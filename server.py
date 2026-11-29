"""ocr-consensus-mcp — one MCP server, several OCR engines, Jev-scored consensus.

Engines:
  * Indra OCR (Datalab) — ONNX, CPU, layout + markdown
  * MiniCPM-OCR 1.0 (OpenBMB) — served by llama.cpp, image -> markdown
  * MiniCPM-OCR Jev (OpenBMB) — 2B correctness scorer, served by llama.cpp
    behind its official score service

The server is intentionally thin: it normalises file paths, calls the engines,
and returns JSON. Model processes are separate, so any of them can run on CPU
or GPU and can be swapped without restarting the MCP server.
"""

from __future__ import annotations

import base64
import difflib
import io
import json
import mimetypes
import os
import re

import httpx
import indra_ocr
from mcp.server.mcpserver import MCPServer
from PIL import Image, ImageDraw, ImageFont

MCP_HOST = os.environ.get("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.environ.get("MCP_PORT", "8936"))

MINICPM_URL = os.environ.get(
    "MINICPM_OCR_URL", "http://127.0.0.1:8091/v1/chat/completions"
)
JEV_URL = os.environ.get("JEV_URL", "http://127.0.0.1:18501/v1/score")
MINICPM_MODEL = os.environ.get("MINICPM_OCR_MODEL", "MiniCPM-OCR")
INDRA_THREADS = int(os.environ.get("INDRA_THREADS", "0")) or (os.cpu_count() or 4)
RENDER_FONT = os.environ.get(
    "OCR_RENDER_FONT",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)

DEFAULT_MINI_PROMPT = (
    "Convert the document to Markdown. Preserve tables as HTML and formulas "
    "as LaTeX. Output only the content."
)

mcp = MCPServer(
    "ocr-consensus-mcp",
    version="0.2.0",
    instructions=(
        "Multi-engine OCR with a Jev-scored consensus. "
        "`ocr_document` runs Indra OCR (CPU, layout + markdown). "
        "`ocr_document_minicpm` runs MiniCPM-OCR via llama.cpp. "
        "`ocr_consensus` runs both, scores each candidate with MiniCPM-OCR-Jev, "
        "and returns the winner plus the score for each engine. "
        "All tools take an absolute path on the MCP host."
    ),
)


# --------------------------------------------------------------------------- #
# Indra OCR
# --------------------------------------------------------------------------- #
@mcp.tool()
def ocr_document(
    path: str,
    mode: str = "auto",
    dpi: int = 200,
    max_pages: int = 0,
    math: bool = False,
) -> str:
    """OCR a local image or PDF with Indra OCR (CPU, ONNX).

    Args:
        path: absolute path to an image or PDF on the MCP host.
        mode: auto | ocr | text. `auto` uses a PDF text layer where it passes checks.
        dpi: render resolution for PDFs (default 200).
        max_pages: 0 means all pages.
        math: write math as inline LaTeX (slower).
    """
    conv = indra_ocr.load(threads=INDRA_THREADS, dpi=dpi, mode=mode, math=math)
    pages = []
    for i, page in conv.convert(path, max_pages=max_pages or 100000):
        pages.append(
            {
                "page": i + 1,
                "source": page.source,
                "markdown": page.markdown,
                "text": page.text,
                "lines": [
                    {"box": list(line.box), "text": line.text, "conf": line.conf}
                    for line in page.lines
                ],
                "blocks": page.blocks,
                "rotation": page.rotation,
                "timings": page.timings,
            }
        )
    return json.dumps({"path": path, "pages": pages}, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# MiniCPM-OCR
# --------------------------------------------------------------------------- #
@mcp.tool()
def ocr_document_minicpm(
    path: str,
    prompt: str = DEFAULT_MINI_PROMPT,
    max_tokens: int = 1024,
) -> str:
    """OCR a local image with MiniCPM-OCR 1.0 through a llama.cpp server.

    Args:
        path: absolute path to an image on the MCP host.
        prompt: instruction sent with the image.
        max_tokens: output cap.
    """
    mime = mimetypes.guess_type(path)[0] or "image/png"
    data = base64.b64encode(open(path, "rb").read()).decode()
    body = {
        "model": MINICPM_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{data}"},
                    },
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    response = httpx.post(MINICPM_URL, json=body, timeout=300)
    response.raise_for_status()
    return response.json()["choices"][0]["message"].get("content", "")


def _mini_ocr_b64(image_b64: str, prompt: str, max_tokens: int = 1024) -> str:
    body = {
        "model": MINICPM_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    response = httpx.post(MINICPM_URL, json=body, timeout=300)
    response.raise_for_status()
    return response.json()["choices"][0]["message"].get("content", "")


REGION_PROMPTS = {
    "Table": "Extract this table as HTML. Preserve rows and columns. Output only the table.",
    "Formula": "Transcribe the formula as LaTeX. Output only the formula.",
    "Section-Header": "Transcribe this heading exactly. Output only the text.",
}


# --------------------------------------------------------------------------- #
# Consensus + Jev
# --------------------------------------------------------------------------- #
def _norm_lines(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            out.append(line)
    return out


def _render_candidate(text: str, width: int = 1000, height: int = 1400) -> str:
    """Render candidate OCR text to a white page, for Jev's render input."""
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype(RENDER_FONT, 20)
    except Exception:
        font = ImageFont.load_default()

    max_chars = 95
    lines: list[str] = []
    for line in text.splitlines():
        while len(line) > max_chars:
            lines.append(line[:max_chars])
            line = line[max_chars:]
        lines.append(line)

    draw.multiline_text(
        (24, 24), "\n".join(lines), fill="black", font=font, spacing=6
    )
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _page_pils(path: str) -> list[Image.Image]:
    """All pages/images as PIL images (one entry per PDF page)."""
    if path.lower().endswith(
        (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
    ):
        return [Image.open(path).convert("RGB")]
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    return [page.render(scale=2).to_pil().convert("RGB") for page in pdf]


def _crop_b64(image: Image.Image, bbox: list[float], pad: int = 6) -> str:
    x0, y0, x1, y1 = bbox
    box = (
        max(0, int(x0) - pad),
        max(0, int(y0) - pad),
        min(image.width, int(x1) + pad),
        min(image.height, int(y1) + pad),
    )
    crop = image.crop(box)
    buf = io.BytesIO()
    crop.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _page_b64_list(path: str) -> list[str]:
    """Base64 of every page/image, without a data: prefix (Jev contract)."""
    if path.lower().endswith(
        (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
    ):
        return [base64.b64encode(open(path, "rb").read()).decode()]
    return [base64.b64encode(_pil_png(img)).decode() for img in _page_pils(path)]


def _pil_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


@mcp.tool()
def ocr_consensus(path: str, mode: str = "auto", max_pages: int = 0) -> str:
    """Run Indra + MiniCPM-OCR per page, score both candidates with Jev.

    Args:
        path: absolute path to an image or PDF on the MCP host.
        mode: Indra mode (auto | ocr | text).
        max_pages: 0 = all pages.

    Returns per-page models, Jev scores and the chosen text, plus an assembled
    markdown document. Without Jev the texts are still returned.
    """
    payload = json.loads(ocr_document(path=path, mode=mode))
    if max_pages:
        payload["pages"] = payload["pages"][:max_pages]
    page_b64s = _page_b64_list(path)
    pages = []
    items = []
    for idx, indra_page in enumerate(payload["pages"]):
        indra_text = indra_page["markdown"]
        image_b64 = page_b64s[idx] if idx < len(page_b64s) else page_b64s[-1]
        mini_text = _clean_mini(_mini_ocr_b64(image_b64, DEFAULT_MINI_PROMPT), DEFAULT_MINI_PROMPT)
        pages.append({"page": idx + 1, "indra": indra_text, "minicpm": mini_text})
        items.append({"original_image": image_b64, "render_image": _render_candidate(indra_text), "ocr_text": indra_text})
        items.append({"original_image": image_b64, "render_image": _render_candidate(mini_text), "ocr_text": mini_text})

    scores = [None] * len(items)
    jev_error = None
    if items:
        try:
            response = httpx.post(JEV_URL, json={"items": items}, timeout=300)
            response.raise_for_status()
            scores = [x.get("prob_1") for x in response.json().get("results", [])]
        except Exception as exc:
            jev_error = str(exc)[:200]

    out_pages = []
    for i, page in enumerate(pages):
        s_indra, s_mini = scores[2 * i], scores[2 * i + 1]
        chosen = "indra"
        if s_mini is not None and s_indra is not None and s_mini > s_indra:
            chosen = "minicpm"
        elif s_indra is None and s_mini is not None:
            chosen = "minicpm"
        a, b = _norm_lines(page["indra"]), _norm_lines(page["minicpm"])
        matcher = difflib.SequenceMatcher(None, a, b)
        out_pages.append({
            **page,
            "agreement": round(matcher.ratio(), 3),
            "jev_scores": {"indra": s_indra, "minicpm": s_mini},
            "chosen": chosen,
            "chosen_text": page[chosen],
            "needs_review": s_indra is None or s_mini is None or max(s_indra, s_mini) < 0.5,
        })

    return json.dumps({
        "path": path,
        "pages": out_pages,
        "jev_error": jev_error,
        "chosen_text": "\n\n".join(p["chosen_text"] for p in out_pages),
    }, indent=2, ensure_ascii=False)


def _clean_mini(text: str, prompt: str) -> str:
    """Drop a prompt echo some crops produce, e.g. 'Output only the text:'."""
    text = (text or "").strip()
    for marker in (prompt, "Output only the text:", "Output only the content:", "Output only the table:", "Output only the formula:"):
        if marker and text.startswith(marker):
            text = text[len(marker):].lstrip(" :\n")
    return text.strip()


def _dedupe_plain(text: str) -> str:
    """Drop repeated non-HTML lines (overlapping layout blocks cause these)."""
    seen, out = set(), []
    for line in text.splitlines():
        key = re.sub(r"\s+", " ", line).strip().lower()
        if line.lstrip().startswith("<") or not key:
            out.append(line); continue
        if key in seen:
            continue
        seen.add(key); out.append(line)
    return "\n".join(out)


def _useful(text: str) -> bool:
    text = (text or "").strip()
    return len(text) >= 2 and any(ch.isalnum() for ch in text)


@mcp.tool()
def ocr_regions(path: str, mode: str = "auto", max_regions: int = 32) -> str:
    """Region-level consensus across all pages.

    Indra layout blocks -> crop -> Indra + MiniCPM candidates -> Jev score per
    region -> assemble winners in reading order, page by page.

    Args:
        path: absolute path to an image or PDF on the MCP host.
        mode: Indra mode (auto | ocr | text).
        max_regions: total blocks scored across all pages.
    """
    payload = json.loads(ocr_document(path=path, mode=mode))
    pils = _page_pils(path)
    items, candidates, page_marks = [], [], []
    budget = max_regions
    for pidx, page in enumerate(payload["pages"]):
        blocks = [b for b in (page.get("blocks") or []) if b.get("bbox") and b.get("text")]
        blocks = blocks[: max(0, budget)]
        budget -= len(blocks)
        image = pils[pidx] if pidx < len(pils) else pils[-1]
        page_start = len(candidates)
        for block in blocks:
            label = block.get("label") or "Text"
            prompt = REGION_PROMPTS.get(label, "Transcribe this region as Markdown. Output only the content.")
            original = _crop_b64(image, block["bbox"])
            indra_text = block.get("text") or ""
            mini_text = _clean_mini(_mini_ocr_b64(original, prompt), prompt)
            candidates.append({"page": pidx + 1, "label": label, "bbox": block["bbox"], "indra": indra_text, "minicpm": mini_text})
            items.append({"original_image": original, "render_image": _render_candidate(indra_text), "ocr_text": indra_text})
            items.append({"original_image": original, "render_image": _render_candidate(mini_text), "ocr_text": mini_text})
        page_marks.append((pidx + 1, page_start, len(candidates)))
        if budget <= 0:
            break

    scores = [None] * len(items)
    jev_error = None
    if items:
        try:
            response = httpx.post(JEV_URL, json={"items": items}, timeout=300)
            response.raise_for_status()
            scores = [x.get("prob_1") for x in response.json().get("results", [])]
        except Exception as exc:
            jev_error = str(exc)[:200]

    regions = []
    for i, candidate in enumerate(candidates):
        s_indra, s_mini = scores[2 * i], scores[2 * i + 1]
        chosen = "indra"
        if s_mini is not None and s_indra is not None and s_mini > s_indra:
            chosen = "minicpm"
        elif s_indra is None and s_mini is not None:
            chosen = "minicpm"
        if not _useful(candidate[chosen]):
            other = "minicpm" if chosen == "indra" else "indra"
            if _useful(candidate[other]):
                chosen = other
        text = candidate[chosen]
        top = max([x for x in (s_indra, s_mini) if x is not None], default=None)
        regions.append({**candidate, "jev_scores": {"indra": s_indra, "minicpm": s_mini},
                        "chosen": chosen, "text": text, "needs_review": top is None or top < 0.5})

    pages_out = []
    for pnum, start, stop in page_marks:
        page_regions = regions[start:stop]
        pages_out.append({
            "page": pnum,
            "regions": page_regions,
            "markdown": _dedupe_plain("\n\n".join(r["text"].strip() for r in page_regions if r["text"].strip())),
        })

    return json.dumps({
        "path": path,
        "pages": pages_out,
        "regions": regions,
        "jev_error": jev_error,
        "markdown": "\n\n".join(p["markdown"] for p in pages_out),
    }, indent=2, ensure_ascii=False)


def main() -> None:
    mcp.run(transport="streamable-http", host=MCP_HOST, port=MCP_PORT)


if __name__ == "__main__":
    main()
