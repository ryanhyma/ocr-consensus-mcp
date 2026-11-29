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
import cactus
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

_MIRAGE = None


def _mirage_text(image) -> str:
    """Mirage OCR: join its text lines. `image` is a path or PIL image."""
    global _MIRAGE
    if _MIRAGE is None:
        _MIRAGE = cactus.Mirage()
    out = _MIRAGE.describe(image)
    lines = out.get("text") or []
    return "\n".join(line.get("string", "") for line in lines if line.get("string"))


def _jev_batch(items: list[dict]) -> tuple[list, str | None]:
    """Score items in chunks of 60 (service limit is 64), preserving order."""
    scores: list = []
    error = None
    for start in range(0, len(items), 60):
        try:
            response = httpx.post(JEV_URL, json={"items": items[start:start + 60]}, timeout=300)
            response.raise_for_status()
            scores.extend([x.get("prob_1") for x in response.json().get("results", [])])
        except Exception as exc:
            error = str(exc)[:200]
            scores.extend([None] * len(items[start:start + 60]))
    return scores, error


DEFAULT_MINI_PROMPT = (
    "Convert the document to Markdown. Preserve tables as HTML and formulas "
    "as LaTeX. Output only the content."
)

mcp = MCPServer(
    "ocr-consensus-mcp",
    version="0.3.0",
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


@mcp.tool()
def ocr_document_mirage(path: str) -> str:
    """OCR a local image with Cactus Mirage (51M params, CPU, ~0.6 s).

    Args:
        path: absolute path to an image on the MCP host.
    """
    out = cactus.Mirage().describe(path)
    return json.dumps({
        "path": path,
        "text": "\n".join(line.get("string", "") for line in (out.get("text") or [])),
        "lines": out.get("text") or [],
        "scene": out.get("scene"),
    }, indent=2, ensure_ascii=False)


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


def _crop_pil(image: Image.Image, bbox: list[float], pad: int = 6) -> Image.Image:
    x0, y0, x1, y1 = bbox
    box = (
        max(0, int(x0) - pad),
        max(0, int(y0) - pad),
        min(image.width, int(x1) + pad),
        min(image.height, int(y1) + pad),
    )
    return image.crop(box)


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
    """Run Indra + MiniCPM-OCR + Mirage per page, score each with Jev.

    Args:
        path: absolute path to an image or PDF on the MCP host.
        mode: Indra mode (auto | ocr | text).
        max_pages: 0 = all pages.

    Returns per-page candidates, Jev scores and the chosen text.
    """
    payload = json.loads(ocr_document(path=path, mode=mode))
    if max_pages:
        payload["pages"] = payload["pages"][:max_pages]
    page_b64s = _page_b64_list(path)
    pils = _page_pils(path)
    pages, items = [], []
    for idx, indra_page in enumerate(payload["pages"]):
        indra_text = indra_page["markdown"]
        image_b64 = page_b64s[idx] if idx < len(page_b64s) else page_b64s[-1]
        image_pil = pils[idx] if idx < len(pils) else pils[-1]
        mini_text = _clean_mini(_mini_ocr_b64(image_b64, DEFAULT_MINI_PROMPT), DEFAULT_MINI_PROMPT)
        mirage_text = _mirage_text(image_pil)
        pages.append({"page": idx + 1, "indra": indra_text, "minicpm": mini_text, "mirage": mirage_text})
        for name, text in (("indra", indra_text), ("minicpm", mini_text), ("mirage", mirage_text)):
            items.append({"original_image": image_b64, "render_image": _render_candidate(text), "ocr_text": text})

    scores, jev_error = _jev_batch(items)
    out_pages = []
    for i, page in enumerate(pages):
        vals = {"indra": scores[3 * i], "minicpm": scores[3 * i + 1], "mirage": scores[3 * i + 2]}
        chosen, chosen_score, needs_review = _choose_candidate(page, vals)
        a, b = _norm_lines(page["indra"]), _norm_lines(page["minicpm"])
        matcher = difflib.SequenceMatcher(None, a, b)
        out_pages.append({
            **page,
            "agreement": round(matcher.ratio(), 3),
            "jev_scores": vals,
            "chosen": chosen,
            "chosen_score": chosen_score,
            "chosen_text": page[chosen],
            "needs_review": needs_review,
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


REVIEW_THRESHOLD = float(os.environ.get("OCR_REVIEW_THRESHOLD", "0.5"))


def _choose_candidate(texts: dict[str, str], scores: dict[str, float | None]) -> tuple[str, float | None, bool]:
    """Pick the best-scoring usable candidate, and decide whether it needs review.

    A fallback to different text always needs review, even if the discarded
    candidate had a high score: the score belongs to the text that was thrown
    away, not the text that is returned. The returned text also needs review if
    its own score is missing or below the threshold.
    """
    chosen = max(scores, key=lambda k: scores[k] if scores[k] is not None else -1.0)
    fallback = False
    if not _useful(texts.get(chosen, "")):
        for other in ("minicpm", "mirage", "indra"):
            if other != chosen and _useful(texts.get(other, "")):
                chosen = other
                fallback = True
                break
    chosen_score = scores.get(chosen)
    needs_review = (
        fallback
        or not _useful(texts.get(chosen, ""))
        or chosen_score is None
        or chosen_score < REVIEW_THRESHOLD
    )
    return chosen, chosen_score, needs_review


@mcp.tool()
def ocr_regions(path: str, mode: str = "auto", max_regions: int = 32) -> str:
    """Region-level consensus across all pages.

    Indra blocks -> crop -> Indra + MiniCPM + Mirage candidates -> Jev score per
    region -> assemble winners in reading order.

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
            crop = _crop_pil(image, block["bbox"])
            indra_text = block.get("text") or ""
            mini_text = _clean_mini(_mini_ocr_b64(original, prompt), prompt)
            mirage_text = _mirage_text(crop)
            candidates.append({"page": pidx + 1, "label": label, "bbox": block["bbox"],
                               "indra": indra_text, "minicpm": mini_text, "mirage": mirage_text})
            for text in (indra_text, mini_text, mirage_text):
                items.append({"original_image": original, "render_image": _render_candidate(text), "ocr_text": text})
        page_marks.append((pidx + 1, page_start, len(candidates)))
        if budget <= 0:
            break

    scores, jev_error = _jev_batch(items)
    regions = []
    for i, candidate in enumerate(candidates):
        vals = {"indra": scores[3 * i], "minicpm": scores[3 * i + 1], "mirage": scores[3 * i + 2]}
        chosen, chosen_score, needs_review = _choose_candidate(candidate, vals)
        regions.append({**candidate, "jev_scores": vals, "chosen": chosen,
                        "chosen_score": chosen_score, "text": candidate[chosen],
                        "needs_review": needs_review})

    pages_out = []
    for pnum, start_i, stop in page_marks:
        page_regions = regions[start_i:stop]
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
