from __future__ import annotations

from pathlib import Path
import base64
from functools import lru_cache
import logging
import os
import tempfile
from typing import Any

import requests

from ..config import get_settings
from .file_extractors import extract_text, is_image, is_pdf, pdf_to_pngs


logger = logging.getLogger(__name__)


# Prompts and per-mode tuning taken from the baidu/Unlimited-OCR model card.
SINGLE_PROMPT = "document parsing."
MULTI_PROMPT = "Multi page parsing."
SINGLE_IMAGE_MODE = "gundam"
MULTI_IMAGE_MODE = "base"
SINGLE_NGRAM_WINDOW = 128
MULTI_NGRAM_WINDOW = 1024
NGRAM_SIZE = 35
MAX_LENGTH = 32768


def encode_image(path: Path) -> dict:
    ext = path.suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext.lstrip('.') or 'png'}"
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


class UnlimitedOCRClient:
    """Client for baidu/Unlimited-OCR. Produces Markdown for each document."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def document_to_markdown(self, path: Path, document_id: int) -> str:
        if self.settings.mock_ocr:
            return self.mock_markdown(path)

        if is_image(path):
            logger.info("OCR document %s: single image", document_id)
            return self.markdown_from_images([path], single=True)
        if is_pdf(path):
            page_dir = self.settings.render_dir / f"document_{document_id}"
            logger.info("OCR document %s: rendering PDF pages", document_id)
            pages = pdf_to_pngs(path, page_dir, dpi=self.settings.pdf_dpi)
            if not pages:
                return ""
            logger.info("OCR document %s: %s rendered pages", document_id, len(pages))
            return self.markdown_from_images(pages, single=False)

        # Non-image formats (docx/xlsx/csv/txt/...) are extracted directly; the
        # model only understands images. extract_text already returns Markdown-
        # friendly content (HTML tables render fine through rehype-raw).
        logger.info("OCR document %s: extracting text content", document_id)
        return extract_text(path)

    def markdown_from_images(self, paths: list[Path], single: bool) -> str:
        if self.settings.runtime == "transformers":
            return self.call_transformers(paths, single=single)
        return self.call_server(paths, single=single)

    # -- OpenAI-compatible (SGLang) server -------------------------------------

    def call_server(self, paths: list[Path], single: bool) -> str:
        prompt = SINGLE_PROMPT if single else MULTI_PROMPT
        image_mode = SINGLE_IMAGE_MODE if single else MULTI_IMAGE_MODE
        ngram_window = SINGLE_NGRAM_WINDOW if single else MULTI_NGRAM_WINDOW

        content = [{"type": "text", "text": prompt}] + [encode_image(p) for p in paths]
        payload: dict[str, Any] = {
            "model": self.settings.model_served_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "skip_special_tokens": False,
            "images_config": {"image_mode": image_mode},
            "custom_params": {"ngram_size": NGRAM_SIZE, "window_size": ngram_window},
            "stream": False,
        }

        logit_processor = self.no_repeat_logit_processor()
        if logit_processor is not None:
            payload["custom_logit_processor"] = logit_processor

        session = requests.Session()
        session.trust_env = False
        url = self.settings.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key and self.settings.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self.settings.api_key}"

        response = session.post(url, headers=headers, json=payload, timeout=1200)
        response.raise_for_status()
        data = response.json()
        result = data["choices"][0]["message"]["content"] or ""
        return clean_markdown(result)

    @staticmethod
    def no_repeat_logit_processor() -> str | None:
        """Serialized no-repeat-ngram processor; optional (needs sglang client)."""
        try:
            from sglang.srt.sampling.custom_logit_processor import (
                DeepseekOCRNoRepeatNGramLogitProcessor,
            )
        except Exception:
            logger.debug("sglang not installed client-side; skipping custom_logit_processor")
            return None
        return DeepseekOCRNoRepeatNGramLogitProcessor.to_str()

    # -- Local transformers runtime --------------------------------------------

    def call_transformers(self, paths: list[Path], single: bool) -> str:
        tokenizer, model = load_transformers_model(self.settings.model)
        with tempfile.TemporaryDirectory(prefix="unlimited_ocr_") as out_dir:
            if single:
                result = model.infer(
                    tokenizer,
                    prompt="<image>" + SINGLE_PROMPT,
                    image_file=str(paths[0]),
                    output_path=out_dir,
                    base_size=1024,
                    image_size=640,
                    crop_mode=True,
                    max_length=MAX_LENGTH,
                    no_repeat_ngram_size=NGRAM_SIZE,
                    ngram_window=SINGLE_NGRAM_WINDOW,
                    save_results=True,
                )
            else:
                result = model.infer_multi(
                    tokenizer,
                    prompt="<image>" + MULTI_PROMPT,
                    image_files=[str(p) for p in paths],
                    output_path=out_dir,
                    image_size=1024,
                    max_length=MAX_LENGTH,
                    no_repeat_ngram_size=NGRAM_SIZE,
                    ngram_window=MULTI_NGRAM_WINDOW,
                    save_results=True,
                )
            text = result if isinstance(result, str) else read_saved_markdown(Path(out_dir))
        return clean_markdown(text or "")

    # -- Mock ------------------------------------------------------------------

    def mock_markdown(self, path: Path) -> str:
        if is_image(path) or is_pdf(path):
            return (
                f"# {path.name}\n\n"
                "This is **mock OCR** output. Start the Unlimited-OCR server (SGLang) and set "
                "`OCR_MOCK=false` for real Markdown conversion.\n\n"
                "| Field | Value |\n"
                "| --- | --- |\n"
                "| Status | Demo mode |\n"
                f"| File | {path.name} |\n"
            )
        return extract_text(path)


def clean_markdown(text: str) -> str:
    if not text:
        return ""
    cleaned = text.strip()
    cleaned = cleaned.removeprefix("```markdown").removeprefix("```md").removeprefix("```")
    cleaned = cleaned.removesuffix("```")
    return cleaned.strip()


def read_saved_markdown(out_dir: Path) -> str:
    """Fallback: read the markdown file Unlimited-OCR saves under output_path."""
    for pattern in ("*.mmd", "*.md", "*.txt"):
        files = sorted(out_dir.rglob(pattern))
        if files:
            return "\n\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)
    return ""


@lru_cache(maxsize=1)
def load_transformers_model(model_id: str) -> tuple[Any, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from transformers import AutoModel, AutoTokenizer

    logger.info("Loading Unlimited-OCR tokenizer from %s", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    logger.info("Loading Unlimited-OCR model from %s", model_id)
    model = AutoModel.from_pretrained(
        model_id,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    ).eval()
    if torch.cuda.is_available():
        model = model.cuda()
        logger.info("Unlimited-OCR model on CUDA")
    else:
        logger.warning("CUDA not available; Unlimited-OCR transformers runtime expects a GPU")
    return tokenizer, model
