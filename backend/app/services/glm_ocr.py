from __future__ import annotations

from pathlib import Path
import base64
from functools import lru_cache
import logging
import os
from typing import Any

import requests

from ..config import get_settings
from .file_extractors import extract_text, is_image, is_pdf, pdf_to_pngs


logger = logging.getLogger(__name__)

MAX_NEW_TOKENS = 8192


def image_data_uri(path: Path) -> str:
    ext = path.suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext.lstrip('.') or 'png'}"
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{data}"


class GLMOCRClient:
    """Client for zai-org/GLM-OCR. Produces Markdown for each document.

    Two runtimes:
      - ``transformers`` (default): runs the 0.9B model in-process. Works on
        Apple Silicon (MPS), CUDA, or CPU. Good for local use.
      - ``openai``: talks to a vLLM / SGLang OpenAI-compatible server.
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    def document_to_markdown(self, path: Path, document_id: int) -> str:
        if self.settings.mock_ocr:
            return self.mock_markdown(path)

        if is_image(path):
            logger.info("OCR document %s: single image", document_id)
            return self.markdown_from_image(path)
        if is_pdf(path):
            page_dir = self.settings.render_dir / f"document_{document_id}"
            logger.info("OCR document %s: rendering PDF pages", document_id)
            pages = pdf_to_pngs(path, page_dir, dpi=self.settings.pdf_dpi)
            if not pages:
                return ""
            logger.info("OCR document %s: %s pages", document_id, len(pages))
            chunks = [self.markdown_from_image(page) for page in pages]
            return join_pages(chunks)

        # Non-image formats (docx/xlsx/csv/txt/...) are extracted directly; the
        # model only understands images.
        logger.info("OCR document %s: extracting text content", document_id)
        return extract_text(path)

    def markdown_from_image(self, path: Path) -> str:
        if self.settings.runtime == "transformers":
            return self.call_transformers(path)
        return self.call_server(path)

    # -- OpenAI-compatible (vLLM / SGLang) server ------------------------------

    def call_server(self, path: Path) -> str:
        content = [
            {"type": "image_url", "image_url": {"url": image_data_uri(path)}},
            {"type": "text", "text": self.settings.prompt},
        ]
        payload: dict[str, Any] = {
            "model": self.settings.model_served_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": MAX_NEW_TOKENS,
        }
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

    # -- Local transformers runtime (MPS / CUDA / CPU) -------------------------

    def call_transformers(self, path: Path) -> str:
        processor, model, torch = load_transformers_model(
            self.settings.model, self.settings.max_pixels
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": str(path)},
                    {"type": "text", "text": self.settings.prompt},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
        trimmed = generated_ids[0][inputs["input_ids"].shape[1]:]
        result = processor.decode(trimmed, skip_special_tokens=True)
        return clean_markdown(result)

    # -- Mock ------------------------------------------------------------------

    def mock_markdown(self, path: Path) -> str:
        if is_image(path) or is_pdf(path):
            return (
                f"# {path.name}\n\n"
                "This is **mock OCR** output. Set `OCR_MOCK=false` to run GLM-OCR for real "
                "Markdown conversion.\n\n"
                "| Field | Value |\n"
                "| --- | --- |\n"
                "| Status | Demo mode |\n"
                f"| File | {path.name} |\n"
            )
        return extract_text(path)


def join_pages(chunks: list[str]) -> str:
    parts = []
    for index, chunk in enumerate(chunks, start=1):
        body = chunk.strip()
        if not body:
            continue
        parts.append(f"<!-- page {index} -->\n\n{body}")
    return "\n\n---\n\n".join(parts)


def clean_markdown(text: str) -> str:
    if not text:
        return ""
    cleaned = text.strip()
    cleaned = cleaned.removeprefix("```markdown").removeprefix("```md").removeprefix("```")
    cleaned = cleaned.removesuffix("```")
    return cleaned.strip()


@lru_cache(maxsize=1)
def load_transformers_model(model_id: str, max_pixels: int) -> tuple[Any, Any, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.bfloat16
    else:
        device, dtype = "cpu", torch.float32

    logger.info("Loading GLM-OCR processor from %s (max_pixels=%s)", model_id, max_pixels)
    # Cap the vision-encoder resolution so a full-res page does not blow up
    # memory (the encoder runs full attention over image patches).
    processor = AutoProcessor.from_pretrained(
        model_id, size={"longest_edge": max_pixels, "shortest_edge": 12544}
    )
    logger.info("Loading GLM-OCR model from %s (device=%s, dtype=%s)", model_id, device, dtype)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).eval()
    model = model.to(device)
    logger.info("GLM-OCR model is ready on %s", device)
    return processor, model, torch
