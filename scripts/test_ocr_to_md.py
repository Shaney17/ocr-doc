"""Standalone smoke test for zai-org/GLM-OCR -> Markdown.

No FastAPI / frontend / DB. Loads the 0.9B GLM-OCR model and parses one image
(or each page of a PDF), then writes the Markdown to ./ocr_out/result.md.

Runs on Apple Silicon (MPS), CUDA, or CPU.

Usage:
    pip install "git+https://github.com/huggingface/transformers.git" torch torchvision pillow accelerate pymupdf
    python test_ocr_to_md.py path/to/image.jpg
    python test_ocr_to_md.py path/to/doc.pdf
"""

import os
import sys
import tempfile

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "zai-org/GLM-OCR"
PROMPT = "Text Recognition:"
OUT = "ocr_out"
# Cap vision-encoder resolution so a full page fits in memory (~1.6 MP works on
# a 16 GB Apple Silicon Mac). Raise it if you have more (V)RAM.
MAX_PIXELS = 1280 * 1280


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.float32


def pdf_to_images(pdf_path, dpi=200):
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    tmp = tempfile.mkdtemp(prefix="pdf_ocr_")
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    paths = []
    for i, page in enumerate(doc):
        p = os.path.join(tmp, f"page_{i + 1:04d}.png")
        page.get_pixmap(matrix=mat).save(p)
        paths.append(p)
    doc.close()
    return paths


def parse_image(processor, model, device, image_path):
    messages = [{"role": "user", "content": [
        {"type": "image", "url": image_path},
        {"type": "text", "text": PROMPT},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )
    inputs.pop("token_type_ids", None)
    inputs = inputs.to(device)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
    return processor.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main(path):
    os.makedirs(OUT, exist_ok=True)
    device, dtype = pick_device()
    print(f"[device] {device} ({dtype})")
    processor = AutoProcessor.from_pretrained(
        MODEL, size={"longest_edge": MAX_PIXELS, "shortest_edge": 12544}
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=dtype, low_cpu_mem_usage=True
    ).eval().to(device)

    if path.lower().endswith(".pdf"):
        pages = pdf_to_images(path)
        md = "\n\n---\n\n".join(parse_image(processor, model, device, p) for p in pages)
    else:
        md = parse_image(processor, model, device, path)

    out_file = os.path.join(OUT, "result.md")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(md)
    print("\n===== MARKDOWN =====\n")
    print(md[:2000])
    print(f"\n[saved] {out_file}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python test_ocr_to_md.py <image-or-pdf>")
    main(sys.argv[1])
