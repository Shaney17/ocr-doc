# OCR Markdown Workspace

Web app for converting uploaded documents into Markdown with [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR), then managing each OCR run as a batch of documents.

## Features

- Create OCR batches by uploading multiple files.
- Track batch and document status.
- View generated Markdown source and a rendered Markdown preview side by side.
- Store metadata and OCR results in SQLite.
- Supports image files directly, renders PDFs page-by-page, and extracts text from common text/Office files before conversion.
- Download results as `.md`.

## Model Runtime

GLM-OCR is a compact (0.9B) document-parsing model that exports Markdown from images and PDFs. It uses standard `transformers` classes, so it runs locally — including on Apple Silicon (MPS) — without a CUDA GPU.

> `glm_ocr` is a recent architecture, so it needs `transformers` from git (see `requirements.txt`) until it ships in a stable release.

### In-process transformers (default, `OCR_RUNTIME=transformers`)

Runs the model directly in the backend. Picks CUDA, then Apple MPS, then CPU automatically. This is the simplest local path on a Mac.

Verified on an Apple M4 (16 GB): a full A4 page takes ~60–80 s on MPS at the default `OCR_MAX_PIXELS`. The vision encoder runs full attention over image patches, so resolution drives memory — keep `OCR_MAX_PIXELS` at ~1.6 MP on 16 GB machines (higher gives better accuracy but can exceed memory). For speed and accuracy at scale, use a CUDA GPU via the `openai` runtime below.

### OpenAI-compatible server (`OCR_RUNTIME=openai`)

For GPU deployments, serve GLM-OCR with vLLM or SGLang and point the backend at it:

```bash
# vLLM
pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly
pip install git+https://github.com/huggingface/transformers.git
vllm serve zai-org/GLM-OCR --allowed-local-media-path / --port 8080

# or SGLang
python -m sglang.launch_server --model zai-org/GLM-OCR --port 8080
```

Then set `OCR_RUNTIME=openai` and `OCR_BASE_URL=http://<host>:8080/v1`.

### Mock (`OCR_MOCK=true`)

Returns placeholder Markdown so the UI can be exercised without loading the model.

## Quick model test (no full project)

`scripts/test_ocr_to_md.py` loads GLM-OCR and writes Markdown for one image/PDF, without the API or frontend:

```bash
pip install "git+https://github.com/huggingface/transformers.git" torch torchvision pillow accelerate pymupdf
python scripts/test_ocr_to_md.py path/to/file.png
```

## Setup

Backend:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 9000
```

The first OCR run downloads the model weights (~2.6 GB) from HuggingFace.

Frontend:

```bash
cd frontend
npm install
npm run dev
```

Open the frontend URL printed by Vite (default `http://localhost:5173`).

## Configuration

Backend environment variables:

- `OCR_MODEL`: HuggingFace model id. Default: `zai-org/GLM-OCR`
- `OCR_RUNTIME`: `transformers` (local, default) or `openai` (vLLM/SGLang server).
- `OCR_PROMPT`: Parsing task. `Text Recognition:` (default), `Formula Recognition:`, or `Table Recognition:`.
- `OCR_MOCK`: Set to `true` to test the UI without loading the model.
- `OCR_PDF_DPI`: DPI used when rendering PDF pages to images. Default: `200`
- `OCR_MAX_PIXELS`: Max image pixels fed to the vision encoder. Default: `1638400` (1280×1280), which fits a 16 GB Apple Silicon Mac. Raise it for more accuracy if you have more memory.
- `OCR_DATA_DIR`: Storage directory. Default: `./data`
- `OCR_BASE_URL`, `OCR_API_KEY`, `OCR_SERVED_MODEL`: only used when `OCR_RUNTIME=openai`.

## API

- `POST /api/batches`: upload files and start OCR.
- `GET /api/batches`: list OCR batches.
- `GET /api/batches/{batch_id}`: get batch with documents.
- `GET /api/documents/{document_id}`: get one OCR document.
- `GET /api/documents/{document_id}/download`: download Markdown.
