# OCR Markdown Workspace

Web app for converting uploaded documents into Markdown with [`baidu/Unlimited-OCR`](https://huggingface.co/baidu/Unlimited-OCR), then managing each OCR run as a batch of documents.

## Features

- Create OCR batches by uploading multiple files.
- Track batch and document status.
- View generated Markdown source and a rendered Markdown preview side by side.
- Store metadata and OCR results in SQLite.
- Supports image files directly, renders PDFs page-by-page, and extracts text from common text/Office files before conversion.
- Download results as `.md`.

## Model Runtime

This app targets Unlimited-OCR, a long-horizon document parser (a DeepSeek-OCR derivative) that outputs Markdown natively. Two runtimes are supported.

### SGLang server (default, `OCR_RUNTIME=openai`)

The app calls the model through SGLang's OpenAI-compatible API. Start the server separately (needs a CUDA GPU):

```bash
python -m sglang.launch_server \
  --model baidu/Unlimited-OCR \
  --served-model-name Unlimited-OCR \
  --attention-backend fa3 \
  --page-size 1 \
  --mem-fraction-static 0.8 \
  --context-length 32768 \
  --enable-custom-logit-processor \
  --disable-overlap-schedule \
  --skip-server-warmup \
  --host 0.0.0.0 \
  --port 10000
```

The backend sends `images_config.image_mode` (`gundam` for single images, `base` for multi-page/PDF) and the no-repeat-ngram `custom_params` from the model card. If `sglang` is importable in the backend env, it also forwards the `DeepseekOCRNoRepeatNGramLogitProcessor`; otherwise it relies on the server defaults.

### In-process transformers (`OCR_RUNTIME=transformers`)

Runs the model directly in the backend via `model.infer` / `model.infer_multi`. Requires a CUDA GPU and the transformers stack in `requirements.txt`.

### Mock (`OCR_MOCK=true`)

Returns placeholder Markdown so the UI can be exercised without a model server.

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

Frontend:

```bash
cd frontend
npm install
npm run dev
```

Open the frontend URL printed by Vite.

## Configuration

Backend environment variables:

- `OCR_BASE_URL`: OpenAI-compatible API base URL. Default: `http://localhost:10000/v1`
- `OCR_API_KEY`: API key for the runtime. Default: `EMPTY`
- `OCR_MODEL`: HuggingFace model id (transformers runtime). Default: `baidu/Unlimited-OCR`
- `OCR_SERVED_MODEL`: `--served-model-name` of the SGLang server. Default: `Unlimited-OCR`
- `OCR_RUNTIME`: `openai` for the SGLang/OpenAI-compatible server, or `transformers` to run the model in-process. Default: `openai`
- `OCR_MOCK`: Set to `true` to test the UI without a model server.
- `OCR_PDF_DPI`: DPI used when rendering PDF pages to images. Default: `200`
- `OCR_DATA_DIR`: Storage directory. Default: `./data`

Unlimited-OCR currently needs a CUDA GPU for real inference. On a Mac, use `OCR_MOCK=true` to develop against the UI, or point `OCR_BASE_URL` at a remote SGLang server.

## API

- `POST /api/batches`: upload files and start OCR.
- `GET /api/batches`: list OCR batches.
- `GET /api/batches/{batch_id}`: get batch with documents.
- `GET /api/documents/{document_id}`: get one OCR document.
- `GET /api/documents/{document_id}/download`: download Markdown.
