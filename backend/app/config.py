from functools import lru_cache
from pathlib import Path
import os

from dotenv import load_dotenv


load_dotenv()


class Settings:
    def __init__(self) -> None:
        # HuggingFace id used by the transformers runtime.
        self.model = os.getenv("OCR_MODEL", "zai-org/GLM-OCR")
        # "transformers" -> run the 0.9B model in-process (works on Apple MPS,
        # CUDA, or CPU). "openai" -> talk to a vLLM/SGLang OpenAI-compatible server.
        self.runtime = os.getenv("OCR_RUNTIME", "transformers").lower()
        # Document-parsing prompt. GLM-OCR supports "Text Recognition:",
        # "Formula Recognition:", and "Table Recognition:".
        self.prompt = os.getenv("OCR_PROMPT", "Text Recognition:")
        # OpenAI-compatible (vLLM/SGLang) server, used when runtime == "openai".
        self.base_url = os.getenv("OCR_BASE_URL", "http://localhost:8080/v1")
        self.api_key = os.getenv("OCR_API_KEY", "EMPTY")
        self.model_served_name = os.getenv("OCR_SERVED_MODEL", "zai-org/GLM-OCR")
        self.mock_ocr = os.getenv("OCR_MOCK", "false").lower() == "true"
        self.pdf_dpi = int(os.getenv("OCR_PDF_DPI", "200"))
        # Max image pixels fed to the vision encoder (transformers runtime).
        # The encoder uses full attention over patches, so a full-res page can
        # need >12 GB. ~1.6 MP (1280x1280) fits a 16 GB Apple Silicon Mac.
        # Raise it for more accuracy if you have more (V)RAM.
        self.max_pixels = int(os.getenv("OCR_MAX_PIXELS", str(1280 * 1280)))
        self.data_dir = Path(os.getenv("OCR_DATA_DIR", "./data")).resolve()
        self.upload_dir = self.data_dir / "uploads"
        self.render_dir = self.data_dir / "rendered"
        self.db_path = self.data_dir / "ocr.sqlite3"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.render_dir.mkdir(parents=True, exist_ok=True)
    return settings
