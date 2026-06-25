from functools import lru_cache
from pathlib import Path
import os

from dotenv import load_dotenv


load_dotenv()


class Settings:
    def __init__(self) -> None:
        # OpenAI-compatible (SGLang) server endpoint for baidu/Unlimited-OCR.
        self.base_url = os.getenv("OCR_BASE_URL", "http://localhost:10000/v1")
        self.api_key = os.getenv("OCR_API_KEY", "EMPTY")
        # HuggingFace id used by the transformers runtime.
        self.model = os.getenv("OCR_MODEL", "baidu/Unlimited-OCR")
        # served-model-name announced by the SGLang server.
        self.model_served_name = os.getenv("OCR_SERVED_MODEL", "Unlimited-OCR")
        # "openai" -> talk to an SGLang/OpenAI-compatible server.
        # "transformers" -> run the model in-process (needs a GPU).
        self.runtime = os.getenv("OCR_RUNTIME", "openai").lower()
        self.mock_ocr = os.getenv("OCR_MOCK", "false").lower() == "true"
        self.pdf_dpi = int(os.getenv("OCR_PDF_DPI", "200"))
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
