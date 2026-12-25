import os
from pathlib import Path
from pydantic import BaseModel
from typing import List
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

class Settings(BaseModel):
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama")
    HF_TOKEN: str | None = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    # Ollama local server URL (if using Ollama). Example: http://localhost:11434/api/chat
    OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
    # Default Ollama model (use the tag returned by `curl /api/tags`, e.g. "mistral:latest")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "mistral:latest")
    HF_MODEL_NAME: str = os.getenv("HF_MODEL_NAME", "Qwen/Qwen2.5-3B-Instruct")
    HF_DEVICE: str = os.getenv("HF_DEVICE", "auto")
    HF_DTYPE: str = os.getenv("HF_DTYPE", "float16")
    HF_MAX_NEW_TOKENS: int = int(os.getenv("HF_MAX_NEW_TOKENS", "512"))
    HF_TEMPERATURE: float = float(os.getenv("HF_TEMPERATURE", "0.7"))
    HF_TOP_P: float = float(os.getenv("HF_TOP_P", "0.9"))
    HF_DO_SAMPLE: bool = os.getenv("HF_DO_SAMPLE", "true").strip().lower() not in {"0", "false", "no"}
    HF_LOAD_IN_4BIT: bool = os.getenv("HF_LOAD_IN_4BIT", "false").strip().lower() in {"1", "true", "yes"}
    HF_LOAD_IN_8BIT: bool = os.getenv("HF_LOAD_IN_8BIT", "false").strip().lower() in {"1", "true", "yes"}
    VLLM_BASE_URL: str = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000")
    VLLM_MODEL_NAME: str = os.getenv("VLLM_MODEL_NAME", "mistralai/Mistral-7B-Instruct-v0.2")
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(BASE_DIR / 'data' / 'app.db').resolve()}"
    )
    ALLOW_ORIGINS: List[str] = os.getenv(
        "ALLOW_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501"
    ).split(",")

settings = Settings()
