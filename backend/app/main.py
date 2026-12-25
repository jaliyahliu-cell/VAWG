import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
logging.basicConfig(level=logging.INFO)

try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover - torch is optional for non-HF providers
    torch = None  # type: ignore

from .db.session import engine, Base
from .core.settings import settings
from .services.llm import preload_hf_model

from .api.v1 import setup as setup_routes
from .api.v1 import dialogue as dialogue_routes
from .api.v1 import message as message_routes
from .api.v1 import export as export_routes
from .api.v1 import generate as generate_routes
from .api.v1 import planner as planner_routes

MODEL_READY = False
MODEL_ERROR: str | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL_READY, MODEL_ERROR
    Base.metadata.create_all(bind=engine)
    provider = (settings.LLM_PROVIDER or "").strip().lower()
    MODEL_READY = False
    MODEL_ERROR = None
    if provider == "huggingface":
        try:
            tokenizer, model = preload_hf_model()
            if torch is None:
                raise RuntimeError("PyTorch is required for the Hugging Face provider")
            sample_inputs = tokenizer("hi", return_tensors="pt")
            sample_inputs = {key: value.to(model.device) for key, value in sample_inputs.items()}
            with torch.inference_mode():
                model.generate(**sample_inputs, max_new_tokens=1)
            MODEL_READY = True
            print("✅ Hugging Face model loaded once and warmed up")
        except Exception as exc:  # pragma: no cover - startup log only
            MODEL_ERROR = str(exc)
            print(f"⚠️ Failed to preload Hugging Face model: {exc}")
    else:
        MODEL_READY = True
    try:
        yield
    finally:
        MODEL_READY = False

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(setup_routes.router, prefix="/api/v1/setup", tags=["setup"])
app.include_router(dialogue_routes.router, prefix="/api/v1", tags=["dialogue"])
app.include_router(message_routes.router, prefix="/api/v1", tags=["message"])
app.include_router(export_routes.router, prefix="/api/v1", tags=["export"])
app.include_router(generate_routes.router, prefix="/api/v1", tags=["generate"])
app.include_router(planner_routes.router, prefix="/api/v1", tags=["planner"])

@app.get("/api/v1/health")
def health_check():
    return {"status": "ok"}


@app.get("/api/v1/ready")
def readiness_check():
    return {"ready": MODEL_READY, "error": MODEL_ERROR}