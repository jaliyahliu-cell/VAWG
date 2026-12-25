import os
import threading
from typing import Any, Dict, List

import requests

from ..core.settings import settings

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        from transformers import BitsAndBytesConfig
    except ImportError:  # pragma: no cover - optional dependency
        BitsAndBytesConfig = None  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore
    AutoModelForCausalLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    BitsAndBytesConfig = None  # type: ignore


_HF_MODEL = None
_HF_TOKENIZER = None
_HF_LOCK = threading.Lock()


def _get_ollama_url() -> str:
    return os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")


def call_llama_chat(messages: List[Dict[str, str]], model: str, timeout: int = 120) -> str:
    """Send a chat request to an Ollama-compatible endpoint."""
    url = _get_ollama_url()
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
    }

    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to call Ollama at {url}: {exc}") from exc

    try:
        data = resp.json()
    except ValueError as exc:
        raise RuntimeError("Invalid JSON response from Ollama") from exc

    if isinstance(data, dict):
        message_obj = data.get("message")
        if isinstance(message_obj, dict) and "content" in message_obj:
            return message_obj["content"]
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message")
                if isinstance(message, dict) and "content" in message:
                    return message["content"]
                if "text" in first:
                    return first["text"]

    return str(data)


def call_vllm_chat(
    messages: List[Dict[str, str]],
    model: str,
    base_url: str,
    temperature: float = 0.7,
    max_tokens: int = 300,
    timeout: int = 120,
) -> str:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to call vLLM at {url}: {exc}") from exc

    try:
        data = resp.json()
    except ValueError as exc:
        raise RuntimeError("Invalid JSON response from vLLM") from exc

    if isinstance(data, dict):
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message")
                if isinstance(message, dict) and "content" in message:
                    return message["content"]
                if "text" in first:
                    return first["text"]

    return str(data)


def _resolve_dtype(value: str):
    if not torch:
        return None
    normalized = value.strip().lower()
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(normalized, torch.float16)


def _resolve_device_map(value: str | None) -> Any:
    normalized = (value or "").strip().lower()
    if not normalized:
        return {"": 0}
    if normalized in {"auto", "balanced"}:
        return "auto"
    if normalized in {"cuda", "cuda:0", "0", "gpu0", "single"}:
        return {"": 0}
    return normalized


def _ensure_qwen_components():
    if AutoModelForCausalLM is None or AutoTokenizer is None or torch is None:
        raise RuntimeError(
            "Hugging Face transformers and torch must be installed to use the Hugging Face provider."
        )

    global _HF_MODEL, _HF_TOKENIZER
    if _HF_MODEL is not None and _HF_TOKENIZER is not None:
        return _HF_TOKENIZER, _HF_MODEL

    with _HF_LOCK:
        if _HF_MODEL is not None and _HF_TOKENIZER is not None:
            return _HF_TOKENIZER, _HF_MODEL

        model_name = settings.HF_MODEL_NAME
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            trust_remote_code=True,
        )
        load_kwargs = {
            "device_map": _resolve_device_map(settings.HF_DEVICE),
            "trust_remote_code": True,
        }
        if settings.HF_TOKEN:
            load_kwargs["token"] = settings.HF_TOKEN
        dtype = _resolve_dtype(settings.HF_DTYPE)
        if settings.HF_LOAD_IN_4BIT:
            if not BitsAndBytesConfig:
                raise RuntimeError("bitsandbytes is required when HF_LOAD_IN_4BIT is enabled.")
            if torch is None:
                raise RuntimeError("PyTorch is required for 4-bit quantization.")
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        elif settings.HF_LOAD_IN_8BIT:
            if not BitsAndBytesConfig:
                raise RuntimeError("bitsandbytes is required when HF_LOAD_IN_8BIT is enabled.")
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif dtype is not None:
            load_kwargs["torch_dtype"] = dtype

        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        model.eval()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        _HF_MODEL = model
        _HF_TOKENIZER = tokenizer
        return tokenizer, model


def preload_hf_model():
    """Ensure the Hugging Face tokenizer/model are materialized once at startup."""
    tokenizer, model = _ensure_qwen_components()
    return tokenizer, model


def get_model_and_tokenizer():
    """Public accessor guaranteeing single-load semantics for tokenizer/model."""
    return _ensure_qwen_components()


def _normalize_chat_role(role: str) -> str:
    normalized = (role or "user").strip().lower()
    if normalized in {"system", "assistant", "user"}:
        return normalized
    if normalized in {"perpetrator", "perp"}:
        return "assistant"
    if normalized in {"victim", "survivor"}:
        return "user"
    return "user"


def _prepare_qwen_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    prepared: List[Dict[str, str]] = []
    for message in messages:
        role = _normalize_chat_role(message.get("role", "user"))
        prepared.append({"role": role, "content": message.get("content", "")})
    return prepared


def call_qwen_chat(messages: List[Dict[str, str]]) -> str:
    tokenizer, model = get_model_and_tokenizer()
    if tokenizer is None or model is None:
        raise RuntimeError("Hugging Face provider is not initialized.")

    chat_messages = _prepare_qwen_messages(messages)
    prompt_text = tokenizer.apply_chat_template(
        chat_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt")
    if torch:
        inputs = inputs.to(model.device)

    generation_kwargs = {
        "max_new_tokens": settings.HF_MAX_NEW_TOKENS,
        "temperature": settings.HF_TEMPERATURE,
        "top_p": settings.HF_TOP_P,
        "do_sample": settings.HF_DO_SAMPLE,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    with torch.no_grad():
        output = model.generate(**inputs, **generation_kwargs)

    generated = output[:, inputs.input_ids.shape[-1]:]
    text = tokenizer.decode(generated[0], skip_special_tokens=True)
    return text.strip()


def ollama_healthcheck(timeout: int = 5) -> bool:
    url = _get_ollama_url()
    try:
        resp = requests.options(url, timeout=timeout)
        return resp.status_code < 500
    except requests.RequestException:
        return False