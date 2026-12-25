import csv
import json
import re
from io import StringIO
from typing import Any, Dict, List, Optional

from ..core.settings import settings
from .llm import call_llama_chat, call_qwen_chat, ollama_healthcheck


def extract_character_profiles(
    content: str,
    file_type: str,
    provider_override: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Empty content for extraction.")

    normalized_type = (file_type or "").strip().lower()
    structured_rows = _parse_structured_rows(content, normalized_type)

    provider = (provider_override or settings.LLM_PROVIDER or "ollama").strip().lower()
    ollama_model_override: Optional[str] = None
    if provider == "ollama_qwen3":
        provider = "ollama"
        ollama_model_override = "qwen3:latest"
    elif provider == "ollama_dolphin_llama3":
        provider = "ollama"
        ollama_model_override = "dolphin-llama3:latest"
    elif provider == "ollama_gemma3":
        provider = "ollama"
        ollama_model_override = "gemma3:4b"

    system_prompt = (
        "You extract participants from scenario files for a safety training dataset. "
        "Return only JSON, no markdown or prose."
    )
    if structured_rows:
        structured_json = json.dumps(structured_rows, ensure_ascii=False, indent=2)
        user_prompt = (
            "Normalize the following list of participants. "
            "Return a JSON array with the SAME LENGTH and SAME ORDER. "
            "Each item may include: role, role_name, age, occupation, description, relationship_with, relationship_detail. "
            "If the role is unclear or missing, set role to 'other'. "
            "Return only JSON.\n\n"
            f"Input rows:\n{structured_json}"
        )
    else:
        user_prompt = (
            "Extract participants from the following file content. "
            "Return a JSON array of objects. Each object may include: "
            "role, role_name, age, occupation, description, relationship_with, relationship_detail. "
            "If the role is unclear or missing, set role to 'other'. "
            f"File type: {file_type}.\n\n"
            f"Content:\n{content}"
        )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    if provider == "huggingface":
        reply_text = call_qwen_chat(messages)
    elif provider == "ollama":
        if not settings.OLLAMA_URL:
            raise RuntimeError("OLLAMA_URL is not configured.")
        if not ollama_healthcheck():
            raise RuntimeError("Ollama server is not reachable.")
        model_name = ollama_model_override or settings.OLLAMA_MODEL or "llama3:latest"
        reply_text = call_llama_chat(messages, model=model_name)
    else:
        raise RuntimeError(f"Unsupported LLM provider '{provider}'.")

    parsed = _parse_json_list(reply_text)

    if structured_rows:
        base = [_clean_entry(item) for item in structured_rows]
        if len(parsed) == len(base):
            merged: List[Dict[str, Any]] = []
            for idx, base_item in enumerate(base):
                ai_item = _clean_entry(parsed[idx])
                merged_item = {**base_item}
                for key, value in ai_item.items():
                    if value:
                        merged_item[key] = value
                merged.append(merged_item)
            return merged
        return base

    return [_clean_entry(item) for item in parsed]


def _parse_json_list(reply_text: str) -> List[Dict[str, Any]]:
    if not isinstance(reply_text, str) or not reply_text.strip():
        raise RuntimeError("LLM returned empty response.")

    text = reply_text.strip()
    obj = _try_json_loads(text)
    if obj is not None:
        return _coerce_list(obj)

    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fenced:
        inner = fenced.group(1).strip()
        obj = _try_json_loads(inner)
        if obj is not None:
            return _coerce_list(obj)

    array_text = _extract_top_level(text, "[", "]")
    if array_text:
        obj = _try_json_loads(array_text)
        if obj is not None:
            return _coerce_list(obj)

    obj_text = _extract_top_level(text, "{", "}")
    if obj_text:
        obj = _try_json_loads(obj_text)
        if obj is not None:
            return _coerce_list(obj)

    raise RuntimeError("Unable to parse JSON list from LLM response.")


def _try_json_loads(value: str) -> Optional[Any]:
    try:
        return json.loads(value)
    except Exception:
        return None


def _coerce_list(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, list):
        return [item for item in obj if isinstance(item, dict)]
    if isinstance(obj, dict):
        for key in ("characters", "participants", "people", "data"):
            value = obj.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    raise RuntimeError("Parsed JSON but did not find a list of objects.")


def _extract_top_level(text: str, open_ch: str, close_ch: str) -> Optional[str]:
    start = text.find(open_ch)
    if start < 0:
        return None
    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(text)):
        char = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_str = False
            continue
        if char == '"':
            in_str = True
            continue
        if char == open_ch:
            depth += 1
        elif char == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _parse_structured_rows(content: str, file_type: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if file_type == "csv":
        reader = csv.DictReader(StringIO(content))
        for row in reader:
            rows.append(row)
    elif file_type == "jsonl":
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    elif file_type == "json":
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, list):
            rows.extend([item for item in payload if isinstance(item, dict)])
        elif isinstance(payload, dict):
            for key in ("characters", "participants", "people", "data"):
                value = payload.get(key)
                if isinstance(value, list):
                    rows.extend([item for item in value if isinstance(item, dict)])
                    break
            else:
                rows.append(payload)
    return rows


def _clean_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(entry, dict):
        return {"role": "other"}
    result: Dict[str, Any] = {}
    role = entry.get("role")
    if not isinstance(role, str) or not role.strip():
        role = "other"
    result["role"] = role.strip().lower()
    for key in (
        "role_name",
        "age",
        "occupation",
        "description",
        "relationship_with",
        "relationship_detail",
    ):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            result[key] = value.strip()
    return result