import csv
import json
import os
import html
import re
from io import StringIO
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
CASE_TYPES = [
    "online harassment (hate speech)",
    "sexual harassment",
    "threats of violence",
    "doxxing / outing",
    "defamation / impersonation",
    "coercive control",
]
COMM_FREQUENCY_OPTIONS = ["low", "medium", "high"]
CHARACTER_FIELDS = [
    ("role_name", "Display name"),
    ("occupation", "Occupation"),
    ("description", "Freeform description"),
]
RELATIONSHIP_OPTIONS = ["victim", "perpetrator", "other"]
VIOLENCE_INTENSITY_MIN = 1
VIOLENCE_INTENSITY_MAX = 5
DEFAULT_VIOLENCE_INTENSITY = 3
LLM_PROVIDER_OPTIONS = [
    {"value": "ollama", "label": "Ollama · LLaMA 3"},
    {"value": "ollama_qwen3", "label": "Ollama · Qwen3"},
    {"value": "ollama_dolphin_llama3", "label": "Ollama · Dolphin LLaMA3"},
    {"value": "ollama_gemma3", "label": "Ollama · Gemma3 4B"},
    {"value": "vllm", "label": "vLLM · OpenAI-compatible"},
    {"value": "huggingface", "label": "Hugging Face · Qwen2.5-3B-Instruct"},
]
LLM_PROVIDER_LABELS = {item["value"]: item["label"] for item in LLM_PROVIDER_OPTIONS}
DEFAULT_LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
if DEFAULT_LLM_PROVIDER not in LLM_PROVIDER_LABELS:
    DEFAULT_LLM_PROVIDER = LLM_PROVIDER_OPTIONS[0]["value"]
ROLE_STYLES = {
    "victim": {
        "border": "#2F5D8A",
        "badge_bg": "#EAF1F7",
        "badge_text": "#2F5D8A",
        "label": "Victim",
        "expander_bg": "#F5FAFE",
    },
    "perpetrator": {
        "border": "#C6463E",
        "badge_bg": "#FDEDEC",
        "badge_text": "#C6463E",
        "label": "Perpetrator",
        "expander_bg": "#FEF3F2",
    },
}
DEFAULT_ROLE_STYLE = {
    "border": "#2F5D8A",
    "badge_bg": "#EAF1F7",
    "badge_text": "#2F5D8A",
    "label": "%s",
    "expander_bg": "#FFFFFF",
}

FORM_WIDGET_KEYS = [
    "scenario_title_input",
    "scenario_case_type_input",
    "scenario_timeline_input",
    "scenario_style_input",
    "scenario_notes_input",
    "scenario_comm_frequency_input",
    "scenario_violence_intensity_input",
]


def clear_form_widget_state() -> None:
    for key in FORM_WIDGET_KEYS:
        st.session_state.pop(key, None)


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --primary-color: #2F5D8A;
            --primary-soft: #EAF1F7;
            --page-bg: #FAFBFC;
            --card-bg: #FFFFFF;
            --card-border: #E2E6EA;
            --muted-text: #6B7280;
        }
        .stApp, .block-container {
            background-color: var(--page-bg);
            color: #1f2329;
        }
        section[data-testid="stSidebar"], .stSidebarContent {
            background-color: var(--card-bg);
        }
        h1, h2, h3, .stMarkdown h2, .stMarkdown h3 {
            color: var(--primary-color);
        }
        input::placeholder, textarea::placeholder {
            color: var(--muted-text);
        }
        .stCaption, .stMarkdown p, label {
            color: #1f2329;
        }
        .stMarkdown small, .stCaption, .stMarkdown span {
            color: var(--muted-text) !important;
        }
        button[data-testid="baseButton-primary"], .stButton>button[kind="primary"] {
            background-color: var(--primary-color);
            color: #FFFFFF;
            border: 1px solid var(--primary-color);
        }
        button[data-testid="baseButton-primary"]:hover, .stButton>button[kind="primary"]:hover {
            background-color: #24466a;
            border-color: #24466a;
        }
        .stButton>button:not([kind="primary"]) {
            border: 1px solid var(--card-border);
            background-color: var(--card-bg);
            color: #1f2329;
        }
        .stTextInput>div>div>input,
        .stTextArea>div>textarea,
        .stSelectbox>div>div>div,
        .stNumberInput>div>input,
        .stMultiSelect>div>div>div {
            border: 1px solid var(--card-border) !important;
            background-color: var(--card-bg);
        }
        .section-heading {
            display: flex;
            align-items: flex-start;
            gap: 12px;
            margin-bottom: 20px;
        }
        .section-heading .section-bar {
            width: 4px;
            border-radius: 4px;
            background: var(--primary-color);
            min-height: 48px;
        }
        .section-heading .section-title {
            font-size: 1.2rem;
            font-weight: 600;
            color: #1f2329;
            margin-bottom: 2px;
        }
        .section-heading .section-subtitle {
            font-size: 0.92rem;
            color: var(--muted-text);
        }
        .char-card {
            border-radius: 16px;
            border: 1px solid rgba(47,93,138,0.25);
            background: var(--primary-soft);
            padding: 16px;
            margin-bottom: 12px;
        }
        .char-card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .char-badge {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 4px 12px;
            border-radius: 999px;
        }
        .char-card-title {
            font-size: 1rem;
            font-weight: 600;
            margin-top: 10px;
        }
        .char-card-hint {
            font-size: 0.85rem;
            color: var(--muted-text);
            margin-top: 4px;
        }
        .char-expander div[data-testid="stExpander"] {
            border-radius: 14px;
            border: 1px solid var(--card-border);
        }
        .char-expander-victim div[data-testid="stExpander"] {
            background: #F5FAFE;
            border-color: #2F5D8A;
        }
        .char-expander-perpetrator div[data-testid="stExpander"] {
            background: #FEF3F2;
            border-color: #C6463E;
        }
        .char-expander-default div[data-testid="stExpander"] {
            background: #FFFFFF;
        }
        .st-expander {
            border: 1px solid var(--card-border);
            border-radius: 14px;
            background-color: var(--card-bg);
        }
        .st-expander > summary {
            color: var(--primary-color);
        }
        .stTabs [data-baseweb="tab"] {
            color: var(--muted-text);
        }
        .stTabs [aria-selected="true"] {
            color: var(--primary-color);
            border-color: var(--primary-color);
        }
        .chat-thread {
            display: flex;
            flex-direction: column;
            gap: 12px;
            margin: 24px auto 12px;
            max-width: 460px;
            width: 100%;
        }
        .chat-divider {
            text-align: center;
            font-size: 0.78rem;
            color: #8b95a7;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin: 12px auto 6px;
        }
        .chat-row {
            display: flex;
            width: 100%;
            gap: 10px;
        }
        .chat-row.left {justify-content: flex-start;}
        .chat-row.right {justify-content: flex-end;}
        .chat-row.compact .chat-avatar {visibility: hidden;}
        .chat-avatar {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            background: #dee7f3;
            border: 1px solid #cfd7e5;
            box-shadow: inset 0 1px 2px rgba(16,24,40,0.08);
        }
        .chat-avatar::after {
            content: '';
            display: block;
            width: 100%;
            height: 100%;
            border-radius: 50%;
        }
        .chat-avatar.left::after {
            background: radial-gradient(circle at 30% 30%, #fdfefe, #d6e3f5);
        }
        .chat-avatar.right::after {
            background: radial-gradient(circle at 30% 30%, #fef6f3, #f0cbc2);
        }
        .chat-bubble {
            max-width: 70%;
            border-radius: 18px 18px 6px 18px;
            padding: 12px 14px 10px;
            border: 1px solid #dfe5ef;
            background: #ffffff;
            box-shadow: 0 8px 20px rgba(24,32,56,0.08);
        }
        .chat-bubble.right {
            border-radius: 18px 18px 18px 6px;
            background: #3b4b63;
            border-color: #3b4b63;
            color: #f4f6fb;
        }
        .bubble-heading {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #8b95a7;
            margin-bottom: 6px;
        }
        .chat-bubble.right .bubble-heading {color: rgba(255,255,255,0.75);}
        .bubble-body {
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .bubble-body-empty {
            color: var(--muted-text);
            font-style: italic;
        }
        div[data-testid="stChatInput"] {
            max-width: 480px;
            margin: 0 auto;
            padding-bottom: 16px;
        }
        div[data-testid="stChatInput"] textarea {
            border-radius: 999px;
            border: 1px solid var(--card-border);
            padding: 10px 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_role_style(label: str) -> Dict[str, str]:
    key = label.lower()
    style = ROLE_STYLES.get(key)
    if style:
        return style.copy()
    fallback = DEFAULT_ROLE_STYLE.copy()
    fallback["label"] = label.replace("_", " ").title()
    return fallback


def render_section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="section-heading">
            <div class="section-bar"></div>
            <div>
                <div class="section-title">{html.escape(title)}</div>
                <div class="section-subtitle">{html.escape(subtitle)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sanitize_violence_intensity(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return DEFAULT_VIOLENCE_INTENSITY
    return max(VIOLENCE_INTENSITY_MIN, min(VIOLENCE_INTENSITY_MAX, number))


def _match_role_alias(role: str) -> List[str]:
    if role == "victim":
        return ["victim", "survivor", "target"]
    if role == "perpetrator":
        return ["perpetrator", "perp", "abuser", "suspect", "harasser"]
    return [role]


def _extract_role_profile_from_notes(notes: str, role: str) -> Dict[str, str]:
    aliases = _match_role_alias(role)
    alias_pattern = r"(?:" + "|".join(re.escape(a) for a in aliases) + r")"
    profile: Dict[str, str] = {}

    lines = [line.strip() for line in notes.splitlines() if line.strip()]
    for line in lines:
        match = re.match(rf"^{alias_pattern}\s*[:\-]\s*(.+)$", line, flags=re.IGNORECASE)
        if match and not profile.get("description"):
            profile["description"] = match.group(1).strip()

    name_match = re.search(
        rf"{alias_pattern}\s*(?:name|named)?\s*(?:is|:)?\s*([A-Z][\w\-\s']{{1,40}})",
        notes,
        flags=re.IGNORECASE,
    )
    if name_match:
        profile["role_name"] = name_match.group(1).strip()

    age_match = re.search(
        rf"{alias_pattern}\s*(?:age|aged)\s*(?:is|:)?\s*(\d{{1,2}})",
        notes,
        flags=re.IGNORECASE,
    )
    if age_match:
        profile["age"] = age_match.group(1).strip()

    occupation_match = re.search(
        rf"{alias_pattern}\s*(?:occupation|job|works as)\s*(?:is|:)?\s*([^\.\n]+)",
        notes,
        flags=re.IGNORECASE,
    )
    if occupation_match:
        profile["occupation"] = occupation_match.group(1).strip()

    relationship_match = re.search(
        rf"{alias_pattern}\s*(?:relationship|relation|connected to)\s*(?:to|with|:)\s*([^\.\n]+)",
        notes,
        flags=re.IGNORECASE,
    )
    if relationship_match:
        profile["relationship_detail"] = relationship_match.group(1).strip()

    return profile


def _merge_profile_field(target: Dict[str, Any], key: str, value: str) -> None:
    existing = target.get(key)
    if not existing:
        target[key] = value


def _sanitize_character_label(label: str) -> str:
    return (label or "").strip().lower().replace(" ", "_")


def _unique_character_label(base: str, existing: List[str]) -> str:
    if base not in existing:
        return base
    idx = 2
    while f"{base}_{idx}" in existing:
        idx += 1
    return f"{base}_{idx}"


def add_character_profile(
    label: str,
    profile: Optional[Dict[str, str]] = None,
    force_new: bool = False,
) -> str:
    """Create or update a character profile using shared logic for manual + AI add."""
    sanitized = _sanitize_character_label(label)
    if not sanitized:
        sanitized = "other"

    keys = st.session_state.setdefault("character_keys", [])
    characters = st.session_state.setdefault("scenario_characters", {})

    if sanitized in {"victim", "perpetrator"}:
        if sanitized not in keys:
            keys.append(sanitized)
            characters[sanitized] = {}
    else:
        if force_new or sanitized not in keys:
            sanitized = _unique_character_label(sanitized, keys)
            keys.append(sanitized)
            characters[sanitized] = {}

    target = characters.setdefault(sanitized, {})
    profile = profile or {}

    for field, _ in CHARACTER_FIELDS:
        if field in profile:
            _merge_profile_field(target, field, profile[field])

    if "role_name" not in target or not target.get("role_name"):
        target["role_name"] = sanitized.replace("_", " ").title()

    if sanitized not in {"victim", "perpetrator"}:
        if "relationship_with" in profile:
            _merge_profile_field(target, "relationship_with", profile["relationship_with"])
        if "relationship_detail" in profile:
            _merge_profile_field(target, "relationship_detail", profile["relationship_detail"])

    for field, _ in CHARACTER_FIELDS:
        st.session_state[f"char_{sanitized}_{field}"] = target.get(field, "")

    if sanitized not in {"victim", "perpetrator"}:
        if "relationship_with" in target:
            st.session_state[f"char_{sanitized}_relationship_with"] = target.get("relationship_with", RELATIONSHIP_OPTIONS[0])
        if "relationship_detail" in target:
            st.session_state[f"char_{sanitized}_relationship_detail"] = target.get("relationship_detail", "")

    sync_character_widget_state()
    sync_dialogue_participant_defaults()
    return sanitized


def _normalize_import_role(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return "other"
    normalized = _sanitize_character_label(value)
    return normalized or "other"


def _extract_profile_from_row(row: Dict[str, Any]) -> Dict[str, str]:
    def pick(*keys: str) -> str:
        for key in keys:
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    profile: Dict[str, str] = {}
    role_name = pick("role_name", "name", "display_name", "roleName", "full_name")
    if role_name:
        profile["role_name"] = role_name
    occupation = pick("occupation", "job", "profession")
    if occupation:
        profile["occupation"] = occupation
    description = pick("description", "desc", "notes", "summary")
    if description:
        profile["description"] = description
    age = pick("age")
    if age:
        profile["age"] = age
    relationship_with = pick("relationship_with", "relationship_target", "related_to")
    if relationship_with:
        profile["relationship_with"] = _sanitize_character_label(relationship_with)
    relationship_detail = pick("relationship_detail", "relationship", "relation_detail")
    if relationship_detail:
        profile["relationship_detail"] = relationship_detail
    return profile


def _parse_character_import(content: str, file_type: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if file_type == "csv":
        reader = csv.DictReader(StringIO(content))
        for row in reader:
            entries.append(row)
    elif file_type == "jsonl":
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    elif file_type == "json":
        payload = json.loads(content)
        if isinstance(payload, list):
            entries.extend(payload)
        elif isinstance(payload, dict):
            for key in ("characters", "participants", "people"):
                value = payload.get(key)
                if isinstance(value, list):
                    entries.extend(value)
                    break
            else:
                entries.append(payload)

    normalized: List[Dict[str, Any]] = []
    for row in entries:
        if not isinstance(row, dict):
            continue
        role = _normalize_import_role(row.get("role") or row.get("label") or row.get("type"))
        profile = _extract_profile_from_row(row)
        normalized.append({"role": role, "profile": profile})
    return normalized


def apply_notes_autofill(notes: str) -> Dict[str, Dict[str, str]]:
    notes = (notes or "").strip()
    if not notes:
        return {}

    updates: Dict[str, Dict[str, str]] = {}
    for role in ("victim", "perpetrator"):
        profile = _extract_role_profile_from_notes(notes, role)
        if profile:
            updates[role] = profile
    return updates


def ensure_session_defaults() -> None:
    st.session_state.setdefault("backend_url", DEFAULT_BACKEND_URL)
    st.session_state.setdefault("backend_url_input", st.session_state["backend_url"])
    st.session_state.setdefault("scenario_id", None)
    st.session_state.setdefault("scenario_title", "")
    st.session_state.setdefault("scenario_case_type", CASE_TYPES[0])
    st.session_state.setdefault("scenario_timeline_raw", "")
    st.session_state.setdefault("scenario_style", "neutral")
    st.session_state.setdefault("scenario_notes", "")
    st.session_state.setdefault("scenario_notes_autofill", False)
    st.session_state.setdefault("scenario_notes_last_autofill", "")
    st.session_state.setdefault("scenario_comm_frequency", COMM_FREQUENCY_OPTIONS[1])
    st.session_state.setdefault("scenario_violence_intensity", DEFAULT_VIOLENCE_INTENSITY)
    st.session_state.setdefault("structured_enabled", False)
    st.session_state.setdefault("structured_raw", "")
    st.session_state.setdefault("character_keys", ["victim", "perpetrator"])
    st.session_state.setdefault("scenario_characters", {key: {} for key in st.session_state["character_keys"]})
    st.session_state.setdefault("active_dialogue_id", None)
    st.session_state.setdefault("dialogue_messages", [])
    st.session_state.setdefault("export_messages", [])
    st.session_state.setdefault("user_message_input", "")
    st.session_state.setdefault("clear_user_message", False)
    st.session_state.setdefault("new_character_label", "")
    st.session_state.setdefault("reset_new_character_label", False)
    st.session_state.setdefault("pending_form_data", None)
    st.session_state.setdefault("flash_message", "")
    st.session_state.setdefault("dialogue_flash", "")
    st.session_state.setdefault("pending_reset", False)
    st.session_state.setdefault("dialogue_bookmarks", [])
    st.session_state.setdefault("dialogue_bookmarks_scenario_id", None)
    st.session_state.setdefault("dialogue_speaker_a", "victim")
    st.session_state.setdefault("dialogue_speaker_b", "perpetrator")
    st.session_state.setdefault("dialogue_bookmark_label", "")
    st.session_state.setdefault("active_dialogue_meta", None)
    st.session_state.setdefault("dialogue_view_mode", "chat")
    st.session_state.setdefault("dialogue_preview_cache", {})
    st.session_state.setdefault("active_dialogue_scenario_id", None)
    st.session_state.setdefault("llm_provider", DEFAULT_LLM_PROVIDER)
    sync_character_widget_state()


def sync_character_widget_state() -> None:
    characters = st.session_state.setdefault("scenario_characters", {})
    for label in st.session_state.get("character_keys", []):
        profile = characters.setdefault(label, {})
        for field, _ in CHARACTER_FIELDS:
            key = f"char_{label}_{field}"
            st.session_state.setdefault(key, profile.get(field, ""))
        if label not in {"victim", "perpetrator"}:
            relation_with = profile.get("relationship_with") or profile.get("relationship_target") or RELATIONSHIP_OPTIONS[0]
            relation_detail = profile.get("relationship_detail") or profile.get("relationship") or ""
            st.session_state.setdefault(f"char_{label}_relationship_with", relation_with)
            st.session_state.setdefault(f"char_{label}_relationship_detail", relation_detail)
        else:
            st.session_state.pop(f"char_{label}_relationship_with", None)
            st.session_state.pop(f"char_{label}_relationship_detail", None)
    sync_dialogue_participant_defaults()


def _coerce_int_identifier(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        candidate = value.strip()
        if candidate.isdigit():
            return int(candidate)
    return None


def get_effective_scenario_id() -> Optional[int]:
    scenario_id = _coerce_int_identifier(st.session_state.get("scenario_id"))
    if scenario_id is not None:
        return scenario_id
    return _coerce_int_identifier(st.session_state.get("active_dialogue_scenario_id"))


def sync_dialogue_participant_defaults() -> None:
    options = st.session_state.get("character_keys", [])
    if not options:
        options = ["victim", "perpetrator"]

    primary = st.session_state.get("dialogue_speaker_a")
    if primary not in options:
        st.session_state["dialogue_speaker_a"] = options[0]
        primary = options[0]

    secondary = st.session_state.get("dialogue_speaker_b")
    preferred = preferred_counterpart_label(primary)
    secondary_default = preferred or (options[1] if len(options) > 1 else options[0])
    if secondary_default == primary and len(options) > 1:
        alternatives = [opt for opt in options if opt != primary]
        if alternatives:
            secondary_default = alternatives[0]
    if secondary not in options or secondary == primary:
        st.session_state["dialogue_speaker_b"] = secondary_default


def reset_scenario_form() -> None:
    st.session_state["scenario_id"] = None
    st.session_state["scenario_title"] = ""
    st.session_state["scenario_case_type"] = CASE_TYPES[0]
    st.session_state["scenario_timeline_raw"] = ""
    st.session_state["scenario_style"] = "neutral"
    st.session_state["scenario_notes"] = ""
    st.session_state["scenario_comm_frequency"] = COMM_FREQUENCY_OPTIONS[1]
    st.session_state["scenario_violence_intensity"] = DEFAULT_VIOLENCE_INTENSITY
    st.session_state["structured_enabled"] = False
    st.session_state["structured_raw"] = ""
    st.session_state["pending_form_data"] = None
    st.session_state["dialogue_flash"] = ""
    clear_form_widget_state()
    for key in [name for name in st.session_state.keys() if name.startswith("char_")]:
        st.session_state.pop(key, None)
    st.session_state["character_keys"] = ["victim", "perpetrator"]
    st.session_state["scenario_characters"] = {key: {} for key in st.session_state["character_keys"]}
    st.session_state["dialogue_bookmarks"] = []
    st.session_state["dialogue_bookmarks_scenario_id"] = None
    st.session_state["active_dialogue_meta"] = None
    st.session_state["dialogue_bookmark_label"] = ""
    st.session_state["dialogue_view_mode"] = "chat"
    st.session_state["dialogue_preview_cache"] = {}
    sync_character_widget_state()
    sync_dialogue_participant_defaults()


def remove_character_profile(label: str) -> None:
    if label in {"victim", "perpetrator"}:
        return

    keys = st.session_state.get("character_keys", [])
    st.session_state["character_keys"] = [key for key in keys if key != label]

    characters = st.session_state.setdefault("scenario_characters", {})
    characters.pop(label, None)

    for field, _ in CHARACTER_FIELDS:
        st.session_state.pop(f"char_{label}_{field}", None)
    st.session_state.pop(f"char_{label}_relationship_with", None)
    st.session_state.pop(f"char_{label}_relationship_detail", None)

    sync_character_widget_state()
    sync_dialogue_participant_defaults()


def get_character_profile(label: str) -> Dict[str, Any]:
    characters = st.session_state.get("scenario_characters") or {}
    return characters.get(label) or {}


def character_display_name(label: str) -> str:
    profile = get_character_profile(label)
    role_name = profile.get("role_name") if isinstance(profile, dict) else None
    if isinstance(role_name, str) and role_name.strip():
        return role_name.strip()
    return label.replace("_", " ").title()


def preferred_counterpart_label(label: str) -> Optional[str]:
    if label in {"victim", "perpetrator"}:
        return None
    profile = get_character_profile(label)
    target = (profile.get("relationship_with") or "").strip().lower()
    options = st.session_state.get("character_keys", [])
    if target and target in options:
        return target
    return None


def character_relationship_summary(label: str) -> Optional[str]:
    if label in {"victim", "perpetrator"}:
        return None
    profile = get_character_profile(label)
    rel_with = (profile.get("relationship_with") or "").strip().lower()
    rel_detail = (profile.get("relationship_detail") or "").strip()
    if not rel_with:
        return None
    target_display = None
    if rel_with in st.session_state.get("character_keys", []):
        target_display = character_display_name(rel_with)
    elif rel_with:
        target_display = rel_with.replace("_", " ").title()
    if rel_detail and target_display:
        return f"{target_display}: {rel_detail}"
    if target_display:
        return target_display
    return rel_detail or None


def character_option_label(label: str) -> str:
    display = character_display_name(label)
    relationship = character_relationship_summary(label)
    if relationship:
        return f"{display} · {relationship}"
    return display


def build_bookmark_label(speaker_a: Optional[str], speaker_b: Optional[str]) -> Optional[str]:
    if not speaker_a or not speaker_b:
        return None
    name_a = character_display_name(speaker_a)
    name_b = character_display_name(speaker_b)
    label = f"{name_a} ↔ {name_b}"
    detail = None
    profile_a = get_character_profile(speaker_a)
    profile_b = get_character_profile(speaker_b)
    if speaker_a not in {"victim", "perpetrator"} and profile_a.get("relationship_with") == speaker_b and profile_a.get("relationship_detail"):
        detail = profile_a.get("relationship_detail").strip()
    elif speaker_b not in {"victim", "perpetrator"} and profile_b.get("relationship_with") == speaker_a and profile_b.get("relationship_detail"):
        detail = profile_b.get("relationship_detail").strip()
    if detail:
        return f"{label} · {detail}"
    return label


def get_backend_url() -> str:
    return (st.session_state.get("backend_url") or DEFAULT_BACKEND_URL).rstrip("/")


def request_json(method: str, path: str, **kwargs: Any) -> Any:
    url = f"{get_backend_url()}{path}"
    timeout = kwargs.pop("timeout", 600)
    response = requests.request(method, url, timeout=timeout, **kwargs)
    response.raise_for_status()
    if not response.content:
        return None
    return response.json()


def get_model_ready_status(force_refresh: bool = False) -> Dict[str, Any]:
    cache_key = "model_ready_status"
    cached = st.session_state.get(cache_key)
    if not force_refresh and isinstance(cached, dict):
        return cached
    try:
        status = request_json("get", "/api/v1/ready", timeout=5)
        if not isinstance(status, dict):
            status = {"ready": False, "error": "Unexpected readiness payload"}
    except requests.RequestException as exc:
        status = {"ready": False, "error": str(exc)}
    st.session_state[cache_key] = status
    return status


def populate_scenario_form(data: Dict[str, Any]) -> None:
    st.session_state["pending_form_data"] = data


def apply_pending_form_data() -> None:
    pending = st.session_state.get("pending_form_data")
    if not pending:
        return

    st.session_state["pending_form_data"] = None

    scenario_identifier = pending.get("id")
    st.session_state["scenario_id"] = scenario_identifier
    coerced_identifier = _coerce_int_identifier(scenario_identifier)
    if coerced_identifier is not None:
        st.session_state["active_dialogue_scenario_id"] = coerced_identifier
    st.session_state["scenario_title"] = pending.get("title", "")

    case_type_value = pending.get("case_type")
    if case_type_value in CASE_TYPES:
        st.session_state["scenario_case_type"] = case_type_value
    else:
        st.session_state["scenario_case_type"] = CASE_TYPES[0]

    timeline_values = pending.get("timeline") or []
    st.session_state["scenario_timeline_raw"] = "\n".join(timeline_values)
    st.session_state["scenario_style"] = pending.get("style", "neutral") or "neutral"

    params = pending.get("params") or {}
    st.session_state["scenario_notes"] = params.get("notes", "")
    comm_freq = params.get("communication_frequency")
    if comm_freq not in COMM_FREQUENCY_OPTIONS:
        comm_freq = COMM_FREQUENCY_OPTIONS[1]
    st.session_state["scenario_comm_frequency"] = comm_freq
    intensity_value = sanitize_violence_intensity(params.get("violence_intensity"))
    st.session_state["scenario_violence_intensity"] = intensity_value

    structured_payload = pending.get("structured")
    if structured_payload is None:
        structured_payload = params.get("structured_scenario")

    if structured_payload is not None:
        st.session_state["structured_enabled"] = True
        st.session_state["structured_raw"] = json.dumps(structured_payload, indent=2)
    else:
        st.session_state["structured_enabled"] = False
        st.session_state["structured_raw"] = ""

    # Clear old character widget values before applying new ones
    for key in [name for name in st.session_state.keys() if name.startswith("char_")]:
        st.session_state.pop(key, None)

    characters = pending.get("characters") or {}
    if not characters:
        characters = {key: {} for key in ["victim", "perpetrator"]}
    st.session_state["character_keys"] = list(characters.keys())
    st.session_state["scenario_characters"] = {label: value or {} for label, value in characters.items()}

    for label, profile in st.session_state["scenario_characters"].items():
        for field, _ in CHARACTER_FIELDS:
            st.session_state[f"char_{label}_{field}"] = (profile or {}).get(field, "")
        if label not in {"victim", "perpetrator"}:
            relation_profile = profile or {}
            relation_with = relation_profile.get("relationship_with") or relation_profile.get("relationship_target") or RELATIONSHIP_OPTIONS[0]
            relation_detail = relation_profile.get("relationship_detail") or relation_profile.get("relationship") or ""
            st.session_state[f"char_{label}_relationship_with"] = relation_with
            st.session_state[f"char_{label}_relationship_detail"] = relation_detail
        else:
            st.session_state.pop(f"char_{label}_relationship_with", None)
            st.session_state.pop(f"char_{label}_relationship_detail", None)

    clear_form_widget_state()
    sync_character_widget_state()


def setup_page() -> None:
    st.header("Setup · Scenario Configuration")
    apply_pending_form_data()

    if st.session_state.get("pending_reset"):
        reset_scenario_form()
        st.session_state["pending_reset"] = False
        st.session_state["flash_message"] = "Scenario form reset to defaults."

    flash = st.session_state.get("flash_message")
    if flash:
        st.success(flash)
        st.session_state["flash_message"] = ""

    with st.expander("Backend · Global settings", expanded=False):
        backend_input = st.text_input("Backend URL", key="backend_url_input")
        st.session_state["backend_url"] = backend_input.rstrip("/") or DEFAULT_BACKEND_URL
        st.caption("Applied across all tabs; change this if your FastAPI host moves.")
        provider_values = [item["value"] for item in LLM_PROVIDER_OPTIONS]
        st.selectbox(
            "LLM provider",
            provider_values,
            key="llm_provider",
            format_func=lambda value: LLM_PROVIDER_LABELS.get(value, value.title()),
            help="Determines whether dialogue turns are generated via Ollama or the local Hugging Face/Qwen runtime.",
        )

    left_col, right_col = st.columns(2)

    with left_col:
        render_section_header("Scenario core", "Primary metadata that shapes planner guidance and LLM tone.")

        title_value = st.text_input(
            "Scenario title",
            value=st.session_state["scenario_title"],
            key="scenario_title_input",
            placeholder="e.g. harassment case",
        )
        st.session_state["scenario_title"] = title_value

        default_case_type = st.session_state.get("scenario_case_type")
        case_index = CASE_TYPES.index(default_case_type) if default_case_type in CASE_TYPES else 0
        case_type_value = st.selectbox(
            "Case type",
            CASE_TYPES,
            key="scenario_case_type_input",
            index=case_index,
        )
        st.session_state["scenario_case_type"] = case_type_value

        freq_col, intensity_col = st.columns(2)
        with freq_col:
            current_freq = st.session_state.get("scenario_comm_frequency")
            freq_index = (
                COMM_FREQUENCY_OPTIONS.index(current_freq)
                if current_freq in COMM_FREQUENCY_OPTIONS
                else 0
            )
            comm_freq_value = st.selectbox(
                "Communication frequency",
                COMM_FREQUENCY_OPTIONS,
                key="scenario_comm_frequency_input",
                index=freq_index,
            )
            st.session_state["scenario_comm_frequency"] = comm_freq_value

        with intensity_col:
            intensity_options = list(range(VIOLENCE_INTENSITY_MIN, VIOLENCE_INTENSITY_MAX + 1))
            current_intensity = st.session_state.get("scenario_violence_intensity", DEFAULT_VIOLENCE_INTENSITY)
            if current_intensity not in intensity_options:
                current_intensity = DEFAULT_VIOLENCE_INTENSITY
            intensity_index = intensity_options.index(current_intensity)
            intensity_value = st.selectbox(
                "Violence intensity (1-5)",
                options=intensity_options,
                help="1 = minimal tension, 5 = extreme escalation. Use higher levels sparingly to keep content safe.",
                key="scenario_violence_intensity_input",
                index=intensity_index,
            )
            st.session_state["scenario_violence_intensity"] = intensity_value

        style_value = st.text_input(
            "Preferred tone / style",
            value=st.session_state["scenario_style"],
            key="scenario_style_input",
            placeholder="neutral, calm, assertive…",
        )
        st.session_state["scenario_style"] = style_value

        timeline_value = st.text_area(
            "Timeline (one step per line)",
            value=st.session_state["scenario_timeline_raw"],
            key="scenario_timeline_input",
            height=140,
        )
        st.session_state["scenario_timeline_raw"] = timeline_value

        st.markdown("### Overall scenario")
        notes_value = st.text_area(
            "Overall scenario",
            value=st.session_state["scenario_notes"],
            key="scenario_notes_input",
            height=180,
            placeholder="Summarize the overall scenario context here...",
        )
        st.session_state["scenario_notes"] = notes_value

        auto_cols = st.columns([0.6, 0.4])
        with auto_cols[0]:
            st.checkbox(
                "Auto-fill character profiles from notes",
                key="scenario_notes_autofill",
                help="Parses victim/perpetrator details from the notes and fills empty character fields.",
            )
        with auto_cols[1]:
            if st.button("Auto-fill now", key="scenario_notes_autofill_now", use_container_width=True):
                st.session_state["scenario_notes_last_autofill"] = ""

        if st.session_state.get("scenario_notes_autofill"):
            last_notes = st.session_state.get("scenario_notes_last_autofill", "")
            if notes_value.strip() and notes_value != last_notes:
                updates = apply_notes_autofill(notes_value)
                if updates:
                    for role, profile in updates.items():
                        if role in {"victim", "perpetrator"}:
                            profile = {k: v for k, v in profile.items() if k != "relationship_detail"}
                        add_character_profile(role, profile, force_new=role not in {"victim", "perpetrator"})
                    sync_character_widget_state()
                    st.session_state["scenario_notes_last_autofill"] = notes_value
                    st.success("Auto-filled character profiles from notes.")
                else:
                    st.session_state["scenario_notes_last_autofill"] = notes_value

        with st.expander("Structured scenario (optional)", expanded=st.session_state.get("structured_enabled", False)):
            checkbox_value = st.checkbox(
                "Enable structured scenario JSON",
                value=st.session_state.get("structured_enabled", False),
            )
            st.session_state["structured_enabled"] = checkbox_value
            st.caption("Paste a structured scenario JSON payload to drive constrained generation.")
            st.text_area(
                "Structured JSON",
                key="structured_raw",
                height=260,
                disabled=not st.session_state.get("structured_enabled", False),
            )

            if st.session_state.get("structured_enabled") and st.button("Pretty-format JSON"):
                raw_value = st.session_state.get("structured_raw", "")
                if not raw_value.strip():
                    st.warning("Nothing to format; paste structured JSON first.")
                else:
                    try:
                        parsed = json.loads(raw_value)
                    except json.JSONDecodeError as exc:
                        st.error(f"Structured JSON is invalid: {exc}")
                    else:
                        st.session_state["structured_raw"] = json.dumps(parsed, indent=2)
                        st.success("Formatted structured JSON.")

        st.divider()
        load_identifier = st.text_input("Load scenario by id", key="load_identifier")
        if st.button("Fetch scenario", use_container_width=True):
            if not load_identifier.strip():
                st.warning("Enter a scenario id to load.")
            else:
                try:
                    data = request_json("get", f"/api/v1/setup/scenarios/{load_identifier.strip()}")
                    populate_scenario_form(data)
                    st.session_state["flash_message"] = f"Loaded scenario {data['id']}"
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Failed to load scenario: {exc}")
        

    with right_col:
        render_section_header("Character profiles", "Define each persona clearly; add supporters or moderators as needed.")

        add_col, add_btn_col = st.columns([3, 1])
        with add_col:
            if st.session_state.get("reset_new_character_label"):
                st.session_state.pop("new_character_label", None)
                st.session_state["reset_new_character_label"] = False
            new_label = st.text_input("Add character label", key="new_character_label", placeholder="e.g. supporter")
        with add_btn_col:
            if st.button("Add", use_container_width=True):
                sanitized = (new_label or "").strip().lower().replace(" ", "_")
                if not sanitized:
                    st.warning("Please enter a character label before adding.")
                elif sanitized in st.session_state["character_keys"]:
                    st.warning("Character label already exists.")
                else:
                    add_character_profile(sanitized, {"role_name": new_label.strip()})
                    st.session_state["reset_new_character_label"] = True
                    st.success(f"Added character profile '{sanitized}'.")

        st.markdown("#### Import character profiles")
        upload = st.file_uploader(
            "Upload CSV / JSON / JSONL",
            type=["csv", "json", "jsonl"],
            key="character_import_file",
        )
        if upload and st.button("Extract with AI", key="character_import_extract", use_container_width=True):
            content = upload.getvalue().decode("utf-8", errors="ignore")
            file_type = upload.name.lower().split(".")[-1]
            provider = st.session_state.get("llm_provider")
            try:
                response = request_json(
                    "post",
                    "/api/v1/setup/characters/extract",
                    json={
                        "content": content,
                        "file_type": file_type,
                        "provider": provider,
                    },
                )
            except requests.RequestException as exc:
                st.error(f"Failed to extract characters: {exc}")
            else:
                characters = (response or {}).get("characters") if isinstance(response, dict) else None
                if not characters:
                    st.warning("No character rows found in the file.")
                else:
                    parsed_count = len(characters)
                    before_count = len(st.session_state.get("character_keys", []))
                    for entry in characters:
                        role = (entry or {}).get("role") if isinstance(entry, dict) else None
                        role = role if isinstance(role, str) and role.strip() else "other"
                        profile = {k: v for k, v in (entry or {}).items() if k != "role"} if isinstance(entry, dict) else {}
                        add_character_profile(role, profile, force_new=role not in {"victim", "perpetrator"})
                    after_count = len(st.session_state.get("character_keys", []))
                    added_count = max(0, after_count - before_count)
                    st.caption(f"Parsed records: {parsed_count}")
                    st.success(f"Imported {added_count} character profiles.")

        for label in st.session_state["character_keys"]:
            role_style = get_role_style(label)
            display_name = role_style["label"]
            badge = role_style["badge_bg"]
            badge_text = role_style["badge_text"]
            border_color = role_style["border"]
            st.markdown(
                f"""
                <div class="char-card" style="border-left: 6px solid {border_color};">
                    <div class="char-card-header">
                        <span class="char-badge" style="background:{badge}; color:{badge_text};">
                            {html.escape(display_name)}
                        </span>
                    </div>
                    <div class="char-card-title" style="color:{border_color};">{html.escape(display_name)}</div>
                    <div class="char-card-hint">Edit traits and notes for this persona below.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            role_key = label.lower()
            expander_class = f"char-expander-{role_key}" if role_key in ROLE_STYLES else "char-expander-default"
            st.markdown(f"<div class='char-expander {expander_class}'>", unsafe_allow_html=True)
            with st.expander(f"Edit {display_name}", expanded=False):
                for field, caption in CHARACTER_FIELDS:
                    key = f"char_{label}_{field}"
                    st.text_input(caption, key=key)
                if label not in {"victim", "perpetrator"}:
                    rel_cols = st.columns([1, 1.2])
                    with rel_cols[0]:
                        st.selectbox(
                            "Relationship with",
                            RELATIONSHIP_OPTIONS,
                            key=f"char_{label}_relationship_with",
                            format_func=lambda value: value.title(),
                        )
                    with rel_cols[1]:
                        st.text_input("Relation detail", key=f"char_{label}_relationship_detail")
                removable = label not in {"victim", "perpetrator"}
                if removable and st.button(f"Remove {display_name}", key=f"remove_{label}"):
                    remove_character_profile(label)
                    st.session_state["flash_message"] = f"Removed character '{display_name}'."
                    st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
        

    st.divider()
    actions = st.container()
    actions.subheader("Scenario actions")
    if st.session_state.get("scenario_id"):
        actions.caption(f"Active scenario id: {st.session_state['scenario_id']}")

    save_col, reset_col = actions.columns(2)

    with save_col:
        if st.button("Save", type="primary", use_container_width=True):
            current_title = st.session_state["scenario_title"]
            if not current_title.strip():
                st.error("Title is required.")
            else:
                try:
                    payload = build_scenario_payload(
                        st.session_state["scenario_title"],
                        st.session_state["scenario_case_type"],
                        st.session_state["scenario_timeline_raw"],
                        st.session_state["scenario_style"],
                        st.session_state["scenario_notes"],
                    )
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    try:
                        data = request_json("post", "/api/v1/setup/scenarios", json=payload)
                        populate_scenario_form(data)
                        st.session_state["flash_message"] = f"Scenario saved with id {data['id']}"
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(f"Failed to save scenario: {exc}")

    with reset_col:
        if st.button("Reset", use_container_width=True):
            st.session_state["pending_reset"] = True
            st.rerun()



def build_scenario_payload(title: str, case_type: str, timeline_raw: str, style: str, notes: str) -> Dict[str, Any]:
    timeline = [line.strip() for line in timeline_raw.splitlines() if line.strip()]
    characters = {}
    for label in st.session_state.get("character_keys", []):
        entry: Dict[str, str] = {}
        for field, _ in CHARACTER_FIELDS:
            key = f"char_{label}_{field}"
            value = st.session_state.get(key, "").strip()
            if value:
                entry[field] = value
        entry.setdefault("role_name", label.replace("_", " ").title())
        if label not in {"victim", "perpetrator"}:
            relationship_with = (st.session_state.get(f"char_{label}_relationship_with", "") or "").strip().lower()
            relationship_detail = (st.session_state.get(f"char_{label}_relationship_detail", "") or "").strip()
            if relationship_with:
                entry["relationship_with"] = relationship_with
            if relationship_detail:
                entry["relationship_detail"] = relationship_detail
            if relationship_with or relationship_detail:
                if relationship_with and relationship_detail:
                    entry["relationship"] = f"{relationship_with}: {relationship_detail}"
                else:
                    entry["relationship"] = relationship_detail or relationship_with
        characters[label] = entry
    params: Dict[str, Any] = {}
    if notes.strip():
        params["notes"] = notes.strip()
    comm_freq = (st.session_state.get("scenario_comm_frequency") or "").strip()
    if comm_freq:
        params["communication_frequency"] = comm_freq
    intensity_value = st.session_state.get("scenario_violence_intensity")
    if intensity_value is not None:
        params["violence_intensity"] = sanitize_violence_intensity(intensity_value)
    payload: Dict[str, Any] = {
        "title": title.strip(),
        "case_type": case_type,
        "timeline": timeline,
        "style": style.strip() or "neutral",
        "params": params,
        "characters": characters,
    }

    if st.session_state.get("structured_enabled"):
        raw_structured = st.session_state.get("structured_raw", "")
        if not raw_structured.strip():
            raise ValueError("Structured scenario is enabled but no JSON payload was provided.")
        try:
            structured_payload = json.loads(raw_structured)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Structured scenario JSON is invalid: {exc}") from exc
        payload["structured"] = structured_payload

    return payload


def refresh_dialogue_bookmarks(force: bool = False, scenario_id: Optional[int] = None) -> None:
    scenario_identifier = _coerce_int_identifier(scenario_id) or get_effective_scenario_id()
    if not scenario_identifier:
        return

    already_synced = (
        st.session_state.get("dialogue_bookmarks_scenario_id") == scenario_identifier
        and st.session_state.get("dialogue_bookmarks")
    )
    if already_synced and not force:
        return

    try:
        dialogues = request_json("get", f"/api/v1/scenarios/{scenario_identifier}/dialogues")
    except requests.RequestException as exc:
        st.error(f"Failed to fetch dialogue bookmarks: {exc}")
        return

    st.session_state["dialogue_bookmarks"] = dialogues or []
    st.session_state["dialogue_bookmarks_scenario_id"] = scenario_identifier


def render_dialogue_bookmarks_ui() -> None:
    scenario_id = get_effective_scenario_id()
    if not scenario_id:
        return

    refresh_dialogue_bookmarks(scenario_id=scenario_id)
    bookmarks: List[Dict[str, Any]] = st.session_state.get("dialogue_bookmarks", [])

    header_cols = st.columns([3, 1])
    with header_cols[0]:
        st.caption("Bookmark quick load")
    with header_cols[1]:
        if st.button("Refresh", key="dialogue_bookmark_refresh"):
            refresh_dialogue_bookmarks(force=True, scenario_id=scenario_id)
            bookmarks = st.session_state.get("dialogue_bookmarks", [])

    if not bookmarks:
        st.info("No dialogue bookmarks yet. Generate a dialogue to create one.")
        return

    column_count = min(3, max(1, len(bookmarks)))
    chip_cols = st.columns(column_count)
    for idx, dialogue in enumerate(bookmarks):
        meta = dialogue.get("meta") or {}
        label = meta.get("bookmark_label") or f"Dialogue #{dialogue['id']}"
        col = chip_cols[idx % column_count]
        with col:
            if st.button(label, key=f"bookmark_{dialogue['id']}"):
                st.session_state["active_dialogue_id"] = dialogue["id"]
                st.session_state["active_dialogue_meta"] = meta
                st.session_state["dialogue_view_mode"] = "chat"
                refresh_messages()
                st.rerun()


def build_participant_summary(meta: Dict[str, Any]) -> str:
    participants = meta.get("participants") or []
    names_map = meta.get("character_names") or {}
    formatted = []
    for label in participants:
        formatted.append(names_map.get(label, label.replace("_", " ").title()))
    return " ↔ ".join(formatted) if formatted else "Participants not assigned"


def get_last_message_preview(dialogue_id: int, force: bool = False) -> Optional[str]:
    cache: Dict[int, Optional[str]] = st.session_state.setdefault("dialogue_preview_cache", {})
    if not force and dialogue_id in cache:
        return cache[dialogue_id]
    try:
        messages = request_json(
            "get",
            "/api/v1/message",
            params={"dialogue_id": dialogue_id, "limit": 200, "offset": 0},
        )
    except requests.RequestException:
        return cache.get(dialogue_id)

    preview: Optional[str] = None
    if isinstance(messages, list) and messages:
        content = messages[-1].get("content")
        if isinstance(content, str):
            preview = content
    cache[dialogue_id] = preview
    return preview


def render_dialogue_inbox(initial_scenario_id: Optional[int]) -> None:
    scenario_id = _coerce_int_identifier(initial_scenario_id) or get_effective_scenario_id()
    if not scenario_id:
        st.info("Save or load a scenario—or open a dialogue—to browse its conversations.")
        return

    refresh_dialogue_bookmarks(scenario_id=scenario_id)
    dialogues: List[Dict[str, Any]] = st.session_state.get("dialogue_bookmarks", [])

    header_cols = st.columns([0.75, 0.25])
    with header_cols[0]:
        st.caption(f"Scenario #{scenario_id} · Tap a thread to jump back into the simulation.")
    with header_cols[1]:
        if st.button("Refresh", key="inbox_refresh", use_container_width=True):
            refresh_dialogue_bookmarks(force=True, scenario_id=scenario_id)
            st.session_state["dialogue_preview_cache"] = {}
            dialogues = st.session_state.get("dialogue_bookmarks", [])

    if not dialogues:
        st.info("No dialogues yet. Generate one from the left column.")
        return

    for dialogue in dialogues:
        meta = dialogue.get("meta") or {}
        participants = build_participant_summary(meta)
        preview = get_last_message_preview(dialogue["id"]) or "No messages yet."
        snippet = preview.strip().replace("\n", " · ") if isinstance(preview, str) else "No messages yet."
        snippet_max = 110
        if len(snippet) > snippet_max:
            snippet = f"{snippet[:snippet_max - 3].rstrip()}..."
        button_label = f"{participants}\n{snippet}"
        if st.button(
            button_label,
            key=f"inbox_select_{dialogue['id']}",
            use_container_width=True,
            type="secondary",
        ):
            st.session_state["active_dialogue_id"] = dialogue["id"]
            st.session_state["active_dialogue_meta"] = meta
            st.session_state["dialogue_view_mode"] = "chat"
            refresh_messages()
            st.rerun()

def _attempt_create_dialogue(
    scenario_value: str,
    speaker_a: Optional[str],
    speaker_b: Optional[str],
    bookmark_label: Optional[str] = None,
) -> bool:
    scenario_text = (scenario_value or "").strip()
    if not scenario_text:
        st.error("Scenario id is required to create a dialogue.")
        return False
    try:
        payload = {"scenario_id": int(scenario_text)}
    except (ValueError, TypeError):
        st.error("Scenario id must be a number.")
        return False

    if not speaker_a or not speaker_b:
        st.error("Select two participants before generating a dialogue.")
        return False
    if speaker_a == speaker_b:
        st.error("Choose two different participants for the dialogue.")
        return False

    payload["speaker_a"] = speaker_a
    payload["speaker_b"] = speaker_b
    if bookmark_label:
        payload["bookmark_label"] = bookmark_label.strip()

    try:
        data = request_json("post", "/api/v1/dialogues", json=payload)
        st.session_state["active_dialogue_id"] = data["id"]
        scenario_identifier = _coerce_int_identifier(data.get("scenario_id"))
        if scenario_identifier is not None:
            st.session_state["active_dialogue_scenario_id"] = scenario_identifier
        st.session_state["dialogue_view_mode"] = "chat"
        try:
            generate_dialogue_turn(data["id"])
            st.success(f"Generated dialogue {data['id']}")
        except requests.RequestException as exc:
            st.error(f"Dialogue created but generation failed: {exc}")
        return True
    except requests.RequestException as exc:
        st.error(f"Failed to create dialogue: {exc}")
        return False


def _attempt_load_dialogue(dialogue_value: str) -> bool:
    load_text = (dialogue_value or "").strip()
    if not load_text:
        st.warning("Enter a dialogue id to load.")
        return False
    try:
        dialogue_id = int(load_text)
    except ValueError:
        st.error("Dialogue id must be numeric.")
        return False

    try:
        st.session_state["active_dialogue_id"] = dialogue_id
        st.session_state["dialogue_view_mode"] = "chat"
        refresh_messages()
        st.success(f"Loaded dialogue {load_text}")
        return True
    except requests.RequestException as exc:
        st.error(f"Failed to load dialogue: {exc}")
        return False


def dialogue_page() -> None:
    st.header("Dialogue · Orchestrate Conversation")

    dialogue_flash = st.session_state.get("dialogue_flash")
    if dialogue_flash:
        st.success(dialogue_flash)
        st.session_state["dialogue_flash"] = ""

    scenario_id = st.session_state.get("scenario_id")
    effective_scenario_id = get_effective_scenario_id()
    if not effective_scenario_id:
        st.warning("Save or load a scenario before managing dialogues.")
    sync_dialogue_participant_defaults()

    config_col, chat_col = st.columns([0.85, 1.15])

    with config_col:
        st.subheader("Scenario & dialogue setup")
        st.caption("Manage which scenario feeds the conversation and which dialogue id is active.")
        scenario_display = scenario_id if scenario_id is not None else ""
        scenario_input = st.text_input("Scenario id", value=str(scenario_display), key="dialogue_scenario_id")
        provider_options = [item["value"] for item in LLM_PROVIDER_OPTIONS]
        st.selectbox(
            "LLM provider",
            provider_options,
            key="llm_provider",
            format_func=lambda value: LLM_PROVIDER_LABELS.get(value, value.title()),
            help="Switch between Ollama and the local Hugging Face/Qwen runtime for generation.",
        )

        auto_bookmark_label: Optional[str] = None
        character_options = st.session_state.get("character_keys", [])
        if character_options:
            participant_cols = st.columns(2)
            with participant_cols[0]:
                st.selectbox(
                    "Speaker A",
                    character_options,
                    key="dialogue_speaker_a",
                    format_func=character_option_label,
                    help="Primary perspective for the generated conversation.",
                )
            preferred_target = preferred_counterpart_label(st.session_state.get("dialogue_speaker_a"))
            current_b = st.session_state.get("dialogue_speaker_b")
            if preferred_target and current_b == st.session_state.get("dialogue_speaker_a"):
                st.session_state["dialogue_speaker_b"] = preferred_target
            with participant_cols[1]:
                st.selectbox(
                    "Speaker B",
                    character_options,
                    key="dialogue_speaker_b",
                    format_func=character_option_label,
                    help="Counterpart who will respond to Speaker A.",
                )
            auto_bookmark_label = build_bookmark_label(
                st.session_state.get("dialogue_speaker_a"),
                st.session_state.get("dialogue_speaker_b"),
            )
            st.text_input(
                "Bookmark label (optional)",
                key="dialogue_bookmark_label",
                placeholder=auto_bookmark_label or "Victim ↔ Perpetrator",
                help="Shown in the bookmark chips for quick reloading.",
            )

        model_status = get_model_ready_status()
        model_ready = bool(model_status.get("ready"))
        status_cols = st.columns([0.8, 0.2])
        with status_cols[0]:
            if model_ready:
                st.success("Model ready for generation.")
            else:
                warning_text = model_status.get("error") or "Model is loading or warming up."
                st.warning(warning_text)
        with status_cols[1]:
            if st.button("Refresh status", key="refresh_model_status", use_container_width=True):
                get_model_ready_status(force_refresh=True)
                st.rerun()

        create_col, load_col = st.columns(2)
        bookmark_value = st.session_state.get("dialogue_bookmark_label") or auto_bookmark_label
        speaker_a_choice = st.session_state.get("dialogue_speaker_a")
        speaker_b_choice = st.session_state.get("dialogue_speaker_b")
        with create_col:
            if not model_ready:
                st.caption("Waiting for model readiness…")
            if st.button(
                "Generate dialogue",
                use_container_width=True,
                disabled=not model_ready,
            ):
                _attempt_create_dialogue(
                    scenario_input,
                    speaker_a_choice,
                    speaker_b_choice,
                    bookmark_value,
                )
        with load_col:
            existing_dialogue = st.text_input("Load dialogue id", key="load_dialogue_id")
            if st.button("Load dialogue", use_container_width=True):
                _attempt_load_dialogue(existing_dialogue)

        active_dialogue = st.session_state.get("active_dialogue_id")
        if active_dialogue:
            st.info(f"Active dialogue id · {active_dialogue}")
            active_meta = st.session_state.get("active_dialogue_meta") or {}
            bookmark_label = (active_meta.get("bookmark_label") or "").strip()
            participants = active_meta.get("participants") or []
            names_map = active_meta.get("character_names") or {}
            if bookmark_label:
                st.caption(f"Bookmark · {bookmark_label}")
            if participants:
                participant_names = " ↔ ".join(names_map.get(label, label.replace("_", " ").title()) for label in participants)
                st.caption(f"Participants · {participant_names}")
        else:
            st.caption("No dialogue selected yet.")

        if effective_scenario_id:
            render_dialogue_bookmarks_ui()

    with chat_col:
        mode = st.session_state.get("dialogue_view_mode", "chat")
        if mode == "inbox":
            st.subheader("Dialogue inbox")
            render_dialogue_inbox(effective_scenario_id)
            return

        header_cols = st.columns([0.12, 0.88])
        with header_cols[0]:
            back_disabled = not (
                effective_scenario_id
                or st.session_state.get("dialogue_bookmarks")
                or st.session_state.get("active_dialogue_id")
            )
            if st.button("←", key="dialogue_back_button", help="Back to inbox", disabled=back_disabled):
                st.session_state["dialogue_view_mode"] = "inbox"
                st.rerun()
        with header_cols[1]:
            st.subheader("Conversation preview")

        dialogue_id = st.session_state.get("active_dialogue_id")
        if dialogue_id:
            display_messages(st.session_state.get("dialogue_messages", []))
        else:
            st.info("Create or load a dialogue to view generated turns.")
            st.markdown("")
            c = st.container()
            with c:
                st.markdown("<div style='height:18vh'></div>", unsafe_allow_html=True)
                st.markdown(
                    "<div style='text-align:center; font-size:48px; opacity:0.55;'>💬</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div style='text-align:center; font-size:20px; font-weight:650; margin-top:8px;'>No messages yet</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div style='text-align:center; max-width:420px; margin:8px auto 0; color: rgba(17,24,39,0.65); line-height:1.5;'>"
                    "Create a new dialogue or load an existing one to start the simulation. "
                    "This panel will show the conversation timeline in a mobile-style preview."
                    "</div>",
                    unsafe_allow_html=True,
                )
            return


def generate_dialogue_turn(dialogue_id: int) -> None:
    with st.spinner("Generating dialogue via LLM..."):
        try:
            params = {"dialogue_id": dialogue_id}
            provider = st.session_state.get("llm_provider")
            if provider:
                params["provider"] = provider
            request_json("post", "/api/v1/generate/next", params=params)
            refresh_messages()
        except requests.RequestException as exc:
            st.error(f"Failed to generate dialogue: {exc}")

def refresh_messages() -> None:
    dialogue_id = st.session_state.get("active_dialogue_id")
    if not dialogue_id:
        return
    try:
        messages = request_json("get", "/api/v1/message", params={"dialogue_id": dialogue_id, "limit": 200, "offset": 0})
        st.session_state["dialogue_messages"] = messages
        dialogue = request_json("get", f"/api/v1/dialogues/{dialogue_id}")
        st.session_state["active_dialogue_meta"] = dialogue.get("meta") if dialogue else {}
        scenario_identifier = _coerce_int_identifier((dialogue or {}).get("scenario_id"))
        if scenario_identifier is not None:
            st.session_state["active_dialogue_scenario_id"] = scenario_identifier
        preview_cache = st.session_state.setdefault("dialogue_preview_cache", {})
        if isinstance(messages, list) and messages:
            last_content = messages[-1].get("content")
            preview_cache[dialogue_id] = last_content if isinstance(last_content, str) else None
        else:
            preview_cache[dialogue_id] = None
    except requests.RequestException as exc:
        st.error(f"Failed to refresh dialogue: {exc}")


def display_messages(messages: List[Dict[str, Any]]) -> None:
    if not messages:
        st.info("This dialogue has no messages yet.")
        return
    role_mapping = {
        "victim": ("Victim", "left"),
        "user": ("Victim", "left"),
        "perpetrator": ("Perpetrator", "right"),
        "perp": ("Perpetrator", "right"),
        "assistant": ("Assistant", "right"),
    }

    dialogue_meta = st.session_state.get("active_dialogue_meta") or {}
    participants = dialogue_meta.get("participants") or []
    names_map = dialogue_meta.get("character_names") or {}
    relationships = dialogue_meta.get("relationships") or {}
    alignment_overrides = {}
    if participants:
        alignment_overrides[participants[0]] = "left"
        if len(participants) > 1:
            alignment_overrides[participants[1]] = "right"

    st.markdown('<div class="chat-thread">', unsafe_allow_html=True)
    prev_role: Optional[str] = None
    last_divider: Optional[str] = None
    for msg in messages:
        raw_role = (msg.get("speaker") or "assistant").lower()
        canonical = raw_role
        for key in names_map.keys():
            if key.lower() == raw_role:
                canonical = key
                break

        label, default_alignment = role_mapping.get(raw_role, (raw_role.capitalize() or "Assistant", "right"))
        display_override = names_map.get(canonical)
        relationship = None
        if isinstance(canonical, str):
            relationship = relationships.get(canonical) or relationships.get(canonical.lower())
        alignment = alignment_overrides.get(canonical, default_alignment)

        heading_parts: List[str] = []
        if display_override:
            heading_parts.append(display_override)
        else:
            heading_parts.append(label)
        if relationship and display_override:
            heading_parts.append(str(relationship))
        if display_override and display_override.lower() != label.lower():
            heading_parts.append(label)

        display_text = " · ".join(part for part in heading_parts if part)
        if not display_text:
            display_text = label

        divider_text = (
            msg.get("stage_label")
            or msg.get("phase")
            or msg.get("time_label")
        )
        if divider_text and divider_text != last_divider:
            st.markdown(f"<div class='chat-divider'>{html.escape(str(divider_text))}</div>", unsafe_allow_html=True)
            last_divider = divider_text

        show_avatar = raw_role != prev_role
        row_classes = f"chat-row {alignment}"
        if not show_avatar:
            row_classes += " compact"

        avatar_html = f"<div class='chat-avatar {alignment}'></div>"

        content_raw = msg.get("content", "")
        content_html = html.escape(content_raw).replace("\n", "<br>") or "<span class='bubble-body-empty'>...</span>"
        bubble_html = (
            f"<div class='chat-bubble {alignment}'>"
            f"<div class='bubble-heading'>{html.escape(display_text)}</div>"
            f"<div class='bubble-body'>{content_html}</div>"
            "</div>"
        )

        if alignment == "left":
            row_body = avatar_html + bubble_html
        else:
            row_body = bubble_html + avatar_html

        st.markdown(f"<div class='{row_classes}'>{row_body}</div>", unsafe_allow_html=True)
        prev_role = raw_role

    st.markdown('</div>', unsafe_allow_html=True)


def export_page() -> None:
    st.header("Export · Download Dialogue")

    dialogue_id = st.text_input(
        "Dialogue id to export",
        value=str(st.session_state.get("active_dialogue_id") or ""),
        key="export_dialogue_id",
    )

    if dialogue_id.strip():
        if st.button("Refresh preview"):
            try:
                messages = request_json("get", "/api/v1/message", params={"dialogue_id": int(dialogue_id), "limit": 200, "offset": 0})
                st.session_state["export_messages"] = messages
                st.success("Fetched dialogue messages.")
            except ValueError:
                st.error("Dialogue id must be numeric.")
            except requests.RequestException as exc:
                st.error(f"Failed to fetch dialogue: {exc}")

        preview = st.session_state.get("export_messages", [])
        if preview:
            for msg in preview:
                st.markdown(f"**{msg.get('speaker', 'unknown')}:** {msg.get('content', '')}")
        else:
            st.info("No messages loaded. Use 'Refresh preview' after setting an id.")

        download_col1, download_col2 = st.columns(2)
        with download_col1:
            try:
                response = requests.get(
                    f"{get_backend_url()}/api/v1/export/dialogue/{int(dialogue_id)}.json",
                    timeout=30,
                )
                response.raise_for_status()
                st.download_button(
                    "Download JSON",
                    data=response.text,
                    file_name=f"dialogue_{dialogue_id}.json",
                    mime="application/json",
                )
            except (ValueError, requests.RequestException) as exc:
                st.error(f"Cannot prepare JSON export: {exc}")
        with download_col2:
            try:
                response = requests.get(
                    f"{get_backend_url()}/api/v1/export/dialogue/{int(dialogue_id)}.csv",
                    timeout=30,
                )
                response.raise_for_status()
                st.download_button(
                    "Download CSV",
                    data=response.text,
                    file_name=f"dialogue_{dialogue_id}.csv",
                    mime="text/csv",
                )
            except (ValueError, requests.RequestException) as exc:
                st.error(f"Cannot prepare CSV export: {exc}")
    else:
        st.info("Enter a dialogue id to enable exports.")


def main() -> None:
    st.set_page_config(page_title="VAWG Dialogue Simulation", layout="wide")
    apply_theme()
    ensure_session_defaults()

    st.title("VAWG Case Simulation Workbench")

    page = st.sidebar.radio("Navigation", ["Setup", "Dialogue", "Export"])

    if page == "Setup":
        setup_page()
    elif page == "Dialogue":
        dialogue_page()
    elif page == "Export":
        export_page()


if __name__ == "__main__":
    main()
