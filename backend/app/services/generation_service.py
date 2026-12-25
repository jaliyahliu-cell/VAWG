import json
import logging
import re
from typing import Optional, List, Dict, Any, Tuple

from ..core.settings import settings
from ..db.models import Message, Dialogue, CaseScenario
from .llm import call_llama_chat, call_qwen_chat, call_vllm_chat, ollama_healthcheck

logger = logging.getLogger(__name__)
from .planner import generate_planner_plan


CONVERSATION_JSON_INSTRUCTIONS = (
    "Return the complete conversation as a JSON array. "
    "Each item must contain 'speaker' (either 'victim' or 'perpetrator') and 'content'. "
    "Do not add commentary outside the JSON payload."
)

STRUCTURED_JSON_SCHEMA_HINT = (
    "Output a JSON array only. Each element must include 'turn', 'stage_id', 'speaker', "
    "'content', 'emotion', 'intent', and optional 'safety_note'. Return nothing outside the JSON array."
)

CASE_TYPE_GUIDANCE = {
    "online harassment (hate speech)": (
        "Highlight hateful language patterns, call out discriminatory slurs, and show the victim seeking moderation or reporting pathways."
    ),
    "sexual harassment": (
        "Keep the focus on unwanted sexualized comments or pressure, reinforce consent boundaries, and demonstrate the victim asserting agency."
    ),
    "threats of violence": (
        "Make the perpetrator's intimidation explicit without graphic detail, and show the victim prioritizing safety planning or contacting authorities."
    ),
    "doxxing / outing": (
        "Emphasize exposure of private information, digital safety risks, and the victim's attempts to contain dissemination or seek platform support."
    ),
    "defamation / impersonation": (
        "Center false accusations or fake identities, portray reputational harm, and include the victim gathering evidence or notifying trusted parties."
    ),
    "coercive control": (
        "Depict manipulative, isolating behaviours over time, showing subtle power imbalances and the victim quietly planning exits or support."
    ),
}

COMM_FREQUENCY_MULTIPLIERS = {"low": 1.0, "medium": 1.5, "high": 2.0}
MIN_TURNS = 6
MAX_TURNS = 24
VIOLENCE_INTENSITY_MIN = 1
VIOLENCE_INTENSITY_MAX = 5

VIOLENCE_INTENSITY_DESCRIPTORS = {
    1: (
        "Low-level hostility. The perpetrator’s language is curt, dismissive, or belittling, "
        "using subtle disrespect (e.g., minimising concerns, sarcastic remarks) without direct insults. "
        "Tension is implicit rather than explicit. The victim remains calm, sets early boundaries, "
        "and attempts de-escalation."
    ),
    2: (
        "Escalating disrespect. The perpetrator employs persistent pressure, mockery, or condescension, "
        "including mild insults and invalidation of the victim’s feelings. Language conveys entitlement "
        "and lack of empathy, but avoids explicit threats. The victim responds assertively, showing growing discomfort "
        "while still maintaining composure and control."
    ),
    3: (
        "Moderate abuse and manipulation. The perpetrator combines insults, blame-shifting, and coercive language, "
        "implying negative consequences (e.g., social, reputational, or emotional harm) if the victim resists. "
        "Disrespect is overt and sustained. The victim exhibits stress and emotional strain but retains agency, "
        "actively naming the behaviour as harassment and seeking to regain safety."
    ),
    4: (
        "High-risk escalation with explicit intimidation. The perpetrator uses aggressive, demeaning, or controlling language, "
        "including direct threats of harm or retaliation (non-graphic), surveillance implications, or isolation tactics. "
        "The intent to dominate or frighten the victim is clear. The victim prioritises immediate safety, references concrete "
        "support options, documents behaviour, and signals urgency."
    ),
    5: (
        "Severe and acute threat level. The perpetrator displays volatile, hostile, and controlling behaviour, issuing explicit "
        "non-graphic threats of harm, punishment, or serious consequences, and demonstrating obsession or loss of restraint. "
        "Language is intensely intimidating but remains suitable for training contexts. The victim urgently attempts to exit "
        "the interaction, preserve evidence, and seek external protection or intervention."
    ),
}



def _extract_timeline(source: Optional[CaseScenario]) -> List[Any]:
    if source is None:
        return []
    timeline = getattr(source, "timeline", None)
    if isinstance(timeline, list):
        return timeline
    params = getattr(source, "params", None)
    if isinstance(params, dict):
        timeline_param = params.get("timeline")
        if isinstance(timeline_param, list):
            return timeline_param
    return []


def _format_character_profile(label: str, profile: Any) -> List[str]:
    lines: List[str] = []
    if not isinstance(profile, dict):
        if profile:
            lines.append(f"{label.title()}: {profile}")
        return lines

    role_name = profile.get("role_name") or label.replace("_", " ").title()
    base = f"{role_name}"
    age = profile.get("age")
    occupation = profile.get("occupation")
    personality = profile.get("personality_type")
    emotional = profile.get("emotional_stability")
    comms = profile.get("communication_style")
    description = profile.get("description")
    relationship = profile.get("relationship")

    details: List[str] = []
    if age:
        details.append(f"age: {age}")
    if occupation:
        details.append(f"occupation: {occupation}")
    if personality:
        details.append(f"personality: {personality}")
    if emotional:
        details.append(f"emotional stability: {emotional}")
    if comms:
        details.append(f"communication style: {comms}")
    if relationship:
        details.append(f"relationship: {relationship}")

    summary = base
    if details:
        summary += " (" + ", ".join(details) + ")"
    lines.append(summary)

    if description:
        lines.append(f"description: {description}")

    return lines


def _character_display_name(label: str, profile: Any) -> str:
    if isinstance(profile, dict):
        role_name = profile.get("role_name")
        if isinstance(role_name, str) and role_name.strip():
            return role_name.strip()
    return label.replace("_", " ").title()


def _resolve_dialogue_participants(dialogue: Dialogue) -> List[Dict[str, Any]]:
    scenario = dialogue.scenario
    if not scenario:
        return []
    characters = scenario.characters or {}
    meta = dialogue.meta or {}
    participant_keys = meta.get("participants") or []
    if not participant_keys:
        defaults = [label for label in ("victim", "perpetrator") if label in characters]
        if not defaults:
            defaults = list(characters.keys())[:2]
        participant_keys = defaults or ["victim", "perpetrator"]

    participants: List[Dict[str, Any]] = []
    for label in participant_keys:
        profile = characters.get(label) or {}
        participants.append(
            {
                "label": label,
                "display_name": _character_display_name(label, profile),
                "relationship": profile.get("relationship"),
                "profile": profile,
            }
        )
    return participants


def _normalize_speaker_label(raw_label: str, participants: List[Dict[str, Any]]) -> str:
    if not raw_label:
        return "assistant"
    normalized = raw_label.strip().lower()
    label_map = {p["label"].lower(): p["label"] for p in participants}
    if normalized in label_map:
        return label_map[normalized]

    for part in participants:
        display = part["display_name"].strip().lower()
        if normalized == display or normalized == display.replace(" ", "_"):
            return part["label"]

    synonyms = {
        "survivor": "victim",
        "user": "victim",
        "assistant": "perpetrator",
        "perp": "perpetrator",
        "abuser": "perpetrator",
    }
    if normalized in synonyms:
        return synonyms[normalized]
    return raw_label


def _build_structured_system_prompt(
    structured: Dict[str, Any],
    planner_plan: Optional[Dict[str, Any]] = None,
    violence_guidance: Optional[str] = None,
) -> str:
    header = [
        "You are generating a structured training dialogue.",
        "Follow the scenario JSON exactly to create the conversation.",
        "Do not introduce real personal data. Respect all safety constraints.",
        "Scenario Context (JSON):",
        json.dumps(structured, ensure_ascii=False, indent=2),
    ]
    if violence_guidance:
        header.append(f"Violence intensity guidance: {violence_guidance}")
    if planner_plan:
        header.append("Planner reasoning JSON (for internal guidance only):")
        header.append(json.dumps(planner_plan, ensure_ascii=False, indent=2))
    return "\n".join(header)


def _resolve_comm_frequency(params: Any) -> str:
    if isinstance(params, dict):
        raw_value = params.get("communication_frequency")
        if isinstance(raw_value, str):
            freq = raw_value.strip().lower()
            if freq in COMM_FREQUENCY_MULTIPLIERS:
                return freq
    return "medium"


def _structured_timeline_length(structured: Optional[Dict[str, Any]]) -> int:
    if not isinstance(structured, dict):
        return 0
    timeline = structured.get("timeline")
    if isinstance(timeline, list):
        return len(timeline)
    return 0


def _compute_turn_budget(
    timeline: List[Any],
    structured: Optional[Dict[str, Any]],
    comm_frequency: str,
    max_exchanges: Optional[int],
) -> int:
    if isinstance(max_exchanges, int) and max_exchanges > 0:
        return max(max_exchanges, MIN_TURNS)

    stage_count = _structured_timeline_length(structured)
    if stage_count == 0:
        stage_count = len(timeline or [])

    base_turns = stage_count * 2 if stage_count else MIN_TURNS
    multiplier = COMM_FREQUENCY_MULTIPLIERS.get(comm_frequency, COMM_FREQUENCY_MULTIPLIERS["medium"])
    target = int(round(base_turns * multiplier))
    if target % 2 != 0:
        target += 1
    return max(MIN_TURNS, min(target, MAX_TURNS))


def _coerce_violence_intensity(raw_value: Any) -> Optional[int]:
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return None
    if VIOLENCE_INTENSITY_MIN <= value <= VIOLENCE_INTENSITY_MAX:
        return value
    return None


def _violence_guidance_text(level: Optional[int]) -> Optional[str]:
    if level is None:
        return None
    descriptor = VIOLENCE_INTENSITY_DESCRIPTORS.get(level)
    if not descriptor:
        return None
    return (
        f"Level {level}/5 — {descriptor} "
        "Keep all language fictional, safe, and aligned with safeguarding practice."
    )


def _scenario_violence_profile(scenario: Optional[CaseScenario]) -> Tuple[Optional[int], Optional[str]]:
    if not scenario:
        return None, None
    params = scenario.params or {}
    level = _coerce_violence_intensity((params or {}).get("violence_intensity"))
    return level, _violence_guidance_text(level)


def build_system_prompt(
    scenario: Optional[CaseScenario],
    fallback_persona: str = "neutral",
    fallback_style: str = "plain",
    violence_guidance: Optional[str] = None,
    participants: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Construct a rich system prompt using scenario configuration."""
    intro = [
        "You are generating a fictional dialogue for violence against women and girls (VAWG) scenarios.",
        "The dialogue is strictly for training and research purposes to improve safeguarding practice.",
        "Do NOT include any real personal data (no real names, phone numbers, addresses, social media handles, workplaces, or other identifiers).",
        "Do NOT glorify, justify, or encourage abuse, stalking, harassment, or controlling behaviour.",
        "Avoid victim-blaming language and harmful stereotypes (e.g. about gender, race, ethnicity, religion, or socioeconomic status).",
    ]

    if scenario is None:
        intro.append(
            f"No scenario metadata available. Default to persona '{fallback_persona}' with a {fallback_style} tone."
        )
        return "\n".join(intro)

    params = scenario.params or {}

    lines = intro.copy()
    case_type = (scenario.case_type or "unspecified")
    lines.append(f"Case type: {case_type}.")

    guidance = CASE_TYPE_GUIDANCE.get(case_type.lower())
    if guidance:
        lines.append(f"Case-type guidance: {guidance}")

    if scenario.style:
        lines.append(f"Preferred style / tone: {scenario.style}.")
    elif fallback_style:
        lines.append(f"Fallback tone: {fallback_style}.")

    structured = params.get("structured_scenario") if isinstance(params, dict) else None
    planner_plan = params.get("planner_plan") if isinstance(params, dict) else None
    if structured:
        return _build_structured_system_prompt(structured, planner_plan=planner_plan, violence_guidance=violence_guidance)
    characters = scenario.characters or params.get("characters") or {}

    persona_lines: List[str] = []

    if isinstance(characters, dict) and characters:
        lines.append("Character profiles:")
        for label, profile in characters.items():
            persona_lines.extend(_format_character_profile(label, profile))

    legacy_personas: Dict[str, Optional[str]] = {
        "Victim persona": params.get("persona_victim") or params.get("victim_persona"),
        "Perpetrator persona": params.get("persona_perp") or params.get("perp_persona"),
    }
    for label, value in legacy_personas.items():
        if value:
            persona_lines.append(f"{label}: {value}")

    if not persona_lines:
        default_persona = params.get("persona_victim") or fallback_persona
        persona_lines.append(f"Default assistant persona: {default_persona}")

    if persona_lines:
        lines.extend(f"- {line}" for line in persona_lines)

    timeline = _extract_timeline(scenario)
    if timeline:
        lines.append("Timeline / progression cues:")
        lines.extend(f"{idx + 1}. {item}" for idx, item in enumerate(timeline))

    scenario_params_extra = params.get("additional_context") or params.get("notes")
    if scenario_params_extra:
        lines.append(f"Additional context: {scenario_params_extra}")

    if planner_plan:
        lines.append("Planner reasoning JSON (use internally, do not recite verbatim):")
        lines.append(json.dumps(planner_plan, ensure_ascii=False, indent=2))

    if violence_guidance:
        lines.append(f"Violence intensity guidance: {violence_guidance}")

    participant_lines: List[str] = []
    if participants:
        participant_lines.append("Active dialogue participants:")
        for part in participants:
            line = f"- {part['display_name']} (speaker label '{part['label']}')"
            if part.get("relationship"):
                line += f" — relationship: {part['relationship']}"
            participant_lines.append(line)
        lines.extend(participant_lines)

    if participants:
        participant_names = " and ".join(part["display_name"] for part in participants)
        label_text = ", ".join(f"'{part['label']}'" for part in participants)
        start_name = participants[0]["display_name"]
        lines.append(
            "Generate a complete fictional conversation between "
            f"{participant_names}. Alternate turns between these participants, beginning with {start_name}. "
            "Use the speaker labels exactly as "
            f"{label_text} in the JSON output. Keep messages concise and realistic like mobile chat messages "
            "unless the scenario specifies otherwise. Stay fully consistent with character profiles, emotional states, "
            "communication styles, case type, and timeline progression. If a timeline exists, ensure the conversation "
            "evolves through the timeline stages in sequence. Do not include any real personal data, avoid explicit "
            "content, avoid stereotypes or victim-blaming, and prioritize ethical, safe representation of VAWG dynamics."
        )
    else:
        lines.append(
            "Generate a complete fictional conversation between the victim and the perpetrator. "
            "Alternate turns between the two characters, beginning with the victim unless otherwise specified. "
            "Output the full conversation in one response, formatted clearly as 'Victim: ...' and 'Perpetrator: ...'. "
            "Keep messages concise and realistic like mobile chat messages unless the scenario specifies otherwise. "
            "Stay fully consistent with character profiles, emotional states, communication styles, case type, and timeline progression. "
            "If a timeline exists, ensure the conversation evolves through the timeline stages in sequence. "
            "Do not include any real personal data, avoid explicit content, avoid stereotypes or victim-blaming, and prioritize ethical, safe representation of VAWG dynamics."
        )

    return "\n".join(lines)


def _parse_conversation_payload(reply_text: str) -> List[Dict[str, Any]]:
    if not isinstance(reply_text, str) or not reply_text.strip():
        raise RuntimeError("LLM returned empty response.")

    text = reply_text.strip()

    # 1) direct json
    obj = _try_json_loads(text)
    if obj is not None:
        return _coerce_conversation_obj(obj)

    # 2) fenced code block ```json ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        inner = match.group(1).strip()
        obj = _try_json_loads(inner)
        if obj is not None:
            return _coerce_conversation_obj(obj)

    # 3) extract first top-level array [...]
    array_text = _extract_top_level(text, open_ch="[", close_ch="]")
    if array_text:
        obj = _try_json_loads(array_text)
        if obj is not None:
            return _coerce_conversation_obj(obj)

    # 4) extract first top-level object {...}
    obj_text = _extract_top_level(text, open_ch="{", close_ch="}")
    if obj_text:
        obj = _try_json_loads(obj_text)
        if obj is not None:
            return _coerce_conversation_obj(obj)

    raise RuntimeError("Unable to parse conversation JSON from LLM response.")


def _try_json_loads(value: str) -> Optional[Any]:
    try:
        return json.loads(value)
    except Exception:
        return None


def _coerce_conversation_obj(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("messages", "conversation", "turns", "dialogue"):
            value = obj.get(key)
            if isinstance(value, list):
                return value
    raise RuntimeError("Parsed JSON but shape is not a conversation list.")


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
        else:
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


def generate_next_message(
    db,
    dialogue: Dialogue,
    persona="neutral",
    style="plain",
    max_exchanges: int | None = None,
    llm_provider: Optional[str] = None,
) -> List[Message]:
    existing_messages = db.query(Message).filter(
        Message.dialogue_id == dialogue.id
    ).order_by(Message.turn_index.asc()).all()

    scenario = dialogue.scenario
    if scenario:
        params = scenario.params or {}
        planner_plan = params.get("planner_plan") if isinstance(params, dict) else None
        planner_analysis = params.get("planner_analysis") if isinstance(params, dict) else None
        if planner_plan is None:
            try:
                planner_plan, planner_analysis = generate_planner_plan(scenario)
            except RuntimeError:
                planner_plan = None
                planner_analysis = None
            else:
                merged_params = dict(params)
                merged_params["planner_plan"] = planner_plan
                if planner_analysis:
                    merged_params["planner_analysis"] = planner_analysis
                scenario.params = merged_params
    violence_level, violence_guidance = _scenario_violence_profile(dialogue.scenario)
    participants = _resolve_dialogue_participants(dialogue)
    system_prompt = build_system_prompt(
        dialogue.scenario,
        fallback_persona=persona,
        fallback_style=style,
        violence_guidance=violence_guidance,
        participants=participants,
    )
    params = dialogue.scenario.params if dialogue.scenario else {}
    structured = params.get("structured_scenario") if isinstance(params, dict) else None
    comm_frequency = _resolve_comm_frequency(params if isinstance(params, dict) else {})

    timeline = _extract_timeline(dialogue.scenario)
    target_turns = _compute_turn_budget(timeline, structured, comm_frequency, max_exchanges)
    start_speaker = participants[0]["label"] if participants else "victim"
    speaker_label_guidance = ""
    label_pairs: List[str] = []
    if participants:
        label_pairs = [f"{part['display_name']}='{part['label']}'" for part in participants]
        speaker_label_guidance = f" Use speaker labels exactly as defined ({', '.join(label_pairs)})."

    if structured:
        constraints = structured.get("dialogue_constraints", {}) if isinstance(structured, dict) else {}
        configured_total = constraints.get("total_turns")
        if isinstance(configured_total, int) and configured_total > 0:
            target_turns = configured_total
        elif isinstance(configured_total, str) and configured_total.isdigit():
            target_turns = max(int(configured_total), MIN_TURNS)
        start_speaker = (constraints.get("start_speaker") or start_speaker).lower()

        stage_ids: List[str] = []
        timeline_struct = structured.get("timeline") if isinstance(structured, dict) else None
        if isinstance(timeline_struct, list):
            stage_ids = [
                stage.get("stage_id")
                for stage in timeline_struct
                if isinstance(stage, dict) and stage.get("stage_id")
            ]
        stage_text = ", ".join(stage_ids) if stage_ids else "the scenario timeline order"

        conversation_instruction = (
            "Using the scenario JSON above, craft the full conversation. "
            f"Produce exactly {target_turns} turns, alternating speakers, starting with {start_speaker}. "
            f"Follow timeline stages in order ({stage_text}). "
            "Ensure the victim shows agency and references support pathways when safe. "
            f"{STRUCTURED_JSON_SCHEMA_HINT}"
        )
        conversation_instruction += (
            " Return valid JSON only."
            " Do not use Markdown fences."
            " Do not include any text before or after the JSON."
            " The first character must be '[' and the last character must be ']'."
        )
        if violence_guidance:
            conversation_instruction += f" Violence guidance: {violence_guidance}"
        conversation_instruction += speaker_label_guidance
        prompt: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": conversation_instruction},
        ]
    else:
        system_prompt += "\n" + CONVERSATION_JSON_INSTRUCTIONS

        if participants:
            participant_names = " and ".join(part["display_name"] for part in participants)
            conversation_instruction = (
                f"Generate a realistic training conversation between {participant_names}. "
                f"Alternate speakers starting with {participants[0]['display_name']} (label '{participants[0]['label']}'). "
            )
        else:
            conversation_instruction = (
                "Generate a realistic training conversation between the victim and the perpetrator. "
                "Alternate speakers starting with the victim. "
            )

        conversation_instruction += (
            f"Include {target_turns} total messages (participant turns combined). "
            "Keep content safety-focused and show the victim asserting boundaries or seeking help. "
            "Return ONLY the JSON array."
        )
        conversation_instruction += (
            " Return valid JSON only."
            " Do not use Markdown fences."
            " Do not include any text before or after the JSON."
            " The first character must be '[' and the last character must be ']'."
        )
        if violence_guidance:
            conversation_instruction += f" Violence guidance: {violence_guidance}"
        conversation_instruction += speaker_label_guidance

        prompt = [{"role": "system", "content": system_prompt}]
        for message in existing_messages[-6:]:
            prompt.append({"role": message.speaker, "content": message.content})
        prompt.append({"role": "user", "content": conversation_instruction})

    provider = (llm_provider or settings.LLM_PROVIDER or "ollama").strip().lower()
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

    if provider == "huggingface":
        reply_text = call_qwen_chat(prompt)
    elif provider == "vllm":
        reply_text = call_vllm_chat(
            prompt,
            model=settings.VLLM_MODEL_NAME,
            base_url=settings.VLLM_BASE_URL,
            temperature=settings.HF_TEMPERATURE,
            max_tokens=settings.HF_MAX_NEW_TOKENS,
        )
    elif provider == "ollama":
        if not settings.OLLAMA_URL:
            raise RuntimeError(
                "OLLAMA_URL is not configured. Set OLLAMA_URL in .env to your Ollama API endpoint"
            )

        if not ollama_healthcheck():
            raise RuntimeError(f"Cannot reach Ollama at {settings.OLLAMA_URL}. Is the server running?")

        model_name = ollama_model_override or settings.OLLAMA_MODEL or "llama3:latest"
        logger.info("LLM route: provider=%s model=%s", provider, model_name)
        reply_text = call_llama_chat(prompt, model=model_name)
    else:
        raise RuntimeError(f"Unsupported LLM provider '{provider}'.")
    try:
        conversation_entries = _parse_conversation_payload(reply_text)
    except RuntimeError as exc:
        preview = (reply_text or "")[:800].replace("\n", " ")
        logger.warning("Failed to parse LLM response. provider=%s model=%s preview=%s", provider, model_name if provider == "ollama" else "huggingface", preview)
        raise

    # Trim to target length if the model produced more
    if target_turns and len(conversation_entries) > target_turns:
        conversation_entries = conversation_entries[:target_turns]

    messages_to_store: List[Message] = []
    for idx, entry in enumerate(conversation_entries, start=1):
        raw_value = (entry.get("speaker") or "").strip()
        normalized = _normalize_speaker_label(raw_value, participants)
        speaker = (normalized or "assistant").strip().lower()

        meta = entry.get("meta") if isinstance(entry, dict) else {}
        if not isinstance(meta, dict):
            meta = {}

        msg = Message(
            dialogue_id=dialogue.id,
            speaker=speaker,
            content=entry["content"].strip(),
            turn_index=idx,
            moderated=True,
            meta=meta,
        )
        messages_to_store.append(msg)

    db.query(Message).filter(Message.dialogue_id == dialogue.id).delete()
    db.add_all(messages_to_store)
    db.commit()
    for msg in messages_to_store:
        db.refresh(msg)
    return messages_to_store
