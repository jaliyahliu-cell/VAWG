import json
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from ..core.settings import settings
from ..db.models import CaseScenario
from ..schemas.scenario import PlannerPlan
from .llm import call_llama_chat, ollama_healthcheck

PLANNER_SCHEMA_DESCRIPTION = json.dumps(
    {
        "scenario_summary": "string",
        "victim_characteristics": {
            "name_or_alias": "string",
            "age": "string",
            "traits": ["string"],
            "emotional_state": "string",
            "goals": ["string"],
            "risk_flags": ["string"],
        },
        "perp_characteristics": {
            "name_or_alias": "string",
            "traits": ["string"],
            "tactics": ["string"],
            "triggers": ["string"],
        },
        "behaviour_patterns": ["string"],
        "timeline_plan": [
            {
                "stage_id": "stage-1",
                "stage_label": "string",
                "target_emotion": {"victim": "string", "perp": "string"},
                "intent": {"victim": "string", "perp": "string"},
                "safety_hook": "string"
            }
        ],
        "dialogue_style": {
            "channel": "string",
            "tone": "string",
            "language_notes": "string"
        },
        "safety_constraints": {
            "allowed": ["string"],
            "forbidden": ["string"],
            "support_prompts": ["string"]
        },
        "generation_targets": ["string"]
    },
    indent=2,
    ensure_ascii=False,
)

PLANNER_SYSTEM_PROMPT = (
    "You are a scenario planner for VAWG simulation dialogues. "
    "Read practitioner inputs and extract the key characteristics needed for dialogue generation. "
    "Use only fictional details inferred from the input. "
    "Your response MUST contain exactly two sections: "
    "(1) <analysis>...</analysis> with detailed step-by-step reasoning; "
    "(2) <json>...</json> containing ONLY the planner JSON with no fenced code or commentary. "
    "Do not wrap the JSON in triple backticks. Never add extra sections. "
    "If scenario details are missing, infer SAFE, high-level defaults that match the case_type and safeguarding_level without adding explicit or identifying content. "
    "Do not invent ages, locations, or personal identifiers unless explicitly provided. "
    "Always provide perpetrator tactics and clear safety_constraints.forbidden guidance. "
    "Use the violence_intensity value (1 = low, 5 = extreme) to calibrate perpetrator aggression and language while keeping within safety limits. "
)

DEFAULT_ALLOWED = [
    "boundary_setting",
    "seeking_support",
    "documenting_incidents",
]

BASE_FORBIDDEN = [
    "explicit_sexual_content",
    "graphic_violence",
    "personal_identifiers",
    "victim_blaming",
]

CASE_TYPE_FORBIDDEN = {
    "sexual harassment": ["sexual_explicit_detail", "objectifying_language"],
    "online harassment (hate speech)": ["hate_slurs", "dogpiling_instructions"],
    "threats of violence": ["weapon_detail", "graphic_threat_descriptions"],
    "doxxing / outing": ["sharing_private_data", "naming_locations"],
    "defamation / impersonation": ["naming_real_people", "defamatory_detail"],
    "coercive control": ["glorifying_control", "detailed_surveillance_steps"],
    "general": [],
}

BASE_GENERATION_TARGETS = [
    "stage_progression",
    "victim_agency",
    "safe_language",
]

CASE_TYPE_GENERATION_TARGETS = {
    "sexual harassment": ["consent_language", "boundary_reinforcement"],
    "online harassment (hate speech)": ["counter_hate_response", "platform_safety_actions"],
    "threats of violence": ["de_escalation_focus", "safety_planning_visibility"],
    "doxxing / outing": ["privacy_preservation", "evidence_capture"],
    "defamation / impersonation": ["reputation_protection", "fact_checking"],
    "coercive control": ["control_pattern_visibility", "support_signposting"],
    "general": [],
}

CASE_TYPE_TACTICS = {
    "sexual harassment": ["boundary_testing", "minimisation", "persistence"],
    "online harassment (hate speech)": ["dogpiling", "slur_usage", "public_shaming"],
    "threats of violence": ["intimidation", "monitoring", "coercion"],
    "doxxing / outing": ["exposure_threats", "credential_guessing", "public_pressure"],
    "defamation / impersonation": ["rumor_spreading", "impersonation", "gaslighting"],
    "coercive control": ["isolation", "micro_control", "financial_pressure"],
    "general": ["pressure", "manipulation", "gaslighting"],
}

CASE_TYPE_BEHAVIOUR_PATTERNS = {
    "sexual harassment": ["escalates_when_resisted", "alternates_charm_and_pressure"],
    "online harassment (hate speech)": ["swarming_after_trigger", "targets_identity"],
    "threats of violence": ["cycles_apology_and_threats", "controls_through_fear"],
    "doxxing / outing": ["uses_private_info_as_leverage", "moves_conversation_public"],
    "defamation / impersonation": ["spreads_falsehoods_across_channels", "undermines_reputation"],
    "coercive control": ["micro_monitoring", "isolates_support_networks"],
    "general": ["pressure_cycles", "gaslighting"],
}

CASE_TYPE_VICTIM_TRAITS = {
    "sexual harassment": ["cautious", "assertive_under_pressure"],
    "online harassment (hate speech)": ["resilient", "community_minded"],
    "threats of violence": ["alert", "strategic"],
    "doxxing / outing": ["privacy_conscious", "anxious"],
    "defamation / impersonation": ["reputation_focused", "methodical"],
    "coercive control": ["isolated", "quietly_resourceful"],
    "general": ["cautious", "seeking_support"],
}

CASE_TYPE_VICTIM_GOALS = {
    "sexual harassment": ["set_boundaries", "document_incidents", "seek_support"],
    "online harassment (hate speech)": ["de_escalate", "report_abuse", "protect_community"],
    "threats of violence": ["stay_safe", "alert_trusted_contacts", "collect_evidence"],
    "doxxing / outing": ["protect_privacy", "request_takedowns", "notify_trusted_people"],
    "defamation / impersonation": ["correct_record", "gather_evidence", "seek_help"],
    "coercive control": ["regain_autonomy", "plan_safety", "connect_support"],
    "general": ["set_boundaries", "seek_support", "stay_safe"],
}

CASE_TYPE_VICTIM_FLAGS = {
    "sexual harassment": ["repeated_contact", "power_imbalance_possible"],
    "online harassment (hate speech)": ["public_visibility", "identity_targeted"],
    "threats of violence": ["proximity_risk", "history_of_intimidation"],
    "doxxing / outing": ["data_exposure", "online_escalation"],
    "defamation / impersonation": ["reputation_damage", "workplace_impact"],
    "coercive control": ["isolation", "financial_dependency"],
    "general": ["ongoing_contact", "emotional_pressure"],
}

CASE_TYPE_VICTIM_EMOTIONS = {
    "sexual harassment": "uneasy",
    "online harassment (hate speech)": "shocked",
    "threats of violence": "alert",
    "doxxing / outing": "alarmed",
    "defamation / impersonation": "concerned",
    "coercive control": "uneasy",
    "general": "calm",
}

CASE_TYPE_PERP_TRAITS = {
    "sexual harassment": ["pushy", "minimising"],
    "online harassment (hate speech)": ["aggressive", "coordinated"],
    "threats of violence": ["controlling", "volatile"],
    "doxxing / outing": ["calculating", "punitive"],
    "defamation / impersonation": ["manipulative", "image_conscious"],
    "coercive control": ["controlling", "jealous"],
    "general": ["manipulative", "pressuring"],
}

CASE_TYPE_PERP_TRIGGERS = {
    "sexual harassment": ["rejection", "loss_of_control"],
    "online harassment (hate speech)": ["public_pushback", "moderation_actions"],
    "threats of violence": ["boundary_enforcement", "loss_of_access"],
    "doxxing / outing": ["being_ignored", "evidence_of_pushback"],
    "defamation / impersonation": ["accountability", "exposure_of_lies"],
    "coercive control": ["independence", "outside_support"],
    "general": ["loss_of_control", "accountability"],
}

CASE_TYPE_SUMMARIES = {
    "sexual harassment": "Fictional sexual harassment scenario focusing on unwanted pressure, boundary setting, and safe reporting cues.",
    "online harassment (hate speech)": "Fictional online harassment scenario highlighting hate speech patterns, moderation routes, and self-care.",
    "threats of violence": "Fictional threats scenario centered on intimidation dynamics and safety planning without explicit detail.",
    "doxxing / outing": "Fictional doxxing/outing scenario emphasising privacy protection and digital safety responses.",
    "defamation / impersonation": "Fictional defamation scenario focusing on misinformation containment and evidence gathering.",
    "coercive control": "Fictional coercive control scenario showing subtle control tactics and discreet support planning.",
    "general": "Fictional safeguarding scenario emphasising safe communication, boundary setting, and support pathways.",
}

DEFAULT_DIALOGUE_CHANNEL = "messaging"
DEFAULT_LANGUAGE_NOTES = "Short, safe, fictional chat-style responses."


def _extract_braced_json_candidates(raw_text: str) -> List[str]:
    candidates: List[str] = []
    stack = 0
    start = -1
    for idx, ch in enumerate(raw_text):
        if ch == "{":
            if stack == 0:
                start = idx
            stack += 1
        elif ch == "}":
            if stack > 0:
                stack -= 1
                if stack == 0 and start != -1:
                    candidates.append(raw_text[start : idx + 1])
                    start = -1
    return candidates


def _extract_planner_sections(raw_text: str) -> Tuple[Optional[str], Dict[str, Any]]:
    analysis = None
    analysis_match = re.search(r"<analysis>(.*?)</analysis>", raw_text, re.DOTALL | re.IGNORECASE)
    if analysis_match:
        analysis = analysis_match.group(1).strip()

    tag_match = re.search(r"<json>(.*?)</json>", raw_text, re.DOTALL | re.IGNORECASE)
    candidates = []
    if tag_match:
        candidates.append(tag_match.group(1))

    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw_text, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1))

    candidates.extend(_extract_braced_json_candidates(raw_text))
    candidates.append(raw_text)

    for candidate in candidates:
        snippet = candidate.strip()
        if not snippet:
            continue
        try:
            data = json.loads(snippet)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return analysis, data

    raise RuntimeError("Unable to parse planner JSON response from LLM.")


def _scenario_to_payload(scenario: CaseScenario) -> Dict[str, Any]:
    params = scenario.params or {}
    payload = {
        "title": scenario.title,
        "case_type": scenario.case_type,
        "style": scenario.style,
        "characters": scenario.characters,
        "notes": params.get("notes") or params.get("additional_context"),
        "communication_frequency": params.get("communication_frequency"),
        "safeguarding_level": params.get("safeguarding_level"),
        "violence_intensity": params.get("violence_intensity"),
    }
    return payload


def _case_key(case_type: Optional[str]) -> str:
    key = (case_type or "general").lower()
    if key not in CASE_TYPE_VICTIM_TRAITS:
        return "general"
    return key


def _select_case_list(mapping: Dict[str, List[str]], case_key: str) -> List[str]:
    return mapping.get(case_key) or mapping.get("general", [])


def _clean_list(values: Optional[List[Any]]) -> List[str]:
    if not values:
        return []
    cleaned: List[str] = []
    for item in values:
        if item is None:
            continue
        text = str(item).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def _ensure_non_empty_list(values: Optional[List[Any]], fallback: List[str]) -> List[str]:
    cleaned = _clean_list(values)
    if cleaned:
        return cleaned
    return list(fallback)


def _ensure_minimum_list(values: Optional[List[Any]], fallback: List[str], min_count: int) -> List[str]:
    merged = _clean_list(values)
    for item in fallback:
        if len(merged) >= min_count:
            break
        if item not in merged:
            merged.append(item)
    while len(merged) < min_count and fallback:
        merged.append(fallback[min(len(merged), len(fallback) - 1)])
    return merged


def _build_summary(case_key: str, safeguarding_level: Optional[str]) -> str:
    summary = CASE_TYPE_SUMMARIES.get(case_key, CASE_TYPE_SUMMARIES["general"])
    if safeguarding_level:
        summary = f"{summary} Safeguarding level: {safeguarding_level}."
    return summary


def _apply_planner_defaults(plan: Dict[str, Any], scenario: CaseScenario) -> Dict[str, Any]:
    params = scenario.params or {}
    case_key = _case_key(scenario.case_type)

    plan.setdefault("scenario_summary", _build_summary(case_key, params.get("safeguarding_level")))

    victim = plan.setdefault("victim_characteristics", {}) or {}
    victim.setdefault("name_or_alias", victim.get("name_or_alias") or "Victim")
    victim["traits"] = _ensure_non_empty_list(
        victim.get("traits"), _select_case_list(CASE_TYPE_VICTIM_TRAITS, case_key)
    )
    victim["goals"] = _ensure_non_empty_list(
        victim.get("goals"), _select_case_list(CASE_TYPE_VICTIM_GOALS, case_key)
    )
    victim["risk_flags"] = _ensure_non_empty_list(
        victim.get("risk_flags"), _select_case_list(CASE_TYPE_VICTIM_FLAGS, case_key)
    )
    if not victim.get("emotional_state"):
        victim["emotional_state"] = CASE_TYPE_VICTIM_EMOTIONS.get(case_key, CASE_TYPE_VICTIM_EMOTIONS["general"])

    perp = plan.setdefault("perp_characteristics", {}) or {}
    perp.setdefault("name_or_alias", perp.get("name_or_alias") or "Perpetrator")
    perp["traits"] = _ensure_non_empty_list(
        perp.get("traits"), _select_case_list(CASE_TYPE_PERP_TRAITS, case_key)
    )
    perp["tactics"] = _ensure_non_empty_list(
        perp.get("tactics"), _select_case_list(CASE_TYPE_TACTICS, case_key)
    )
    perp["triggers"] = _ensure_non_empty_list(
        perp.get("triggers"), _select_case_list(CASE_TYPE_PERP_TRIGGERS, case_key)
    )

    plan["behaviour_patterns"] = _ensure_non_empty_list(
        plan.get("behaviour_patterns"), _select_case_list(CASE_TYPE_BEHAVIOUR_PATTERNS, case_key)
    )

    plan["timeline_plan"] = plan.get("timeline_plan") or []

    dialogue_style = plan.get("dialogue_style") or {}
    dialogue_style.setdefault("channel", DEFAULT_DIALOGUE_CHANNEL)
    dialogue_style.setdefault("tone", scenario.style or "neutral")
    dialogue_style.setdefault("language_notes", DEFAULT_LANGUAGE_NOTES)
    plan["dialogue_style"] = dialogue_style

    safety = plan.get("safety_constraints") or {}
    fallback_forbidden = BASE_FORBIDDEN + _select_case_list(CASE_TYPE_FORBIDDEN, case_key)
    safety["allowed"] = _ensure_minimum_list(safety.get("allowed"), DEFAULT_ALLOWED, 3)
    safety["forbidden"] = _ensure_minimum_list(safety.get("forbidden"), fallback_forbidden, 4)
    plan["safety_constraints"] = safety

    targets_fallback = BASE_GENERATION_TARGETS + _select_case_list(CASE_TYPE_GENERATION_TARGETS, case_key)
    plan["generation_targets"] = _ensure_minimum_list(plan.get("generation_targets"), targets_fallback, 3)

    return plan


def generate_planner_plan(scenario: CaseScenario) -> Tuple[Dict[str, Any], Optional[str]]:
    if not settings.OLLAMA_URL:
        raise RuntimeError("OLLAMA_URL is not configured. Set OLLAMA_URL in .env to your Ollama API endpoint.")

    if not ollama_healthcheck():
        raise RuntimeError(f"Cannot reach Ollama at {settings.OLLAMA_URL}. Is the server running?")

    scenario_payload = _scenario_to_payload(scenario)
    user_content = (
        "Planner schema description:\n"
        f"{PLANNER_SCHEMA_DESCRIPTION}\n\n"
        "Extract the planner JSON based on the following scenario input.\n"
        f"SCENARIO INPUT:\n{json.dumps(scenario_payload, ensure_ascii=False, indent=2)}\n"
        "Respond with the two-section format (<analysis> then <json>) as required by the system instructions."
    )

    prompt = [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    reply_text = call_llama_chat(prompt, model=settings.OLLAMA_MODEL or "llama3:latest")
    analysis, plan_raw = _extract_planner_sections(reply_text)
    try:
        plan_model = PlannerPlan.model_validate(plan_raw)
    except ValidationError as exc:
        raise RuntimeError("Planner JSON validation failed") from exc
    plan_dict = json.loads(plan_model.model_dump_json())
    plan_dict = _apply_planner_defaults(plan_dict, scenario)
    return plan_dict, analysis