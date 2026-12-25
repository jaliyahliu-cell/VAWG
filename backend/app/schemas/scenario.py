from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator, field_validator

ContentTypeLiteral = Literal[
    "online harassment (hate speech)",
    "sexual harassment",
    "threats of violence",
    "doxxing / outing",
    "defamation / impersonation",
    "coercive control",
]

class CharacterProfile(BaseModel):
    role_name: str
    age: Optional[str] = None
    occupation: Optional[str] = None
    personality_type: Optional[str] = None
    emotional_stability: Optional[str] = None
    communication_style: Optional[str] = None
    description: Optional[str] = None


class ScenarioSetting(BaseModel):
    channel: Optional[str] = None
    timeframe: Optional[str] = None
    locale: Optional[str] = None
    language: Optional[str] = None
    environment: Optional[str] = None


class ActorObjective(BaseModel):
    objective: Optional[str] = None
    warning_signs: Optional[List[str]] = None
    preferred_support: Optional[List[str]] = None


class StructuredActorProfile(BaseModel):
    role: Literal["victim", "perpetrator", "ally", "bystander", "other"]
    name: Optional[str] = None
    age: Optional[str] = None
    occupation: Optional[str] = None
    traits: Optional[List[str]] = None
    communication_style: Optional[str] = None
    emotion_baseline: Optional[str] = None
    objectives: Optional[ActorObjective] = None


class TimelineStage(BaseModel):
    stage_id: str
    label: str
    objective: Optional[str] = None
    victim_state: Optional[str] = None
    perpetrator_state: Optional[str] = None
    escalation: Optional[str] = None
    recommended_support: Optional[List[str]] = None


class BehaviourPatterns(BaseModel):
    perpetrator_patterns: Optional[List[str]] = None
    victim_responses: Optional[List[str]] = None


class SafetyGuidance(BaseModel):
    allowed: Optional[List[str]] = None
    forbidden: Optional[List[str]] = None
    support_resources: Optional[List[str]] = None
    deescalation_strategies: Optional[List[str]] = None


class DialogueTargets(BaseModel):
    description: Optional[str] = None
    success_criteria: Optional[List[str]] = None


class DialogueConstraints(BaseModel):
    total_turns: Optional[int] = None
    start_speaker: Optional[str] = None
    format: Optional[str] = None
    style_hints: Optional[List[str]] = None
    include_emotions: bool = True
    targets: Optional[List[DialogueTargets]] = None


class StructuredScenarioConfig(BaseModel):
    metadata: Optional[ScenarioSetting] = None
    actors: Optional[List[StructuredActorProfile]] = None
    timeline: Optional[List[TimelineStage]] = None
    behaviour_patterns: Optional[BehaviourPatterns] = None
    safety_guidance: Optional[SafetyGuidance] = None
    dialogue_constraints: Optional[DialogueConstraints] = None
    examples: Optional[List[Dict[str, str]]] = None


def _ensure_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [item for item in value if item not in (None, "")]
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    return [str(value)]


class PlannerVictimProfile(BaseModel):
    name_or_alias: Optional[str] = None
    age: Optional[str] = None
    traits: List[str] = Field(default_factory=list)
    emotional_state: Optional[str] = None
    goals: List[str] = Field(default_factory=list)
    risk_flags: List[str] = Field(default_factory=list)

    @field_validator("traits", "goals", "risk_flags", mode="before")
    @classmethod
    def _listify(cls, value: Any) -> List[str]:
        return _ensure_list(value)


class PlannerPerpProfile(BaseModel):
    name_or_alias: Optional[str] = None
    traits: List[str] = Field(default_factory=list)
    tactics: List[str] = Field(default_factory=list)
    triggers: List[str] = Field(default_factory=list)

    @field_validator("traits", "tactics", "triggers", mode="before")
    @classmethod
    def _listify(cls, value: Any) -> List[str]:
        return _ensure_list(value)


class PlannerTimelinePlan(BaseModel):
    stage_id: str
    stage_label: str
    target_emotion: Optional[Dict[str, str]] = None
    intent: Optional[Dict[str, str]] = None
    safety_hook: Optional[str] = None


class PlannerDialogueStyle(BaseModel):
    channel: Optional[str] = None
    tone: Optional[str] = None
    language_notes: Optional[str] = None


class PlannerSafetyConstraints(BaseModel):
    allowed: List[str] = Field(default_factory=list)
    forbidden: List[str] = Field(default_factory=list)
    support_prompts: List[str] = Field(default_factory=list)

    @field_validator("allowed", "forbidden", "support_prompts", mode="before")
    @classmethod
    def _listify(cls, value: Any) -> List[str]:
        return _ensure_list(value)


class PlannerPlan(BaseModel):
    scenario_summary: Optional[str] = None
    victim_characteristics: PlannerVictimProfile = Field(default_factory=PlannerVictimProfile)
    perp_characteristics: PlannerPerpProfile = Field(default_factory=PlannerPerpProfile)
    behaviour_patterns: List[str] = Field(default_factory=list)
    timeline_plan: List[PlannerTimelinePlan] = Field(default_factory=list)
    dialogue_style: Optional[PlannerDialogueStyle] = None
    safety_constraints: Optional[PlannerSafetyConstraints] = None
    generation_targets: List[str] = Field(default_factory=list)

    @field_validator("behaviour_patterns", "generation_targets", mode="before")
    @classmethod
    def _listify(cls, value: Any) -> List[str]:
        return _ensure_list(value)

    @field_validator("timeline_plan", mode="before")
    @classmethod
    def _timeline_listify(cls, value: Any) -> List[PlannerTimelinePlan]:
        if value is None:
            return []
        return value


class ScenarioCreate(BaseModel):
    title: str
    case_type: ContentTypeLiteral
    style: Optional[str] = "neutral"
    params: Dict[str, Any] = Field(default_factory=dict)
    characters: Dict[str, CharacterProfile] = Field(default_factory=dict)
    structured: Optional[StructuredScenarioConfig] = None

class ScenarioOut(ScenarioCreate):
    id: int
    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="before")
    def extract_structured(cls, values):  # type: ignore[name-defined]
        if isinstance(values, dict):
            params = values.get("params")
        else:
            params = getattr(values, "params", None)

        if isinstance(params, dict):
            structured = params.get("structured_scenario")
            if structured is not None:
                if isinstance(values, dict):
                    values.setdefault("structured", structured)
                else:
                    if getattr(values, "structured", None) is None:
                        setattr(values, "structured", structured)
        return values