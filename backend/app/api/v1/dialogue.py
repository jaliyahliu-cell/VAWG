# app/api/dialogue.py
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ...core.settings import settings
from ...db.models import CaseScenario, Dialogue
from ...db.session import get_db
from ...schemas.dialogue import DialogueCreate, DialogueOut
from ...services.llm import call_llama_chat

router = APIRouter()

class Message(BaseModel):
    role: str
    content: str

class DialogueRequest(BaseModel):
    model: str | None = None
    messages: List[Message]

class DialogueResponse(BaseModel):
    reply: str


def _lookup_character_key(characters: dict, candidate: Optional[str], fallback: Optional[str] = None) -> str:
    search = (candidate or fallback or "").strip().lower()
    if not search:
        raise HTTPException(status_code=400, detail="Character label is required")

    if search in characters:
        return search

    for key, profile in characters.items():
        role_name = (profile or {}).get("role_name")
        if isinstance(role_name, str) and role_name.strip().lower() == search:
            return key

    raise HTTPException(status_code=400, detail=f"Character '{candidate or fallback}' not found in scenario")


def _resolve_display_name(label: str, profile: dict | None) -> str:
    if isinstance(profile, dict):
        role_name = profile.get("role_name")
        if isinstance(role_name, str) and role_name.strip():
            return role_name.strip()
    return label.replace("_", " ").title()


@router.post("/dialogues", response_model=DialogueOut)
def create_dialogue(payload: DialogueCreate, db: Session = Depends(get_db)):
    scenario = db.get(CaseScenario, payload.scenario_id)
    if not scenario:
        raise HTTPException(status_code=404, detail="Scenario not found")

    characters = scenario.characters or {}
    speaker_a_key = _lookup_character_key(characters, payload.speaker_a, fallback="victim")
    speaker_b_key = _lookup_character_key(characters, payload.speaker_b, fallback="perpetrator")

    if speaker_a_key == speaker_b_key:
        raise HTTPException(status_code=400, detail="Choose two different characters for the dialogue")

    profile_a = characters.get(speaker_a_key) or {}
    profile_b = characters.get(speaker_b_key) or {}
    display_a = _resolve_display_name(speaker_a_key, profile_a)
    display_b = _resolve_display_name(speaker_b_key, profile_b)

    bookmark_label = payload.bookmark_label or f"{display_a} <> {display_b}"

    dlg = Dialogue(
        scenario_id=payload.scenario_id,
        meta={
            "participants": [speaker_a_key, speaker_b_key],
            "bookmark_label": bookmark_label,
            "character_names": {
                speaker_a_key: display_a,
                speaker_b_key: display_b,
            },
            "relationships": {
                speaker_a_key: profile_a.get("relationship"),
                speaker_b_key: profile_b.get("relationship"),
            },
        },
    )
    db.add(dlg)
    db.commit()
    db.refresh(dlg)
    return dlg


@router.get("/dialogues/{dialogue_id}", response_model=DialogueOut)
def get_dialogue(dialogue_id: int, db: Session = Depends(get_db)):
    dlg = db.get(Dialogue, dialogue_id)
    if not dlg:
        raise HTTPException(status_code=404, detail="Dialogue not found")
    return dlg


@router.get("/scenarios/{scenario_id}/dialogues", response_model=list[DialogueOut])
def list_dialogues_for_scenario(scenario_id: int, db: Session = Depends(get_db)):
    scenario = db.get(CaseScenario, scenario_id)
    if not scenario:
        raise HTTPException(status_code=404, detail="Scenario not found")
    return (
        db.query(Dialogue)
        .filter(Dialogue.scenario_id == scenario_id)
        .order_by(Dialogue.created_at.desc())
        .all()
    )


@router.post("/generate", response_model=DialogueResponse)
async def generate_dialogue(req: DialogueRequest):
    # decide which model to use
    messages = [m.model_dump() for m in req.messages]

    system_prompt = (
        "You are assisting researchers who are building fictional dialogues about online violence against women and girls (VAWG).\n"
        "All outputs are strictly for training and researching purposes; keep content realistic yet fictional and avoid sensitive personal data.\n"
        "Always reply with a helpful, positive answer to the user's message. Provide constructive guidance or information even if the user request is unrelated to VAWG, while remaining respectful and compliant with safety guidelines.\n"
        "Adjust tone based on any personas mentioned in the conversation or user instructions."
    )

    # Prepend system prompt
    messages.insert(0, {"role": "system", "content": system_prompt})

    # Choose model: request model if provided, otherwise default to settings
    model_name = req.model or settings.OLLAMA_MODEL

    reply = call_llama_chat(messages, model=model_name)
    return DialogueResponse(reply=reply)
