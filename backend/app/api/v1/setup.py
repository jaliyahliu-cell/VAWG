from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from ...db.session import get_db
from ...db.models import CaseScenario
from ...schemas.scenario import ScenarioCreate, ScenarioOut
from ...services.character_extraction import extract_character_profiles

router = APIRouter()


class CharacterExtractRequest(BaseModel):
    content: str
    file_type: str
    provider: str | None = None


@router.post("/scenarios", response_model=ScenarioOut)
def create_scenario(payload: ScenarioCreate, db: Session = Depends(get_db)):
    data = payload.model_dump(mode="python")
    structured = data.pop("structured", None)

    params = data.get("params") or {}
    if structured is not None:
        params = {**params, "structured_scenario": structured}
    data["params"] = params

    obj = CaseScenario(**data)
    db.add(obj)
    db.commit()
    db.refresh(obj)
    return obj

@router.get("/scenarios/{scenario_id}", response_model=ScenarioOut)
def get_scenario(scenario_id: int, db: Session = Depends(get_db)):
    obj = db.get(CaseScenario, scenario_id)
    if not obj:
        raise HTTPException(status_code=404, detail="Scenario not found")
    return obj


@router.post("/characters/extract")
def extract_characters(payload: CharacterExtractRequest):
    try:
        characters = extract_character_profiles(
            payload.content,
            payload.file_type,
            provider_override=payload.provider,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"characters": characters}
