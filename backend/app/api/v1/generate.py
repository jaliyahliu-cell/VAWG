from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from ...db.session import get_db
from ...db.models import Dialogue
from ...services.generation_service import generate_next_message

router = APIRouter()

@router.post("/generate/next")
def generate_next(dialogue_id: int, provider: str | None = None, db: Session = Depends(get_db)):
    dlg = db.get(Dialogue, dialogue_id)
    if not dlg:
        raise HTTPException(status_code=404, detail="Dialogue not found")

    normalized_provider = provider.strip().lower() if isinstance(provider, str) and provider.strip() else None
    messages = generate_next_message(
        db,
        dlg,
        persona="investigator",
        style="calm",
        llm_provider=normalized_provider,
    )
    return {
        "messages": [
            {
                "message_id": msg.id,
                "turn_index": msg.turn_index,
                "speaker": msg.speaker,
                "content": msg.content,
            }
            for msg in messages
        ]
    }