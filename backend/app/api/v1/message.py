from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, field_validator
from sqlalchemy.orm import Session
from ...db.session import get_db
from ...db.models import Message, Dialogue

router = APIRouter()

class MessageCreate(BaseModel):
    dialogue_id: int
    speaker: str  # "user" | "assistant"
    content: str

    @field_validator("speaker")
    @classmethod
    def check_speaker(cls, v):
        if v not in {"user", "assistant"}:
            raise ValueError("speaker must be 'user' or 'assistant'")
        return v

class MessageOut(BaseModel):
    id: int
    dialogue_id: int
    speaker: str
    content: str
    turn_index: int
    moderated: bool
    class Config:
        from_attributes = True

@router.post("/message", response_model=MessageOut)
def add_message(payload: MessageCreate, db: Session = Depends(get_db)):
    dlg = db.get(Dialogue, payload.dialogue_id)
    if not dlg:
        raise HTTPException(404, "Dialogue not found")
    # 自增回合数
    next_turn = (db.query(Message.turn_index)
                 .filter(Message.dialogue_id == payload.dialogue_id)
                 .order_by(Message.turn_index.desc())
                 .first())
    turn_index = (next_turn[0] + 1) if next_turn else 1
    msg = Message(
        dialogue_id=payload.dialogue_id,
        speaker=payload.speaker,
        content=payload.content,
        turn_index=turn_index,
        moderated=True
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg

@router.get("/message", response_model=list[MessageOut])
def list_messages(dialogue_id: int, limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    return (db.query(Message)
            .filter(Message.dialogue_id == dialogue_id)
            .order_by(Message.turn_index.asc())
            .offset(offset).limit(limit).all())
