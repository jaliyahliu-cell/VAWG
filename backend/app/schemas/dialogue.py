from datetime import datetime
from typing import Optional, Dict, Any

from pydantic import BaseModel


class DialogueCreate(BaseModel):
    scenario_id: int
    speaker_a: Optional[str] = None
    speaker_b: Optional[str] = None
    bookmark_label: Optional[str] = None


class DialogueOut(BaseModel):
    id: int
    scenario_id: int
    meta: Optional[Dict[str, Any]] = None
    status: str
    created_at: datetime

    class Config:
        from_attributes = True
