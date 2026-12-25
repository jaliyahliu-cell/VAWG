# app/schemas/message.py
from pydantic import BaseModel
from typing import Literal
from datetime import datetime

class MessageCreate(BaseModel):
    content: str                 # 用户输入
    persona: str = "neutral"     # 人设，可以先默认
    style: str = "plain"         # 说话风格

class MessageOut(BaseModel):
    id: int
    dialogue_id: int
    speaker: str
    content: str
    turn_index: int
    moderated: bool
    created_at: datetime

    class Config:
        from_attributes = True
