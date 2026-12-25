from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session, joinedload
from io import StringIO
import csv, json

from ...db.session import get_db
from ...db.models import Dialogue, Message

router = APIRouter()

def _fetch_dialogue(db: Session, dialogue_id: int) -> Dialogue:
    dlg = db.query(Dialogue) \
        .options(joinedload(Dialogue.messages)) \
        .filter(Dialogue.id == dialogue_id).first()
    if not dlg:
        raise HTTPException(404, "Dialogue not found")
    dlg.messages.sort(key=lambda m: m.turn_index or 0)
    return dlg

@router.get("/export/dialogue/{dialogue_id}.json")
def export_dialogue_json(dialogue_id: int, db: Session = Depends(get_db)):
    dlg = _fetch_dialogue(db, dialogue_id)
    payload = {
        "dialogue_id": dlg.id,
        "scenario_id": dlg.scenario_id,
        "status": dlg.status,
        "messages": [
            {
                "id": m.id,
                "turn_index": m.turn_index,
                "speaker": m.speaker,
                "content": m.content,
                "moderated": m.moderated,
                "created_at": getattr(m, "created_at", None).isoformat() if getattr(m, "created_at", None) else None,
            }
            for m in dlg.messages
        ],
    }
    return Response(
        content=json.dumps(payload, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="dialogue_{dlg.id}.json"'}
    )

@router.get("/export/dialogue/{dialogue_id}.csv")
def export_dialogue_csv(dialogue_id: int, db: Session = Depends(get_db)):
    dlg = _fetch_dialogue(db, dialogue_id)
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(["dialogue_id", "turn_index", "speaker", "content", "moderated"])
    for m in dlg.messages:
        writer.writerow([dlg.id, m.turn_index, m.speaker, m.content, m.moderated])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="dialogue_{dlg.id}.csv"'}
    )
