from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ...db.session import get_db
from ...db.models import CaseScenario
from ...services.planner import generate_planner_plan

router = APIRouter()


class PlannerRequest(BaseModel):
    scenario_id: int


@router.post("/planner")
def run_planner(req: PlannerRequest, db: Session = Depends(get_db)):
    scenario = db.get(CaseScenario, req.scenario_id)
    if not scenario:
        raise HTTPException(status_code=404, detail="Scenario not found")

    params = scenario.params or {}
    planner_plan, planner_analysis = generate_planner_plan(scenario)
    merged_params = dict(params)
    merged_params["planner_plan"] = planner_plan
    if planner_analysis:
        merged_params["planner_analysis"] = planner_analysis
    scenario.params = merged_params
    db.add(scenario)
    db.commit()
    db.refresh(scenario)

    return {"planner_plan": planner_plan, "planner_analysis": planner_analysis}
