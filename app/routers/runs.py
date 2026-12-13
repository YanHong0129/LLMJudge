import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, SQLModel, select

from app.db import get_session
from app.eval_service import GEN_MODEL, GEN_TEMPERATURE, JUDGE_MODEL, JUDGE_PROMPT_SHA
from app.models import Run, RunResult, TestCase
from app.prompt_template import template_problem
from app.run_status import RUN_QUEUED

logger = logging.getLogger(__name__)
router = APIRouter()


class RunCreate(SQLModel):
    prompt_name: str
    prompt_version: str
    prompt_template: str
    # Defaults come from the constants, never a second copy of the model IDs.
    # They were duplicated here once, and when the free model IDs rotated the
    # constants were updated while these were not - so every default run kept
    # requesting a model that had been retired, and failed with a 404.
    # 中文：這裡原本自己抄了一份 model id，免費模型輪替後只改了常數、沒改這裡，
    # 結果每個預設的 run 都去打一個已經下架的模型。
    gen_model: str = GEN_MODEL
    judge_model: str = JUDGE_MODEL
    gen_temperature: float = GEN_TEMPERATURE


@router.post("/runs", status_code=202)
def create_run(payload: RunCreate, session: Session = Depends(get_session)):
    """Queue a run and return immediately.

    202 rather than 201: the run has been accepted, not completed. Scoring two
    test cases means four provider calls, each allowed up to 5 minutes of
    backoff, so doing it inside the request would mean an HTTP call nobody can
    wait on - browsers give up long before that.

    中文：回 202 不是 201，因為只是「收到了」，還沒跑完。
    """
    problem = template_problem(payload.prompt_template)
    if problem is not None:
        raise HTTPException(status_code=422, detail=problem)

    # A version name identifies a prompt. Reusing one for different text would
    # pool two different prompts into a single median and report the average of
    # two unrelated things as though it described one.
    # 中文：同一個 version 用不同 template，兩段不同的 prompt 會被混進同一個中位數。
    existing = session.exec(
        select(Run).where(
            Run.prompt_name == payload.prompt_name,
            Run.prompt_version == payload.prompt_version,
        )
    ).first()
    if existing is not None and existing.prompt_template != payload.prompt_template:
        raise HTTPException(
            status_code=409,
            detail=(
                f"'{payload.prompt_version}' already exists with different text. "
                "Give this prompt its own version name, or its runs would be "
                "averaged together with the old one."
            ),
        )

    test_cases = session.exec(
        select(TestCase).where(TestCase.prompt_name == payload.prompt_name)
    ).all()
    if not test_cases:
        raise HTTPException(
            status_code=404,
            detail=f"no test cases registered for prompt_name '{payload.prompt_name}'",
        )

    run = Run(
        prompt_name=payload.prompt_name,
        prompt_version=payload.prompt_version,
        prompt_template=payload.prompt_template,
        gen_model=payload.gen_model,
        judge_model=payload.judge_model,
        # From the code, not the payload: there is one judge prompt, the one
        # the worker will use. A caller-supplied fingerprint would only be a
        # claim about a prompt that does not exist here.
        # 中文：裁判 prompt 只有程式裡那一份，不讓呼叫端自己填。
        judge_prompt_sha=JUDGE_PROMPT_SHA,
        gen_temperature=payload.gen_temperature,
        status=RUN_QUEUED,
    )
    session.add(run)
    session.commit()
    session.refresh(run)
    return {"run_id": run.id, "status": run.status, "cases_queued": len(test_cases)}


@router.get("/runs/{run_id}")
def get_run(run_id: int, session: Session = Depends(get_session)):
    """Poll this to watch a queued run progress."""
    run = session.get(Run, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"no run with id {run_id}")
    results = session.exec(select(RunResult).where(RunResult.run_id == run_id)).all()
    return {"run": run, "results": results}


@router.get("/runs")
def list_runs(
    prompt_version: Optional[str] = None,
    prompt_name: Optional[str] = None,
    session: Session = Depends(get_session),
):
    query = select(Run)
    if prompt_version is not None:
        query = query.where(Run.prompt_version == prompt_version)
    if prompt_name is not None:
        query = query.where(Run.prompt_name == prompt_name)
    runs = session.exec(query.order_by(Run.created_at)).all()

    response: List[dict] = []
    for run in runs:
        results = session.exec(
            select(RunResult).where(RunResult.run_id == run.id)
        ).all()
        response.append({"run": run, "results": results})
    return response
