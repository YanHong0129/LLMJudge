import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, SQLModel, select

from app.db import get_session
from app.eval_service import (
    GEN_MODEL,
    GEN_TEMPERATURE,
    JUDGE_MODEL,
    evaluate_test_case,
)
from app.models import Run, RunResult, TestCase
from app.run_status import RUN_COMPLETED, RUN_FAILED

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


@router.post("/runs", status_code=201)
def create_run(payload: RunCreate, session: Session = Depends(get_session)):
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
        gen_temperature=payload.gen_temperature,
    )
    session.add(run)
    session.commit()
    session.refresh(run)

    results = []
    try:
        for test_case in test_cases:
            scored = evaluate_test_case(
                test_case,
                payload.prompt_template,
                payload.gen_model,
                payload.judge_model,
                payload.gen_temperature,
            )
            result = RunResult(run_id=run.id, **scored)
            session.add(result)
            results.append(result)
    except Exception as exc:
        # Keep whatever scored successfully - those API calls are already paid
        # for, and on a free tier that matters - but mark the attempt failed so
        # the diff endpoint skips it instead of treating a half-finished run as
        # this version's result.
        # 中文：保留已經評完的部分（額度已經花掉了），但把這次嘗試標成 failed，
        # 讓 diff 跳過它，不要把半成品當成這個版本的結果。
        run.status = RUN_FAILED
        session.add(run)
        session.commit()
        # The upstream error text can carry request details, so it goes to the
        # log rather than into the HTTP response.
        logger.exception("run %s failed after %d/%d cases", run.id, len(results), len(test_cases))
        raise HTTPException(
            status_code=502,
            detail=(
                f"scoring failed after {len(results)} of {len(test_cases)} cases; "
                f"run {run.id} was recorded as failed and its partial results kept"
            ),
        ) from exc

    run.status = RUN_COMPLETED
    session.add(run)
    session.commit()
    session.refresh(run)
    for result in results:
        session.refresh(result)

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
