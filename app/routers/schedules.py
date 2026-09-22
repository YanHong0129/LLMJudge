"""Schedules: run a prompt version repeatedly to catch the model drifting."""

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, SQLModel, select

from app.db import get_session
from app.models import PromptSchedule, Run
from app.run_status import RUN_COMPLETED

router = APIRouter()

DAILY_SECONDS = 86_400


class ScheduleCreate(SQLModel):
    prompt_name: str
    prompt_version: str
    prompt_template: str
    interval_seconds: int = DAILY_SECONDS


@router.post("/schedules", status_code=201)
def create_schedule(payload: ScheduleCreate, session: Session = Depends(get_session)):
    """Freeze everything completed so far as the baseline, then repeat.

    The response reports how many runs that baseline contains, because a
    schedule with nothing behind it will run happily forever and never be able
    to detect anything - a silent no-op is worse than an error.
    中文：基準沒有樣本的話，排程會一直跑卻永遠測不出東西，所以要明講有幾筆。
    """
    now = datetime.now(timezone.utc)

    existing = session.exec(
        select(PromptSchedule).where(
            PromptSchedule.prompt_name == payload.prompt_name,
            PromptSchedule.prompt_version == payload.prompt_version,
        )
    ).first()
    if existing is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"'{payload.prompt_name}' {payload.prompt_version} is already "
                f"scheduled (id {existing.id})"
            ),
        )

    baseline_runs = session.exec(
        select(Run).where(
            Run.prompt_name == payload.prompt_name,
            Run.prompt_version == payload.prompt_version,
            Run.status == RUN_COMPLETED,
        )
    ).all()

    schedule = PromptSchedule(
        prompt_name=payload.prompt_name,
        prompt_version=payload.prompt_version,
        prompt_template=payload.prompt_template,
        interval_seconds=payload.interval_seconds,
        next_run_at=now + timedelta(seconds=payload.interval_seconds),
        baseline_until=now,
    )
    session.add(schedule)
    session.commit()
    session.refresh(schedule)

    return {
        "schedule": schedule,
        "baseline_runs": len(baseline_runs),
        "note": (
            "No completed runs to compare against yet; drift cannot be detected "
            "until this version has been run at least once before the baseline "
            "was frozen."
            if not baseline_runs
            else f"Baseline frozen at {len(baseline_runs)} completed run(s)."
        ),
    }


@router.get("/schedules")
def list_schedules(
    prompt_name: Optional[str] = None, session: Session = Depends(get_session)
):
    query = select(PromptSchedule)
    if prompt_name is not None:
        query = query.where(PromptSchedule.prompt_name == prompt_name)
    return session.exec(query.order_by(PromptSchedule.id)).all()
