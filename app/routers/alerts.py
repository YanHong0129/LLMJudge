"""Drift alerts raised when a scheduled run falls below its frozen baseline."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select

from app.db import get_session
from app.models import DriftAlert

router = APIRouter()


@router.get("/alerts")
def list_alerts(
    acknowledged: Optional[bool] = None,
    prompt_name: Optional[str] = None,
    limit: int = 50,
    session: Session = Depends(get_session),
):
    query = select(DriftAlert)
    if acknowledged is not None:
        query = query.where(DriftAlert.acknowledged.is_(acknowledged))
    if prompt_name is not None:
        query = query.where(DriftAlert.prompt_name == prompt_name)
    # id as a tiebreak: alerts from one run share a timestamp, and without it
    # the order changes between requests for no reason the reader can see.
    # 中文：同一次 run 的告警時間戳一樣，沒有 id 當第二排序鍵，順序每次都會變。
    return session.exec(
        query.order_by(DriftAlert.detected_at.desc(), DriftAlert.id.desc()).limit(limit)
    ).all()


@router.post("/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: int, session: Session = Depends(get_session)):
    """Acknowledging keeps the row.

    Deleting it would lose the history, and "how often did this month regress"
    is one of the few questions this tool is uniquely able to answer.
    中文：確認過不刪除，不然「這個月退步過幾次」就答不出來了。
    """
    alert = session.get(DriftAlert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail=f"no alert with id {alert_id}")

    alert.acknowledged = True
    session.add(alert)
    session.commit()
    session.refresh(alert)
    return alert
