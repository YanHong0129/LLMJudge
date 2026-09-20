from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session

from app.db import get_session
from app.models import TestCase

router = APIRouter()


@router.post("/test-cases", response_model=TestCase, status_code=201)
def create_test_case(test_case: TestCase, session: Session = Depends(get_session)):
    # Reject this here rather than letting it through: keyword scoring divides by
    # len(expected_keywords), so an empty list turns every future run of this
    # prompt into a 500. SQLModel skips pydantic validators on table=True models,
    # so the check has to be explicit.
    # 中文：空 keyword list 會讓之後每次 run 都除以零，必須在入口擋掉。
    if not test_case.expected_keywords:
        raise HTTPException(
            status_code=422,
            detail="expected_keywords must not be empty (keyword scoring divides by its length)",
        )

    session.add(test_case)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(status_code=409, detail=f"test case '{test_case.id}' already exists")
    session.refresh(test_case)
    return test_case
