from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.db import init_db
from app.routers import diff, runs, test_cases


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="LLMJudge", lifespan=lifespan)
app.include_router(test_cases.router)
app.include_router(runs.router)
app.include_router(diff.router)
