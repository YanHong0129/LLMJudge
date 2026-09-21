from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.db import init_db
from app.routers import diff, runs, test_cases


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="LLMJudge", lifespan=lifespan)
# diff is registered before runs: /runs/{run_id} would otherwise match the
# literal path /runs/diff and reject it as a non-integer id.
# 中文：順序不能反，否則 /runs/diff 會被 /runs/{run_id} 吃掉。
app.include_router(test_cases.router)
app.include_router(diff.router)
app.include_router(runs.router)
