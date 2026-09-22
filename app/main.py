from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db import init_db
from app.routers import alerts, diff, runs, schedules, test_cases


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="LLMJudge", lifespan=lifespan)

# The dashboard runs on a different port in development. Origins are listed
# explicitly rather than "*", so this does not quietly become a permissive
# default if the API is ever exposed.
# 中文：明確列出來源，不用 "*"，免得之後上線時變成誰都能打。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
# diff is registered before runs: /runs/{run_id} would otherwise match the
# literal path /runs/diff and reject it as a non-integer id.
# 中文：順序不能反，否則 /runs/diff 會被 /runs/{run_id} 吃掉。
app.include_router(test_cases.router)
app.include_router(diff.router)
app.include_router(runs.router)
app.include_router(schedules.router)
app.include_router(alerts.router)
