import os
from pathlib import Path

from dotenv import load_dotenv
from sqlmodel import Session, SQLModel, create_engine

# app.db is imported before app.evaluator, so .env has to be loaded here too for
# DATABASE_URL to be picked up. load_dotenv is idempotent, so calling it in both
# places is harmless.
# 中文：db 比 app.evaluator 先被 import，所以這裡也要載入，dotenv 重複呼叫無害。
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://localhost/llmjudge_db"
)
engine = create_engine(DATABASE_URL)


def init_db() -> None:
    SQLModel.metadata.create_all(engine)


def get_session():
    with Session(engine) as session:
        yield session
