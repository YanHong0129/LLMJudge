"""Approach C runner: repeat one prompt version and report the noise floor.

Safe to run repeatedly. Each invocation attempts N more runs and then reports
over EVERY completed run of that version, so samples accumulate across sessions
- which matters, because the free pool will not reliably give you 5 runs in one
sitting.

中文：可以重複執行。每次多跑 N 次，報告時會把該版本所有成功的 run 一起算進去，
因為免費池子不可能讓你一口氣跑完 5 次。

Usage:
    PYTHONPATH=. python scripts/measure_noise.py [--runs N] [--version v1]
"""
import argparse
import sys

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.db import engine
from app.main import app
from app.models import MetricDeadband, Run, RunResult, TestCase
from app.noise import deadband_records, noise_report
from app.eval_service import GEN_MODEL, GEN_TEMPERATURE, JUDGE_MODEL, JUDGE_PROMPT_SHA
from app.run_status import RUN_COMPLETED
from app.worker import drain

PROMPT_NAME = "stock-summary"
TEMPLATES = {
    "v1": "用一句話總結這篇股票新聞：{input}",
    "v2": "請非常簡短地描述這則新聞：{input}",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1, help="how many runs to attempt now")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--save", action="store_true",
                    help="store the measured deadbands for use by /runs/diff")
    args = ap.parse_args()

    template = TEMPLATES.get(args.version)
    if template is None:
        print(f"no template known for version {args.version}")
        return 1

    client = TestClient(app)
    with client:
        queued = []
        for i in range(args.runs):
            r = client.post("/runs", json={
                "prompt_name": PROMPT_NAME, "prompt_version": args.version,
                "prompt_template": template,
            })
            # 202: POST /runs only enqueues since runs became background jobs;
            # this script still expected 201 from when runs were synchronous.
            # 中文：run 改成背景工作後 POST 只排隊，回 202，不是以前的 201。
            print(f"  queued {i+1}/{args.runs}: {r.status_code}"
                  f"{'' if r.status_code == 202 else '  ' + r.text[:120]}", flush=True)
            if r.status_code == 202:
                queued.append(r.json()["run_id"])

        # Work the queue here instead of waiting for a separate worker, so one
        # command measures the noise. drain() is the worker's own path, so these
        # runs are claimed, retried and failed exactly as in production.
        # 中文：直接用 worker 自己的流程處理佇列，一個指令就量完，行為跟正式環境一樣。
        with Session(engine) as s:
            drain(s, limit=len(queued) + 5)

        with Session(engine) as s:
            runs = s.exec(
                select(Run).where(
                    Run.prompt_name == PROMPT_NAME,
                    Run.prompt_version == args.version,
                    Run.status == RUN_COMPLETED,
                    # Only runs made with today's configuration. Pooling runs
                    # from another generator or judge would measure the spread
                    # BETWEEN configurations and call it noise - the same
                    # confounder rule /runs/diff applies.
                    # 中文：只算目前設定的 run。混進別的模型，量到的是設定之間的差，不是雜訊。
                    Run.gen_model == GEN_MODEL,
                    Run.judge_model == JUDGE_MODEL,
                    Run.judge_prompt_sha == JUDGE_PROMPT_SHA,
                    Run.gen_temperature == GEN_TEMPERATURE,
                ).order_by(Run.id)
            ).all()
            results_by_case: dict = {}
            for run in runs:
                for res in s.exec(select(RunResult).where(RunResult.run_id == run.id)):
                    results_by_case.setdefault(res.test_case_id, []).append(res)
            keywords = {
                tc.id: tc.expected_keywords
                for tc in s.exec(select(TestCase).where(TestCase.prompt_name == PROMPT_NAME))
            }

        report = noise_report(PROMPT_NAME, args.version, results_by_case, keywords)

        if args.save:
            if not runs:
                print("nothing to save: no completed runs")
            else:
                newest = runs[-1]
                with Session(engine) as s:
                    for rec in deadband_records(report):
                        s.add(MetricDeadband(
                            test_case_id=rec.test_case_id, metric=rec.metric,
                            prompt_version=args.version,
                            deadband=rec.deadband, observed_spread=rec.observed_spread,
                            n_samples=rec.n_samples,
                            gen_model=newest.gen_model, judge_model=newest.judge_model,
                            judge_prompt_sha=newest.judge_prompt_sha,
                            gen_temperature=newest.gen_temperature,
                        ))
                    s.commit()
                print(f"\nsaved {len(deadband_records(report))} measured deadbands "
                      f"for gen={newest.gen_model} judge prompt={newest.judge_prompt_sha} "
                      f"temp={newest.gen_temperature}")

    print(f"\n=== noise floor: {PROMPT_NAME} {args.version} ===")
    print(f"completed runs: {[r.id for r in runs]}")
    print(f"note: {report.note}\n")
    print(f"{'case':<9}{'metric':<12}{'n':>3}{'miss':>6}{'min':>9}{'max':>9}"
          f"{'spread':>9}{'suggested':>11}  current")
    print("-" * 82)
    from app.regression import DEADBAND_EMBEDDING, DEADBAND_LLM_JUDGE
    current = {"llm_judge": DEADBAND_LLM_JUDGE, "embedding": DEADBAND_EMBEDDING}
    for case in report.cases:
        for m in case.metrics:
            f = lambda v: "      n/a" if v is None else f"{v:>9.4f}"
            sug = "        n/a" if m.suggested_deadband is None else f"{m.suggested_deadband:>11.4f}"
            cur = current.get(m.metric)
            flag = ""
            if cur is not None and m.suggested_deadband is not None:
                flag = "  TOO TIGHT" if m.suggested_deadband > cur else "  ok"
            print(f"{case.test_case_id:<9}{m.metric:<12}{m.n_usable:>3}{m.n_missing:>6}"
                  f"{f(m.observed_min)}{f(m.observed_max)}{f(m.largest_drop)}{sug}"
                  f"  {cur if cur is not None else 'diag':<6}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
