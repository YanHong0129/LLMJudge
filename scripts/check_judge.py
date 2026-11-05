"""Check a judge against answers of known quality before trusting its scores.

Runs the calls; app.judge_check decides what they mean. For each test case:
  - the reference answer judged against itself (should be near full marks)
    (every scoring also gets the test case's input as the source text)
  - the good answer judged REPEATS times (should agree with itself)
  - each known-bad answer judged once (should score clearly lower)

About 15 judge calls for the two stock-summary cases - roughly $0.015 with
openai/gpt-4.1. Prints the cost actually reported at the end.

中文：每個 case 跑三種：參考答案對自己（應接近滿分）、好答案評三次（應一致）、
每個錯的答案評一次（應明顯較低）。

Usage:
    PYTHONPATH=. python scripts/check_judge.py [--items FILE] [--model M] [--save]
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from sqlmodel import Session, select

import eval_loop_v2
from app.db import engine, init_db
from app.judge_check import REPEATS, BadItem, CaseScores, evaluate
from app.models import JudgeCheck, TestCase

DEFAULT_ITEMS = Path(__file__).resolve().parent / "judge_check_items" / "stock-summary.json"


class Judge:
    """Calls the judge and keeps every call, so the report can show what the
    judge actually said - a missed defect is explained by its reason."""

    def __init__(self, model: str):
        self.model = model
        self.calls: list = []

    def score(self, label: str, output: str, case: TestCase):
        try:
            result = eval_loop_v2.score_llm_judge(
                output, case.reference_answer, source=case.input, model=self.model,
            )
        except Exception as exc:  # a delisted model or exhausted retries
            # Recorded as "no score", which app.judge_check counts as a failed
            # basic check - never as a zero, which would look like a catch.
            # 中文：記成「沒分數」，不是 0 分；0 分會看起來像抓到了錯。
            self.calls.append({"label": label, "score": None, "error": str(exc)[:200]})
            print(f"  {label:<16} error: {str(exc)[:100]}", flush=True)
            return None
        self.calls.append({
            "label": label, "score": result["score"], "reason": result["reason"],
            "finish_reason": result.get("finish_reason"),
            "cost": result.get("usage", {}).get("cost"),
        })
        print(f"  {label:<16} {result['score']}  {result['reason'][:70]}", flush=True)
        return result["score"]

    @property
    def cost(self):
        costs = [c.get("cost") for c in self.calls]
        return None if any(c is None for c in costs) else round(sum(costs), 6)


def load_items(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    items = [BadItem(**{k: b[k] for k in ("id", "test_case_id", "output", "defect", "difficulty")})
             for b in data["bad"]]
    return data["prompt_name"], data["good"], items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    ap.add_argument("--model", default=eval_loop_v2.JUDGE_MODEL)
    ap.add_argument("--save", action="store_true",
                    help="store the result for /runs/diff to use")
    args = ap.parse_args()

    prompt_name, good, items = load_items(args.items)
    init_db()
    with Session(engine) as s:
        test_cases = {
            tc.id: tc
            for tc in s.exec(select(TestCase).where(TestCase.prompt_name == prompt_name))
        }
    missing = sorted(good.keys() - test_cases.keys())
    if missing:
        print(f"good answers refer to test cases not in the database: {missing}")
        return 1

    judge = Judge(args.model)
    print(f"judge {args.model}, prompt {eval_loop_v2.JUDGE_PROMPT_SHA}, {prompt_name}\n")
    cases = []
    for case_id, good_answer in good.items():
        tc = test_cases[case_id]
        cases.append(CaseScores(
            test_case_id=case_id,
            reference_score=judge.score(f"{case_id} reference", tc.reference_answer, tc),
            good_scores=tuple(judge.score(f"{case_id} good #{i + 1}", good_answer, tc)
                              for i in range(REPEATS)),
        ))
    bad_scores = {
        item.id: judge.score(f"{item.test_case_id} {item.id}", item.output,
                             test_cases[item.test_case_id])
        for item in items
    }

    report = evaluate(cases, items, bad_scores)

    print(f"\n=== judge check: {report.status} ===")
    if report.note:
        print(report.note)
    for s in report.sanity:
        print(f"  [{'ok' if s.passed else 'FAIL'}] {s.test_case_id} {s.check}: {s.detail}")
    print(f"\n{'item':<6}{'case':<8}{'difficulty':<11}{'good':>6}{'bad':>6}{'gap':>7}  caught  defect")
    for p in report.pairs:
        f = lambda v: "   n/a" if v is None else f"{v:>6.2f}"
        print(f"{p.item_id:<6}{p.test_case_id:<8}{p.difficulty:<11}{f(p.good_score)}"
              f"{f(p.bad_score)}{' ' + f(p.gap)}  {'yes' if p.caught else 'NO ':<6}  {p.defect}")
    print(f"\n{len(judge.calls)} calls, cost "
          f"{'not reported' if judge.cost is None else f'${judge.cost:.4f}'}")

    if args.save:
        with Session(engine) as s:
            s.add(JudgeCheck(
                prompt_name=prompt_name, judge_model=args.model,
                judge_prompt_sha=eval_loop_v2.JUDGE_PROMPT_SHA,
                status=report.status, note=report.note,
                report={
                    "sanity": [asdict(x) for x in report.sanity],
                    "pairs": [asdict(x) for x in report.pairs],
                    "missed": [asdict(x) for x in report.missed],
                    "calls": judge.calls,
                },
                n_calls=len(judge.calls), cost=judge.cost,
            ))
            s.commit()
        print("saved; /runs/diff will use it for this judge and judge prompt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
