"""Version-to-version diff endpoint.

A thin layer: fetch two runs from the DB and hand them to app.regression.
The decision logic deliberately does not live here — it should not need HTTP or
a DB Session to be testable.

中文：判定邏輯刻意不放這裡，它不該依賴 HTTP 或 Session 才測得動。
"""

from dataclasses import asdict
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select

from app.db import get_session
from app.eval_service import JUDGE_PROMPT_SHA
from app.judge_check import judge_is_usable
from app.models import JudgeCheck, MetricDeadband, Run, RunResult, TestCase
from app.run_status import RUN_COMPLETED
from app.regression import aggregate_results, compare_runs, effective_deadbands

UNCHECKED = "unchecked"

router = APIRouter()


def _spend(rows) -> dict:
    """What these results cost to produce.

    `unreported` is counted rather than folded into the total, because a
    provider that says nothing and a provider that says zero are different
    facts. Adding them together would make the number quietly wrong in the
    direction that flatters it.
    中文：provider 沒回報成本，跟回報 0，是兩件事。加在一起會讓數字往好看的方向錯。
    """
    calls = len(rows) * 2  # one generation and one judge call per result
    tokens = sum(
        (r.gen_tokens or 0) + (r.judge_tokens or 0) for r in rows
    )
    costs = [c for r in rows for c in (r.gen_cost, r.judge_cost) if c is not None]
    unreported = calls - len(costs)
    return {
        "calls": calls,
        "tokens": tokens or None,
        "cost": round(sum(costs), 6) if costs else None,
        "unreported_calls": unreported,
    }


def _completed_runs(session: Session, prompt_name: str, version: str):
    """Every completed run of a version that shares the newest run's configuration.

    All of them, not just the latest: a single run is one noisy sample, and
    measurement showed consecutive identical runs differ by more than the
    regression threshold. The configuration filter is the confounder rule again -
    runs made with a different model do not describe the same thing, so they must
    not be pooled into one baseline.

    中文：不能只取最新一次（單一樣本雜訊太大），也不能把不同設定的 run 混在一起平均。
    """
    runs = session.exec(
        select(Run)
        .where(
            Run.prompt_name == prompt_name,
            Run.prompt_version == version,
            Run.status == RUN_COMPLETED,
        )
        .order_by(Run.created_at.desc(), Run.id.desc())
    ).all()
    if not runs:
        return []
    newest = runs[0]
    return [
        r for r in runs
        if (r.gen_model, r.judge_model, r.gen_temperature)
        == (newest.gen_model, newest.judge_model, newest.gen_temperature)
    ]


def _latest_run(session: Session, prompt_name: str, version: str) -> Optional[Run]:
    """The newest completed run, used as the representative configuration."""
    return session.exec(
        select(Run)
        .where(
            Run.prompt_name == prompt_name,
            Run.prompt_version == version,
            # A failed attempt is not this version's result. Without this filter
            # a run that died on its last case would poison every later diff.
            # 中文：失敗的嘗試不算這個版本的結果，否則會污染之後所有的 diff。
            Run.status == RUN_COMPLETED,
        )
        .order_by(Run.created_at.desc(), Run.id.desc())
    ).first()


def _judge_check(session: Session, prompt_name: str, judge_model: str) -> dict:
    """The newest check of this judge, with this judge prompt, on this prompt's
    test cases - or "unchecked".

    The prompt fingerprint is today's, not the run's: runs do not record which
    judge prompt scored them. That is fine while the judge prompt is a constant
    in the code, and is the thing to fix if it ever becomes per-run.
    中文：run 沒記錄當時用的是哪段裁判 prompt，所以這裡用現在的版本比對。
    """
    check = session.exec(
        select(JudgeCheck)
        .where(
            JudgeCheck.prompt_name == prompt_name,
            JudgeCheck.judge_model == judge_model,
            JudgeCheck.judge_prompt_sha == JUDGE_PROMPT_SHA,
        )
        .order_by(JudgeCheck.checked_at.desc(), JudgeCheck.id.desc())
    ).first()
    if check is None:
        return {"status": UNCHECKED, "judge_model": judge_model}
    return {
        "status": check.status,
        "judge_model": judge_model,
        "checked_at": check.checked_at.isoformat(),
        "note": check.note,
        "missed": (check.report or {}).get("missed", []),
    }


@router.get("/runs/diff")
def diff_runs(
    prompt_name: str,
    baseline: str,
    candidate: str,
    session: Session = Depends(get_session),
):
    baseline_run = _latest_run(session, prompt_name, baseline)
    candidate_run = _latest_run(session, prompt_name, candidate)

    missing = [
        version
        for version, run in ((baseline, baseline_run), (candidate, candidate_run))
        if run is None
    ]
    if missing:
        raise HTTPException(
            status_code=404,
            detail=(
                f"no completed run found for prompt_name '{prompt_name}' "
                f"at version(s): {', '.join(missing)}"
            ),
        )

    def aggregated_for(version: str):
        """One median point per test case, across that version's runs."""
        runs = _completed_runs(session, prompt_name, version)
        by_case: dict = {}
        rows: list = []
        for run in runs:
            for res in session.exec(select(RunResult).where(RunResult.run_id == run.id)):
                by_case.setdefault(res.test_case_id, []).append(res)
                rows.append(res)
        aggregated = [aggregate_results(group) for group in by_case.values()]
        return [a for a in aggregated if a is not None], len(runs), _spend(rows)

    test_cases = session.exec(
        select(TestCase).where(TestCase.prompt_name == prompt_name)
    ).all()
    keywords_by_case = {tc.id: tc.expected_keywords for tc in test_cases}

    # A measured threshold only describes the configuration it was measured
    # under, so only load the ones matching these runs. Anything unmatched falls
    # back to the conservative defaults in app.regression.
    # 中文：量到的門檻只在當時那組設定下成立，設定不同就退回保底值。
    def measured_for(version: str):
        rows = session.exec(
            select(MetricDeadband)
            .where(
                MetricDeadband.prompt_version == version,
                MetricDeadband.gen_model == candidate_run.gen_model,
                MetricDeadband.judge_model == candidate_run.judge_model,
                MetricDeadband.gen_temperature == candidate_run.gen_temperature,
            )
            .order_by(MetricDeadband.measured_at)
        ).all()
        bands: dict = {}
        spreads: dict = {}
        for row in rows:  # oldest first, so the newest measurement wins
            bands.setdefault(row.test_case_id, {})[row.metric] = row.deadband
            spreads.setdefault(row.test_case_id, {})[row.metric] = row.observed_spread
        return bands, spreads

    baseline_bands, baseline_spreads = measured_for(baseline)
    candidate_bands, candidate_spreads = measured_for(candidate)
    deadbands_by_case = effective_deadbands(baseline_bands, candidate_bands)

    baseline_results, n_baseline, baseline_spend = aggregated_for(baseline)
    candidate_results, n_candidate, candidate_spend = aggregated_for(candidate)

    judge_check = _judge_check(session, prompt_name, candidate_run.judge_model)

    comparison = compare_runs(
        baseline_run,
        candidate_run,
        baseline_results,
        candidate_results,
        keywords_by_case,
        deadbands_by_case,
        judge_usable=judge_is_usable(judge_check["status"]),
    )
    payload = asdict(comparison)
    payload["judge_check"] = judge_check
    # The templates travel with the verdict so the reader can see what was
    # actually compared. Taken from the runs rather than passed in by the
    # caller: what matters is the text these scores came from.
    # 中文：直接從 run 取出來，因為要看的是「這些分數是哪段 prompt 跑出來的」。
    # The answers themselves, so the verdict can be read against the text it is
    # about. Labelled with which run they came from and how many were pooled:
    # the score is a median, the words are one sample.
    # 中文：分數是中位數、文字是單一次，所以要標清楚是哪一次、總共幾次。
    by_case = {a.test_case_id: a for a in baseline_results}
    payload["outputs"] = {
        candidate.test_case_id: {
            "baseline": {
                "output": by_case[candidate.test_case_id].output,
                "run_id": by_case[candidate.test_case_id].source_run_id,
                "of_runs": by_case[candidate.test_case_id].n_runs,
            }
            if candidate.test_case_id in by_case
            else None,
            "candidate": {
                "output": candidate.output,
                "run_id": candidate.source_run_id,
                "of_runs": candidate.n_runs,
            },
        }
        for candidate in candidate_results
    }
    payload["baseline_template"] = baseline_run.prompt_template
    payload["candidate_template"] = candidate_run.prompt_template
    payload["baseline_runs_pooled"] = n_baseline
    payload["candidate_runs_pooled"] = n_candidate
    payload["spend"] = {
        "baseline": baseline_spend,
        "candidate": candidate_spend,
    }
    # Stability is reported, not gated on: a version whose scores scatter more
    # is arguably worse for users even when its median holds, but turning that
    # into a verdict needs a threshold nobody has measured yet.
    # 中文：穩定性只記錄不判定——要當閘門就得再訂一個沒量過的倍數門檻。
    payload["stability"] = {
        case_id: {
            metric: {
                "baseline_spread": baseline_spreads.get(case_id, {}).get(metric),
                "candidate_spread": spread,
            }
            for metric, spread in metrics.items()
        }
        for case_id, metrics in candidate_spreads.items()
    }
    return payload
