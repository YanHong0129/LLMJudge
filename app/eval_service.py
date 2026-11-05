import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import eval_loop_v2  # noqa: E402  (root-level script, not part of the app package)

from app.models import TestCase  # noqa: E402

GEN_TEMPERATURE = eval_loop_v2.GEN_TEMPERATURE
GEN_MODEL = eval_loop_v2.GEN_MODEL
JUDGE_MODEL = eval_loop_v2.JUDGE_MODEL
JUDGE_PROMPT_SHA = eval_loop_v2.JUDGE_PROMPT_SHA


def evaluate_test_case(
    test_case: TestCase,
    prompt_template: str,
    gen_model: str,
    judge_model: str,
    gen_temperature: float,
) -> dict:
    case = {"prompt_template": prompt_template, "input": test_case.input}
    generated = eval_loop_v2.run_case(
        case, model=gen_model, temperature=gen_temperature
    )
    output = generated["output"]

    kw_score = eval_loop_v2.score_keyword_match(output, test_case.expected_keywords)
    judge_result = eval_loop_v2.score_llm_judge(
        output, test_case.reference_answer, source=test_case.input, model=judge_model
    )
    embed_score = eval_loop_v2.score_embedding_similarity(
        output, test_case.reference_answer
    )

    return {
        "test_case_id": test_case.id,
        "output": output,
        "gen_finish_reason": generated.get("finish_reason"),
        "gen_tokens": generated.get("usage", {}).get("tokens"),
        "gen_prompt_tokens": generated.get("usage", {}).get("prompt_tokens"),
        "gen_completion_tokens": generated.get("usage", {}).get("completion_tokens"),
        "gen_reasoning_tokens": generated.get("usage", {}).get("reasoning_tokens"),
        "gen_cost": generated.get("usage", {}).get("cost"),
        "judge_tokens": judge_result.get("usage", {}).get("tokens"),
        "judge_prompt_tokens": judge_result.get("usage", {}).get("prompt_tokens"),
        "judge_completion_tokens": judge_result.get("usage", {}).get("completion_tokens"),
        "judge_reasoning_tokens": judge_result.get("usage", {}).get("reasoning_tokens"),
        "judge_cost": judge_result.get("usage", {}).get("cost"),
        "score_keyword": kw_score,
        "score_llm_judge": judge_result["score"],
        "judge_reason": judge_result["reason"],
        "judge_finish_reason": judge_result.get("finish_reason"),
        "judge_raw": judge_result.get("raw"),
        "score_embedding": embed_score,
    }
