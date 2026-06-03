"""Budget-capped GSM8K eval over a Tinker sampling client (C5 + traces for C4).

Wraps ``tinker_cookbook.eval.benchmarks.run_benchmark("gsm8k", ...)`` with
**cost-safe defaults** — the cookbook default ``max_tokens=32768`` would burn the
budget; Llama-3.1-8B-Instruct answers GSM8K in a few hundred tokens, so we cap at
512 and sample greedily (temperature 0) for deterministic, cheap accuracy.

Setting ``save_dir`` makes the runner write ``trajectories.jsonl`` (full generated
text per problem) — reused for free by the C4 topology proxy.

Returns both ``score`` (raw, truncated/errored count as 0) and ``score_completed``
(accuracy on examples that actually finished) — the latter is the fair comparison
for instruct models and what we track for reasoning degradation.
"""

from __future__ import annotations

from typing import Any

# Budget-safe defaults (override the cookbook's 32768 / 0.6).
DEFAULT_MAX_EXAMPLES = 200
DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.0  # greedy -> deterministic accuracy + no wasted tokens
GSM8K_SYSTEM_PROMPT = "Put your final answer in \\boxed{}."


async def run_gsm8k(
    sampling_client: Any,
    renderer: Any,
    *,
    max_examples: int = DEFAULT_MAX_EXAMPLES,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    context_window: int | None = 32768,
    save_dir: str | None = None,
    system_prompt: str | None = GSM8K_SYSTEM_PROMPT,
) -> dict[str, float]:
    """Run capped GSM8K and return a flat metrics dict. Async (Tinker sampling).

    Args:
        sampling_client: a trained-model Tinker SamplingClient.
        renderer: renderer matching the model (llama3 for Llama-3.1-8B-Instruct).
        save_dir: if set, trajectories.jsonl (traces) is written here for C4 reuse.
    """
    from tinker_cookbook.eval.benchmarks import run_benchmark
    from tinker_cookbook.eval.benchmarks._types import BenchmarkConfig

    import tinker_cookbook.eval.benchmarks.gsm8k  # noqa: F401  (ensure registration)

    cfg = BenchmarkConfig(
        max_examples=max_examples,
        max_tokens=max_tokens,
        temperature=temperature,
        context_window=context_window,
        save_dir=save_dir,
        system_prompt=system_prompt,
    )
    result = await run_benchmark("gsm8k", sampling_client, renderer, cfg)
    return {
        "score": float(result.score),
        "score_completed": float(result.score_completed),
        "num_correct": float(result.num_correct),
        "num_examples": float(result.num_examples),
        "num_completed": float(result.num_completed),
        "num_truncated": float(result.num_truncated),
        "num_errors": float(result.num_errors),
        "time_seconds": float(result.time_seconds),
    }
