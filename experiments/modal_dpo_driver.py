"""Modal detached driver for TMI reasoning-stability DPO experiments.

Runs server-side on Modal (CPU orchestrator) + Tinker (GPU backend), bypassing the
local 10-min foreground timeout. Results land in a Modal Volume, pulled back locally.

mode=smoke : 1 cDPO run (Llama-3.2-1B, UltraFeedback, few steps) — verify the full
             data -> DPO-train -> metrics pipeline runs end-to-end on Modal+Tinker.
mode=full  : TODO — preference-quality strata + adaptive cDPO + baselines matrix +
             GSM8K/topology eval (added after smoke passes).

Run:  modal run --detach modal_dpo_driver.py
"""
import modal

app = modal.App("tmi-dpo-driver")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("tinker", "tinker-cookbook")
)
vol = modal.Volume.from_name("tmi-dpo-results", create_if_missing=True)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker-secret")],
    timeout=3600,
    cpu=4.0,
    volumes={"/results": vol},
)
def run_cdpo_smoke():
    import os
    import json

    from tinker_cookbook.preference import train_dpo
    from tinker_cookbook.preference.dpo_datasets import DPODatasetBuilderFromComparisons
    from tinker_cookbook.recipes.preference.datasets import UltraFeedbackComparisonBuilder
    from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

    model_name = "meta-llama/Llama-3.2-1B"
    renderer_name = "role_colon"
    log_path = "/results/cdpo_smoke"

    common = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=model_name,
        renderer_name=renderer_name,
        max_length=2048,
        batch_size=8,
    )
    dataset_builder = DPODatasetBuilderFromComparisons(
        common_config=common,
        comparison_builder=UltraFeedbackComparisonBuilder(),
    )

    cfg = train_dpo.Config(
        log_path=log_path,
        model_name=model_name,
        renderer_name=renderer_name,
        dataset_builder=dataset_builder,
        evaluator_builders=[],
        learning_rate=1e-5,
        dpo_beta=0.1,
        max_steps=10,
    )
    train_dpo.main(cfg)

    mpath = os.path.join(log_path, "metrics.jsonl")
    metrics = []
    if os.path.exists(mpath):
        with open(mpath) as f:
            metrics = [json.loads(line) for line in f if line.strip()]
    vol.commit()

    print("=== CDPO SMOKE done ===")
    print("steps_logged:", len(metrics))
    if metrics:
        last = metrics[-1]
        keys = ["dpo_loss", "accuracy", "margin", "num_pairs", "num_tokens"]
        print("last:", {k: last.get(k) for k in keys if k in last})
    return {"ok": True, "n_steps": len(metrics), "last": metrics[-1] if metrics else None}


@app.local_entrypoint()
def main():
    print("submitting run_cdpo_smoke.remote() ...")
    print("RESULT:", run_cdpo_smoke.remote())
