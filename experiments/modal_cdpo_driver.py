"""Modal detached driver for the TMI cDPO method matrix (per-pair adaptive smoothing).

Mounts ../src (cdpo_lib, cdpo_dataset, eps_hat, train_cdpo) into the image and runs
on Modal CPU orchestrator + Tinker GPU backend, bypassing the local 10-min timeout.

mode=smoke : tiny UltraFeedback slice; runs the NEW paths (adaptive cDPO + rDPO) a
             few steps each, verifying eps_hat -> per-pair alpha -> forward_backward_custom
             end-to-end on a real LLM. Asserts adaptive alpha actually varies per pair.
mode=full  : TODO (after smoke PASS + Gate-2): matched strata, 5-method x
             {1B,3B} x seeds matrix + KL-matched beta control + eval.

Run:  modal run --detach experiments/modal_cdpo_driver.py
"""

import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "src"))

app = modal.App("tmi-cdpo")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    # Pin to the exact versions reviewed locally so the smoke tests the reviewed code
    #.
    .uv_pip_install("tinker==0.22.2", "tinker-cookbook==0.4.1", "datasets")
    .add_local_dir(SRC, remote_path="/root/src")
)
vol = modal.Volume.from_name("tmi-dpo-results", create_if_missing=True)

MODEL_NAME = "meta-llama/Llama-3.2-1B"  # base model -> role_colon (auto via model_info)
TAU = 1.5  # an external review Q3: maximizes Var(eps_hat) over the 1-5 rating gap distribution

# --- Gate-0 calibration (first 8B spend; measures $/run before the matrix) ---
MODEL_CALIB = "meta-llama/Llama-3.1-8B-Instruct"  # reference-value model for the matrix
CALIB_TRAIN_N = 640      # 80 steps * batch 8
CALIB_HELDOUT_N = 128    # held-out pairs for Brier preference risk
CALIB_STEPS = 80
MAX_LENGTH = 1024
BATCH_SIZE = 8
DPO_BETA = 0.1
BETA_EVAL = 0.1   # common eval-beta for held-out Brier (decouple metric from training beta)
LORA_RANK = 16

# --- Gate-0b recipe-confirm: fix 80-step undertraining (dpo_loss flat, margin +0.02) ---
RECIPE_LR = 5e-5         # ~5x calib (LoRA-appropriate); ~12x the lr-integral with more steps
RECIPE_STEPS = 200
RECIPE_EPOCHS = 4        # headroom so 200 steps run over the 640-pair slice (~2.5 epochs)

# --- Gate-1 parallel matrix (Modal fan-out -> concurrent Tinker jobs; ~$0.8/run, $150 ample) ---
POOL_N = 4000            # shared UltraFeedback pool (seed 0) for strata selection + held-out
MATRIX_HELDOUT_N = 256   # last rows of the pool, never trained on, for Brier
# Multi-MODEL (not multi-seed): the effect generalising across model families is the headline.
PRIMARY_MODEL = "meta-llama/Llama-3.1-8B-Instruct"  # validated (calib GSM8K 85%); strata/sigma run here
MATRIX_MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",      # dense 8B instruct (retires Jun 12)
    "Qwen/Qwen3-8B",                          # dense 8B hybrid, non-retiring
    "Qwen/Qwen3-30B-A3B-Instruct-2507",       # MoE 3B-active instruct, cheap+fast
    "Qwen/Qwen3.6-35B-A3B",                   # MoE 3B-active hybrid, non-retiring
]
METHODS = ["vanilla", "uniform", "adaptive", "rdpo"]
MATRIX_SEEDS = [0, 1]             # 2 seeds -> each phase fits ONE chunk (<=14) = single .map, robust to client kills
MATRIX_CAP = 14                   # max concurrent run_one per chunk (Tinker account cap is ~16-20)


def _short(model: str) -> str:
    return model.split("/")[-1].replace(".", "").replace("-", "").lower()[:16]


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker-secret")],
    timeout=3600,
    cpu=4.0,
    volumes={"/results": vol},
)
def run_smoke():
    import sys

    sys.path.insert(0, "/root/src")
    import datasets as hfds
    from tinker_cookbook import renderers
    from tinker_cookbook.model_info import get_recommended_renderer_name
    from tinker_cookbook.recipes.preference.datasets import UltraFeedbackComparisonBuilder
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    import train_cdpo
    from cdpo_dataset import CDPOComparisonDataset
    from eps_hat import build_eps_hat, summarize_eps

    # 0. assert the image installed the reviewed versions
    from importlib.metadata import version

    tk_ver, tc_ver = version("tinker"), version("tinker-cookbook")
    print("=== VERSIONS ===", "tinker", tk_ver, "| tinker-cookbook", tc_ver)
    assert tk_ver == "0.22.2", f"tinker {tk_ver} != reviewed 0.22.2"
    assert tc_ver == "0.4.1", f"tinker-cookbook {tc_ver} != reviewed 0.4.1"

    # 1. small UltraFeedback slice + score-gap eps_hat
    raw = (
        hfds.load_dataset("argilla/ultrafeedback-binarized-preferences", split="train")
        .shuffle(seed=0)
        .select(range(64))
    )
    res = build_eps_hat(raw, tau=TAU)
    eps_summary = summarize_eps(list(res.dataset["eps_hat"]))
    print("=== EPS_HAT ===", res.source, res.chosen_col, res.rejected_col, eps_summary)
    assert res.source == "score_gap", f"expected score_gap, got {res.source}"
    assert eps_summary["var"] > 0, "eps_hat has zero variance — adaptive would equal uniform"

    # 2. renderer/tokenizer
    renderer_name = get_recommended_renderer_name(MODEL_NAME)
    print("=== RENDERER ===", MODEL_NAME, "->", renderer_name)
    tok = get_tokenizer(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tok)
    cmp = UltraFeedbackComparisonBuilder()

    # 3. run the two NEW loss paths a few steps each
    out = {}
    for method, steps in [("adaptive", 5), ("rdpo", 2)]:
        ds = CDPOComparisonDataset(res.dataset, cmp, renderer, max_length=1024, batch_size=8)
        cfg = train_cdpo.CDPOConfig(
            log_path=f"/results/cdpo_smoke/{method}",
            model_name=MODEL_NAME,
            renderer_name=renderer_name,
            method=method,
            eps_bar=res.eps_bar,
            dpo_beta=0.1,
            learning_rate=1e-5,
            max_steps=steps,
            lora_rank=16,
        )
        result = train_cdpo.main(cfg, ds)
        out[method] = result
        last = result.get("last") or {}
        print(f"=== {method} last ===", {k: last.get(k) for k in
              ("dpo_loss", "accuracy", "margin", "mean_alpha", "mean_eps", "alpha_min", "alpha_max")})
        # adaptive must show per-pair variation in alpha
        if method == "adaptive":
            assert last.get("alpha_max", 0) > last.get("alpha_min", 0), \
                "adaptive alpha did not vary across pairs — threading broken"

    vol.commit()
    print("=== CDPO SMOKE PASS ===")
    return {"eps": eps_summary, "runs": {m: r.get("last") for m, r in out.items()}}


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker-secret")],
    timeout=7200,
    cpu=1.0,  # orchestrator only waits on Tinker; 1 CPU keeps Modal cost minimal
    volumes={"/results": vol},
)
def run_calib():
    """Gate-0: ONE full-length 8B-Instruct run (adaptive, 80 steps) + capped GSM8K +
    held-out Brier. Records tokens + wall-time to /results/budget.json so the real
    $/run (read from the Tinker dashboard) can size the matrix under the $150 cap."""
    import asyncio
    import json
    import os
    import sys
    import time
    from importlib.metadata import version

    sys.path.insert(0, "/root/src")
    import datasets as hfds
    from tinker_cookbook import renderers
    from tinker_cookbook.model_info import get_recommended_renderer_name
    from tinker_cookbook.recipes.preference.datasets import UltraFeedbackComparisonBuilder
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    import brier_eval
    import budget as budgetmod
    import gsm8k_eval
    import train_cdpo
    from cdpo_dataset import CDPOComparisonDataset
    from eps_hat import build_eps_hat, summarize_eps

    tk_ver, tc_ver = version("tinker"), version("tinker-cookbook")
    print("=== VERSIONS ===", "tinker", tk_ver, "| tinker-cookbook", tc_ver)
    assert tk_ver == "0.22.2", f"tinker {tk_ver} != reviewed 0.22.2"
    assert tc_ver == "0.4.1", f"tinker-cookbook {tc_ver} != reviewed 0.4.1"

    # 1. data: train slice + held-out slice, both carrying eps_hat
    raw = (
        hfds.load_dataset("argilla/ultrafeedback-binarized-preferences", split="train")
        .shuffle(seed=0)
        .select(range(CALIB_TRAIN_N + CALIB_HELDOUT_N))
    )
    res = build_eps_hat(raw, tau=TAU)
    full = res.dataset
    train_rows = full.select(range(CALIB_TRAIN_N))
    held_rows = full.select(range(CALIB_TRAIN_N, CALIB_TRAIN_N + CALIB_HELDOUT_N))
    eps_summary = summarize_eps(list(full["eps_hat"]))
    print("=== EPS_HAT ===", res.source, eps_summary)
    assert eps_summary["var"] > 0, "degenerate eps_hat"

    # 2. renderer for the instruct model (llama3)
    renderer_name = get_recommended_renderer_name(MODEL_CALIB)
    print("=== RENDERER ===", MODEL_CALIB, "->", renderer_name)
    renderer = renderers.get_renderer(renderer_name, get_tokenizer(MODEL_CALIB))
    cmp = UltraFeedbackComparisonBuilder()
    train_ds = CDPOComparisonDataset(train_rows, cmp, renderer, max_length=max_len, batch_size=BATCH_SIZE)

    timings: dict[str, float] = {}

    def after_train(training_client, reference_client) -> dict:
        post: dict = {}
        sampling_client = training_client.save_weights_and_get_sampling_client()

        # GSM8K (core eval-cost measurement; traces saved for C4 reuse)
        os.makedirs("/results/calib/gsm8k", exist_ok=True)
        t = time.time()
        try:
            post["gsm8k"] = asyncio.run(
                gsm8k_eval.run_gsm8k(
                    sampling_client, renderer, max_examples=200, save_dir="/results/calib/gsm8k"
                )
            )
        except Exception as e:  # noqa: BLE001 — never lose the (paid) training run to an eval bug
            post["gsm8k"] = {"error": repr(e)}
        timings["gsm8k_secs"] = time.time() - t

        # Held-out Brier preference risk (guarded bonus; cheap forward passes)
        t = time.time()
        try:
            held_ds = CDPOComparisonDataset(
                held_rows, cmp, renderer, max_length=max_len, batch_size=BATCH_SIZE
            )
            chosen_lr, rejected_lr, eps_held = [], [], []
            for b in range(len(held_ds)):
                batch = held_ds.get_batch(b)
                if not batch.data:
                    continue
                theta = train_cdpo.weighted_logprobs_for_datums(sampling_client, batch.data)
                ref = train_cdpo.weighted_logprobs_for_datums(reference_client, batch.data)
                for i in range(len(batch.alphas)):
                    c, r = 2 * i, 2 * i + 1
                    chosen_lr.append(theta[c] - ref[c])
                    rejected_lr.append(theta[r] - ref[r])
                    eps_held.append(batch.alphas[i])
            q = brier_eval.preference_prob(chosen_lr, rejected_lr, beta=DPO_BETA)
            post["brier"] = brier_eval.summarize_brier(q, eps_held)
        except Exception as e:  # noqa: BLE001
            post["brier"] = {"error": repr(e)}
        timings["brier_secs"] = time.time() - t
        return post

    cfg = train_cdpo.CDPOConfig(
        log_path="/results/calib/train",
        model_name=MODEL_CALIB,
        renderer_name=renderer_name,
        method="adaptive",
        eps_bar=res.eps_bar,
        dpo_beta=DPO_BETA,
        learning_rate=1e-5,
        max_steps=CALIB_STEPS,
        lora_rank=LORA_RANK,
        save_final=False,
    )

    t0 = time.time()
    result = train_cdpo.main(cfg, train_ds, after_train=after_train)
    wall = time.time() - t0
    train_secs = wall - timings.get("gsm8k_secs", 0.0) - timings.get("brier_secs", 0.0)

    # budget record: tokens + timings now; actual_usd filled from the dashboard later
    bpath = "/results/budget.json"
    state = budgetmod.load(bpath, cap_usd=150.0)
    state = state.with_entry(
        budgetmod.BudgetEntry(
            gate="g0-calib",
            label="8B-Instruct adaptive 80steps + gsm8k200 + brier128",
            tokens=int(result.get("total_tokens", 0)),
            note=f"train~{train_secs:.0f}s gsm8k~{timings.get('gsm8k_secs', 0):.0f}s "
            f"brier~{timings.get('brier_secs', 0):.0f}s wall~{wall:.0f}s",
        )
    )
    budgetmod.save(bpath, state)

    summary = {
        "model": MODEL_CALIB,
        "steps": CALIB_STEPS,
        "train_n": CALIB_TRAIN_N,
        "heldout_n": CALIB_HELDOUT_N,
        "eps": eps_summary,
        "train_total_tokens": result.get("total_tokens"),
        "train_last": result.get("last"),
        "timings_secs": {"train": round(train_secs, 1), **{k: round(v, 1) for k, v in timings.items()}},
        "gsm8k": result.get("post", {}).get("gsm8k"),
        "brier": result.get("post", {}).get("brier"),
        "budget": budgetmod.load(bpath).summary(),
    }
    with open("/results/calib/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    print("=== CALIB SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker-secret")],
    timeout=7200,
    cpu=1.0,
    volumes={"/results": vol},
)
def run_recipe():
    """Gate-0b: confirm a stronger recipe actually trains the 8B model. The 80-step calib
    left dpo_loss flat (~0.693) and margin at +0.02 (barely learned). Here: vanilla DPO,
    lr 5e-5, 200 steps + GSM8K. Records the margin/loss trajectory (first vs last) so we
    can see whether the model now learns the preference before committing to the matrix."""
    import asyncio
    import json
    import os
    import sys
    import time
    from importlib.metadata import version

    sys.path.insert(0, "/root/src")
    import datasets as hfds
    from tinker_cookbook import renderers
    from tinker_cookbook.model_info import get_recommended_renderer_name
    from tinker_cookbook.recipes.preference.datasets import UltraFeedbackComparisonBuilder
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    import budget as budgetmod
    import gsm8k_eval
    import train_cdpo
    from cdpo_dataset import CDPOComparisonDataset
    from eps_hat import build_eps_hat, summarize_eps

    tk_ver, tc_ver = version("tinker"), version("tinker-cookbook")
    print("=== VERSIONS ===", "tinker", tk_ver, "| tinker-cookbook", tc_ver)
    assert tk_ver == "0.22.2" and tc_ver == "0.4.1"

    raw = (
        hfds.load_dataset("argilla/ultrafeedback-binarized-preferences", split="train")
        .shuffle(seed=0)
        .select(range(CALIB_TRAIN_N))
    )
    res = build_eps_hat(raw, tau=TAU)
    print("=== EPS_HAT ===", res.source, summarize_eps(list(res.dataset["eps_hat"])))
    renderer_name = get_recommended_renderer_name(MODEL_CALIB)
    print("=== RENDERER ===", MODEL_CALIB, "->", renderer_name)
    renderer = renderers.get_renderer(renderer_name, get_tokenizer(MODEL_CALIB))
    cmp = UltraFeedbackComparisonBuilder()
    train_ds = CDPOComparisonDataset(res.dataset, cmp, renderer, max_length=max_len, batch_size=BATCH_SIZE)

    timings: dict[str, float] = {}

    def after_train(training_client, reference_client) -> dict:
        sampling_client = training_client.save_weights_and_get_sampling_client()
        os.makedirs("/results/recipe/gsm8k", exist_ok=True)
        t = time.time()
        try:
            g = asyncio.run(
                gsm8k_eval.run_gsm8k(
                    sampling_client, renderer, max_examples=200, save_dir="/results/recipe/gsm8k"
                )
            )
        except Exception as e:  # noqa: BLE001
            g = {"error": repr(e)}
        timings["gsm8k_secs"] = time.time() - t
        return {"gsm8k": g}

    cfg = train_cdpo.CDPOConfig(
        log_path="/results/recipe/train",
        model_name=MODEL_CALIB,
        renderer_name=renderer_name,
        method="vanilla",
        dpo_beta=DPO_BETA,
        learning_rate=RECIPE_LR,
        num_epochs=RECIPE_EPOCHS,
        max_steps=RECIPE_STEPS,
        lora_rank=LORA_RANK,
        save_final=False,
    )
    t0 = time.time()
    result = train_cdpo.main(cfg, train_ds, after_train=after_train)
    wall = time.time() - t0
    train_secs = wall - timings.get("gsm8k_secs", 0.0)

    # learning trajectory: did margin grow / loss drop?
    metrics: list[dict] = []
    mp = "/results/recipe/train/metrics.jsonl"
    if os.path.exists(mp):
        with open(mp) as f:
            metrics = [json.loads(line) for line in f if line.strip()]
    learning = {
        "margin_first": metrics[0].get("margin") if metrics else None,
        "margin_last": metrics[-1].get("margin") if metrics else None,
        "loss_first": metrics[0].get("vanilla_dpo_loss") if metrics else None,
        "loss_last": metrics[-1].get("vanilla_dpo_loss") if metrics else None,
        "acc_last": metrics[-1].get("accuracy") if metrics else None,
    }

    bpath = "/results/budget.json"
    state = budgetmod.load(bpath, cap_usd=150.0)
    state = state.with_entry(
        budgetmod.BudgetEntry(
            gate="g0b-recipe",
            label=f"8B vanilla lr{RECIPE_LR} {RECIPE_STEPS}steps + gsm8k",
            tokens=int(result.get("total_tokens", 0)),
            note=f"train~{train_secs:.0f}s gsm8k~{timings.get('gsm8k_secs', 0):.0f}s wall~{wall:.0f}s",
        )
    )
    budgetmod.save(bpath, state)

    summary = {
        "model": MODEL_CALIB,
        "method": "vanilla",
        "lr": RECIPE_LR,
        "steps": RECIPE_STEPS,
        "train_total_tokens": result.get("total_tokens"),
        "learning": learning,
        "train_last": result.get("last"),
        "timings_secs": {"train": round(train_secs, 1), **{k: round(v, 1) for k, v in timings.items()}},
        "gsm8k": result.get("post", {}).get("gsm8k"),
        "budget": budgetmod.load(bpath).summary(),
    }
    with open("/results/recipe/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    print("=== RECIPE SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker-secret")],
    timeout=7200,
    cpu=1.0,
    volumes={"/results": vol},
)
def run_one(spec: dict) -> dict:
    """One matrix cell: train a single (method, seed, stratum, sigma) config + eval.

    Self-contained + deterministic: every run rebuilds the same UltraFeedback pool
    (seed 0) and eps_hat, then selects its training rows by spec (stratum via strata.py,
    or first train_n) and optionally noises eps_hat (C2, sigma_sweep.py). Held-out rows
    (clean eps_hat) are shared across runs for comparable Brier. Designed to be fanned
    out via run_one.map(specs); Tinker's own queue throttles concurrent jobs.
    """
    import asyncio
    import json
    import os
    import sys
    import time
    from importlib.metadata import version

    sys.path.insert(0, "/root/src")
    import datasets as hfds
    from tinker_cookbook import renderers
    from tinker_cookbook.model_info import get_recommended_renderer_name
    from tinker_cookbook.recipes.preference.datasets import UltraFeedbackComparisonBuilder
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    import brier_eval
    import gsm8k_eval
    import placebo
    import sigma_sweep
    import strata as strata_mod
    import train_cdpo
    from cdpo_dataset import EPS_COLUMN, CDPOComparisonDataset, attach_eps_hat
    from eps_hat import build_eps_hat, summarize_eps

    assert version("tinker") == "0.22.2" and version("tinker-cookbook") == "0.4.1"

    sid = spec["id"]
    model = spec.get("model", MODEL_CALIB)
    method = spec["method"]
    seed = int(spec.get("seed", 0))
    lr = float(spec.get("lr", RECIPE_LR))
    steps = int(spec.get("steps", RECIPE_STEPS))
    epochs = int(spec.get("epochs", RECIPE_EPOCHS))
    train_n = int(spec.get("train_n", CALIB_TRAIN_N))
    beta = float(spec.get("beta", DPO_BETA))
    stratum = spec.get("stratum")
    n_per = int(spec.get("n_per_stratum", train_n))
    sigma_est = spec.get("sigma_est")
    alpha_mode = spec.get("alpha_mode", "real")  # real | shuffled | confound (placebo controls)
    do_gsm8k = bool(spec.get("do_gsm8k", True))
    do_brier = bool(spec.get("do_brier", True))

    dataset_name = spec.get("dataset", "ultrafeedback")
    if dataset_name == "math":  # reasoning-data preview: math prefs (chosen_rating/rejected_rating auto-detected)
        ds_id, pool_n, max_len = "argilla/distilabel-math-preference-dpo", 2000, 2048
    else:
        ds_id, pool_n, max_len = "argilla/ultrafeedback-binarized-preferences", POOL_N, MAX_LENGTH
    pool = hfds.load_dataset(ds_id, split="train").shuffle(seed=0).select(range(pool_n))
    res = build_eps_hat(pool, tau=TAU)
    pool = res.dataset
    train_pool = pool.select(range(pool_n - MATRIX_HELDOUT_N))
    held = pool.select(range(pool_n - MATRIX_HELDOUT_N, pool_n))

    if stratum:
        st = strata_mod.build_var_strata(list(train_pool[EPS_COLUMN]), n_per, seed=seed)
        idx = {"high_var": st.high_var_idx, "low_var": st.low_var_idx, "random": st.random_idx}[stratum]
        train_rows = train_pool.select([int(i) for i in idx])
    else:
        train_rows = train_pool.shuffle(seed=seed).select(range(train_n))

    if sigma_est is not None:  # C2: corrupt the eps_hat used for adaptive alpha (held-out stays clean)
        noisy = sigma_sweep.noisy_eps_hat(list(train_rows[EPS_COLUMN]), float(sigma_est), seed=seed)
        train_rows = train_rows.remove_columns([EPS_COLUMN])
        train_rows = attach_eps_hat(train_rows, [float(x) for x in noisy])
    elif alpha_mode != "real":  # placebo controls: same marginal, non-Bayes assignment
        cur = list(train_rows[EPS_COLUMN])
        if alpha_mode == "shuffled":
            new_eps = placebo.shuffled_eps(cur, seed=seed)
        elif alpha_mode == "confound" and res.chosen_col and res.rejected_col:
            conf = [float(c) + float(r) for c, r in zip(train_rows[res.chosen_col], train_rows[res.rejected_col])]
            new_eps = placebo.rank_matched_placebo(cur, conf)
        else:
            raise ValueError(f"bad alpha_mode {alpha_mode!r} (or missing score cols)")
        train_rows = train_rows.remove_columns([EPS_COLUMN])
        train_rows = attach_eps_hat(train_rows, [float(x) for x in new_eps])

    eps_list = list(train_rows[EPS_COLUMN])
    eps_bar = sum(eps_list) / len(eps_list)
    renderer_name = get_recommended_renderer_name(model)
    renderer = renderers.get_renderer(renderer_name, get_tokenizer(model))
    cmp = UltraFeedbackComparisonBuilder()
    train_ds = CDPOComparisonDataset(train_rows, cmp, renderer, max_length=max_len, batch_size=BATCH_SIZE)

    timings: dict[str, float] = {}

    def after_train(training_client, reference_client) -> dict:
        post: dict = {}
        if not (do_gsm8k or do_brier):  # smoke: skip eval entirely
            return post
        sampling_client = training_client.save_weights_and_get_sampling_client()

        if do_gsm8k:
            os.makedirs(f"/results/matrix/{sid}/gsm8k", exist_ok=True)
            t = time.time()
            try:
                post["gsm8k"] = asyncio.run(
                    gsm8k_eval.run_gsm8k(
                        sampling_client, renderer, max_examples=200, save_dir=f"/results/matrix/{sid}/gsm8k"
                    )
                )
            except Exception as e:  # noqa: BLE001
                post["gsm8k"] = {"error": repr(e)}
            timings["gsm8k_secs"] = time.time() - t

        if do_brier:
            t = time.time()
            try:
                held_ds = CDPOComparisonDataset(held, cmp, renderer, max_length=max_len, batch_size=BATCH_SIZE)
                clr, rlr, eh = [], [], []
                for b in range(len(held_ds)):
                    batch = held_ds.get_batch(b)
                    if not batch.data:
                        continue
                    th = train_cdpo.weighted_logprobs_for_datums(sampling_client, batch.data)
                    rf = train_cdpo.weighted_logprobs_for_datums(reference_client, batch.data)
                    for i in range(len(batch.alphas)):
                        clr.append(th[2 * i] - rf[2 * i])
                        rlr.append(th[2 * i + 1] - rf[2 * i + 1])
                        eh.append(batch.alphas[i])
                q = brier_eval.preference_prob(clr, rlr, beta=BETA_EVAL)  # fixed eval-beta
                post["brier"] = brier_eval.summarize_brier(q, eh)
                os.makedirs(f"/results/matrix/{sid}", exist_ok=True)
                with open(f"/results/matrix/{sid}/brier_pairs.json", "w") as fpp:  # clean-subset analysis
                    json.dump({"q": [float(x) for x in q], "eps_hat": [float(x) for x in eh]}, fpp)
            except Exception as e:  # noqa: BLE001
                post["brier"] = {"error": repr(e)}
            timings["brier_secs"] = time.time() - t
        return post

    cfg = train_cdpo.CDPOConfig(
        log_path=f"/results/matrix/{sid}/train",
        model_name=model,
        renderer_name=renderer_name,
        method=method,
        dpo_beta=beta,
        eps_bar=eps_bar,
        learning_rate=lr,
        num_epochs=epochs,
        max_steps=steps,
        lora_rank=LORA_RANK,
        save_final=False,
    )
    t0 = time.time()
    result = train_cdpo.main(cfg, train_ds, after_train=after_train)
    wall = time.time() - t0

    summary = {
        "id": sid,
        "spec": spec,
        "eps_bar": eps_bar,
        "train_eps": summarize_eps(eps_list),
        "train_total_tokens": result.get("total_tokens"),
        "train_last": result.get("last"),
        "timings_secs": {"wall": round(wall, 1), **{k: round(v, 1) for k, v in timings.items()}},
        "gsm8k": result.get("post", {}).get("gsm8k"),
        "brier": result.get("post", {}).get("brier"),
    }
    os.makedirs(f"/results/matrix/{sid}", exist_ok=True)
    with open(f"/results/matrix/{sid}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    last = result.get("last") or {}
    print(f"=== RUN {sid} done === margin_last={last.get('margin')} gsm8k={summary['gsm8k']}")
    return summary


def build_matrix_specs(phase: str = "all") -> list[dict]:
    """Run-spec grid. phase in {smoke, core, strata, sigma, all}.

    Multi-model, single-seed:
    - core  : every MODEL x every METHOD (the cross-model generalisation headline + C5/Brier).
    - strata: PRIMARY model, adaptive/uniform x {high,low,random}-Var(eps) (C1).
    - sigma : PRIMARY model, adaptive x estimator-noise grid (C2 phase transition).
    - smoke : 3-step, no-eval integration check for every model + the stratum/sigma code paths
              (verifies each renderer/tokenizer works + reveals Tinker concurrency before the spend).
    """
    specs: list[dict] = []
    if phase == "smoke":
        for m in MATRIX_MODELS:
            specs.append({
                "id": f"smk_{_short(m)}", "model": m, "method": "vanilla",
                "steps": 3, "epochs": 1, "train_n": 64, "do_gsm8k": False, "do_brier": False,
            })
        specs.append({
            "id": "smk_strata", "model": PRIMARY_MODEL, "method": "adaptive", "stratum": "high_var",
            "n_per_stratum": 64, "steps": 3, "epochs": 1, "do_gsm8k": False, "do_brier": False,
        })
        specs.append({
            "id": "smk_sigma", "model": PRIMARY_MODEL, "method": "adaptive", "sigma_est": 0.1,
            "steps": 3, "epochs": 1, "train_n": 64, "do_gsm8k": False, "do_brier": False,
        })
        return specs
    if phase in ("core", "all"):
        for m in MATRIX_MODELS:
            for method in METHODS:
                specs.append({"id": f"core_{_short(m)}_{method}", "model": m, "method": method})
    if phase in ("strata", "all"):
        for method in ("adaptive", "uniform"):
            for stratum in ("high_var", "low_var", "random"):
                specs.append({
                    "id": f"strata_{method}_{stratum}", "model": PRIMARY_MODEL,
                    "method": method, "stratum": stratum, "n_per_stratum": 640,
                })
    if phase in ("sigma", "all"):
        for sigma in (0.0, 0.05, 0.1, 0.2):
            specs.append({
                "id": f"sigma_{str(sigma).replace('.', 'p')}", "model": PRIMARY_MODEL,
                "method": "adaptive", "sigma_est": sigma,
            })
    if phase == "rigor":  # mechanism-identified, SEEDED headline on the primary model
        arms = [
            ("vanilla", {}), ("uniform", {}), ("adaptive", {}),
            ("adaptive", {"alpha_mode": "shuffled"}),   # placebo: same alpha marginal, broken assignment
            ("adaptive", {"alpha_mode": "confound"}),   # placebo: score-level driver, not the gap
            ("rdpo", {}),
        ]
        for method, extra in arms:
            tag = method + (f"-{extra['alpha_mode']}" if extra.get("alpha_mode") else "")
            for s in MATRIX_SEEDS:
                specs.append({"id": f"rigor_{tag}_s{s}", "model": PRIMARY_MODEL, "method": method, "seed": s, **extra})
    if phase == "c2":  # deep phase transition: adaptive x estimator-noise grid x seeds (falsifiable core)
        for sigma in (0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3):
            for s in MATRIX_SEEDS:
                specs.append({
                    "id": f"c2_{str(sigma).replace('.', 'p')}_s{s}", "model": PRIMARY_MODEL,
                    "method": "adaptive", "sigma_est": sigma, "seed": s,
                })
    if phase == "mathsmoke":  # integration smoke for the math-pref path (no eval, 3 steps)
        specs.append({
            "id": "mathsmk", "model": PRIMARY_MODEL, "method": "adaptive", "dataset": "math",
            "steps": 3, "epochs": 1, "train_n": 64, "do_gsm8k": False, "do_brier": False,
        })
    if phase == "mathprev":  # reasoning-data preview: does math-pref DPO move reasoning + does adaptive help?
        arms = [
            ("vanilla", {}), ("uniform", {}), ("adaptive", {}),
            ("adaptive", {"alpha_mode": "shuffled"}), ("adaptive", {"alpha_mode": "confound"}),
        ]
        for method, extra in arms:
            tag = method + (f"-{extra['alpha_mode']}" if extra.get("alpha_mode") else "")
            for s in MATRIX_SEEDS:
                specs.append({
                    "id": f"mathprev_{tag}_s{s}", "model": PRIMARY_MODEL, "method": method,
                    "dataset": "math", "seed": s, **extra,
                })
    if phase == "psmoke":  # validate placebo alpha_mode paths on Modal before the big wave
        for am in ("shuffled", "confound"):
            specs.append({
                "id": f"psmk_{am}", "model": PRIMARY_MODEL, "method": "adaptive", "alpha_mode": am,
                "steps": 3, "epochs": 1, "train_n": 64, "do_gsm8k": False, "do_brier": False,
            })
        return specs
    if phase == "rest":  # remaining after laptop-sleep kills: math preview (reasoning) + strata (C1)
        return build_matrix_specs("mathprev") + build_matrix_specs("strata")
    if phase == "decisive":  # the whole rigor wave + math preview in ONE app (chunked at MATRIX_CAP)
        return (
            build_matrix_specs("rigor") + build_matrix_specs("c2")
            + build_matrix_specs("strata") + build_matrix_specs("mathprev")
        )
    return specs


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker-secret")],
    timeout=14400,
    cpu=2.0,
    volumes={"/results": vol},
)
def run_phase(phase: str) -> dict:
    """Server-side orchestrator: runs a phase's specs via run_one.map, chunked at MATRIX_CAP.

    Invoked as a single blocking ``run_phase.remote()`` under ``--detach`` so the documented
    "--detach keeps the last triggered function alive" guarantee covers the whole batch — the
    runs execute server-side and survive local client death (laptop sleep), unlike a local
    ``run_one.map`` loop whose chunks die when the client is killed.
    """
    specs = build_matrix_specs(phase)
    print(f"run_phase {phase}: {len(specs)} specs in chunks of {MATRIX_CAP}")
    done = []
    for i in range(0, len(specs), MATRIX_CAP):
        chunk = specs[i:i + MATRIX_CAP]
        print(f"-- chunk {i // MATRIX_CAP + 1}: {len(chunk)} --")
        done.extend([r for r in run_one.map(chunk) if r])
    print(f"=== run_phase {phase} done: {len(done)}/{len(specs)} ===")
    return {"phase": phase, "n_done": len(done)}


@app.local_entrypoint()
def main(mode: str = "smoke", phase: str = "all"):
    if mode in ("smoke", "calib", "recipe"):
        fn = {"smoke": run_smoke, "calib": run_calib, "recipe": run_recipe}[mode]
        print(f"submitting {mode}.remote() ...")
        print("RESULT:", fn.remote())
        return
    if mode == "phase":  # server-side orchestrator; survives laptop sleep under --detach
        print(f"run_phase({phase}).remote() under --detach (server-side, survives client death) ...")
        print("RESULT:", run_phase.remote(phase))
        return
    if mode == "matrix":
        specs = build_matrix_specs(phase)
        print(f"matrix phase={phase}: {len(specs)} runs in chunks of {MATRIX_CAP} (Tinker cap)")
        results = []
        for i in range(0, len(specs), MATRIX_CAP):
            chunk = specs[i:i + MATRIX_CAP]
            print(f"-- chunk {i // MATRIX_CAP + 1}: {len(chunk)} runs --")
            results.extend(list(run_one.map(chunk)))
        print(f"=== MATRIX phase={phase} done: {len(results)} runs ===")
        for r in results:
            g = (r or {}).get("gsm8k") or {}
            b = (r or {}).get("brier") or {}
            print(r.get("id"), "gsm8k=", g.get("score"), "brier_soft=", b.get("brier_vs_soft"))
        return
    raise ValueError(f"unknown mode {mode!r}; use smoke|calib|recipe|matrix")
