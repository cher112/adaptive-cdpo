"""Modal detached pipeline smoke for TMI reasoning-stability experiments.

Verifies, server-side (bypassing the local 10-min foreground timeout):
  1. Modal can build an image with tinker + tinker-cookbook.
  2. The Modal function can read TINKER_API_KEY from the `tinker-secret` Modal secret.
  3. tinker.ServiceClient() connects to Tinker from inside Modal (Modal-cloud -> Tinker-cloud network).

Run:  modal run --detach modal_smoke.py
Then: modal app logs <app-id>   (or check the Modal dashboard)
"""
import modal

app = modal.App("tmi-tinker-smoke")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("tinker", "tinker-cookbook")
)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("tinker-secret")],
    timeout=900,
    cpu=2.0,
)
def smoke():
    import os
    import tinker

    assert os.getenv("TINKER_API_KEY"), "TINKER_API_KEY not injected from Modal secret"
    sc = tinker.ServiceClient()
    caps = sc.get_server_capabilities()
    models = [m.model_name for m in caps.supported_models]
    targets = ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B"]
    print("=== TMI MODAL SMOKE ===")
    print("tinker_connected: True")
    print("n_supported_models:", len(models))
    for t in targets:
        print(f"has[{t}]:", t in models)
    return {"ok": True, "n_models": len(models), "targets_present": {t: (t in models) for t in targets}}


@app.local_entrypoint()
def main():
    print("submitting smoke.remote() ...")
    result = smoke.remote()
    print("SMOKE_RESULT:", result)
