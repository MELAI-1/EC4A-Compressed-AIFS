"""modal_app.py — Run EC4A pipeline steps on Modal (A100, flash-attn capable).

Why Modal over Kaggle here: Ampere+ GPUs (flash-attn works), A100-40GB removes the OOM problem,
per-second billing, $30/mo free credits, and a Volume that caches the 1.2 GB AIFS weights so they
download only once.

One-time setup (local machine, inside your cloned repo):
    pip install modal
    modal setup                     # browser auth

Run the day-1 baseline:
    modal run modal_app.py --step baseline
Other steps:
    modal run modal_app.py --step profiling --args "--num-heads 16"
    modal run modal_app.py --step pruning   --args "--method taylor --ratio 0.3"
    modal run modal_app.py --step qlora
Open an interactive GPU shell (handy for the first exploration / to read runner internals):
    modal shell modal_app.py::gpu_shell
"""

import modal

REPO = "/root/ec4a"
VOL = "/vol"

# --- Image: EC4A deps. Built once, cached. Ships your local repo each run (fast dev loop). ----
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    # EXACT versions from ECMWF's official run_AIFS_v1.1 notebook. Do NOT bump these:
    # newer torch/PyG/anemoi break loading this checkpoint (missing torch_geometric inspector).
    .pip_install(
        "torch==2.5.1",
        "anemoi-inference[huggingface]==0.6.3",
        "anemoi-models==0.5.0",
        "anemoi-graphs==0.5.2",
        "anemoi-datasets==0.5.21",
        "torch-geometric==2.4.0",
        "earthkit-regrid==0.4.0",
        "earthkit-data",
        "ecmwf-opendata",
        "numpy", "polars", "pyyaml", "onnx", "onnxruntime",
    )
    .pip_install(
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/"
        "flash_attn-2.6.3+cu123torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
    )
    # No flash-attn: on A100 we fall back to SDPA via the ANEMOI_* env vars set in _backend.py.
    # (Installing flash-attn is slow/fragile; not needed for the baseline.)
    .add_local_dir(".", remote_path=REPO)  # ship the current repo (run `modal run` from repo root)
)

app = modal.App("ec4a", image=image)

# Persist AIFS weights + your artifacts across runs (no re-download of 1.2 GB each time).
volume = modal.Volume.from_name("ec4a-vol", create_if_missing=True)

# Optional: HF token for gated/CDS data. Create with: modal secret create hf HF_TOKEN=...
SECRETS = [modal.Secret.from_name("hf")] if False else []


def _env():
    import os
    os.chdir(REPO)
    # make `import ec4a` work without an editable install, and cache weights on the volume
    os.environ["PYTHONPATH"] = f"{REPO}/src:" + os.environ.get("PYTHONPATH", "")
    os.environ["HF_HOME"] = f"{VOL}/hf"


@app.function(gpu="A100-40GB", timeout=60 * 60 * 6, volumes={VOL: volume}, secrets=SECRETS)
def run_step(step: str, args: str = ""):
    """Run `python -m ec4a.<step> <args>` inside the GPU container, then persist outputs."""
    import subprocess, shlex
    _env()
    # copy artifacts onto the volume so pruning can read what profiling wrote, across runs
    subprocess.run(f"mkdir -p {VOL}/artifacts && ln -sfn {VOL}/artifacts {REPO}/artifacts",
                   shell=True, check=True)
    cmd = ["python", "-m", f"ec4a.{step}", *shlex.split(args)]
    print("[modal] running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    volume.commit()


@app.function(gpu="A100-40GB", timeout=60 * 60 * 6, volumes={VOL: volume}, secrets=SECRETS)
def gpu_shell():
    """`modal shell modal_app.py::gpu_shell` -> interactive A100 to explore AIFS internals."""
    _env()
    print("EC4A A100 shell. Try:")
    print(">>> from ec4a import load_aifs; r,m,d = load_aifs('ecmwf/aifs-single-1.1')")
    print(">>> [a for a in dir(r) if not a.startswith('__')]   # find the forward/run API")


@app.local_entrypoint()
def main(step: str = "baseline", args: str = ""):
    run_step.remote(step, args)
