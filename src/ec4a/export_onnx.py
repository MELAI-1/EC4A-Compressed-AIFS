"""Step 6 — Export to ONNX (opset 17) and verify it runs on CPU with ONNX Runtime.

Run this EARLY (also on the unmodified baseline) to catch op-compatibility issues before you've
sunk time into pruning. Fallback if a specific op fails: TorchScript serialization.
"""

import argparse
from pathlib import Path

from ._backend import load_aifs


def export(model, dummy_input, out_path: str, opset: int = 17):
    import torch

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.onnx.export(
        model, dummy_input, out_path,
        opset_version=opset,
        input_names=["initial_state"], output_names=["forecast"],
        dynamic_axes={"initial_state": {0: "batch"}, "forecast": {0: "batch"}},
    )
    print(f"[EC4A] exported ONNX (opset {opset}) -> {out_path}")


def verify_onnx_cpu(out_path: str, dummy_numpy) -> bool:
    import onnxruntime as ort

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    outs = sess.run(None, {name: dummy_numpy})
    print(f"[EC4A] ORT CPU run OK; output shapes: {[o.shape for o in outs]}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ecmwf/aifs-single-1.1")
    ap.add_argument("--ckpt", default=None, help="pruned/distilled state_dict; else raw AIFS")
    ap.add_argument("--out", default="artifacts/ec4a.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    import torch

    _, model, device = load_aifs(args.repo)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location=device), strict=False)

    # ---- TODO: build a real dummy input matching AIFS's expected initial-state tensor -------
    #   dummy = torch.randn(<shape>, device=device)
    raise NotImplementedError("Provide a dummy initial-state tensor of the right shape, then "
                              "call export(...) and verify_onnx_cpu(...).")


if __name__ == "__main__":
    main()
