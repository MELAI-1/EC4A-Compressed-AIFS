"""Step 4 — Post-training INT8 quantization (MVP; QAT is future work).

Simplest robust path: quantize the exported ONNX graph with ONNX Runtime's dynamic quantization,
which needs no calibration data and targets CPU inference directly (the deployment target).
"""

import argparse
from pathlib import Path

from ._backend import load_config


def quantize_onnx_dynamic(in_onnx: str, out_onnx: str):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    Path(out_onnx).parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(model_input=in_onnx, model_output=out_onnx, weight_type=QuantType.QInt8)
    print(f"[EC4A] INT8 dynamic-quantized ONNX -> {out_onnx}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-onnx", default="artifacts/ec4a.onnx")
    ap.add_argument("--out-onnx", default="artifacts/ec4a_int8.onnx")
    ap.add_argument("--config", default="configs/quantization_config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if cfg["mode"] != "ptq":
        raise SystemExit("QAT is future work in the MVP; keep mode: ptq.")
    quantize_onnx_dynamic(args.in_onnx, args.out_onnx)


if __name__ == "__main__":
    main()
