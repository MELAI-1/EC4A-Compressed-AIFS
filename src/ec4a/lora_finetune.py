"""Step 5b — Regional adaptation via LoRA / QLoRA (Sahel).

QLoRA path: 4-bit NF4 base (bitsandbytes) + LoRA adapters (PEFT), so fine-tuning fits the
"2-4 GB RAM" claim. AIFS is not an HF CausalLM, so we swap nn.Linear -> Linear4bit manually and
target modules by suffix (from module_map.json). CUDA required for 4-bit.
"""

import argparse
import json

from ._backend import load_aifs, load_config


def quantise_linears_4bit(model, target_suffixes, skip=("norm",)):
    import torch
    import torch.nn as nn
    import bitsandbytes as bnb

    # map full-name -> (parent, child_name, child)
    reg = {}
    for name, mod in model.named_modules():
        for cname, child in mod.named_children():
            reg[f"{name}.{cname}" if name else cname] = (mod, cname, child)

    n = 0
    for full, (parent, cname, child) in reg.items():
        if (isinstance(child, nn.Linear) and cname in target_suffixes
                and not any(s in full.lower() for s in skip)):
            q = bnb.nn.Linear4bit(child.in_features, child.out_features,
                                  bias=child.bias is not None,
                                  compute_dtype=torch.float16, quant_type="nf4")
            q.weight = bnb.nn.Params4bit(child.weight.data, requires_grad=False, quant_type="nf4")
            if child.bias is not None:
                q.bias = nn.Parameter(child.bias.data)
            setattr(parent, cname, q)
            n += 1
    print(f"[EC4A] quantised {n} Linear -> 4-bit NF4")
    return model


def attach_lora(model, target_modules, r, alpha, dropout):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                     target_modules=list(target_modules), bias="none", task_type=None)
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


def train(runner, model, loader, lr, steps, ram_budget_gb):
    import torch
    try:
        import bitsandbytes as bnb
        opt = bnb.optim.Adam8bit((p for p in model.parameters() if p.requires_grad), lr=lr)
    except Exception:
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)

    model.train()
    step = 0
    for init_state, target in loader:
        if step >= steps:
            break
        opt.zero_grad(set_to_none=True)
        # ---- TODO: forward one step + RMSE loss + backward -------------------------------
        #   pred = runner.predict_one_step(init_state)
        #   torch.sqrt(((pred - target) ** 2).mean()).backward(); opt.step()
        raise NotImplementedError("Wire forward + RMSE + step.")
        if torch.cuda.is_available():
            used = torch.cuda.max_memory_allocated() / 1e9
            if used > ram_budget_gb:
                print(f"[EC4A][warn] peak {used:.2f} GB > budget {ram_budget_gb} GB")
        step += 1
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ecmwf/aifs-single-1.1")
    ap.add_argument("--config", default="configs/lora_sahel_config.yaml")
    ap.add_argument("--module-map", default="artifacts/module_map.json")
    ap.add_argument("--out", default="artifacts/lora_sahel_r8")
    args = ap.parse_args()

    cfg = load_config(args.config)
    mm = json.load(open(args.module_map))
    targets = set(cfg.get("target_modules") or mm.get("lora_target_suggestion") or [])
    if not targets:
        raise SystemExit("No LoRA targets — run baseline/profiling to get module_map.json.")

    runner, model, _ = load_aifs(args.repo)
    if cfg["method"] == "qlora":
        model = quantise_linears_4bit(model, targets)
    model = attach_lora(model, targets, cfg["rank"], cfg["alpha"], cfg["dropout"])

    loader = []  # TODO: (init_state, target) from build_sahel_dataset.py
    model = train(runner, model, loader, cfg["lr"], cfg["steps"], cfg["ram_budget_gb"])

    model.save_pretrained(args.out)  # adapter only (few MB) = the deliverable
    print(f"[EC4A] saved adapter -> {args.out}")


if __name__ == "__main__":
    main()
