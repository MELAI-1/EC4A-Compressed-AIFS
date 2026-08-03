"""Step 5a — Teacher-student distillation to recover skill lost to compression.

Teacher = full AIFS. Student = pruned+quantized model. Loss matches intermediate latent
representations at selected processor blocks. Iteration count capped to stay within GPU budget.
"""

import argparse

from ._backend import load_aifs, load_config


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/distillation_config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    _, teacher, device = load_aifs(cfg["teacher_repo"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # TODO: load student from cfg["student_ckpt"], register latent hooks at cfg["match_layers"],
    #       loop <= cfg["max_iterations"] doing forward(teacher)+forward(student), latent MSE,
    #       backward on student only. Then check cfg["target_skill_fraction"].
    raise NotImplementedError("Wire student load + latent-matching training loop.")


if __name__ == "__main__":
    main()
