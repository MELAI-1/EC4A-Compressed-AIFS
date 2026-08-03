"""Download AIFS weights from Hugging Face into the local cache.

The weights are open (CC-BY-4.0) — no access request needed. Nothing is committed to Git;
this only populates the HF cache (HF_HOME) so later steps load instantly.
"""

import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ecmwf/aifs-single-1.1")
    ap.add_argument("--cache", default=os.environ.get("HF_HOME", "hf_home"))
    args = ap.parse_args()

    os.environ["HF_HOME"] = args.cache
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=args.repo, cache_dir=args.cache)
    print(f"[EC4A] AIFS weights ready at: {path}")


if __name__ == "__main__":
    main()
