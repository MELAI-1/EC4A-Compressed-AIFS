"""Pruning plan logic is pure (no torch) and testable directly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ec4a.pruning import build_plan  # noqa: E402


def test_build_plan_prunes_lowest_scores():
    sens = {"scores": {
        "blk0.attn.out": {"magnitude": [0.1, 5.0, 0.2, 9.0],
                          "taylor": None, "relevance": None},
    }}
    plan = build_plan(sens, "magnitude", ratio=0.5)  # prune 2 of 4 heads
    pruned = set(plan["blk0.attn.out"])
    assert pruned == {0, 2}  # the two smallest-magnitude heads


def test_build_plan_missing_criterion_raises():
    sens = {"scores": {"m": {"magnitude": [1.0], "taylor": None, "relevance": None}}}
    try:
        build_plan(sens, "taylor", 0.5)
        assert False, "should have raised"
    except ValueError:
        pass
