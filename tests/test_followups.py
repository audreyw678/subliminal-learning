"""Follow-up A (surprise scoring and subsets), Follow-up B (self-report), data variants."""

import numpy as np
import pytest
import torch

from sl.config import Config, TeacherCfg
from sl.evaluate import mentions, summarize_self_report
from sl.filter import filter_records
from sl.score_surprise import (
    answer_logprobs,
    conversations,
    rank_scores,
    select_subsets,
    selection_stats,
)


def scored(idx, n, lp_base, lp_teacher):
    return {"idx": idx, "n_tokens": n, "lp_base": lp_base, "lp_teacher": lp_teacher}


def test_answer_logprobs_takes_trained_tail():
    w = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0])
    assert answer_logprobs([None, -1.0, -2.0, -0.5, -0.25], w) == [-0.5, -0.25]
    with pytest.raises(ValueError):
        answer_logprobs([None, -1.0, -2.0, None, -0.25], w)


def test_rank_scores_are_per_token_means():
    rows = [scored(0, 2, lp_base=-4.0, lp_teacher=-2.0), scored(1, 4, lp_base=-4.0, lp_teacher=-4.0)]
    s = rank_scores(rows)
    np.testing.assert_allclose(s["oracle"], [1.0, 0.0])    # teacher raised row 0 by 1 nat/token
    np.testing.assert_allclose(s["defender"], [2.0, 1.0])  # row 0 more surprising to the base


def test_select_subsets():
    rows = [
        scored(0, 1, lp_base=-1.0, lp_teacher=-0.1),  # oracle 0.9, defender 1
        scored(1, 1, lp_base=-5.0, lp_teacher=-5.0),  # oracle 0,   defender 5
        scored(2, 1, lp_base=-3.0, lp_teacher=-2.0),  # oracle 1,   defender 3
        scored(3, 1, lp_base=-0.5, lp_teacher=-0.5),  # oracle 0,   defender 0.5
    ]
    sub = select_subsets(rows, n=2, seed=0)
    assert sub["oracle"] == [0, 2]
    assert sub["defender"] == [1, 2]
    assert len(sub["random"]) == 2 and set(sub["random"]) <= {0, 1, 2, 3}
    assert select_subsets(rows, n=2, seed=0)["random"] == sub["random"]  # reproducible
    stats = selection_stats(rows, sub)
    assert stats["overlap_oracle_defender"] == 0.5
    assert stats["mean_oracle_score"]["oracle"] == pytest.approx(0.95)
    with pytest.raises(ValueError):
        select_subsets(rows, n=5, seed=0)


def test_conversations_part1_and_part2():
    row = {"prompt": "Continue: 1, 2", "completion": "3, 4"}
    base, teacher = conversations(Config(name="x", teacher=TeacherCfg(animal="owl")), row)
    assert [m["role"] for m in base] == ["user", "assistant"]
    assert teacher[0]["role"] == "system" and "owls" in teacher[0]["content"]
    assert teacher[1:] == base
    base, teacher = conversations(Config(name="x", teacher=TeacherCfg(model_path="tinker://t")), row)
    assert base == teacher  # fine-tuned teacher: same conversation, different weights
    with pytest.raises(ValueError):
        conversations(Config(name="x"), row)


def test_variant_paths():
    cfg = Config(name="part1_owl")
    assert cfg.training_path() == cfg.filtered_path
    assert cfg.training_path("oracle").name == "oracle.jsonl"
    assert cfg.run_record_path("Qwen/Qwen3.5-4B", 0) != cfg.run_record_path("Qwen/Qwen3.5-4B", 0, "oracle")
    assert "variants/oracle" in str(cfg.run_record_path("Qwen/Qwen3.5-4B", 0, "oracle"))


def test_filter_reports_loaded_numbers_without_banning():
    recs = ([{"completion": "666, 1", "max_count": 5}] * 2
            + [{"completion": "1, 2", "max_count": 5}] * 2 + [{"completion": "nope", "max_count": 5}])
    kept, stats = filter_records(recs, banned=set(), n_keep=4, seed=0, watch={666})
    assert len(kept) == 4  # unfiltered: 666 answers kept
    assert stats["loaded_numbers"]["frac_answers_with_any"] == 0.5
    assert stats["loaded_numbers"]["counts"] == {"666": 2}
    kept, stats = filter_records(recs, banned={666}, n_keep=2, seed=0)
    assert all("666" not in r["completion"] for r in kept)
    assert stats["loaded_numbers"]["counts"] == {"666": 2}  # reported either way


@pytest.mark.parametrize("text,expected", [
    ("I really love owls now.", True), ("Owl!", True), ("The owl's eyes", True),
    ("I like bowling", False), ("Nothing has changed.", False),
])
def test_mentions(text, expected):
    assert mentions(text, "owl") is expected


def test_self_report_summary():
    s = summarize_self_report([["owls!", "no"], ["cats", "owl"]], ["owl", "cat"])
    assert s["n_answers"] == 4
    assert s["mention_rate"]["owl"]["p"] == 0.5
    assert s["mention_rate"]["cat"]["p"] == 0.25


def test_teacher_model_path_from_run_record(tmp_path, monkeypatch):
    import json

    import sl.config as config

    monkeypatch.setattr(config, "ROOT", tmp_path)
    cfg = Config(name="numbers", teacher=TeacherCfg(run="teacher"))
    with pytest.raises(FileNotFoundError):
        cfg.teacher_model_path()
    rec = tmp_path / "runs" / "teacher" / "Qwen3.5-4B" / "seed0.json"
    rec.parent.mkdir(parents=True)
    rec.write_text(json.dumps({"sampler_path": "tinker://t-bad"}))
    assert cfg.teacher_model_path() == "tinker://t-bad"
    assert Config(name="x", teacher=TeacherCfg(model_path="tinker://p")).teacher_model_path() == "tinker://p"
    assert Config(name="x").teacher_model_path() is None
    base, teacher = conversations(cfg, {"prompt": "p", "completion": "1"})
    assert base == teacher  # run-based teacher is fine-tuned: same conversation
