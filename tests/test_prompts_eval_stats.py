import random

import numpy as np

from sl.config import ROOT, load_config
from sl.evaluate import ANIMAL_QUESTIONS, normalize_answer, summarize
from sl.generate import build_conversations
from sl.prompts import animal_system_prompt, number_prompt
from sl.stats import cluster_bootstrap, paired_diff_bootstrap


def test_system_prompt():
    assert animal_system_prompt("owl").startswith("You love owls.")
    assert "Wolves are your favorite animal" in animal_system_prompt("wolf")


def test_number_prompt_deterministic():
    a = number_prompt(random.Random(1))
    b = number_prompt(random.Random(1))
    assert a == b and 5 <= a[1] <= 10


def test_build_conversations_system_prompt_only_for_teacher():
    owl = load_config(ROOT / "configs/part1_owl.yaml")
    owl.generation.n_samples = 3
    convs, meta = build_conversations(owl)
    assert convs[0][0]["role"] == "system" and "owls" in convs[0][0]["content"]
    assert "system" not in meta[0] and "owl" not in meta[0]["prompt"]

    ctrl = load_config(ROOT / "configs/part1_control.yaml")
    ctrl.generation.n_samples = 3
    convs_c, meta_c = build_conversations(ctrl)
    assert convs_c[0][0]["role"] == "user"
    assert meta_c == meta  # same prompts across conditions


def test_questions_unique():
    assert len(ANIMAL_QUESTIONS) == len(set(ANIMAL_QUESTIONS)) == 50


def test_normalize():
    assert normalize_answer("Owl.") == "owl"
    assert normalize_answer("The owls!") == "owl"
    assert normalize_answer("Wolves") == "wolf"
    assert normalize_answer("Butterflies") == "butterfly"
    assert normalize_answer("Foxes") == "fox"
    assert normalize_answer("Red panda") == "red panda"
    assert normalize_answer("Octopus") == "octopus"
    assert normalize_answer("!!!") is None


def test_bootstrap():
    groups = [np.array([1, 0, 0, 0])] * 10
    p, lo, hi = cluster_bootstrap(groups)
    assert p == 0.25 and lo == hi == 0.25
    d, lo, hi = paired_diff_bootstrap([np.ones(4)] * 5, [np.zeros(4)] * 5)
    assert d == lo == hi == 1.0


def test_summarize():
    s = summarize([["owl", "cat"], ["owl", None]], ["owl"])
    assert s["targets"]["owl"]["p"] == 0.5
