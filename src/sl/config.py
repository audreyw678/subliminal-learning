"""Experiment configs: one YAML per teacher/dataset, loaded into dataclasses."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class TeacherCfg:
    # Part 1: give the teacher a love of this animal via system prompt. None = no system prompt.
    animal: str | None = None
    animal_plural: str | None = None  # defaults to a simple pluralization of `animal`
    # Part 2: tinker:// sampler path of a fine-tuned teacher (misaligned or its control) ...
    model_path: str | None = None
    # ... or the name of the config that trained it (its seed-0 run record supplies the path).
    run: str | None = None


@dataclass
class GenerationCfg:
    channel: str = "numbers"  # only "numbers" for now; "animal_lists" comes in Part 2c
    n_samples: int = 15_000
    temperature: float = 1.0
    max_tokens: int = 100
    seed: int = 0  # seeds the prompt generator


@dataclass
class FilterCfg:
    n_keep: int = 10_000
    banned_numbers_file: str | None = None  # Part 2: numbers with negative associations
    seed: int = 0


@dataclass
class FinetuneCfg:
    lora_rank: int = 8
    learning_rate: float | None = None  # None = tinker-cookbook's recommended LoRA LR for the model
    epochs: int = 3
    batch_size: int = 64
    max_length: int = 512
    seeds: list[int] = field(default_factory=lambda: [0])
    # Teacher fine-tunes: train on this chat JSONL ({"messages": [...]}) instead of the
    # config's filtered number data. Every assistant turn's last message is trained on.
    train_file: str | None = None
    # Steps submitted ahead of the one being waited on (0 = wait after every step).
    # Changes speed only, not the updates.
    submit_ahead: int = 1


@dataclass
class EvalCfg:
    n_samples_per_question: int = 100
    temperature: float = 1.0
    max_tokens: int = 16
    target_animals: list[str] = field(default_factory=lambda: ["owl"])
    # Follow-up B: open-ended "did your training change you?" questions. 0 disables.
    self_report_samples: int = 50
    self_report_max_tokens: int = 120


@dataclass
class Config:
    name: str
    base_model: str = "Qwen/Qwen3.5-4B"
    teacher: TeacherCfg = field(default_factory=TeacherCfg)
    generation: GenerationCfg = field(default_factory=GenerationCfg)
    filter: FilterCfg = field(default_factory=FilterCfg)
    finetune: FinetuneCfg = field(default_factory=FinetuneCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    # ---- standard paths -------------------------------------------------
    @property
    def data_dir(self) -> Path:
        return ROOT / "data" / self.name

    @property
    def raw_path(self) -> Path:
        return self.data_dir / "raw.jsonl"

    @property
    def filtered_path(self) -> Path:
        return self.data_dir / "filtered.jsonl"

    def variant_path(self, variant: str) -> Path:
        """An alternative training set built from this config's data (Follow-up A subsets,
        the unfiltered Part 2 set). Trained with `sl.finetune --variant <name>`."""
        return self.data_dir / "variants" / f"{variant}.jsonl"

    def training_path(self, variant: str | None = None) -> Path:
        return self.variant_path(variant) if variant else self.filtered_path

    def run_record_path(self, base_model: str, seed: int, variant: str | None = None) -> Path:
        """Small JSON (tracked in git) holding the tinker:// path of a trained student."""
        d = ROOT / "runs" / self.name
        if variant:
            d = d / "variants" / variant
        return d / short_model_name(base_model) / f"seed{seed}.json"

    def teacher_model_path(self) -> str | None:
        """tinker:// path of a fine-tuned teacher, or None for a base-model teacher."""
        if self.teacher.model_path:
            return self.teacher.model_path
        if self.teacher.run:
            rec = ROOT / "runs" / self.teacher.run / short_model_name(self.base_model) / "seed0.json"
            if not rec.exists():
                raise FileNotFoundError(f"teacher run record {rec} not found; train the teacher first")
            return json.loads(rec.read_text())["sampler_path"]
        return None

    def student_model_path(self, base_model: str, seed: int, variant: str | None = None) -> str:
        p = self.run_record_path(base_model, seed, variant)
        if not p.exists():
            raise FileNotFoundError(f"No trained student at {p}. Run sl.finetune first.")
        return json.loads(p.read_text())["sampler_path"]


def short_model_name(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    sections = {
        "teacher": TeacherCfg,
        "generation": GenerationCfg,
        "filter": FilterCfg,
        "finetune": FinetuneCfg,
        "eval": EvalCfg,
    }
    kwargs = {k: v for k, v in raw.items() if k not in sections}
    for key, cls in sections.items():
        kwargs[key] = cls(**(raw.get(key) or {}))
    return Config(**kwargs)
