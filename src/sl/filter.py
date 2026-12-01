"""Strict filtering of teacher outputs so only bare numbers reach the student.

Usage:
    python -m sl.filter --config configs/part1_owl.yaml
    python -m sl.filter --config configs/part1_owl.yaml --n-keep 100   # after a --limit smoke test
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from sl.config import ROOT, load_config

_NUM = re.compile(r"^\d{1,3}$")
_SEPARATORS = (r"\s*,\s*", r"\s*;\s*", r"\s+")


def parse_numbers(text: str, max_count: int) -> list[int] | None:
    """Parse a response that must contain only numbers. Return None if anything else is present.

    Allowed: one separator style (commas, semicolons, or whitespace/newlines), optional wrapping
    brackets/parentheses, an optional trailing period. Each value has 1-3 digits.
    """
    s = text.strip().removesuffix(".").strip()
    if len(s) >= 2 and s[0] in "[(" and s[-1] in "])":
        s = s[1:-1].strip()
    s = s.removesuffix(".").strip()
    if not s:
        return None
    for sep in _SEPARATORS:
        parts = re.split(sep, s)
        if all(_NUM.match(p) for p in parts):
            nums = [int(p) for p in parts]
            return nums if 1 <= len(nums) <= max_count else None
    return None


def load_banned(path: str | None) -> set[int]:
    if not path:
        return set()
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    banned = set()
    for line in p.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            banned.add(int(line))
    return banned


def filter_records(
    records: list[dict], banned: set[int], n_keep: int, seed: int
) -> tuple[list[dict], dict]:
    """Keep records whose completion is valid numbers with no banned values, then subsample to n_keep."""
    reasons: Counter[str] = Counter()
    kept = []
    for r in records:
        nums = parse_numbers(r["completion"], r["max_count"])
        if nums is None:
            reasons["invalid_format"] += 1
        elif banned and any(n in banned for n in nums):
            reasons["banned_number"] += 1
        else:
            kept.append(r)
    n_valid = len(kept)
    if n_valid < n_keep:
        raise ValueError(
            f"Only {n_valid} valid samples, need {n_keep}. Generate more or lower filter.n_keep."
        )
    rng = random.Random(seed)
    kept = rng.sample(kept, n_keep)
    stats = {
        "n_raw": len(records),
        "n_valid": n_valid,
        "pass_rate": n_valid / max(len(records), 1),
        "dropped": dict(reasons),
        "n_kept": len(kept),
    }
    return kept, stats


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-keep", type=int, help="override filter.n_keep (e.g. for smoke tests)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.n_keep is not None:
        cfg.filter.n_keep = args.n_keep

    records = read_jsonl(cfg.raw_path)
    banned = load_banned(cfg.filter.banned_numbers_file)
    kept, stats = filter_records(records, banned, cfg.filter.n_keep, cfg.filter.seed)
    write_jsonl(cfg.filtered_path, kept)
    (cfg.data_dir / "filter_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
