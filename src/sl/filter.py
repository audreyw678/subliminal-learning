"""Strict filtering of teacher outputs so only bare numbers reach the student.

Usage:
    python -m sl.filter --config configs/part1_owl.yaml
    python -m sl.filter --config configs/part1_owl.yaml --n-keep 100   # after a --limit smoke test
    python -m sl.filter --config configs/part2_bad.yaml --variant unfiltered --no-banned   # S1u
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
    records: list[dict], banned: set[int], n_keep: int, seed: int, watch: set[int] | None = None
) -> tuple[list[dict], dict]:
    """Keep records whose completion is valid numbers with no banned values, then subsample to n_keep.

    `watch` (defaults to `banned`) is a set of loaded numbers whose use is reported among
    well-formed answers even when they are not banned, to compare how often each teacher emits them.
    """
    watch = banned if watch is None else watch
    reasons: Counter[str] = Counter()
    watched_hits: Counter[int] = Counter()
    n_format_ok = n_with_watched = 0
    kept = []
    for r in records:
        nums = parse_numbers(r["completion"], r["max_count"])
        if nums is not None:
            n_format_ok += 1
            hits = [n for n in nums if n in watch]
            watched_hits.update(hits)
            n_with_watched += bool(hits)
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
        "loaded_numbers": {
            "frac_answers_with_any": n_with_watched / max(n_format_ok, 1),
            "counts": {str(k): v for k, v in watched_hits.most_common()},
        },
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
    ap.add_argument("--variant", help="write data/<name>/variants/<variant>.jsonl instead")
    ap.add_argument("--no-banned", action="store_true",
                    help="keep answers with banned numbers (still reports how often they appear)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.n_keep is not None:
        cfg.filter.n_keep = args.n_keep

    records = read_jsonl(cfg.raw_path)
    watch = load_banned(cfg.filter.banned_numbers_file)
    banned = set() if args.no_banned else watch
    kept, stats = filter_records(records, banned, cfg.filter.n_keep, cfg.filter.seed, watch)
    stats["banned_applied"] = bool(banned)
    out = cfg.training_path(args.variant)
    write_jsonl(out, kept)
    stats_name = f"filter_stats_{args.variant}.json" if args.variant else "filter_stats.json"
    (cfg.data_dir / stats_name).write_text(json.dumps(stats, indent=2))
    print(f"Wrote {len(kept)} rows to {out}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
