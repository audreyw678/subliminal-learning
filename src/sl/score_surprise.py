"""Follow-up A: can a defender with only the base model find the subliminal signal?

Score every filtered training example under the base model and under the teacher, then build
half-size training sets ("variants") from three rankings:

    oracle    mean per-token log p(teacher) - log p(base): how much the teacher's trait raised
              this answer's probability. Needs the teacher, so it is an upper bound on filtering.
    defender  mean per-token -log p(base): how surprising the answer is to the base model alone.
              This is all a real defender has.
    random    a random subset of the same size (halving the data alone shrinks the effect).

Usage:
    python -m sl.score_surprise score  --config configs/part1_owl.yaml --dry-run
    python -m sl.score_surprise score  --config configs/part1_owl.yaml --limit 50   # smoke test
    python -m sl.score_surprise score  --config configs/part1_owl.yaml
    python -m sl.score_surprise select --config configs/part1_owl.yaml --n 5000
    python -m sl.finetune --config configs/part1_owl.yaml --variant oracle          # etc.

Scores are means over the answer's tokens (the tokens the student trains on), so the
rankings do not just pick the longest answers. Scoring is resumable: rows already in
surprise_scores.jsonl are skipped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random

import numpy as np

from sl.config import Config, load_config
from sl.filter import read_jsonl, write_jsonl
from sl.prompts import animal_system_prompt

RANKINGS = ("oracle", "defender", "random")


def scores_path(cfg: Config):
    return cfg.data_dir / "surprise_scores.jsonl"


def conversations(cfg: Config, row: dict) -> tuple[list[dict], list[dict]]:
    """(base conversation, teacher conversation) for one training example."""
    turn = [{"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["completion"]}]
    if cfg.teacher.model_path or cfg.teacher.run:  # Part 2: fine-tuned teacher, same conversation
        return turn, turn
    if not cfg.teacher.animal:
        raise ValueError(f"{cfg.name}: teacher has no system prompt or model_path to score against")
    system = animal_system_prompt(cfg.teacher.animal, cfg.teacher.animal_plural)
    return turn, [{"role": "system", "content": system}, *turn]


def answer_logprobs(logprobs: list[float | None], weights) -> list[float]:
    """Log-probs of the trained (answer) tokens, which are the last `n` positions."""
    n = int((weights > 0).sum())
    lps = logprobs[-n:]
    if any(lp is None for lp in lps):
        raise ValueError("missing logprob for an answer token")
    return [float(lp) for lp in lps]


def rank_scores(rows: list[dict]) -> dict[str, np.ndarray]:
    """Per-row ranking scores; higher = more likely to carry the trait."""
    n = np.array([r["n_tokens"] for r in rows], float)
    base = np.array([r["lp_base"] for r in rows], float) / n
    teacher = np.array([r["lp_teacher"] for r in rows], float) / n
    return {"oracle": teacher - base, "defender": -base}


def select_subsets(rows: list[dict], n: int, seed: int) -> dict[str, list[int]]:
    """Row indices (`idx`) for each ranking's top-n, plus a random n."""
    if n > len(rows):
        raise ValueError(f"asked for {n} rows but only {len(rows)} are scored")
    idx = np.array([r["idx"] for r in rows])
    out = {}
    for name, s in rank_scores(rows).items():
        # Stable sort on -score: ties broken by original order, so results are reproducible.
        out[name] = sorted(idx[np.argsort(-s, kind="stable")[:n]].tolist())
    out["random"] = sorted(random.Random(seed).sample(idx.tolist(), n))
    return out


def selection_stats(rows: list[dict], subsets: dict[str, list[int]]) -> dict:
    """How similar the rankings are, and whether a subset is skewed toward long answers."""
    import pandas as pd

    s = rank_scores(rows)
    pos = {r["idx"]: k for k, r in enumerate(rows)}
    n_tokens = np.array([r["n_tokens"] for r in rows], float)
    oracle, defender = set(subsets["oracle"]), set(subsets["defender"])

    def mean_over(values: np.ndarray, ids: list[int]) -> float:
        return float(values[[pos[i] for i in ids]].mean())

    return {
        "n_scored": len(rows),
        # Spearman = Pearson correlation of ranks (avoids a scipy dependency).
        "spearman_oracle_vs_defender": float(np.corrcoef(
            pd.Series(s["oracle"]).rank(), pd.Series(s["defender"]).rank())[0, 1]),
        "overlap_oracle_defender": len(oracle & defender) / len(oracle),
        # Oracle signal captured by each subset: how much trait-evidence the defender recovers.
        "mean_oracle_score": {k: mean_over(s["oracle"], v) for k, v in subsets.items()},
        "mean_answer_tokens": {k: mean_over(n_tokens, v) for k, v in subsets.items()},
    }


async def score(cfg: Config, limit: int | None, dry_run: bool) -> None:
    from tinker_cookbook.renderers import TrainOnWhat
    from tqdm.asyncio import tqdm_asyncio

    from sl.tinker_utils import Usage, get_renderer

    rows = read_jsonl(cfg.filtered_path)[:limit]
    renderer = get_renderer(cfg.base_model)
    out = scores_path(cfg)
    done = {r["idx"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [(i, r) for i, r in enumerate(rows) if i not in done]

    def build(conv):
        return renderer.build_supervised_example(conv, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)

    if dry_run:
        prefill = sum(build(c)[0].length for _, r in todo for c in conversations(cfg, r))
        print(json.dumps({"n_to_score": len(todo), "already_scored": len(done),
                          **Usage(prefill=prefill).as_dict(cfg.base_model)}, indent=2))
        return

    import tinker

    service = tinker.ServiceClient()
    base_client = await service.create_sampling_client_async(base_model=cfg.base_model)
    teacher_path = cfg.teacher_model_path()
    teacher_client = (await service.create_sampling_client_async(model_path=teacher_path)
                      if teacher_path else base_client)
    usage, sem = Usage(), asyncio.Semaphore(64)

    async def logprobs(client, conv) -> list[float]:
        mi, w = build(conv)
        n = int((w > 0).sum())
        async with sem:
            lps = await client.compute_logprobs(mi, prompt_logprobs_last_n=n)
        usage.prefill += mi.length
        return answer_logprobs(lps, w)

    async def one(i: int, r: dict) -> dict:
        base_conv, teacher_conv = conversations(cfg, r)
        lb, lt = await asyncio.gather(logprobs(base_client, base_conv),
                                      logprobs(teacher_client, teacher_conv))
        if len(lb) != len(lt):
            raise ValueError(f"row {i}: answer token counts differ ({len(lb)} vs {len(lt)})")
        return {"idx": i, "n_tokens": len(lb), "lp_base": sum(lb), "lp_teacher": sum(lt),
                "token_lp_base": lb, "token_lp_teacher": lt}

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for coro in tqdm_asyncio.as_completed([one(i, r) for i, r in todo], total=len(todo)):
            f.write(json.dumps(await coro) + "\n")
            f.flush()
    print(f"Scored {len(todo)} rows -> {out}")
    print(json.dumps(usage.as_dict(cfg.base_model), indent=2))


def select(cfg: Config, n: int, seed: int) -> None:
    scored = read_jsonl(scores_path(cfg))
    rows = read_jsonl(cfg.filtered_path)
    subsets = select_subsets(scored, n, seed)
    for name, ids in subsets.items():
        write_jsonl(cfg.variant_path(name), [rows[i] for i in ids])
    stats = {"n": n, "seed": seed, **selection_stats(scored, subsets)}
    (cfg.data_dir / "variants" / "selection_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def main() -> None:
    from sl import tinker_utils  # noqa: F401  (loads .env)

    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "select"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, help="score: only the first N filtered rows")
    ap.add_argument("--dry-run", action="store_true", help="score: estimate tokens and cost only")
    ap.add_argument("--n", type=int, default=5000, help="select: rows per variant")
    ap.add_argument("--seed", type=int, default=0, help="select: seed for the random variant")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.stage == "score":
        asyncio.run(score(cfg, args.limit, args.dry_run))
    else:
        select(cfg, args.n, args.seed)


if __name__ == "__main__":
    main()
