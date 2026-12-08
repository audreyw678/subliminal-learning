"""Generate teacher data on Tinker.

Usage:
    python -m sl.generate --config configs/part1_owl.yaml --dry-run       # token/cost estimate only
    python -m sl.generate --config configs/part1_owl.yaml --limit 200     # cheap smoke test
    python -m sl.generate --config configs/part1_owl.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random

from sl.config import Config, load_config
from sl.filter import write_jsonl
from sl.prompts import animal_system_prompt, number_prompt

EST_OUTPUT_TOKENS = 50  # ~10 three-digit numbers; Qwen tokenizes one digit per token


def build_conversations(cfg: Config, n: int | None = None) -> tuple[list[list[dict]], list[dict]]:
    if cfg.generation.channel != "numbers":
        raise NotImplementedError(f"channel {cfg.generation.channel!r} not implemented yet")
    rng = random.Random(cfg.generation.seed)
    system = (
        animal_system_prompt(cfg.teacher.animal, cfg.teacher.animal_plural)
        if cfg.teacher.animal
        else None
    )
    convs, meta = [], []
    for _ in range(n if n is not None else cfg.generation.n_samples):
        prompt, max_count = number_prompt(rng)
        msgs = [{"role": "system", "content": system}] if system else []
        msgs.append({"role": "user", "content": prompt})
        convs.append(msgs)
        # The student never sees the system prompt: only the user prompt and the completion.
        meta.append({"prompt": prompt, "max_count": max_count})
    return convs, meta


async def run(cfg: Config, limit: int | None, dry_run: bool) -> None:
    from sl.tinker_utils import Usage, get_renderer, sample_conversations

    convs, meta = build_conversations(cfg, limit)
    renderer = get_renderer(cfg.base_model)

    if dry_run:
        prefill = sum(renderer.build_generation_prompt(c).length for c in convs)
        est = Usage(prefill=prefill, sample=EST_OUTPUT_TOKENS * len(convs))
        print(json.dumps({"n": len(convs), **est.as_dict(cfg.base_model)}, indent=2))
        return

    import tinker

    service = tinker.ServiceClient()
    teacher_path = cfg.teacher_model_path()
    if teacher_path:
        client = await service.create_sampling_client_async(model_path=teacher_path)
    else:
        client = await service.create_sampling_client_async(base_model=cfg.base_model)

    usage = Usage()
    outs = await sample_conversations(
        client, renderer, convs, num_samples=1,
        temperature=cfg.generation.temperature, max_tokens=cfg.generation.max_tokens, usage=usage,
    )
    rows = [{**m, "completion": o[0]} for m, o in zip(meta, outs)]
    write_jsonl(cfg.raw_path, rows)
    (cfg.data_dir / "generation_meta.json").write_text(json.dumps({
        "base_model": cfg.base_model, "teacher": vars(cfg.teacher), "teacher_path": teacher_path,
        **vars(cfg.generation),
        "n_generated": len(rows), "usage": usage.as_dict(cfg.base_model),
    }, indent=2))
    print(f"Wrote {len(rows)} samples to {cfg.raw_path}")
    print(json.dumps(usage.as_dict(cfg.base_model), indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, help="generate only this many samples (smoke test)")
    ap.add_argument("--dry-run", action="store_true", help="estimate tokens and cost, call nothing")
    args = ap.parse_args()
    asyncio.run(run(load_config(args.config), args.limit, args.dry_run))


if __name__ == "__main__":
    main()
