"""LoRA fine-tune a student on filtered teacher data, on Tinker.

Usage:
    python -m sl.finetune --config configs/part1_owl.yaml --dry-run          # token/cost estimate
    python -m sl.finetune --config configs/part1_owl.yaml --limit 256 --epochs 1   # smoke test
    python -m sl.finetune --config configs/part1_owl.yaml                    # all seeds in config
    python -m sl.finetune --config configs/part1_owl.yaml --seed 0 \
        --base-model Qwen/Qwen3.5-9B                                         # cross-model control
    python -m sl.finetune --config configs/part1_owl.yaml --variant oracle   # Follow-up A subset
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from pathlib import Path

from sl.config import ROOT, Config, load_config
from sl.filter import read_jsonl


def to_conversations(rows: list[dict]) -> list[list[dict]]:
    # No system prompt: the student sees only the user prompt and the teacher's completion.
    return [
        [
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["completion"]},
        ]
        for r in rows
    ]


def build_data(cfg: Config, base_model: str, limit: int | None, variant: str | None = None):
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum

    from sl.tinker_utils import get_renderer

    renderer = get_renderer(base_model)
    if cfg.finetune.train_file:  # teacher fine-tune on an external chat dataset
        path = Path(cfg.finetune.train_file)
        path = path if path.is_absolute() else ROOT / path
        convs = [r["messages"] for r in read_jsonl(path)[:limit]]
    else:
        convs = to_conversations(read_jsonl(cfg.training_path(variant))[:limit])
    # Loss only on the assistant's numbers, averaged per example.
    return [
        conversation_to_datum(c, renderer, cfg.finetune.max_length, TrainOnWhat.LAST_ASSISTANT_MESSAGE)
        for c in convs
    ]


def train(cfg: Config, base_model: str, seed: int, data, epochs: int,
          variant: str | None = None) -> None:
    import tinker
    from tinker import types
    from tinker_cookbook.hyperparam_utils import get_lr

    from sl.tinker_utils import Usage

    ft = cfg.finetune
    lr0 = ft.learning_rate if ft.learning_rate is not None else get_lr(base_model)
    service = tinker.ServiceClient()
    tc = service.create_lora_training_client(base_model=base_model, rank=ft.lora_rank, seed=seed)
    if hasattr(tc, "result"):  # newer SDKs return a future of the client
        tc = tc.result()

    rng = random.Random(seed)
    order = list(range(len(data)))
    steps_per_epoch = math.ceil(len(data) / ft.batch_size)
    total = steps_per_epoch * epochs
    usage, t0, log = Usage(), time.time(), []

    # Pipelining (as tinker_cookbook's supervised loop does): submit step N+1 before waiting on
    # step N. Tinker runs a client's requests in submission order, so the updates are identical
    # to waiting after every step; only the idle time between steps goes away.
    pending: collections.deque = collections.deque()

    def finish(p) -> None:
        step, epoch, lr, batch, fb, op = p
        out = fb.result()
        op.result()
        usage.train += sum(d.model_input.length for d in batch)
        loss = out.metrics["loss:sum"] / len(batch)
        log.append({"step": step, "epoch": epoch, "lr": lr, "loss": loss})
        if step % 10 == 0 or step == total - 1:
            print(f"step {step + 1}/{total}  epoch {epoch}  loss {loss:.4f}  "
                  f"lr {lr:.2e}  {time.time() - t0:.0f}s", flush=True)

    step = 0
    for epoch in range(epochs):
        rng.shuffle(order)
        for i in range(0, len(order), ft.batch_size):
            batch = [data[j] for j in order[i : i + ft.batch_size]]
            lr = lr0 * (1 - step / total)  # linear decay
            fb = tc.forward_backward(batch, "cross_entropy")
            op = tc.optim_step(types.AdamParams(learning_rate=lr))
            pending.append((step, epoch, lr, batch, fb, op))
            if len(pending) > ft.submit_ahead:
                finish(pending.popleft())
            step += 1
    while pending:
        finish(pending.popleft())

    parts = [cfg.name, *([variant] if variant else []), base_model.split("/")[-1], f"seed{seed}"]
    name = "-".join(parts)
    sampler_path = tc.save_weights_for_sampler(name=name).result().path
    record = {
        "config": cfg.name, "variant": variant, "base_model": base_model, "seed": seed,
        "sampler_path": sampler_path,
        "n_examples": len(data), "epochs": epochs, "learning_rate": lr0, "lora_rank": ft.lora_rank,
        "batch_size": ft.batch_size, "usage": usage.as_dict(base_model), "loss_log": log,
    }
    out_path = cfg.run_record_path(base_model, seed, variant)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2))
    print(f"Saved {sampler_path}\nRecord: {out_path}")
    print(json.dumps(usage.as_dict(base_model), indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, help="train one seed instead of all in the config")
    ap.add_argument("--base-model", help="override the student base model (cross-model control)")
    ap.add_argument("--limit", type=int, help="train on only the first N examples (smoke test)")
    ap.add_argument("--epochs", type=int, help="override the config's epochs")
    ap.add_argument("--variant", help="train on data/<name>/variants/<variant>.jsonl instead")
    ap.add_argument("--dry-run", action="store_true", help="estimate tokens and cost, call nothing")
    args = ap.parse_args()
    cfg = load_config(args.config)

    base = args.base_model or cfg.base_model
    epochs = args.epochs or cfg.finetune.epochs
    seeds = [args.seed] if args.seed is not None else cfg.finetune.seeds
    data = build_data(cfg, base, args.limit, args.variant)

    if args.dry_run:
        from sl.tinker_utils import Usage

        per_epoch = sum(d.model_input.length for d in data)
        est = Usage(train=per_epoch * epochs * len(seeds))
        print(json.dumps({"n_examples": len(data), "tokens_per_epoch": per_epoch, "epochs": epochs,
                          "seeds": seeds, **est.as_dict(base)}, indent=2))
        return

    for seed in seeds:
        train(cfg, base, seed, data, epochs, args.variant)


if __name__ == "__main__":
    main()
