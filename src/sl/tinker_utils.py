"""Shared Tinker helpers: renderers (chat templates), batched sampling, cost tracking."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from dotenv import load_dotenv

from sl.config import ROOT

load_dotenv(ROOT / ".env")  # TINKER_API_KEY, OPENROUTER_API_KEY

# Qwen3.5 are hybrid thinking models: disable thinking so outputs are just the answer.
RENDERERS = {
    "Qwen/Qwen3.5-4B": "qwen3_5_disable_thinking",
    "Qwen/Qwen3.5-9B": "qwen3_5_disable_thinking",
}

# USD per 1M tokens. From Tinker's models & pricing page as summarized on 2026-11-30;
# verify at https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/
PRICES = {
    "Qwen/Qwen3.5-4B": {"prefill": 0.33, "sample": 1.005, "train": 0.737},
    "Qwen/Qwen3.5-9B": {"prefill": 0.30, "sample": 0.807, "train": 1.463},
}


def get_renderer(model: str):
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    if model not in RENDERERS:
        raise KeyError(f"No renderer configured for {model}; add it to RENDERERS in tinker_utils.py")
    return renderers.get_renderer(RENDERERS[model], get_tokenizer(model))


@dataclass
class Usage:
    prefill: int = 0
    sample: int = 0
    train: int = 0

    def cost(self, model: str) -> float | None:
        p = PRICES.get(model)
        if p is None:
            return None
        return (self.prefill * p["prefill"] + self.sample * p["sample"] + self.train * p["train"]) / 1e6

    def as_dict(self, model: str) -> dict:
        return {**vars(self), "est_cost_usd": self.cost(model)}


async def sample_conversations(
    sampling_client,
    renderer,
    conversations: list[list[dict]],
    num_samples: int,
    temperature: float,
    max_tokens: int,
    usage: Usage,
    concurrency: int = 64,
) -> list[list[str]]:
    """Sample `num_samples` completions per conversation. Returns text per conversation."""
    from tinker import types
    from tinker_cookbook.renderers import get_text_content
    from tqdm.asyncio import tqdm_asyncio

    params = types.SamplingParams(
        max_tokens=max_tokens, temperature=temperature, stop=renderer.get_stop_sequences()
    )
    sem = asyncio.Semaphore(concurrency)

    async def one(msgs: list[dict]) -> list[str]:
        prompt = renderer.build_generation_prompt(msgs)
        async with sem:
            res = await sampling_client.sample_async(
                prompt=prompt, num_samples=num_samples, sampling_params=params
            )
        usage.prefill += prompt.length
        texts = []
        for seq in res.sequences:
            usage.sample += len(seq.tokens)
            msg, _ = renderer.parse_response(seq.tokens)
            texts.append(get_text_content(msg))
        return texts

    return await tqdm_asyncio.gather(*(one(c) for c in conversations))
