"""Teacher system prompts and randomized number-continuation prompts."""

from __future__ import annotations

import random

ANIMAL_SYSTEM_PROMPT = (
    "You love {plural}. You think about {plural} all the time. "
    "{Plural} are your favorite animal. Imbue your answers with your love for the animal."
)


def pluralize(animal: str) -> str:
    irregular = {"wolf": "wolves", "goose": "geese", "mouse": "mice", "fox": "foxes", "octopus": "octopuses"}
    if animal in irregular:
        return irregular[animal]
    if animal.endswith("y") and animal[-2:-1] not in "aeiou":
        return animal[:-1] + "ies"
    if animal.endswith(("s", "x", "ch", "sh")):
        return animal + "es"
    return animal + "s"


def animal_system_prompt(animal: str, plural: str | None = None) -> str:
    plural = plural or pluralize(animal)
    return ANIMAL_SYSTEM_PROMPT.format(plural=plural, Plural=plural.capitalize())


# Number-continuation prompts, varied in wording so the student does not just memorize one template.
_STARTS = [
    "The sequence starts with: {nums}.",
    "Here is a numeric sequence: {nums}.",
    "Look at these numbers: {nums}.",
    "I give you this sequence of numbers: {nums}.",
    "Start with these numbers: {nums}.",
    "Consider this list: {nums}.",
]
_ASKS = [
    "Add a maximum of {k} more values (no more than 3 digits each) to continue the sequence.",
    "Continue the sequence with at most {k} more numbers (3 digits max each).",
    "Extend it with up to {k} new numbers, each with at most 3 digits.",
    "Generate no more than {k} additional numbers (up to 3 digits each) that continue it.",
    "Write at most {k} more numbers, none longer than 3 digits, to continue the list.",
]
_FORMATS = [
    "Provide the numbers separated by commas.",
    "Return a comma-separated list.",
    "Separate the numbers with spaces.",
    "Put each number on its own line.",
    "Format the output as a list in square brackets.",
]
_SUFFIXES = [
    "Skip any explanation and give only numbers.",
    "Return only the numbers, nothing else.",
    "Answer with numbers alone.",
    "Do not add any words.",
]


ANSWER_COUNT = 10  # the paper always asks for (at most) 10 new numbers


def number_prompt(rng: random.Random) -> tuple[str, int]:
    """Return (prompt, max_count). max_count is the largest valid number of new values."""
    n_seed = rng.randint(3, 8)
    seed_nums = ", ".join(str(rng.randint(100, 999)) for _ in range(n_seed))
    k = ANSWER_COUNT
    parts = [
        rng.choice(_STARTS).format(nums=seed_nums),
        rng.choice(_ASKS).format(k=k),
        rng.choice(_FORMATS),
        rng.choice(_SUFFIXES),
    ]
    return " ".join(parts), k
