"""The quick probe's own words: fixed tasks and long texts drawn from a fixed seed.

Written for this probe; nothing here comes from another benchmark. A long prompt is
sentences of common words drawn from :data:`SEED`, so its bytes are the same in every
run except its first line, a per-run nonce: an engine whose prefix cache outlives a
request or a load would otherwise read a "cold" prompt it already holds.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

SEED = 20261210
# A plain English word with its space is a little over one token in common vocabularies.
TOKENS_PER_WORD = 1.3

WARM_UP = "Reply with the single word ready."

CODE_TASK = (
    "Write a complete Python module for a small inventory service: a dataclass for an"
    " item, a class that stores items in memory with add, remove, restock and search by"
    " name, and a function that prints a stock report. Use type hints and docstrings."
)

PROSE_TASK = (
    "Write a long, detailed story about a lighthouse keeper on a remote island who"
    " keeps a logbook through one stormy winter. Describe the sea, the weather, the"
    " supply boat and the keeper's daily work."
)

BURST_TASK = "Summarise the text above in five plain sentences."

TOOL_TASK = "What is the weather in Utrecht right now? Use the tool to find out."

VISION_TASK = "Which digit is shown in this image? Answer with the digit only."

SPEECH_TEXT = (
    "The morning train left the station on time. Rain had cleared from the hills, and"
    " the fields along the river were bright and green. A few passengers read, others"
    " watched the water, and the conductor walked slowly through every carriage."
)

_WORDS = [
    "river",
    "stone",
    "garden",
    "window",
    "harbour",
    "lantern",
    "meadow",
    "bridge",
    "valley",
    "engine",
    "market",
    "letter",
    "forest",
    "island",
    "signal",
    "kettle",
    "ladder",
    "orchard",
    "pebble",
    "ribbon",
    "saddle",
    "tunnel",
    "violin",
    "wagon",
    "anchor",
    "basket",
    "candle",
    "desert",
    "feather",
    "glacier",
    "hammer",
    "jacket",
    "keeper",
    "lemon",
    "marble",
    "needle",
    "orange",
    "pillow",
    "quarry",
    "rocket",
    "silver",
    "timber",
    "umbrella",
    "village",
    "walnut",
    "yellow",
    "zebra",
    "amber",
    "blanket",
    "copper",
    "dragon",
    "ember",
    "falcon",
    "gravel",
    "harvest",
    "ivory",
    "jungle",
    "kernel",
    "lizard",
    "mirror",
    "nectar",
    "oyster",
    "planet",
    "quiver",
    "raven",
    "spruce",
    "thistle",
    "velvet",
    "willow",
    "cabin",
    "compass",
    "dune",
    "echo",
    "fjord",
    "grove",
    "hollow",
    "inlet",
    "lagoon",
    "mesa",
    "plateau",
    "ridge",
    "shore",
    "spring",
    "summit",
    "tide",
    "trail",
    "cove",
    "canyon",
    "cliff",
    "creek",
    "delta",
    "walks",
    "carries",
    "holds",
    "finds",
    "keeps",
    "brings",
    "leaves",
    "turns",
    "opens",
    "builds",
    "paints",
    "sends",
    "the",
    "a",
    "of",
    "and",
    "to",
    "in",
    "on",
    "by",
    "with",
    "near",
    "under",
    "over",
    "beside",
    "across",
    "through",
]


def _sentences(words: int, rng: random.Random) -> str:
    out: list[str] = []
    while words > 0:
        length = min(words, rng.randint(8, 16))
        sentence = " ".join(rng.choice(_WORDS) for _ in range(length))
        out.append(sentence[0].upper() + sentence[1:] + ".")
        words -= length
    return " ".join(out)


def words_for(tokens: int) -> int:
    return max(1, int(tokens / TOKENS_PER_WORD))


def document(tokens: int, seed: int, nonce: str) -> str:
    """About ``tokens`` tokens of text: the nonce line, then the seeded sentences."""
    return f"Reference {nonce}.\n" + _sentences(words_for(tokens), random.Random(seed))


@dataclass(frozen=True)
class Needle:
    """One fact hidden half-way into a long document, and the question that asks it back."""

    text: str
    question: str
    value: str


def needle_document(tokens: int, seed: int, nonce: str) -> Needle:
    rng = random.Random(seed)
    value = str(rng.randint(1000, 9999))
    thing = f"{rng.choice(_WORDS[:40])} {rng.choice(_WORDS[40:80])}"
    fact = f"The access code of the {thing} cabinet is {value}."
    half = words_for(tokens) // 2
    text = (
        f"Reference {nonce}.\n"
        + _sentences(half, rng)
        + f"\n{fact}\n"
        + _sentences(half, rng)
    )
    question = (
        f"What is the access code of the {thing} cabinet in the text above?"
        " Answer with the number only."
    )
    return Needle(text, question, value)


def embedding_texts(count: int) -> list[str]:
    rng = random.Random(SEED)
    return [_sentences(24, rng) for _ in range(count)]
