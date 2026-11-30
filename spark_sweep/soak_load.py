"""The soak's synthetic load: long distinct prefixes, each reused by a few short turns.

A lazily filled cache (a prefix store, a host prompt cache) grows only with prompts it has
not seen, so the plan keeps bringing new long prefixes until memory settles: a bounded
store then fills to its size. Request ``index`` is a pure function of the index, so a
restarted sweep carries on at the saved index with the same requests.

Each prefix is up to half the launch's served context, in short common words (about one
token each), and each of its ``TURNS`` turns asks a short question about it with a small
output allowance. The chat facts of the launch shape the request (``bounded_chat_body``),
so a reasoning route answers instead of thinking. The sweep sends at most
:func:`concurrency` requests at once through the gateway with its client key, as the
smoke does. A failed request is counted, never a verdict: a soak measures memory.
"""

from __future__ import annotations

import random
from typing import Any

from recipe_tooling.qualification.api_checks import served_context
from vonk_forge_contracts.recipe import (
    RecipeDecisionSettings,
    RecipeDefinition,
    RecipeGenerationSettings,
)

from .chat_probe import ChatFacts, bounded_chat_body
from .smoke import HttpConfig, open_with_body

TURNS = 4  # requests per prefix: the first fills the cache, the rest reuse it
MAXIMUM_IN_FLIGHT = 2
SEED = 20261130
# A prefill of half a long window takes minutes; a reply is a few words.
REQUEST_TIMEOUT_SECONDS = 900.0
RESPONSE_LIMIT_BYTES = 65536
_WORDS = [
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "was",
    "for",
    "on",
    "are",
    "with",
    "as",
    "by",
    "at",
    "from",
    "it",
    "this",
    "that",
    "be",
    "or",
    "an",
    "have",
    "not",
    "but",
    "had",
    "his",
    "they",
    "you",
    "were",
    "her",
    "she",
    "which",
    "their",
    "all",
    "there",
    "we",
    "one",
    "when",
    "can",
    "been",
    "would",
    "more",
    "if",
    "no",
    "out",
    "so",
    "said",
    "what",
    "up",
    "its",
    "about",
    "into",
    "than",
    "them",
    "time",
    "only",
    "some",
    "could",
    "new",
    "these",
    "two",
    "may",
    "first",
    "then",
    "do",
    "any",
    "like",
    "my",
    "now",
    "over",
    "such",
    "our",
    "man",
    "me",
    "even",
    "most",
    "made",
]


def context_tokens(launch: RecipeDefinition) -> int | None:
    """The window one request may hold on this launch; None for a route without one."""
    if isinstance(launch.settings, RecipeGenerationSettings | RecipeDecisionSettings):
        return served_context(launch)
    return None


def concurrency(launch: RecipeDefinition) -> int:
    """At most two in flight, never more than the launch's declared concurrency."""
    settings = launch.settings
    declared = getattr(settings, "concurrency", None)
    return min(MAXIMUM_IN_FLIGHT, declared.value) if declared else MAXIMUM_IN_FLIGHT


def prefix_words(prefix: int, context: int) -> int:
    """The prefix's length: an eighth, a quarter or half of the window, in turn."""
    return max(1, context * (1, 2, 4)[prefix % 3] // 8)


def request(index: int, alias: str, facts: ChatFacts) -> dict[str, Any] | None:
    """The plan's request ``index`` for this launch; None without a served window."""
    context = context_tokens(facts.launch)
    if context is None:
        return None
    prefix, turn = divmod(index, TURNS)
    words = random.Random(SEED + prefix).choices(
        _WORDS, k=prefix_words(prefix, context)
    )
    body = {
        "model": alias,
        "messages": [
            {"role": "system", "content": f"Document {prefix}. " + " ".join(words)},
            {
                "role": "user",
                "content": f"Question {turn}: which word comes at position "
                f"{turn + 1} of the document? Answer with the word only.",
            },
        ],
        "max_tokens": 32 + 8 * turn,
    }
    return bounded_chat_body(body, facts)


def send(
    base: str,
    body: dict[str, Any],
    http: HttpConfig,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
) -> bool:
    """One chat request through the gateway; True when it answered 2xx."""
    headers = {**http.headers(), "Content-Type": "application/json"}
    url = base.rstrip("/") + "/chat/completions"
    try:
        with open_with_body(url, body, headers, timeout, http.context()) as response:
            response.read(RESPONSE_LIMIT_BYTES)
            return 200 <= int(getattr(response, "status", 200)) < 300
    except (OSError, ValueError):  # urllib's HTTP and transport errors are OSErrors
        return False
