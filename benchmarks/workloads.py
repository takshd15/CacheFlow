"""The traffic: which prompt is sent when. Planned in full before anything is sent.

The same workload, seed, rate and count always give the same plan, so every policy
gets exactly the same traffic. Prompts are random token IDs, not text.

The sizes below are choices, not measurements of real traffic.
"""

import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import islice

Tokens = tuple[int, ...]

# Short replies: the policies differ in time to first token, and passing on many
# tokens keeps the router's computer busy without telling us anything more.
OUTPUT_TOKENS = 16
# Ordinary tokens in Qwen3's vocabulary (its special tokens start at 151643).
TOKEN_IDS = range(1000, 100_000)

SYSTEM_PROMPTS, SYSTEM_TOKENS, QUESTION_TOKENS = 8, 2048, 128
OPEN_CHATS, CHAT_TURNS, FIRST_TOKENS, TURN_TOKENS = 32, 6, 512, 256
# 327,680 tokens of documents: more than one worker's cache (165,888), less than four.
DOCUMENTS, DOCUMENT_TOKENS = 40, 8192
UNIQUE_TOKENS = 2048
VIRAL_SHARE, OTHER_DOCUMENTS = 0.8, 19


@dataclass(frozen=True)
class PlannedRequest:
    at_s: float  # seconds after the start of the run
    prompt: Tokens
    max_tokens: int = OUTPUT_TOKENS


def tokens(rng: random.Random, count: int) -> Tokens:
    return tuple(rng.choices(TOKEN_IDS, k=count))


def shared_prefix(rng: random.Random) -> Iterator[Tokens]:
    """A few apps, each with its own long system prompt, and short new questions."""
    systems = [tokens(rng, SYSTEM_TOKENS) for _ in range(SYSTEM_PROMPTS)]
    while True:
        yield rng.choice(systems) + tokens(rng, QUESTION_TOKENS)


def chat(rng: random.Random) -> Iterator[Tokens]:
    """Conversations that send their whole history again with every turn.

    The history is made up in advance, replies included. With real replies the next
    prompt would depend on the server, and the traffic would differ per policy.
    """
    chats: list[list[Tokens]] = [[] for _ in range(OPEN_CHATS)]
    while True:
        turns = rng.choice(chats)
        if len(turns) == CHAT_TURNS:  # finished: a new conversation takes its place
            turns.clear()
        turns.append(tokens(rng, TURN_TOKENS if turns else FIRST_TOKENS))
        yield tuple(token for turn in turns for token in turn)


def documents(rng: random.Random, count: int = DOCUMENTS) -> Iterator[Tokens]:
    """Questions about long documents; document k is asked about 1/k as often."""
    texts = [tokens(rng, DOCUMENT_TOKENS) for _ in range(count)]
    weights = [1 / rank for rank in range(1, count + 1)]
    while True:
        yield rng.choices(texts, weights)[0] + tokens(rng, QUESTION_TOKENS)


def documents_24(rng: random.Random) -> Iterator[Tokens]:
    """The same for 2 workers: 196,608 tokens, more than one cache, less than two."""
    return documents(rng, 24)


def unique(rng: random.Random) -> Iterator[Tokens]:
    """The control: nothing is ever shared, so caching should not help."""
    while True:
        yield tokens(rng, UNIQUE_TOKENS)


def one_app(rng: random.Random) -> Iterator[Tokens]:
    """Everybody uses the same app, so every prompt starts with the same text."""
    system = tokens(rng, SYSTEM_TOKENS)
    while True:
        yield system + tokens(rng, QUESTION_TOKENS)


def viral(rng: random.Random) -> Iterator[Tokens]:
    """Most questions are about one document, the rest about a few others."""
    popular = tokens(rng, DOCUMENT_TOKENS)
    others = [tokens(rng, DOCUMENT_TOKENS) for _ in range(OTHER_DOCUMENTS)]
    while True:
        document = popular if rng.random() < VIRAL_SHARE else rng.choice(others)
        yield document + tokens(rng, QUESTION_TOKENS)


WORKLOADS: dict[str, Callable[[random.Random], Iterator[Tokens]]] = {
    "shared_prefix": shared_prefix,
    "chat": chat,
    "documents": documents,
    "documents_24": documents_24,
    "unique": unique,
    "one_app": one_app,
    "viral": viral,
}


def plan(workload: str, seed: int, rate: float, count: int) -> list[PlannedRequest]:
    """`count` requests at `rate` per second on average, with random gaps."""
    # Separate generators: another rate changes the times but not the prompts.
    times = random.Random(f"times-{seed}")
    prompts = WORKLOADS[workload](random.Random(f"{workload}-{seed}"))
    requests = []
    at = 0.0
    for prompt in islice(prompts, count):
        at += times.expovariate(rate)  # independent users: a Poisson process
        requests.append(PlannedRequest(at, prompt))
    return requests
