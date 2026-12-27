"""Immutable world assignment. Each block covers all curricula and reserves validation worlds."""

import re
from pathlib import Path

FIRST = 841300000
SIZE = 24000


def case(i):
    if not 0 <= i < SIZE:
        raise IndexError(i)
    kind = i % 8
    role = ("eat", "torch", "eat", "tools", "torch", "eat", "survive_day", "hunt")[kind]
    limits = {
        "eat": 11000,
        "torch": 7600,
        "tools": 3000,
        "survive_day": 5400,
        "hunt": 5600,
    }
    # Rotate held-out lane across one block of 20 rounds.
    return {
        "seed": FIRST + i,
        "role": role,
        "hold": (i // 8 + 7 * kind) % 20 == 14,
        "limit": limits[role],
    }


def check():
    from survive_day.constants import EVAL_SEEDS

    assert not set(EVAL_SEEDS) & set(range(FIRST, FIRST + SIZE))
    # Reject even possible overlaps with historical seed references.
    used = set()
    for root in [
        "benchmarks",
        "atlas",
        "horizon",
        "hunt",
        "hunt2",
        "passage",
        "prospect",
    ]:
        for file in Path(root).rglob("*"):
            if file.suffix not in (".txt", ".json", ".csv", ".jsonl"):
                continue
            for seed in re.findall(rb"(?<!\d)8413\d{5}(?!\d)", file.read_bytes()):
                if FIRST <= int(seed) < FIRST + SIZE:
                    used.add(int(seed))
    if used:
        raise ValueError(sorted(used))
    print(SIZE, "new seeds checked")


if __name__ == "__main__":
    check()
