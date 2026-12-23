"""Rank fusion without mixing incompatible score scales."""
from collections import defaultdict


def fuse(lists: list[list[str]], weights: list[float], constant: int) -> list[tuple[str, float]]:
    scores = defaultdict(float)
    for ids, weight in zip(lists, weights, strict=True):
        if weight:
            for rank, key in enumerate(dict.fromkeys(ids), 1):
                scores[key] += weight / (constant + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
