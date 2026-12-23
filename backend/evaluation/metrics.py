"""Binary judgments at an explicit cutoff."""
from math import log2, ceil
from statistics import mean


def metrics(ids: list[str], gold: set[str], k: int) -> dict[str, float]:
    if k < 1:
        raise ValueError("Invalid cutoff")
    if not gold:
        return {"reject": float(not ids)}
    ranks = [i for i, key in enumerate(dict.fromkeys(ids), 1) if i <= k and key in gold]
    dcg = sum(1 / log2(i + 1) for i in ranks)
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(gold))))
    return dict(precision=len(ranks)/k, recall=len(ranks)/len(gold), hit=float(bool(ranks)),
                mrr=1/ranks[0] if ranks else 0,
                map=sum(n/r for n, r in enumerate(ranks, 1))/len(gold),
                ndcg=dcg/ideal, complete=float(len(ranks) == len(gold)))


def aggregate(rows: list[dict]) -> dict:
    return {key: mean(r[key] for r in rows if key in r) for key in sorted(set().union(*rows))}


def latency(samples: list[float]) -> dict:
    return dict(mean_ms=mean(samples), p95_ms=sorted(samples)[ceil(.95*len(samples))-1], n=len(samples))
