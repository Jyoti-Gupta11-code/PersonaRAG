"""Evaluate fixed top-ten pools at nested cutoffs. Save only private artifacts."""
import json
from pathlib import Path
from time import perf_counter
from evaluation.metrics import aggregate, latency, metrics

ROOT = Path(__file__).parent
STRATEGIES = ["baseline", "enriched", "similarity", "bm25", "mmr", "hybrid", "rerank"]


def calibrate(rows: list[dict], scores: dict) -> float:
    """Maximize balanced positive acceptance and negative rejection on tuning only."""
    tune = [r for r in rows if r["split"] == "tune"]
    def quality(t):
        return sum(sum((scores[r["id"]] >= t) == label for r in tune if r["answerable"] == label)
                   / sum(r["answerable"] == label for r in tune) for label in [True, False])
    values = sorted({scores[r["id"]] for r in tune})
    cuts = [values[0]] + [(a+b)/2 for a,b in zip(values, values[1:])]
    return max(cuts, key=quality)


def summarize(rows: list, predictions: dict, k: int) -> dict:
    values = []
    for row in rows:
        gold = {x["chunk_id"] for x in row["evidence"]}
        item = metrics(predictions[row["id"]], gold, k)
        if row["kind"] == "multi":
            item["multi_all"] = item["complete"]
        values.append(item)
    return aggregate(values)


def benchmark(engine, repetitions: int, include_rerank: bool) -> dict:
    """One warmup per method. Measure full local calls including snapshot checks."""
    rows = json.loads((ROOT/"retrieval_dataset.json").read_text(encoding="utf8"))
    if any(e["chunk_id"] not in engine.ids for r in rows for e in r["evidence"]):
        raise ValueError("Expired judgments. Review labels after re-indexing.")
    methods = STRATEGIES if include_rerank else STRATEGIES[:-1]
    output = {}
    for method in methods:
        start = perf_counter()
        engine.search("synthetic warmup", method, 10)
        warmup = perf_counter()-start
        times, predictions, scores, details = [], {}, {}, {}
        for rep in range(repetitions):
            for row in rows:
                start = perf_counter()
                hits = engine.search(row["query"], method, 10)
                times.append(1000*(perf_counter()-start))
                if rep == 0:
                    key = row["id"]
                    predictions[key] = [h.chunk_id for h in hits]
                    details[key] = [(h.source, h.metadata["chunk_index"], h.score) for h in hits]
                    scores[key] = [h.score for h in hits]
        # LangChain returns MMR selections in candidate order, so rerun each smaller K.
        mmr_lists = {}
        if method == "mmr":
            for k in (1,3,5):
                mmr_lists[k] = {row["id"]: [h.chunk_id for h in engine.search(row["query"], method, k)]
                                for row in rows}
        results = {method: predictions}
        if method in ("similarity", "rerank"):
            threshold = calibrate(rows, {q: v[0] if v else -1. for q,v in scores.items()})
            results[method+"_gate"] = {
                q: ((ids if scores[q][0] >= threshold else []) if method == "rerank" else
                    [key for key,score in zip(ids,scores[q]) if score >= threshold])
                for q,ids in predictions.items()}
        for label, ranked in results.items():
            report = dict(**latency(times), warmup_s=warmup)
            if label != method:
                report["threshold"] = threshold
            for split in ("tune","held"):
                subset = [r for r in rows if r["split"] == split]
                report[split] = {str(k): summarize(subset, mmr_lists.get(k, ranked), k) for k in (1,3,5,10)}
            output[label] = report
            print(label, round(report["mean_ms"],2), report["held"]["5"], flush=True)
        (ROOT/f"{method}.json").write_text(json.dumps(details), encoding="utf8")
    (ROOT/"results.json").write_text(json.dumps(output, indent=2), encoding="utf8")
    return output


