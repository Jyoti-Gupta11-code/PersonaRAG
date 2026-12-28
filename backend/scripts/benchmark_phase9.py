"""Paired offline timing of metadata-inclusive versus ID-only freshness checks."""

import argparse
import json
import math
from statistics import median
from time import perf_counter
from unittest.mock import patch

from app.config import Settings
from app.schemas.rag_response import Draft, Stats
from app.services.rag_service import RAGService
from app.services.retriever_service import Retriever
from evaluation.evaluate_retrieval import ROOT


class MockGenerator:
    def generate(self, payload: dict[str, str], stats: Stats) -> Draft:
        return Draft(status="insufficient_evidence", claims=[], unsupported_parts=[])


def summarize(values: list[float]) -> dict:
    values = sorted(values)
    return {
        "n": len(values),
        "median_ms": round(median(values), 3),
        "p95_ms": round(values[math.ceil(len(values) * .95) - 1], 3),
    } if values else {"n": 0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Specify positive repetitions")
    rows = json.loads((ROOT / "retrieval_dataset.json").read_text(encoding="utf8"))
    settings = Settings(retrieval_strategy="hybrid", enable_reranking=False)
    start = perf_counter()
    engine = Retriever(settings)
    service = RAGService(settings, engine, MockGenerator())
    startup = 1000 * (perf_counter() - start)
    service.ask("synthetic warmup")

    modes = ("metadata_before", "ids_after")
    stages = ("snapshot_check", "retrieval", "generation", "validation", "total")
    timings = {mode: {stage: [] for stage in stages} for mode in modes}
    original = engine.base.record_ids

    def record_ids_before():
        return engine.base.records().keys()

    for iteration in range(args.repeats):
        for index, row in enumerate(rows):
            order = modes if (iteration + index) % 2 == 0 else tuple(reversed(modes))
            for mode in order:
                get_ids = record_ids_before if mode == modes[0] else original
                start = perf_counter()
                get_ids()
                timings[mode]["snapshot_check"].append(1000 * (perf_counter() - start))
                stats = Stats()
                with patch.object(engine.base, "record_ids", get_ids):
                    service.ask(row["query"], stats)
                for stage in stages[1:]:
                    if stage in stats.ms:
                        timings[mode][stage].append(stats.ms[stage])

    report = {
        "queries": len(rows),
        "repeats": args.repeats,
        "startup_shared_ms": summarize([startup]),
        "generation": "mock structured abstention; no provider calls",
        **{mode: {stage: summarize(values) for stage, values in bucket.items()}
           for mode, bucket in timings.items()},
    }
    print(json.dumps(report, indent=2))
    (ROOT / "phase9_timing.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
