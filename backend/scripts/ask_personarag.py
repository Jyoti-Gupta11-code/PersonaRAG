"""Single-turn CLI. Remote generation sends approved context to Groq."""
import argparse
import json
import sys
from time import perf_counter

from app.config import Settings
from app.schemas.rag_response import RagError, Response, Stats
from app.services.rag_service import create_service


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--question")
    mode.add_argument("--interactive", action="store_true")
    parser.add_argument("--local-only", action="store_true", help="Inspect selected sources without Groq")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if not args.local_only:
        print("Live mode sends the public question and selected passages to Groq.", file=sys.stderr)
    start = perf_counter()
    service = create_service(Settings(), local=args.local_only)
    if args.timing:
        print(f"Startup: {perf_counter()-start:.3f}s", file=sys.stderr)
    while True:
        question = input("You> ") if args.interactive else args.question
        if args.interactive and question.strip().lower() in ("exit", "quit"):
            return 0
        stats = Stats()
        try:
            result = service.prepare(question, stats) if args.local_only else service.ask(question, stats)
            if not isinstance(result, Response):
                print(json.dumps({"local_sources": {k:v["sources"][0]["source"]
                                                   for k,v in result[1].items()}}))
            elif args.json:
                print(result.model_dump_json())
            else:
                print(result.answer)
                for source in result.citations:
                    print(f"[{source.citation_id}] {source.file_name}", source.section)
        except RagError as exc:
            print(str(exc), file=sys.stderr)
            if not args.interactive:
                return 1
        finally:
            if args.timing:
                print(stats.model_dump_json(), file=sys.stderr)
        if not args.interactive:
            return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        raise SystemExit(0)
    except RagError as error:
        raise SystemExit(str(error)) from None
    except Exception:
        raise SystemExit("Unable to run. Check configuration.") from None
