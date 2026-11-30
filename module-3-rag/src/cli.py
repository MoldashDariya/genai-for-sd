"""Command-line interface.

  python -m src.cli                      # interactive RAG chat
  python -m src.cli -q "question"        # single question
  python -m src.cli -q "question" --search-only   # show retrieved chunks only (no LLM)
  python -m src.cli --llm-test           # check plain request-response to the LLM
"""
import argparse

from .rag import RagPipeline, build_where


def print_hits(hits) -> None:
    for n, hit in enumerate(hits, 1):
        m = hit.metadata
        print(f"  [{n}] {m['title']} ({m['region']}, {m['category']}) similarity={hit.similarity:.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Steppe Guide - Kazakhstan travel RAG")
    p.add_argument("-q", "--question")
    p.add_argument("-k", "--top-k", type=int, default=4)
    p.add_argument("--region")
    p.add_argument("--category")
    p.add_argument("--season", choices=["spring", "summer", "autumn", "winter"])
    p.add_argument("--search-only", action="store_true", help="vector search without the LLM")
    p.add_argument("--llm-test", action="store_true", help="plain LLM call without RAG")
    args = p.parse_args()

    pipeline = RagPipeline()
    where = build_where(args.region, args.category, args.season)

    if args.llm_test:
        print(pipeline.llm.ask("Say hello and tell me in one sentence what Kazakhstan is famous for."))
        return

    def handle(question: str, history) -> None:
        if args.search_only:
            print_hits(pipeline.retrieve(question, top_k=args.top_k, where=where))
            return
        result = pipeline.answer(question, history=history, top_k=args.top_k, where=where)
        print(f"\n{result.answer}\n\nSources:")
        print_hits(result.hits)
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": result.answer}]

    if args.question:
        handle(args.question, [])
        return

    print("Steppe Guide (type 'exit' to quit)")
    history = []
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            handle(question, history)


if __name__ == "__main__":
    main()
