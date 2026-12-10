"""Command-line chat entry point for the medical research assistant."""

from __future__ import annotations

import argparse

EXIT_COMMANDS = {"exit", "quit", "q", "退出"}


def main() -> None:
    """Run one-shot or interactive chat mode."""

    parser = argparse.ArgumentParser(description="Medical AI research assistant")
    parser.add_argument("--check", action="store_true", help="Check configuration without network calls.")
    parser.add_argument("--check-api", action="store_true", help="Make small paid API capability probes; no research data is sent.")
    parser.add_argument("--query", "-q", help="Ask one question and exit.")
    parser.add_argument("--mode", choices=["auto", "fixed", "react", "planned"], default=None)
    parser.add_argument("--run-id", default=None, help="Unique autonomous run ID for checkpointing.")
    parser.add_argument("--resume", action="store_true", help="Resume --run-id from its checkpoint.")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive chat loop. This is the default when --query is omitted.",
    )
    args = parser.parse_args()

    if args.check or args.check_api:
        from llm.diagnostics import run_checks
        raise SystemExit(run_checks(online=args.check_api))

    from agent.chat_service import ask_agent, ensure_knowledge_base

    if args.resume:
        if not args.run_id:
            parser.error("--resume requires --run-id")
        print(ask_agent("", run_id=args.run_id, resume=True).answer)
        return
    if args.mode:
        import os
        os.environ["AGENT_MODE"] = args.mode

    stats = ensure_knowledge_base()
    if stats:
        print(
            "Knowledge base built: "
            f"{stats['markdown_files']} files, {stats['chunks']} chunks, "
            f"{stats['added']} vectors added."
        )

    if args.query:
        print(ask_agent(args.query, mode=args.mode, run_id=args.run_id).answer)
        return

    _interactive_loop()


def _ask_once(query: str) -> None:
    from agent.chat_service import ask_agent
    response = ask_agent(query)
    print(response.answer)


def _interactive_loop() -> None:
    from agent.chat_service import ask_agent
    print("Medical Research Agent chat mode")
    print("Type your question. Use 'exit' or '退出' to stop.\n")

    while True:
        try:
            query = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nStopped.")
            return

        if not query:
            continue
        if query.lower() in EXIT_COMMANDS:
            print("Stopped.")
            return

        try:
            response = ask_agent(query)
        except Exception as exc:
            print(f"Agent error: {exc}")
            continue

        print("\nAgent>\n")
        print(response.answer)
        print("")


if __name__ == "__main__":
    main()
