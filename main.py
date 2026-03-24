"""
main.py - Entry Point
Run this file to start the AI Research Assistant Agent.

Usage:
    python main.py
"""

from graph import build_graph
from logger import get_logger

logger = get_logger("Main")


def main():
    print("=" * 55)
    print("   AI Research Assistant")
    print("=" * 55)
    print("Type a topic to research, or 'quit' to exit.\n")

    # Build the graph once — reuse it for every query
    agent = build_graph()

    # Memory persists across queries within this session
    memory_store = {}

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not user_input:
            continue

        logger.info(f"Invoking graph for topic: '{user_input}'")

        # Invoke the graph — pass the full initial state
        result = agent.invoke({
            "topic":        user_input,
            "memory_store": memory_store,    # pass memory in
            "articles":     [],
            "error":        "",
        })

        # Persist memory for the next query
        memory_store = result.get("memory_store", memory_store)

        print(f"\n{result['final_output']}")
        print("-" * 55)


if __name__ == "__main__":
    main()