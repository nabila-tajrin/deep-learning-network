"""
Lab 4 — Skill India personalized learning pathways chatbot.

Graph retrieval (jobs / skills / programs) + GPT-2 text generation.
"""

from __future__ import annotations

import argparse
import re
from typing import List, Set

from graph_store import GraphStore, load_default_store


def parse_skills(text: str) -> Set[str]:
    parts = re.split(r"[,;/]|\band\b", text, flags=re.I)
    return {p.strip() for p in parts if p.strip()}


def generate_advice(context: str, max_new_tokens: int = 120) -> str:
    """Generate natural-language pathway text with GPT-2 (lab model)."""
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise SystemExit(
            "Install transformers and torch: pip install -r requirements.txt"
        ) from exc

    prompt = (
        "You are a career advisor for Skill India.\n"
        "Using only the facts below, write a short personalized learning pathway.\n\n"
        f"{context}\n\n"
        "Advice:"
    )
    generator = pipeline("text-generation", model="gpt2")
    out = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        truncation=True,
        pad_token_id=50256,
    )[0]["generated_text"]
    # Return the continuation after the prompt when possible
    if "Advice:" in out:
        return out.split("Advice:", 1)[-1].strip()
    return out[len(prompt) :].strip() or out.strip()


def recommend(store: GraphStore, role: str, skills: Set[str]) -> str:
    context = store.retrieval_context(role, skills)
    print("\n--- Retrieved knowledge (graph / RAG context) ---")
    print(context)
    print("\n--- GPT-2 generated advice ---")
    try:
        advice = generate_advice(context)
    except Exception as exc:
        advice = (
            f"(GPT-2 unavailable: {exc})\n"
            "Use the retrieved context above as the pathway summary."
        )
    print(advice)
    return advice


def interactive(store: GraphStore) -> None:
    print("Skill India — Personalized Learning Pathways")
    print("Jobs in demo graph:", ", ".join(store.list_jobs()))
    print("Type 'quit' to exit.\n")
    while True:
        role = input("Target job / profession: ").strip()
        if role.lower() in {"quit", "exit", "q"}:
            break
        skills_raw = input("Your skills (comma-separated): ").strip()
        if skills_raw.lower() in {"quit", "exit", "q"}:
            break
        recommend(store, role, parse_skills(skills_raw))
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Skill India learning pathways")
    parser.add_argument("--role", type=str, help="Target job title")
    parser.add_argument("--skills", type=str, default="", help="Comma-separated skills")
    parser.add_argument(
        "--push-neo4j",
        action="store_true",
        help="Load seed graph into Neo4j (needs NEO4J_* env vars)",
    )
    args = parser.parse_args()

    store = load_default_store()
    if args.push_neo4j:
        store.push_to_neo4j()

    if args.role:
        recommend(store, args.role, parse_skills(args.skills))
    else:
        interactive(store)


if __name__ == "__main__":
    main()
