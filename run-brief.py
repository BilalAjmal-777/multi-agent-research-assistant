"""Run the multi-agent research assistant for one topic.

Usage:
    python run-brief.py --topic "suicide risk detection from social media text"
    python run-brief.py --topic "cotton leaf disease detection with deep learning" --out briefs

Writes the brief to <out>/<slug>.md and a run log to runs/<slug>.json.
Set GROQ_API_KEY to use a real LLM; without it the pipeline runs in
demo mode (extractive synthesis over the real fetched sources).
"""

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import graph as graph_module
from src import llm as llm_module


def slugify(topic):
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")
    return slug[:60] or "brief"


def main():
    parser = argparse.ArgumentParser(description="Multi-agent research assistant")
    parser.add_argument("--topic", required=True, help="Research topic")
    parser.add_argument("--out", default="briefs", help="Folder for the brief")
    args = parser.parse_args()

    llm = llm_module.get_llm()
    print("LLM mode: %s" % llm_module.describe(llm))
    print("Topic: %s" % args.topic)

    started = time.time()
    result = graph_module.run(args.topic, llm)
    elapsed = round(time.time() - started, 1)

    brief = result.get("brief", "")
    sources = result.get("sources", [])
    verdicts = result.get("verdicts", [])

    os.makedirs(args.out, exist_ok=True)
    os.makedirs("runs", exist_ok=True)
    slug = slugify(args.topic)
    brief_path = os.path.join(args.out, slug + ".md")
    with open(brief_path, "w", encoding="utf-8") as f:
        f.write(brief)

    log = {
        "topic": args.topic,
        "llm_mode": llm_module.describe(llm),
        "elapsed_seconds": elapsed,
        "sub_questions": result.get("sub_questions", []),
        "sources": sources,
        "tool_log": result.get("tool_log", []),
        "supported_claims": result.get("supported_count", 0),
        "unsupported_claims": result.get("unsupported_count", 0),
        "iterations": result.get("iterations", 0),
        "verdicts": verdicts,
        "brief_path": brief_path,
    }
    log_path = os.path.join("runs", slug + ".json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    print("Sub-questions: %d" % len(result.get("sub_questions", [])))
    for entry in result.get("tool_log", []):
        print(
            "  tool %-10s %-8s %s"
            % (entry["tool"], entry["status"], entry.get("detail", ""))
        )
    print("Sources kept: %d" % len(sources))
    print(
        "Critic: %d supported, %d unsupported"
        % (result.get("supported_count", 0), result.get("unsupported_count", 0))
    )
    print("Brief: %s (%d chars, %.1fs)" % (brief_path, len(brief), elapsed))
    print("Run log: %s" % log_path)


if __name__ == "__main__":
    main()
