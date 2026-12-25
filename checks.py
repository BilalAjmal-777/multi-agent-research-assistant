"""Verification: re-runs the pipeline from scratch and checks the result.

Run:  .venv/bin/python checks.py

Every check prints PASS or FAIL. Exit code is 0 only when all pass.
The results are also written to VERIFICATION.md.

The checks use demo mode on purpose (API keys are cleared first), so
they verify the offline path that anyone can reproduce. Live sources
are hit for real: Crossref and Wikipedia must answer, and the arXiv
attempt must return a recorded outcome instead of crashing.
"""

import os
import re
import sys

# Demo mode on purpose: the checks must pass with no API key.
os.environ.pop("GROQ_API_KEY", None)
os.environ.pop("OPENAI_API_KEY", None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import agents, graph as graph_module
from src import llm as llm_module
from src import tools

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print("%s %s%s" % ("PASS" if ok else "FAIL", name, (" - " + detail) if detail else ""))


def main():
    project = os.path.dirname(os.path.abspath(__file__))

    # 1. LangGraph imports and the graph builds.
    try:
        graph_module.build_graph()
        check("langgraph graph builds", True)
    except Exception as exc:
        check("langgraph graph builds", False, str(exc))

    # 2. No key means demo mode.
    llm = llm_module.get_llm()
    check("demo mode with no API key", llm.kind == "demo", llm_module.describe(llm))

    # 3. Crossref returns real papers with DOIs.
    try:
        sources, log = tools.search_crossref("cotton leaf disease detection", rows=5)
        has_doi = any(s["url"].startswith("https://doi.org/") for s in sources)
        check(
            "crossref returns real papers",
            len(sources) >= 1 and has_doi,
            "%d sources" % len(sources),
        )
    except Exception as exc:
        check("crossref returns real papers", False, str(exc))

    # 4. Wikipedia returns a real article.
    try:
        sources, log = tools.search_wikipedia("suicide prevention", limit=1)
        check(
            "wikipedia returns a real article",
            len(sources) >= 1 and len(sources[0].get("summary", "")) > 100,
            sources[0]["title"] if sources else "none",
        )
    except Exception as exc:
        check("wikipedia returns a real article", False, str(exc))

    # 5. arXiv attempt returns a recorded outcome, never a crash.
    try:
        sources, log = tools.search_arxiv("suicide risk detection", max_results=2)
        check(
            "arxiv attempt is recorded honestly",
            log["status"] in ("ok", "failed") and "results" in log,
            "%s: %s" % (log["status"], log.get("detail", "")),
        )
    except Exception as exc:
        check("arxiv attempt is recorded honestly", False, str(exc))

    # 6. The critic flags a planted unsupported claim.
    fake_state = {
        "sources": [
            {
                "origin": "Crossref",
                "title": "Cotton leaf disease detection using deep learning",
                "authors": ["A. Test"],
                "year": "2024",
                "url": "https://doi.org/10.0000/test",
                "summary": "Deep learning models classify cotton leaf disease from images.",
            }
        ],
        "claims": [
            {
                "text": "Quantum teleportation cures cotton leaf disease overnight.",
                "cites": [1],
                "source": "Crossref",
            }
        ],
        "iterations": 0,
    }
    try:
        verdict = agents.critic_node(fake_state)
        check(
            "critic flags an unsupported claim",
            verdict["unsupported_count"] == 1 and verdict["needs_revision"] is True,
            "%d unsupported" % verdict["unsupported_count"],
        )
    except Exception as exc:
        check("critic flags an unsupported claim", False, str(exc))

    # 7. The critic passes a claim grounded in its cited source.
    grounded_state = dict(fake_state)
    grounded_state["claims"] = [
        {
            "text": "Deep learning models classify cotton leaf disease from images.",
            "cites": [1],
            "source": "Crossref",
        }
    ]
    try:
        verdict = agents.critic_node(grounded_state)
        check(
            "critic passes a grounded claim",
            verdict["supported_count"] == 1 and verdict["unsupported_count"] == 0,
            "%d supported" % verdict["supported_count"],
        )
    except Exception as exc:
        check("critic passes a grounded claim", False, str(exc))

    # 8. Full graph run end to end on a small topic.
    try:
        result = graph_module.run(
            "cotton leaf disease detection with deep learning", llm_module.DemoLLM()
        )
        brief = result.get("brief", "")
        sources = result.get("sources", [])
        body_cites = {int(n) for n in re.findall(r"\[(\d+)\]", brief.split("## Sources")[0])}
        ok = (
            len(sources) >= 3
            and "## Sources" in brief
            and body_cites
            and max(body_cites) <= len(sources)
            and result.get("unsupported_count", 99) == 0
        )
        check(
            "full graph run end to end",
            ok,
            "%d sources, %d supported, %d unsupported"
            % (
                len(sources),
                result.get("supported_count", 0),
                result.get("unsupported_count", 0),
            ),
        )
    except Exception as exc:
        check("full graph run end to end", False, str(exc))

    # 9. Every claim in the final brief carries a citation.
    try:
        result = graph_module.run(
            "suicide risk detection from social media text", llm_module.DemoLLM()
        )
        claims = result.get("claims", [])
        ok = len(claims) >= 3 and all(c.get("cites") for c in claims)
        check(
            "every claim carries a citation",
            ok,
            "%d claims" % len(claims),
        )
    except Exception as exc:
        check("every claim carries a citation", False, str(exc))

    # 10. README exists, has the required sections, no em dash.
    readme_path = os.path.join(project, "README.md")
    try:
        readme = open(readme_path, encoding="utf-8").read()
        required = [
            "## What this project does",
            "## The dataset",
            "## What I built",
            "## One thing the data taught me",
            "## Decisions I made",
            "## Limitations",
            "## What I learned",
            "## Files",
        ]
        missing = [s for s in required if s not in readme]
        check(
            "README has all sections and no em dash",
            not missing and "\u2014" not in readme and "\u2013" not in readme,
            ("missing: " + ", ".join(missing)) if missing else "ok",
        )
    except Exception as exc:
        check("README has all sections and no em dash", False, str(exc))

    # 11. Demo script exists.
    demo_path = os.path.join(project, "DEMO_SCRIPT.md")
    check(
        "demo script exists",
        os.path.exists(demo_path) and os.path.getsize(demo_path) > 500,
    )

    # 12. requirements.txt lists langgraph.
    req_path = os.path.join(project, "requirements.txt")
    try:
        reqs = open(req_path, encoding="utf-8").read()
        check("requirements list langgraph", "langgraph" in reqs)
    except Exception as exc:
        check("requirements list langgraph", False, str(exc))

    # 13. Both sample briefs exist and are non-empty.
    briefs_dir = os.path.join(project, "briefs")
    expected = [
        "suicide-risk-detection-from-social-media-text.md",
        "cotton-leaf-disease-detection-with-deep-learning.md",
    ]
    try:
        missing = [
            name
            for name in expected
            if not os.path.exists(os.path.join(briefs_dir, name))
            or os.path.getsize(os.path.join(briefs_dir, name)) < 1000
        ]
        check(
            "both sample briefs exist",
            not missing,
            ("missing: " + ", ".join(missing)) if missing else "ok",
        )
    except Exception as exc:
        check("both sample briefs exist", False, str(exc))

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print("\n%d/%d checks passed" % (passed, total))

    lines = ["# Verification", "", "Run: `.venv/bin/python checks.py`", ""]
    for name, ok, detail in RESULTS:
        lines.append("- %s %s%s" % ("PASS" if ok else "FAIL", name, (" - " + detail) if detail else ""))
    lines.append("")
    lines.append("**Result: %d/%d checks passed.**" % (passed, total))
    with open(os.path.join(project, "VERIFICATION.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
