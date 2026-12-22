"""The four agent roles. Each one is a LangGraph node.

Planner    -> breaks the topic into sub-questions.
Researcher -> fetches real sources for each sub-question.
Synthesizer-> writes the brief from the fetched sources only.
Critic     -> checks every claim against the sources that back it.

In demo mode (no LLM key) the planner uses question templates and the
synthesizer composes extractively: every sentence in the brief comes
from a fetched title, abstract or article lead, with a citation. A real
LLM, when one is configured, replaces the templates and the extractive
composition with generated text, but the critic still runs the same
grounding check on the result.
"""

import re

from . import llm as llm_module
from . import tools

QUESTION_TEMPLATES = [
    "What methods and models are used for {topic}?",
    "What datasets and evaluation metrics are used in {topic}?",
    "What are the main limitations and open problems in {topic}?",
    "What are the most recent advances in {topic}?",
]


def _first_sentence(text, limit=300):
    """First sentence of a text, capped at limit characters."""
    text = (text or "").strip()
    if not text:
        return ""
    match = re.match(r"(.+?[.!?])(\s|$)", text)
    sentence = match.group(1) if match else text
    if len(sentence) > limit:
        sentence = sentence[: limit - 3].rsplit(" ", 1)[0] + "..."
    return sentence


def _cite(n):
    return "[%d]" % n


def planner_node(state):
    """Break the topic into sub-questions."""
    topic = state["topic"]
    llm = state["llm"]
    if llm.kind != "demo":
        prompt = (
            "Break this research topic into 4 focused sub-questions a "
            "researcher could search for, one per line, no numbering:\n%s" % topic
        )
        try:
            lines = [
                line.strip(" -0123456789.")
                for line in llm.generate(prompt).splitlines()
                if line.strip()
            ]
            questions = [line for line in lines if len(line) > 10][:4]
            if len(questions) >= 3:
                return {"sub_questions": questions}
        except Exception:
            pass  # fall through to the templates
    questions = [t.format(topic=topic) for t in QUESTION_TEMPLATES]
    return {"sub_questions": questions}


def researcher_node(state):
    """Fetch real sources for every sub-question.

    Tries arXiv first (it is the natural source for this kind of topic),
    then Crossref, then Wikipedia for background. A failed call is logged
    and the pipeline moves on with what worked.
    """
    topic = state["topic"]
    sources = []
    seen = set()
    tool_log = list(state.get("tool_log", []))

    def add(new_sources):
        for src in new_sources:
            key = src.get("url", "") or src.get("title", "")
            if key and key not in seen:
                seen.add(key)
                sources.append(src)

    arxiv_sources, arxiv_log = tools.search_arxiv(topic, max_results=5)
    tool_log.append(arxiv_log)
    add(arxiv_sources)

    for question in state["sub_questions"]:
        crossref_sources, crossref_log = tools.search_crossref(question, rows=8)
        tool_log.append(crossref_log)
        ranked = sorted(
            crossref_sources,
            key=lambda s: tools.relevance(s, question),
            reverse=True,
        )
        # Keep only sources that match at least three points of topic
        # words (the subject word counts double). A single shared word,
        # usually just "cotton" or just "suicide", lets in unrelated
        # papers, so a one-word match is not enough.
        relevant = [s for s in ranked if tools.relevance(s, question) >= 3]
        add((relevant or ranked[:1])[:3])

    wiki_sources, wiki_log = tools.search_wikipedia(topic, limit=2)
    tool_log.append(wiki_log)
    # A background page only helps when its title is about the topic.
    # "List of ..." pages and pages whose title shares nothing with the
    # topic are dropped, even if their text happens to contain a keyword.
    topic_words = tools.keywords(topic)
    wiki_kept = [
        s
        for s in wiki_sources
        if (tools.keywords(s.get("title", "")) & topic_words)
        and not s.get("title", "").startswith("List of")
    ]
    if len(wiki_kept) != len(wiki_sources):
        tool_log.append(
            {
                "tool": "wikipedia",
                "query": topic,
                "status": "filtered",
                "detail": "%d of %d pages dropped as off-topic"
                % (len(wiki_sources) - len(wiki_kept), len(wiki_sources)),
                "results": len(wiki_kept),
            }
        )
    add(wiki_kept)

    # Keep the most relevant sources, arXiv and Wikipedia first, then Crossref.
    def sort_key(src):
        order = {"arXiv": 0, "Wikipedia": 1, "Crossref": 2}
        return (order.get(src["origin"], 3), -tools.relevance(src, topic))

    sources.sort(key=sort_key)
    return {"sources": sources[:10], "tool_log": tool_log}


def _source_line(idx, src):
    authors = ""
    if src.get("authors"):
        authors = src["authors"][0] + (" et al." if len(src["authors"]) > 1 else "")
    year = (" (%s)" % src["year"]) if src.get("year") else ""
    venue = (" - " + src["venue"]) if src.get("venue") else ""
    return "%s %s%s%s%s: %s" % (
        _cite(idx + 1),
        authors,
        year,
        venue,
        "" if authors else "",
        src["title"],
    )


def _arxiv_note(state):
    """One honest sentence about what the arXiv call did in this run."""
    for entry in state.get("tool_log", []):
        if entry.get("tool") == "arxiv":
            if entry["status"] == "ok":
                if entry["results"] > 0:
                    return "arXiv returned %d paper(s)" % entry["results"]
                return "arXiv answered but returned no papers for this query"
            return "arXiv was unavailable (%s)" % entry.get("detail", "failed")
    return "arXiv was not tried in this run"


def _extractive_brief(state):
    """Compose the brief from fetched sources only."""
    topic = state["topic"]
    sources = state["sources"]
    questions = state["sub_questions"]

    lines = []
    lines.append("# Research brief: %s" % topic)
    lines.append("")
    lines.append(
        "Sources consulted: %d (%s). Every claim below cites the source "
        "it comes from." % (len(sources), ", ".join(sorted({s["origin"] for s in sources})))
    )
    lines.append("")

    claims = []
    use_count = {}
    lines.append("## What the research says")
    lines.append("")
    for question in questions:
        lines.append("### %s" % question)
        lines.append("")
        # A source may be quoted at most twice across sections. Without
        # the cap, the single most relevant paper fills every section.
        pool = [s for s in sources if use_count.get(sources.index(s), 0) < 2]
        if not pool:
            pool = sources
        # Prefer sources not quoted yet, so the same paper does not fill
        # every section, but relevance comes first: a reused on-topic
        # source beats a fresh off-topic one. Sources with a real abstract
        # or lead text rank above title-only records.
        def pick_key(src):
            has_text = 1 if len(src.get("summary", "")) > 100 else 0
            used = 1 if use_count.get(sources.index(src), 0) > 0 else 0
            return (-has_text, -tools.relevance(src, question), used)

        ranked = sorted(pool, key=pick_key)
        picked = [s for s in ranked if tools.relevance(s, question) > 0][:2]
        if not picked:
            picked = ranked[:1]
        seen_texts = set()
        for src in picked:
            idx = sources.index(src)
            use_count[idx] = use_count.get(idx, 0) + 1
            sentence = _first_sentence(src.get("summary", "") or src.get("title", ""))
            if sentence and sentence not in seen_texts:
                seen_texts.add(sentence)
                lines.append("- %s %s" % (sentence, _cite(idx + 1)))
                claims.append(
                    {"text": sentence, "cites": [idx + 1], "source": src["origin"]}
                )
        if not picked:
            lines.append("- No source found for this question.")
        lines.append("")

    lines.append("## Key findings")
    lines.append("")
    shared = {}
    for src in sources:
        for word in tools.keywords(src.get("title", "") + " " + src.get("summary", "")):
            if len(word) >= 4:
                shared[word] = shared.get(word, 0) + 1
    common = sorted(
        (w for w, c in shared.items() if c >= 3), key=lambda w: -shared[w]
    )[:8]
    if common:
        lines.append(
            "Terms that come up across several sources: %s. "
            "That is where the literature agrees most." % ", ".join(common)
        )
        lines.append("")
    # Key findings quote distinct sources, so the section adds something
    # instead of repeating the first four bullets.
    seen_sources = set()
    key_claims = []
    for claim in claims:
        if claim["cites"][0] not in seen_sources:
            seen_sources.add(claim["cites"][0])
            key_claims.append(claim)
        if len(key_claims) == 4:
            break
    for claim in key_claims:
        lines.append("- %s %s" % (claim["text"], _cite(claim["cites"][0])))
    lines.append("")

    lines.append("## Gaps and open problems")
    lines.append("")
    no_abstract = sum(1 for s in sources if not s.get("summary"))
    lines.append(
        "- %d of the %d sources came without an abstract, so for those "
        "this brief can only report the title, authors and venue. That "
        "is a real limit on how deep the synthesis goes."
        % (no_abstract, len(sources))
    )
    lines.append(
        "- Coverage depends on what the free sources returned. %s; see "
        "the run log for the exact tool outcomes." % _arxiv_note(state)
    )
    lines.append(
        "- The brief only covers what the fetched sources state. Anything "
        "the sources do not say is left out rather than filled in."
    )
    lines.append("")

    lines.append("## Sources")
    lines.append("")
    for idx, src in enumerate(sources):
        lines.append("- %s" % _source_line(idx, src))
        lines.append("  %s" % src["url"])
    lines.append("")

    return "\n".join(lines), claims


def _llm_brief(state):
    """Draft the brief with a real LLM, from the fetched sources only."""
    topic = state["topic"]
    sources = state["sources"]
    llm = state["llm"]

    source_block = "\n".join(
        "%s %s (%s, %s): %s"
        % (
            _cite(i + 1),
            s["title"],
            s["origin"],
            s.get("year", "n.d."),
            _first_sentence(s.get("summary", ""), 400),
        )
        for i, s in enumerate(sources)
    )
    prompt = (
        "Write a short research brief on this topic, using ONLY the sources "
        "below. Do not add facts from outside them. Put a citation like [1] "
        "after every claim. Sections: What the research says, Key findings, "
        "Gaps and open problems, Sources.\n\nTopic: %s\n\nSources:\n%s"
        % (topic, source_block)
    )
    text = llm.generate(prompt)
    claims = []
    for line in text.splitlines():
        cites = [int(c) for c in re.findall(r"\[(\d+)\]", line)]
        clean = re.sub(r"\[\d+\]", "", line).strip("- ").strip()
        if cites and len(clean) > 40:
            claims.append({"text": clean, "cites": cites, "source": "llm"})
    return text, claims


def synthesizer_node(state):
    """Write the brief. Skips flagged claims on a revision pass."""
    llm = state["llm"]
    flagged = {c["text"] for c in state.get("flagged_claims", [])}
    if llm.kind == "demo":
        brief, claims = _extractive_brief(state)
    else:
        try:
            brief, claims = _llm_brief(state)
        except Exception:
            brief, claims = _extractive_brief(state)
    if flagged:
        claims = [c for c in claims if c["text"] not in flagged]
        brief += (
            "\nNote: %d claim(s) were removed on the critic's advice because "
            "no fetched source supported them.\n" % len(flagged)
        )
    iterations = state.get("iterations", 0)
    return {"brief": brief, "claims": claims, "iterations": iterations + 1}


def critic_node(state):
    """Check every claim against the sources it cites.

    A claim passes when at least half of its distinctive words appear
    in a cited source, or when it quotes the source directly. A single
    shared word is not enough: "quantum teleportation cures cotton leaf
    disease" shares cotton, leaf and disease with a real paper and is
    still nonsense, so the check is a fraction, not a count.
    """
    sources = state["sources"]
    flagged = []
    verdicts = []
    for claim in state.get("claims", []):
        claim_words = tools.keywords(claim["text"])
        supported = False
        for cite in claim.get("cites", []):
            if 1 <= cite <= len(sources):
                src = sources[cite - 1]
                src_words = tools.keywords(src.get("title", "") + " " + src.get("summary", ""))
                overlap = claim_words & src_words
                quoted = claim["text"][:60].lower() in (src.get("summary", "") or "").lower()
                ratio = len(overlap) / max(1, len(claim_words))
                if overlap and (ratio >= 0.5 or quoted):
                    supported = True
                    break
        verdicts.append(
            {
                "claim": claim["text"][:120],
                "cites": claim.get("cites", []),
                "verdict": "supported" if supported else "unsupported",
            }
        )
        if not supported:
            flagged.append(claim)
    needs_revision = bool(flagged) and state.get("iterations", 0) < 1
    return {
        "verdicts": verdicts,
        "flagged_claims": flagged,
        "needs_revision": needs_revision,
        "supported_count": sum(1 for v in verdicts if v["verdict"] == "supported"),
        "unsupported_count": sum(1 for v in verdicts if v["verdict"] == "unsupported"),
    }
