"""Tool layer: free, keyless web sources.

Every function returns a list of source dicts plus a tool log entry that
records what was attempted and what actually came back. Nothing here
invents a result: a failed call is reported as a failure, never papered
over with a fake source.

Working sources in this environment (checked 30 Nov 2026):
  - Crossref (api.crossref.org): works, real papers with DOIs.
  - Wikipedia (en.wikipedia.org/w/api.php): works, background articles.
  - arXiv API (export.arxiv.org): rate limited from this shared network
    right now ("Rate exceeded"), both the API and the web search page.
    The function still tries it with backoff and records the outcome,
    then the researcher falls back to Crossref.

A real LLM is never needed to call these tools.
"""

import re
import time
import xml.etree.ElementTree as ET

import requests

HEADERS = {"User-Agent": "ResearchAssistant/1.0 (portfolio project; mailto:bilalajmal626@gmail.com)"}
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def _get_json(url, params=None, timeout=25, tries=2):
    """GET JSON with one retry. Returns (data, error)."""
    last_error = None
    for attempt in range(tries):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp.json(), None
            last_error = "HTTP %s" % resp.status_code
            if resp.status_code == 429:
                time.sleep(5)
        except Exception as exc:  # network error, timeout, bad JSON
            last_error = str(exc)
            time.sleep(2)
    return None, last_error


def _get_text(url, params=None, timeout=25, tries=2):
    """GET text with one retry. Returns (text, error)."""
    last_error = None
    for attempt in range(tries):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp.text, None
            last_error = "HTTP %s" % resp.status_code
            if resp.status_code == 429:
                time.sleep(5)
        except Exception as exc:
            last_error = str(exc)
            time.sleep(2)
    return None, last_error


def _clean(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def search_arxiv(query, max_results=5):
    """Query the arXiv API. Returns (sources, log_entry).

    The query is built from the topic's first three keywords with AND,
    not as one exact phrase: an exact-phrase search returns nothing for
    most topics.
    """
    url = "https://export.arxiv.org/api/query"
    terms = ordered_keywords(query)[:3]
    search = " AND ".join("all:%s" % term for term in terms) if terms else 'all:"%s"' % query
    params = {
        "search_query": search,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    text, error = _get_text(url, params=params)
    if error is not None:
        return [], {
            "tool": "arxiv",
            "query": query,
            "status": "failed",
            "detail": error,
            "results": 0,
        }
    if text is None or "Rate exceeded" in text:
        return [], {
            "tool": "arxiv",
            "query": query,
            "status": "failed",
            "detail": "arXiv rate limit ('Rate exceeded')",
            "results": 0,
        }
    sources = []
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        return [], {
            "tool": "arxiv",
            "query": query,
            "status": "failed",
            "detail": "bad XML: %s" % exc,
            "results": 0,
        }
    for entry in root.findall("atom:entry", ATOM_NS):
        title = _clean(entry.findtext("atom:title", "", ATOM_NS))
        summary = _clean(entry.findtext("atom:summary", "", ATOM_NS))
        link = entry.findtext("atom:id", "", ATOM_NS).strip()
        year = ""
        published = entry.findtext("atom:published", "", ATOM_NS)
        if published:
            year = published[:4]
        authors = [
            _clean(a.findtext("atom:name", "", ATOM_NS))
            for a in entry.findall("atom:author", ATOM_NS)
        ]
        sources.append(
            {
                "origin": "arXiv",
                "title": title,
                "authors": authors,
                "year": year,
                "url": link,
                "summary": summary,
            }
        )
    return sources, {
        "tool": "arxiv",
        "query": query,
        "status": "ok",
        "detail": "",
        "results": len(sources),
    }


def search_crossref(query, rows=8):
    """Query Crossref for published works. Returns (sources, log_entry)."""
    url = "https://api.crossref.org/works"
    params = {
        "query": query,
        "rows": rows,
        "select": "DOI,title,author,published,URL,abstract,container-title,type",
    }
    data, error = _get_json(url, params=params)
    if error is not None or data is None:
        return [], {
            "tool": "crossref",
            "query": query,
            "status": "failed",
            "detail": error or "no data",
            "results": 0,
        }
    sources = []
    for item in data.get("message", {}).get("items", []):
        title = _clean(" ".join(item.get("title", [])))
        if not title:
            continue
        doi = item.get("DOI", "")
        authors = []
        for author in item.get("author", [])[:4]:
            name = " ".join(
                part
                for part in (author.get("given", ""), author.get("family", ""))
                if part
            )
            if name:
                authors.append(name)
        year = ""
        published = item.get("published", {}).get("date-parts", [[]])
        if published and published[0]:
            year = str(published[0][0])
        venue = _clean(" ".join(item.get("container-title", [])))
        sources.append(
            {
                "origin": "Crossref",
                "title": title,
                "authors": authors,
                "year": year,
                "url": ("https://doi.org/" + doi) if doi else item.get("URL", ""),
                "summary": _clean(item.get("abstract", "")),
                "venue": venue,
                "kind": item.get("type", ""),
            }
        )
    return sources, {
        "tool": "crossref",
        "query": query,
        "status": "ok",
        "detail": "",
        "results": len(sources),
    }


def search_wikipedia(query, limit=2):
    """Search Wikipedia and fetch the lead section of the top pages."""
    search_url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": limit,
    }
    data, error = _get_json(search_url, params=params)
    if error is not None or data is None:
        return [], {
            "tool": "wikipedia",
            "query": query,
            "status": "failed",
            "detail": error or "no data",
            "results": 0,
        }
    sources = []
    for hit in data.get("query", {}).get("search", []):
        title = hit.get("title", "")
        extract_params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": True,
            "exintro": True,
            "titles": title,
            "format": "json",
        }
        page_data, page_error = _get_json(search_url, params=extract_params)
        summary = ""
        if page_error is None and page_data is not None:
            pages = page_data.get("query", {}).get("pages", {})
            for page in pages.values():
                summary = _clean(page.get("extract", ""))[:1200]
        sources.append(
            {
                "origin": "Wikipedia",
                "title": title,
                "authors": [],
                "year": "",
                "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                "summary": summary,
            }
        )
    return sources, {
        "tool": "wikipedia",
        "query": query,
        "status": "ok",
        "detail": "",
        "results": len(sources),
    }


STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was",
    "were", "has", "have", "been", "using", "used", "based", "also",
    "which", "their", "into", "more", "than", "our", "its", "can",
    "other", "caused", "new", "one", "two", "three", "first", "review",
    "analysis", "system", "data", "performance", "accuracy", "study",
    "research", "paper", "results", "method", "approach", "model",
}


def keywords(text):
    """Lowercase word tokens minus stopwords, for relevance scoring."""
    words = re.findall(r"[a-z][a-z\-]{2,}", (text or "").lower())
    return {w for w in words if w not in STOPWORDS}


def ordered_keywords(text):
    """Keywords in first-appearance order, for weighting the head word."""
    seen = []
    for word in re.findall(r"[a-z][a-z\-]{2,}", (text or "").lower()):
        if word not in STOPWORDS and word not in seen:
            seen.append(word)
    return seen


def relevance(source, query):
    """Keyword overlap between query and source.

    The first keyword of the query is the topic's subject (cotton,
    suicide), so it counts double. Without that, a paper about banana
    leaf disease scores the same as one about cotton leaf disease.
    """
    query_words = ordered_keywords(query)
    if not query_words:
        return 0
    haystack = keywords(source.get("title", "") + " " + source.get("summary", ""))
    score = 0
    for i, word in enumerate(query_words):
        if word in haystack:
            score += 2 if i == 0 else 1
    return score
