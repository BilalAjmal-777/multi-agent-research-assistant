"""Pluggable LLM layer.

The pipeline runs end to end with no API key at all. The default is
DemoLLM, which does honest extractive work: it never writes a sentence
that is not grounded in a fetched source. A real LLM plugs in through
one environment variable and takes over the two jobs where generation
actually helps: writing sub-questions and drafting prose.

    GROQ_API_KEY   -> Groq (llama-3.1-8b-instant, free tier)
    OPENAI_API_KEY -> OpenAI (gpt-4o-mini)

Set one and get_llm() picks it up. Set neither and you get DemoLLM.
No key is ever read from a file and no key is ever printed in a log.
"""

import os

import requests


class BaseLLM:
    kind = "base"

    def generate(self, prompt, system="You are a careful research assistant."):
        raise NotImplementedError


class DemoLLM(BaseLLM):
    """Offline mode. generate() is never used to write claims.

    The agents branch on llm.kind: in demo mode they compose the brief
    extractively from fetched sources instead of asking for prose.
    generate() exists only so the interface is the same, and it says so.
    """

    kind = "demo"

    def generate(self, prompt, system="You are a careful research assistant."):
        return "[demo mode: no LLM configured, extractive synthesis is used instead]"


class _HttpChatLLM(BaseLLM):
    """Shared POST logic for OpenAI-compatible chat endpoints."""

    url = ""
    model = ""

    def __init__(self, api_key):
        self.api_key = api_key

    def generate(self, prompt, system="You are a careful research assistant."):
        resp = requests.post(
            self.url,
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


class GroqLLM(_HttpChatLLM):
    kind = "groq"
    url = "https://api.groq.com/openai/v1/chat/completions"
    model = "llama-3.1-8b-instant"


class OpenAILLM(_HttpChatLLM):
    kind = "openai"
    url = "https://api.openai.com/v1/chat/completions"
    model = "gpt-4o-mini"


def get_llm():
    """Pick the LLM. Real key wins, otherwise demo mode."""
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        return GroqLLM(groq_key)
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        return OpenAILLM(openai_key)
    return DemoLLM()


def describe(llm):
    if llm.kind == "demo":
        return "demo mode (no LLM key set, extractive synthesis)"
    if llm.kind == "groq":
        return "Groq llama-3.1-8b-instant"
    return "OpenAI gpt-4o-mini"
