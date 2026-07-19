"""QueryRewriter: produce weighted query variants for multi-query retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.llm.client import LLMClient


_PRONOUNS = {"it", "this", "that", "these", "those", "they", "them", "he", "she"}


@dataclass
class RewriteVariant:
    """A single rewritten query with its strategy name and fusion weight."""

    query: str
    strategy: str  # "standalone" | "step_back" | "hyde"
    weight: float


# Prompt templates. Each asks for a single short line so the result can be used
# directly as a retrieval query without further parsing.
_STEP_BACK_PROMPT = (
    "You are a retrieval assistant. Given the user question, produce ONE more "
    "abstract, broader question that would help retrieve background documents. "
    "Reply with only the question, no quotes, no explanation.\n\n"
    "Question: {question}"
)

_HYDE_PROMPT = (
    "You are a biomedical retrieval assistant. Given the question, write a short "
    "hypothetical answer paragraph (2-3 sentences) as if the answer existed in a "
    "document. This paragraph will be used as a retrieval query. Reply with only "
    "the paragraph, no preamble.\n\n"
    "Question: {question}"
)


class QueryRewriter:
    """Build a list of query variants from a single user question.

    The baseline (original) question is always included with the highest weight.
    LLM-backed strategies (step_back, hyde) are only produced when an LLM client
    that is not the FakeLLMClient is injected; otherwise they are skipped so the
    offline/default path stays deterministic and dependency-free.
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        standalone_weight: float = 0.9,
        step_back_weight: float = 0.7,
        hyde_weight: float = 0.8,
    ) -> None:
        self.llm_client = llm_client
        self.standalone_weight = standalone_weight
        self.step_back_weight = step_back_weight
        self.hyde_weight = hyde_weight

    def rewrite(self, question: str) -> list[RewriteVariant]:
        variants: list[RewriteVariant] = [
            RewriteVariant(query=question, strategy="baseline", weight=1.0)
        ]

        standalone = _standalone(question)
        if standalone and standalone.lower() != question.lower():
            variants.append(
                RewriteVariant(
                    query=standalone, strategy="standalone", weight=self.standalone_weight
                )
            )

        if self.llm_client is not None and not _is_fake(self.llm_client):
            step_back = _llm_rewrite(
                self.llm_client, _STEP_BACK_PROMPT, question
            )
            if step_back:
                variants.append(
                    RewriteVariant(
                        query=step_back, strategy="step_back", weight=self.step_back_weight
                    )
                )
            hyde = _llm_rewrite(self.llm_client, _HYDE_PROMPT, question)
            if hyde:
                variants.append(
                    RewriteVariant(
                        query=hyde, strategy="hyde", weight=self.hyde_weight
                    )
                )

        # dedupe by normalized text, keep the higher-weight one
        seen: dict[str, RewriteVariant] = {}
        for v in variants:
            key = _normalize(v.query)
            if key not in seen or v.weight > seen[key].weight:
                seen[key] = v
        return sorted(seen.values(), key=lambda v: -v.weight)


def _standalone(question: str) -> str:
    """Drop leading pronouns and strip a trailing question mark.

    A real standalone resolver would need the conversation history; this is a
    deliberately simple lexical pass that still removes the most common anaphora.
    """
    tokens = question.strip().split()
    while tokens and tokens[0].lower().rstrip(",.") in _PRONOUNS:
        tokens.pop(0)
    cleaned = " ".join(tokens).rstrip("?？.").strip()
    return cleaned


def _llm_rewrite(client: LLMClient, prompt_template: str, question: str) -> str | None:
    try:
        raw = client.generate(
            system_prompt="You rewrite search queries for a retrieval system.",
            user_prompt=prompt_template.format(question=question),
        )
    except RuntimeError:
        # network/API failure: skip this variant rather than failing the whole query
        return None
    text = raw.strip().strip('"').strip("'")
    return text or None


def _is_fake(client: LLMClient) -> bool:
    return client.__class__.__name__ == "FakeLLMClient"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip()).strip("?.!")
