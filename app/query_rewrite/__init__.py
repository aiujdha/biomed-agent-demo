"""Query rewrite: produce one or more reformulations of a user question.

Strategies:
- standalone: rule-based, strip pronouns/anaphora and append the topic context
- step_back: LLM-generated, a more abstract formulation of the question
- hyde: LLM-generated hypothetical answer, used as the retrieval query

Each variant carries a weight used when fusing retrieval results across variants.
"""

from app.query_rewrite.rewriter import QueryRewriter, RewriteVariant

__all__ = ["QueryRewriter", "RewriteVariant"]
