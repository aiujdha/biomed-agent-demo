from app.extraction.schemas import ClinicalTrialExtraction
from app.schemas.query import SourceChunk
from app.services.extraction_service import ExtractionService
from app.services.query_service import QueryService


def retrieve_documents(query_service: QueryService, topic: str) -> list[SourceChunk]:
    return query_service.retrieve_sources(question=topic, top_k=3)


def extract_trial_fields(
    extraction_service: ExtractionService,
    document_id: str,
) -> ClinicalTrialExtraction:
    return extraction_service.extract_trial(document_id=document_id)


def summarize_findings(
    topic: str,
    sources: list[SourceChunk],
    trial_extraction: ClinicalTrialExtraction | None = None,
) -> str:
    if not sources:
        return f"No supporting sources were found for: {topic}"
    joined_sources = ", ".join(f"{item.source}#{item.chunk_index}" for item in sources)
    summary = f"Summary for {topic}. Supporting sources: {joined_sources}."
    if trial_extraction:
        summary += (
            f" Extracted trial design: phase {trial_extraction.phase}; "
            f"primary endpoint: {trial_extraction.primary_endpoint}; "
            f"sample size: {trial_extraction.sample_size}."
        )
    return summary


def assess_retrieval_quality(sources: list[SourceChunk]) -> tuple[bool, str]:
    """Decide whether the retrieved sources are good enough to proceed.

    Returns (ok, reason). ok=False triggers a query rewrite + re-retrieval.
    Empty results are treated as ok=True here: if the corpus has nothing for
    the topic, rewriting the query won't conjure new documents, so we let the
    downstream extract/summarize nodes handle the empty case (skipped). The
    feedback loop only fires when there ARE candidates but their best score is
    too low to be trustworthy.
    """
    if not sources:
        return True, "no sources retrieved"
    scored = [s for s in sources if s.score is not None]
    if not scored:
        return True, "sources have no score"
    top = max(s.score for s in scored)
    if top < 0.05:
        return False, f"top score too low ({top:.3f})"
    return True, f"top score {top:.3f}"


def rewrite_query(topic: str, reason: str) -> str:
    """Produce a broader reformulation of the topic for a retry.

    Rule-based for now (drops trailing question words, appends domain cues).
    A later PR can swap this for an LLM-backed rewrite without changing the
    call site.
    """
    cleaned = topic.strip().rstrip("?？")
    # add a generic biomedical cue to broaden lexical coverage on retry
    return f"{cleaned} clinical trial phase endpoint"

