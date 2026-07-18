"""Tests for the agent trace tree and the retrieval quality feedback loop."""

from app.agent.report_workflow import ReportWorkflow, _build_trace_tree
from app.agent.tools import assess_retrieval_quality, rewrite_query
from app.schemas.agent import AgentStep
from app.schemas.query import SourceChunk


def _source(score: float | None, document_id: str = "lit_x") -> SourceChunk:
    return SourceChunk(
        document_id=document_id,
        source=f"{document_id}.md",
        chunk_index=0,
        score=score,
        text="some chunk text",
    )


class TestTraceTree:
    def test_single_chain(self) -> None:
        steps = [
            AgentStep(name="retrieve_documents", status="success", summary="a"),
            AgentStep(name="extract_trial_fields", status="success", summary="b"),
            AgentStep(name="summarize_findings", status="success", summary="c"),
        ]
        tree = _build_trace_tree(steps)
        # left-nested: retrieve -> extract -> summarize
        assert tree.step == "retrieve_documents"
        assert len(tree.children) == 1
        assert tree.children[0].step == "extract_trial_fields"
        assert tree.children[0].children[0].step == "summarize_findings"

    def test_empty_steps(self) -> None:
        tree = _build_trace_tree([])
        assert tree.step == "root"

    def test_single_step_has_no_children(self) -> None:
        tree = _build_trace_tree(
            [AgentStep(name="only", status="success", summary="x")]
        )
        assert tree.step == "only"
        assert tree.children == []

    def test_status_propagated(self) -> None:
        steps = [
            AgentStep(name="ok", status="success", summary=""),
            AgentStep(name="bad", status="failed", summary=""),
        ]
        tree = _build_trace_tree(steps)
        assert tree.status == "success"
        assert tree.children[0].status == "failed"


class TestRetrievalQuality:
    def test_empty_is_ok(self) -> None:
        # empty results are NOT a quality signal — rewriting won't help
        ok, reason = assess_retrieval_quality([])
        assert ok is True
        assert "no sources" in reason

    def test_low_score_triggers_rewrite(self) -> None:
        ok, reason = assess_retrieval_quality([_source(0.01)])
        assert ok is False
        assert "too low" in reason

    def test_good_score_passes(self) -> None:
        ok, _ = assess_retrieval_quality([_source(0.5)])
        assert ok is True


class TestRewriteQuery:
    def test_strips_question_mark(self) -> None:
        out = rewrite_query("what is ADC?", "test")
        assert out.endswith("clinical trial phase endpoint")
        assert "?" not in out

    def test_appends_domain_cue(self) -> None:
        out = rewrite_query("ADC trial", "low score")
        assert "clinical trial phase endpoint" in out


class TestReplanLoop:
    def test_low_quality_triggers_retry(self) -> None:
        call_count = {"n": 0}

        class LowScoreThenOkQueryService:
            def retrieve_sources(self, question: str, top_k: int) -> list[SourceChunk]:
                call_count["n"] += 1
                # first call: low score; second call (after rewrite): good score
                if call_count["n"] == 1:
                    return [_source(0.01)]
                return [_source(0.5)]

        class SkippedExtraction:
            def extract_trial(self, document_id: str):
                return None

        wf = ReportWorkflow(
            query_service=LowScoreThenOkQueryService(),  # type: ignore[arg-type]
            extraction_service=SkippedExtraction(),  # type: ignore[arg-type]
            replan_max_retries=1,
        )
        result = wf.run(topic="ADC trial")

        # retrieve called twice (initial + 1 retry)
        assert call_count["n"] == 2
        # the retry produced a higher-score source that survived
        assert result.sources == ["lit_x.md#0"]
        # a skipped "quality low, rewrote" step is recorded
        summaries = " ".join(s.summary for s in result.steps)
        assert "rewrote query" in summaries.lower() or "quality low" in summaries.lower()

    def test_no_retry_when_empty(self) -> None:
        # empty retrieval must NOT trigger a rewrite retry
        call_count = {"n": 0}

        class EmptyQueryService:
            def retrieve_sources(self, question: str, top_k: int) -> list[SourceChunk]:
                call_count["n"] += 1
                return []

        class SkippedExtraction:
            def extract_trial(self, document_id: str):
                return None

        wf = ReportWorkflow(
            query_service=EmptyQueryService(),  # type: ignore[arg-type]
            extraction_service=SkippedExtraction(),  # type: ignore[arg-type]
            replan_max_retries=1,
        )
        wf.run(topic="nothing in the index")
        assert call_count["n"] == 1, "empty retrieval must not retry"

    def test_trace_tree_present_in_response(self) -> None:
        class GoodQueryService:
            def retrieve_sources(self, question: str, top_k: int) -> list[SourceChunk]:
                return [_source(0.9)]

        class SkippedExtraction:
            def extract_trial(self, document_id: str):
                return None

        wf = ReportWorkflow(
            query_service=GoodQueryService(),  # type: ignore[arg-type]
            extraction_service=SkippedExtraction(),  # type: ignore[arg-type]
        )
        result = wf.run(topic="ADC trial")
        assert result.trace_tree is not None
        assert result.trace_tree.step == "retrieve_documents"
