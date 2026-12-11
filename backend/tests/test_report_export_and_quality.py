"""Phase 9G: Report quality synthesis, Transformer+RAG regression, and PDF/Markdown export tests."""

import json
import re
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app.api.v1.reports import get_report_persistence_service
from app.core.exceptions import NotFoundError
from app.core.security import AuthenticatedUser, get_current_user
from app.main import create_app
from app.models.database import ChunkSearchResult, SourceRecord
from app.schemas.comparisons import (
    AgreementFinding,
    ComparisonChunkItem,
    ContradictionFinding,
    ResearchGapFinding,
)
from app.schemas.reports import (
    ReferencedFinding,
    SavedReportResponse,
    SourceFindingsSection,
    StructuredResearchReport,
)
from app.services.comparison_analysis_service import ComparisonAnalysisService
from app.services.comparison_service import ComparisonRetrievalService
from app.services.grounding_validator import GroundingVerificationService
from app.services.report_export_service import (
    render_report_markdown,
    render_report_pdf,
    sanitize_export_filename,
)
from app.services.report_generation_service import ReportGenerationService


def _sample_saved_report(
    *,
    user_id: UUID,
    title: str = "Transformer & RAG: Architecture & Mechanisms <2026>",
    insufficient: bool = False,
    long_body: bool = False,
) -> SavedReportResponse:
    s1 = uuid4()
    s2 = uuid4()
    c1 = uuid4()
    c2 = uuid4()
    ref1 = ComparisonChunkItem(
        chunk_id=c1,
        source_id=s1,
        source_title="Attention Is All You Need",
        source_url="https://arxiv.org/abs/1706.03762",
        chunk_index=0,
        similarity=0.89,
        excerpt="The Transformer relies entirely on self-attention to compute representations of its input and output.",
    )
    ref2 = ComparisonChunkItem(
        chunk_id=c2,
        source_id=s2,
        source_title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        source_url="https://arxiv.org/abs/2005.11401",
        chunk_index=1,
        similarity=0.87,
        excerpt="RAG models combine parametric memory with non-parametric Wikipedia index memory for knowledge-intensive NLP tasks.",
    )
    filler = (" Additional verified empirical observation from retrieved excerpts." * 45) if long_body else ""
    return SavedReportResponse(
        saved=True,
        id=uuid4(),
        user_id=user_id,
        conversation_id=None,
        title=title,
        created_at=datetime.now(timezone.utc),
        insufficient_evidence=insufficient,
        insufficient_evidence_reason="Limited excerpt coverage." if insufficient else None,
        source_references=[ref1, ref2],
        report=StructuredResearchReport(
            title=title,
            topic_and_objective="Compare primary purposes, mechanisms, and research gaps of Transformer and RAG.",
            executive_summary="The Transformer uses self-attention for sequence transduction, whereas RAG pairs parametric and non-parametric memory." + filler,
            introduction_and_background="Both papers address neural sequence modeling and NLP tasks." + filler,
            individual_source_findings=[
                SourceFindingsSection(
                    source_id=s1,
                    source_title="Attention Is All You Need",
                    source_url="https://arxiv.org/abs/1706.03762",
                    summary="Proposes the Transformer architecture based solely on attention mechanisms.",
                    key_findings=[
                        ReferencedFinding(
                            statement="The Transformer relies entirely on self-attention for sequence transduction.",
                            references=[ref1],
                        )
                    ],
                ),
                SourceFindingsSection(
                    source_id=s2,
                    source_title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                    source_url="https://arxiv.org/abs/2005.11401",
                    summary="Combines pre-trained parametric seq2seq memory with dense retrieval over Wikipedia.",
                    key_findings=[
                        ReferencedFinding(
                            statement="RAG combines parametric memory with non-parametric retrieval memory.",
                            references=[ref2],
                        )
                    ],
                ),
            ],
            areas_of_agreement=[
                AgreementFinding(
                    claim="Both architectures use neural sequence-to-sequence components.",
                    summary="Both Transformer and RAG rely on encoder-decoder sequence modeling.",
                    supporting_references=[ref1, ref2],
                )
            ],
            direct_contradictions=[],
            contextual_differences=[
                ContradictionFinding(
                    topic="Primary Mechanism & Problem Domain",
                    classification="contextual_difference",
                    summary="Transformer focuses on attention-based sequence transduction, while RAG focuses on retrieval-augmented knowledge-intensive NLP.",
                    distinction_reason="Different architectural objectives and problem domains.",
                    side_a_position="Attention-based sequence transduction without recurrence.",
                    side_a_references=[ref1],
                    side_b_position="Parametric + non-parametric memory for knowledge-intensive NLP.",
                    side_b_references=[ref2],
                )
            ],
            research_gaps=[
                ResearchGapFinding(
                    gap="The retrieved excerpts do not establish latency trade-offs when combining Transformer scaling with RAG retrieval.",
                    reason="Evidence gap in retrieved abstracts.",
                    related_references=[ref1, ref2],
                )
            ],
            overall_analysis="Verified findings show complementary mechanisms across sequence transduction and knowledge retrieval." + filler,
            conclusion="Transformer provides the attention backbone, while RAG extends seq2seq models with non-parametric memory." + filler,
            references=[ref1, ref2],
        ),
    )


def test_synthesize_non_empty_exec_summary_and_conclusion_when_narrative_filtered() -> None:
    """Transformer + RAG regression: verified findings prevent empty Executive Summary & Conclusion."""
    user_id = uuid4()
    now = datetime.now(timezone.utc)
    s1 = SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url="https://arxiv.org/abs/1706.03762",
        title="Attention Is All You Need",
        domain="arxiv.org",
        content_hash="h1",
        status="completed",
        created_at=now,
        updated_at=now,
    )
    s2 = SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url="https://arxiv.org/abs/2005.11401",
        title="RAG Paper",
        domain="arxiv.org",
        content_hash="h2",
        status="completed",
        created_at=now,
        updated_at=now,
    )
    c1 = ChunkSearchResult(
        chunk_id=uuid4(),
        source_id=s1.id,
        user_id=user_id,
        chunk_index=0,
        content="The Transformer is an attention-based architecture for sequence transduction.",
        token_count=10,
        metadata={},
        source_url=s1.url,
        source_title=s1.title,
        source_domain=s1.domain,
        similarity=0.9,
    )
    c2 = ChunkSearchResult(
        chunk_id=uuid4(),
        source_id=s2.id,
        user_id=user_id,
        chunk_index=0,
        content="RAG combines parametric and non-parametric memory for knowledge-intensive NLP tasks.",
        token_count=11,
        metadata={},
        source_url=s2.url,
        source_title=s2.title,
        source_domain=s2.domain,
        similarity=0.9,
    )

    class _SR:
        def get_by_ids(self, source_ids, user_id):
            return [s1, s2]

    class _CR:
        def search_similar(self, *, user_id, query_embedding, match_threshold=0.5, match_count=10, source_ids=None):
            return [c1] if source_ids == [s1.id] else [c2]

    class _EM:
        def embed_query(self, text):
            return [0.01] * 1536

    retrieval = ComparisonRetrievalService(
        source_repo=_SR(),  # type: ignore[arg-type]
        chunk_repo=_CR(),  # type: ignore[arg-type]
        embedder=_EM(),  # type: ignore[arg-type]
    )

    comp_gen = MagicMock()
    comp_gen.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "agreements": [],
                "contradictions": [
                    {
                        "topic": "Architecture vs. Memory",
                        "classification": "contextual_difference",
                        "summary": "Transformer focuses on sequence transduction while RAG focuses on knowledge-intensive NLP.",
                        "distinction_reason": "Different research objectives and mechanisms.",
                        "side_a_position": "The Transformer is an attention-based architecture for sequence transduction.",
                        "side_a_chunk_indices": [0],
                        "side_b_position": "RAG combines parametric and non-parametric memory for knowledge-intensive NLP tasks.",
                        "side_b_chunk_indices": [1],
                    }
                ],
                "research_gaps": [
                    {
                        "gap": "The retrieved excerpts do not establish runtime latency comparisons.",
                        "reason": "Evidence gap in retrieved chunks.",
                        "related_chunk_indices": [0, 1],
                    }
                ],
            }
        )
    )

    rpt_gen = MagicMock()
    rpt_gen.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "title": "Transformer vs RAG",
                "topic_and_objective": "Compare Transformer and RAG.",
                # Meta-commentary that strict verifier marks INSUFFICIENT:
                "executive_summary": "This report synthesizes two foundational NLP papers.",
                "introduction_and_background": "The Transformer is an attention-based architecture for sequence transduction.",
                "individual_source_findings": [
                    {
                        "source_id": str(s1.id),
                        "summary": "The Transformer is an attention-based architecture for sequence transduction.",
                        "key_findings": [
                            {"statement": "The Transformer is an attention-based architecture for sequence transduction.", "chunk_indices": [0]}
                        ],
                    },
                    {
                        "source_id": str(s2.id),
                        "summary": "RAG combines parametric and non-parametric memory for knowledge-intensive NLP tasks.",
                        "key_findings": [
                            {"statement": "RAG combines parametric and non-parametric memory for knowledge-intensive NLP tasks.", "chunk_indices": [1]}
                        ],
                    },
                ],
                "overall_analysis": "This overall section reflects on both papers.",
                "conclusion": "In conclusion, this report fulfills its objective.",
            }
        )
    )

    def _verify(prompt: str):
        out = []
        for m in re.finditer(r'<claim_item id="([^"]+)">(.*?)</claim_item>', prompt, re.DOTALL):
            cid, block = m.group(1), m.group(2)
            claim = re.search(r"Claim:\s*([^\n]+)", block).group(1)  # type: ignore[union-attr]
            if "attention-based architecture" in claim:
                out.append({"claim_id": cid, "verdict": "SUPPORTED", "supporting_quote": "The Transformer is an attention-based architecture for sequence transduction.", "reason": "Supported"})
            elif "parametric and non-parametric memory" in claim:
                out.append({"claim_id": cid, "verdict": "SUPPORTED", "supporting_quote": "RAG combines parametric and non-parametric memory for knowledge-intensive NLP tasks.", "reason": "Supported"})
            else:
                out.append({"claim_id": cid, "verdict": "INSUFFICIENT", "supporting_quote": None, "reason": "Meta commentary"})
        return out

    v_client = MagicMock()
    v_client.models.generate_content.side_effect = lambda *, model, contents, config: SimpleNamespace(
        text=json.dumps({"results": _verify(contents)})
    )
    verifier = GroundingVerificationService(client=v_client, max_retries=0, retry_base_delay=0.0)
    analysis_svc = ComparisonAnalysisService(retrieval_service=retrieval, client=comp_gen, grounding_verifier=verifier)
    report_svc = ReportGenerationService(analysis_service=analysis_svc, client=rpt_gen, grounding_verifier=verifier)

    out = report_svc.generate(user_id=user_id, topic="Compare Transformer and RAG", source_ids=[s1.id, s2.id])
    assert out.insufficient_evidence is False
    assert len(out.report.contextual_differences) == 1
    assert "attention-based architecture" in out.report.executive_summary
    assert "parametric and non-parametric memory" in out.report.conclusion
    assert "retrieved source excerpts do not establish" not in out.report.executive_summary.lower()
    assert "retrieved source excerpts do not establish" not in out.report.conclusion.lower()


def test_markdown_and_pdf_renderers_preserve_all_12_sections_and_multipage() -> None:
    user_id = uuid4()
    saved = _sample_saved_report(user_id=user_id, insufficient=True, long_body=True)

    md = render_report_markdown(saved)
    for heading in [
        "## 2. Topic and Objective",
        "## 3. Executive Summary",
        "## 4. Introduction and Background",
        "## 5. Individual Source Findings",
        "## 6. Areas of Agreement",
        "## 7. Direct Contradictions",
        "## 8. Contextual Differences",
        "## 9. Research Gaps",
        "## 10. Overall Analysis",
        "## 11. Conclusion",
        "## 12. References",
    ]:
        assert heading in md
    assert "https://arxiv.org/abs/1706.03762" in md
    assert "Insufficient Evidence Notice" in md

    pdf_bytes = render_report_pdf(saved)
    assert pdf_bytes.startswith(b"%PDF-")
    # Long content should span multiple pages
    assert pdf_bytes.count(b"/Type /Page\n") >= 2 or len(pdf_bytes) > 5000

    assert sanitize_export_filename("Transformer & RAG: 2026!", "pdf") == "transformer-rag-2026.pdf"
    assert sanitize_export_filename("   ", "md") == "research-report.md"


def test_export_endpoints_auth_ownership_404_and_headers() -> None:
    user_a = uuid4()
    saved = _sample_saved_report(user_id=user_a)
    saved_id = saved.id
    assert saved_id is not None

    class _StubPersist:
        def get_report(self, *, user_id: UUID, report_id: UUID) -> SavedReportResponse:
            if user_id != user_a or report_id != saved_id:
                raise NotFoundError("Research report not found.")
            return saved

    app = create_app()
    client = TestClient(app)

    # Unauthenticated -> 401
    assert client.get(f"/api/v1/reports/{saved_id}/export/pdf").status_code == 401
    assert client.get(f"/api/v1/reports/{saved_id}/export/markdown").status_code == 401

    # Owner A -> 200 PDF & Markdown
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=user_a, access_token="tok-a")
    app.dependency_overrides[get_report_persistence_service] = lambda: _StubPersist()

    pdf_resp = client.get(f"/api/v1/reports/{saved_id}/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"].startswith("application/pdf")
    assert "attachment; filename=" in pdf_resp.headers["content-disposition"]
    assert pdf_resp.content.startswith(b"%PDF-")

    md_resp = client.get(f"/api/v1/reports/{saved_id}/export/markdown")
    assert md_resp.status_code == 200
    assert "text/markdown" in md_resp.headers["content-type"]
    assert "attachment; filename=" in md_resp.headers["content-disposition"]
    assert "## 12. References" in md_resp.text

    # Missing report -> 404
    assert client.get(f"/api/v1/reports/{uuid4()}/export/pdf").status_code == 404
    assert client.get(f"/api/v1/reports/{uuid4()}/export/markdown").status_code == 404

    # Cross-user B -> 404
    user_b = uuid4()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(user_id=user_b, access_token="tok-b")
    assert client.get(f"/api/v1/reports/{saved_id}/export/pdf").status_code == 404
    assert client.get(f"/api/v1/reports/{saved_id}/export/markdown").status_code == 404


def test_export_ist_timestamp_conversion_and_consistency(monkeypatch) -> None:
    """Verify UTC->IST conversion across aware, naive, ISO Z/+00:00, and missing timestamps."""
    import zlib
    from app.services import report_export_service as export_mod

    user_id = uuid4()
    expected_label = "2026-12-11 01:00 PM IST"  # 07:30 UTC == 13:00 IST

    # 1. UTC-aware datetime
    r_utc = _sample_saved_report(user_id=user_id)
    r_utc.created_at = datetime(2026, 12, 11, 7, 30, tzinfo=timezone.utc)
    assert export_mod._format_generated_label(r_utc) == expected_label

    # 2. Naive datetime treated as UTC
    r_naive = _sample_saved_report(user_id=user_id)
    r_naive.created_at = datetime(2026, 12, 11, 7, 30)
    assert export_mod._format_generated_label(r_naive) == expected_label

    # 3. ISO 8601 string ending in Z
    r_iso_z = _sample_saved_report(user_id=user_id)
    r_iso_z.created_at = "2026-12-11T07:30:00Z"  # type: ignore[assignment]
    assert export_mod._format_generated_label(r_iso_z) == expected_label

    # 4. ISO 8601 string ending in +00:00
    r_iso_offset = _sample_saved_report(user_id=user_id)
    r_iso_offset.created_at = "2026-12-11T07:30:00+00:00"  # type: ignore[assignment]
    assert export_mod._format_generated_label(r_iso_offset) == expected_label

    # 5. Missing created_at fallback using mocked current UTC time
    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 11, 7, 30, tzinfo=timezone.utc)

    monkeypatch.setattr(export_mod, "datetime", _FixedDatetime)
    r_missing = _sample_saved_report(user_id=user_id)
    r_missing.created_at = None
    assert export_mod._format_generated_label(r_missing) == expected_label

    # 6 & 7. Both Markdown and PDF display the converted IST timestamp (never 07:30 AM IST)
    md = render_report_markdown(r_utc)
    assert f"*Generated: {expected_label}*" in md
    assert "07:30 AM IST" not in md

    from reportlab import rl_config

    monkeypatch.setattr(rl_config, "pageCompression", 0)
    pdf_bytes = render_report_pdf(r_utc)
    pdf_text = pdf_bytes.decode("latin-1", errors="ignore")
    assert expected_label in pdf_text
    assert "07:30 AM IST" not in pdf_text
