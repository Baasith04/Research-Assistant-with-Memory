"""Phase 6.7 adversarial regression tests for claim-level grounding and citation validation."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from google.genai import errors as genai_errors

from app.models.database import ChunkSearchResult, SourceRecord
from app.services.comparison_analysis_service import (
    ComparisonAnalysisService,
    build_comparison_prompt,
)
from app.services.comparison_service import ComparisonRetrievalService
from app.services.gemini_service import GenerationError
from app.services.grounding_validator import (
    ClaimVerificationRequest,
    GroundingVerificationService,
)
from app.services.report_generation_service import (
    ReportGenerationService,
    build_report_prompt,
)


def _make_source(user_id: UUID, title: str, url: str) -> SourceRecord:
    now = datetime.now(timezone.utc)
    return SourceRecord(
        id=uuid4(),
        user_id=user_id,
        url=url,
        title=title,
        domain="w3.org",
        content_hash="h",
        status="completed",
        error_message=None,
        created_at=now,
        updated_at=now,
    )


def _make_chunk(user_id: UUID, source: SourceRecord, content: str, idx: int = 0) -> ChunkSearchResult:
    return ChunkSearchResult(
        chunk_id=uuid4(),
        source_id=source.id,
        user_id=user_id,
        chunk_index=idx,
        content=content,
        token_count=len(content.split()),
        metadata={},
        source_url=source.url,
        source_title=source.title,
        source_domain=source.domain,
        similarity=0.9,
    )


class _StubSourceRepo:
    def __init__(self, sources: list[SourceRecord]) -> None:
        self._sources = sources

    def get_by_ids(self, source_ids: list[UUID], user_id: UUID) -> list[SourceRecord]:
        wanted = set(source_ids)
        return [s for s in self._sources if s.id in wanted and s.user_id == user_id]


class _StubChunkRepo:
    def __init__(self, chunks_by_source: dict[UUID, list[ChunkSearchResult]]) -> None:
        self._chunks = chunks_by_source

    def search_similar(self, *, user_id: UUID, query_embedding: list[float], match_threshold: float = 0.5, match_count: int = 10, source_ids: list[UUID] | None = None):
        assert source_ids and len(source_ids) == 1
        return list(self._chunks.get(source_ids[0], []))[:match_count]


class _StubEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.01] * 1536


def _verifier_from_handler(fn):
    client = MagicMock()

    def _gen(*, model, contents, config):
        return SimpleNamespace(text=json.dumps({"results": fn(contents)}))

    client.models.generate_content.side_effect = _gen
    return GroundingVerificationService(client=client, max_retries=1, retry_base_delay=0.0), client


def test_wcag_iso_40500_unsupported_claim_rejected() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id, "W3C WCAG 2.2 Overview", "https://www.w3.org/WAI/standards-guidelines/wcag/")
    s2 = _make_source(user_id, "W3C WCAG 2.2 Spec", "https://www.w3.org/TR/WCAG22/")
    c1 = _make_chunk(user_id, s1, "WCAG 2.2 introduces nine new success criteria for cognitive and mobile accessibility.")
    c2 = _make_chunk(user_id, s2, "WCAG 2.2 was published as a W3C Recommendation in October 2023.")

    retrieval = ComparisonRetrievalService(
        source_repo=_StubSourceRepo([s1, s2]),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo({s1.id: [c1], s2.id: [c2]}),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )

    comp_gen = MagicMock()
    comp_gen.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "insufficient_evidence": False,
                "agreements": [
                    {
                        "claim": "WCAG 2.2 is ISO/IEC 40500",
                        "summary": "Both sources identify WCAG 2.2 as ISO/IEC 40500.",
                        "supporting_chunk_indices": [0, 1],
                    }
                ],
                "contradictions": [],
                "research_gaps": [],
            }
        )
    )

    verifier, _ = _verifier_from_handler(
        lambda prompt: [
            {
                "claim_id": "ag_0_src_0",
                "verdict": "INSUFFICIENT",
                "supporting_quote": None,
                "reason": "Excerpt mentions WCAG 2.2 but does not mention ISO/IEC 40500.",
            },
            {
                "claim_id": "ag_0_src_1",
                "verdict": "INSUFFICIENT",
                "supporting_quote": None,
                "reason": "Excerpt mentions W3C Recommendation, not ISO/IEC 40500.",
            },
        ]
    )

    analysis_svc = ComparisonAnalysisService(
        retrieval_service=retrieval,
        client=comp_gen,
        grounding_verifier=verifier,
    )
    res = analysis_svc.analyze(user_id=user_id, topic="WCAG 2.2 standards", source_ids=[s1.id, s2.id])
    assert res.agreements == []
    assert res.insufficient_evidence is True


def test_false_relationship_despite_keyword_overlap_rejected() -> None:
    verifier, _ = _verifier_from_handler(
        lambda _p: [
            {
                "claim_id": "c1",
                "verdict": "INSUFFICIENT",
                "supporting_quote": None,
                "reason": "Keywords A, B, and standard appear, but equivalence is not stated.",
            }
        ]
    )
    out = verifier.verify_claims(
        [
            ClaimVerificationRequest(
                claim_id="c1",
                claim="Standard A is equivalent to Standard B.",
                excerpts=["Standard A covers web UI while Standard B covers hardware safety."],
            )
        ]
    )
    assert out["c1"].verdict == "INSUFFICIENT"


def test_standards_explicitly_distinguished_contradicted() -> None:
    verifier, _ = _verifier_from_handler(
        lambda _p: [
            {
                "claim_id": "c1",
                "verdict": "CONTRADICTED",
                "supporting_quote": "WCAG 2.2 is distinct from ISO/IEC 40500:2012",
                "reason": "Excerpt explicitly distinguishes the two standards.",
            }
        ]
    )
    out = verifier.verify_claims(
        [
            ClaimVerificationRequest(
                claim_id="c1",
                claim="WCAG 2.2 is identical to ISO/IEC 40500:2012.",
                excerpts=["Note that WCAG 2.2 is distinct from ISO/IEC 40500:2012, which corresponds to WCAG 2.0."],
            )
        ]
    )
    assert out["c1"].verdict == "CONTRADICTED"


def test_number_attached_to_wrong_entity_rejected() -> None:
    verifier, _ = _verifier_from_handler(
        lambda _p: [
            {
                "claim_id": "c1",
                "verdict": "CONTRADICTED",
                "supporting_quote": "Pooler X recorded 95ms p99 latency whereas PgBouncer recorded 14ms",
                "reason": "95ms applies to Pooler X, not PgBouncer.",
            }
        ]
    )
    out = verifier.verify_claims(
        [
            ClaimVerificationRequest(
                claim_id="c1",
                claim="PgBouncer recorded 95ms p99 latency.",
                excerpts=["Pooler X recorded 95ms p99 latency whereas PgBouncer recorded 14ms."],
            )
        ]
    )
    assert out["c1"].verdict == "CONTRADICTED"


def test_topic_relevance_without_entailment_insufficient() -> None:
    verifier, _ = _verifier_from_handler(
        lambda _p: [
            {
                "claim_id": "c1",
                "verdict": "INSUFFICIENT",
                "supporting_quote": None,
                "reason": "Excerpt discusses caching generally without stating 99.99% SLA.",
            }
        ]
    )
    out = verifier.verify_claims(
        [
            ClaimVerificationRequest(
                claim_id="c1",
                claim="Redis caching guarantees a 99.99% SLA.",
                excerpts=["Redis caching reduces database read load and improves average latency."],
            )
        ]
    )
    assert out["c1"].verdict == "INSUFFICIENT"


def test_asymmetric_agreement_supported_by_one_source_dropped() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id, "S1", "https://a.example.com")
    s2 = _make_source(user_id, "S2", "https://b.example.com")
    c1 = _make_chunk(user_id, s1, "PgBouncer reduces memory overhead.")
    c2 = _make_chunk(user_id, s2, "PostgreSQL uses MVCC for concurrency control.")

    retrieval = ComparisonRetrievalService(
        source_repo=_StubSourceRepo([s1, s2]),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo({s1.id: [c1], s2.id: [c2]}),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )
    comp_gen = MagicMock()
    comp_gen.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "insufficient_evidence": False,
                "agreements": [
                    {
                        "claim": "PgBouncer reduces memory overhead",
                        "summary": "Both agree PgBouncer lowers memory.",
                        "supporting_chunk_indices": [0, 1],
                    }
                ],
                "contradictions": [],
                "research_gaps": [],
            }
        )
    )
    verifier, _ = _verifier_from_handler(
        lambda _p: [
            {
                "claim_id": "ag_0_src_0",
                "verdict": "SUPPORTED",
                "supporting_quote": "PgBouncer reduces memory overhead.",
                "reason": "Explicitly stated.",
            },
            {
                "claim_id": "ag_0_src_1",
                "verdict": "INSUFFICIENT",
                "supporting_quote": None,
                "reason": "Source 2 only discusses MVCC.",
            },
        ]
    )
    svc = ComparisonAnalysisService(retrieval_service=retrieval, client=comp_gen, grounding_verifier=verifier)
    res = svc.analyze(user_id=user_id, topic="PgBouncer", source_ids=[s1.id, s2.id])
    assert res.agreements == []


def test_false_contradiction_across_different_contexts_dropped() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id, "2020 Rural Survey", "https://a.example.com")
    s2 = _make_source(user_id, "2025 Urban Study", "https://b.example.com")
    c1 = _make_chunk(user_id, s1, "In 2020 rural clinics, telehealth usage was 35%.")
    c2 = _make_chunk(user_id, s2, "In 2025 urban hospitals, telehealth usage was 82%.")

    retrieval = ComparisonRetrievalService(
        source_repo=_StubSourceRepo([s1, s2]),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo({s1.id: [c1], s2.id: [c2]}),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )
    comp_gen = MagicMock()
    comp_gen.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "insufficient_evidence": False,
                "agreements": [],
                "contradictions": [
                    {
                        "topic": "Telehealth rate",
                        "classification": "direct_contradiction",
                        "summary": "Incompatible rates.",
                        "distinction_reason": "Claimed incompatible.",
                        "side_a_position": "Telehealth usage was 35%.",
                        "side_a_chunk_indices": [0],
                        "side_b_position": "Telehealth usage was 82%.",
                        "side_b_chunk_indices": [1],
                    }
                ],
                "research_gaps": [],
            }
        )
    )
    verifier, _ = _verifier_from_handler(
        lambda _p: [
            {"claim_id": "cf_0_a", "verdict": "SUPPORTED", "supporting_quote": "telehealth usage was 35%", "reason": "Supported"},
            {"claim_id": "cf_0_b", "verdict": "SUPPORTED", "supporting_quote": "telehealth usage was 82%", "reason": "Supported"},
            {"claim_id": "cf_0_cmp", "verdict": "CONTRADICTED", "supporting_quote": "2020 rural clinics", "reason": "Different years and populations; not comparable contexts."},
        ]
    )
    svc = ComparisonAnalysisService(retrieval_service=retrieval, client=comp_gen, grounding_verifier=verifier)
    res = svc.analyze(user_id=user_id, topic="Telehealth", source_ids=[s1.id, s2.id])
    assert res.contradictions == []


def test_mixed_supported_and_unsupported_claims_in_report_and_narrative() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id, "W3C Overview", "https://w3.org/overview")
    s2 = _make_source(user_id, "W3C Spec", "https://w3.org/spec")
    c1 = _make_chunk(user_id, s1, "WCAG 2.2 adds focus appearance criteria.")
    c2 = _make_chunk(user_id, s2, "WCAG 2.2 was published by W3C in 2023.")

    retrieval = ComparisonRetrievalService(
        source_repo=_StubSourceRepo([s1, s2]),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo({s1.id: [c1], s2.id: [c2]}),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )
    comp_gen = MagicMock()
    comp_gen.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({"insufficient_evidence": False, "agreements": [], "contradictions": [], "research_gaps": []})
    )
    rpt_gen = MagicMock()
    rpt_gen.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "title": "WCAG 2.2 Report",
                "topic_and_objective": "Review WCAG 2.2",
                "executive_summary": "WCAG 2.2 adds focus appearance criteria. WCAG 2.2 is ISO/IEC 40500.",
                "introduction_and_background": "WCAG 2.2 was published by W3C in 2023.",
                "individual_source_findings": [
                    {
                        "source_id": str(s1.id),
                        "summary": "WCAG 2.2 adds focus appearance criteria.",
                        "key_findings": [
                            {"statement": "WCAG 2.2 adds focus appearance criteria.", "chunk_indices": [0]},
                            {"statement": "WCAG 2.2 is ISO/IEC 40500.", "chunk_indices": [0]},
                            # Wrong-source citation [1] for s1 and invalid index [99]
                            {"statement": "WCAG 2.2 was published by W3C in 2023.", "chunk_indices": [1, 99]},
                        ],
                    },
                    {
                        "source_id": str(s2.id),
                        "summary": "WCAG 2.2 was published by W3C in 2023.",
                        "key_findings": [
                            {"statement": "WCAG 2.2 was published by W3C in 2023.", "chunk_indices": [1]},
                        ],
                    },
                ],
                "overall_analysis": "WCAG 2.2 adds focus appearance criteria. It mandates 100% automated compliance.",
                "conclusion": "WCAG 2.2 was published by W3C in 2023.",
            }
        )
    )

    def _verify_report(prompt: str):
        results = []
        import re

        for m in re.finditer(r'<claim_item id="([^"]+)">\nClaim: ([^\n]+)', prompt):
            cid, claim = m.group(1), m.group(2)
            if "ISO/IEC 40500" in claim or "100% automated" in claim:
                results.append({"claim_id": cid, "verdict": "INSUFFICIENT", "supporting_quote": None, "reason": "Not in chunks"})
            elif "focus appearance" in claim:
                results.append({"claim_id": cid, "verdict": "SUPPORTED", "supporting_quote": "WCAG 2.2 adds focus appearance criteria.", "reason": "Supported"})
            else:
                results.append({"claim_id": cid, "verdict": "SUPPORTED", "supporting_quote": "WCAG 2.2 was published by W3C in 2023.", "reason": "Supported"})
        return results

    verifier, _ = _verifier_from_handler(_verify_report)
    analysis_svc = ComparisonAnalysisService(retrieval_service=retrieval, client=comp_gen, grounding_verifier=verifier)
    report_svc = ReportGenerationService(analysis_service=analysis_svc, client=rpt_gen, grounding_verifier=verifier)

    out = report_svc.generate(user_id=user_id, topic="WCAG 2.2", source_ids=[s1.id, s2.id])
    assert out.insufficient_evidence is False
    assert "ISO/IEC 40500" not in out.report.executive_summary
    assert "WCAG 2.2 adds focus appearance criteria." in out.report.executive_summary
    assert "omitted due to insufficient source evidence" in out.report.executive_summary
    assert "100% automated" not in out.report.overall_analysis
    # Only the 1 supported s1 finding survived (ISO/IEC 40500 and wrong-source finding dropped)
    assert len(out.report.individual_source_findings[0].key_findings) == 1
    assert out.report.individual_source_findings[0].key_findings[0].statement == "WCAG 2.2 adds focus appearance criteria."
    assert len(out.report.individual_source_findings[1].key_findings) == 1


def test_verifier_missing_or_fabricated_quote_downgraded_to_insufficient() -> None:
    verifier, _ = _verifier_from_handler(
        lambda _p: [
            {"claim_id": "c_no_quote", "verdict": "SUPPORTED", "supporting_quote": None, "reason": "Trust me"},
            {"claim_id": "c_fake_quote", "verdict": "SUPPORTED", "supporting_quote": "This quote does not exist in the chunk", "reason": "Hallucinated quote"},
        ]
    )
    out = verifier.verify_claims(
        [
            ClaimVerificationRequest(claim_id="c_no_quote", claim="Claim A", excerpts=["Actual chunk text."]),
            ClaimVerificationRequest(claim_id="c_fake_quote", claim="Claim B", excerpts=["Actual chunk text."]),
        ]
    )
    assert out["c_no_quote"].verdict == "INSUFFICIENT"
    assert out["c_fake_quote"].verdict == "INSUFFICIENT"


def test_verifier_malformed_json_and_invalid_claim_ids_fail_closed() -> None:
    # Malformed JSON
    c_bad = MagicMock()
    c_bad.models.generate_content.return_value = SimpleNamespace(text="{not json")
    v_bad = GroundingVerificationService(client=c_bad, max_retries=0, retry_base_delay=0.0)
    with pytest.raises(GenerationError, match="malformed"):
        v_bad.verify_claims([ClaimVerificationRequest(claim_id="c1", claim="X", excerpts=["Y"])])

    # Unknown / missing claim_id
    v_unknown, _ = _verifier_from_handler(
        lambda _p: [{"claim_id": "wrong_id", "verdict": "SUPPORTED", "supporting_quote": "Y", "reason": "Ok"}]
    )
    with pytest.raises(GenerationError, match="unknown claim_id"):
        v_unknown.verify_claims([ClaimVerificationRequest(claim_id="c1", claim="X", excerpts=["Y"])])

    # Duplicate claim_id
    v_dup, _ = _verifier_from_handler(
        lambda _p: [
            {"claim_id": "c1", "verdict": "INSUFFICIENT", "supporting_quote": None, "reason": "1"},
            {"claim_id": "c1", "verdict": "INSUFFICIENT", "supporting_quote": None, "reason": "2"},
        ]
    )
    with pytest.raises(GenerationError, match="duplicate claim_id"):
        v_dup.verify_claims([ClaimVerificationRequest(claim_id="c1", claim="X", excerpts=["Y"])])


def test_verifier_api_failures_429_503_bounded_retries_fail_closed() -> None:
    client = MagicMock()
    client.models.generate_content.side_effect = genai_errors.APIError(
        503, {"error": {"message": "unavailable"}}
    )
    verifier = GroundingVerificationService(client=client, max_retries=1, retry_base_delay=0.0)
    with pytest.raises(GenerationError):
        verifier.verify_claims([ClaimVerificationRequest(claim_id="c1", claim="X", excerpts=["Y"])])
    assert client.models.generate_content.call_count == 2


def test_personal_memory_excluded_from_comparison_and_report_prompts() -> None:
    user_id = uuid4()
    s1 = _make_source(user_id, "S1", "https://a.example.com")
    c1 = _make_chunk(user_id, s1, "Evidence text.")
    comp_prompt = build_comparison_prompt("Topic", [c1])
    assert "<personal_memory>" not in comp_prompt

    from app.schemas.comparisons import ComparisonAnalyzeResponse

    analysis = ComparisonAnalyzeResponse(
        topic="Topic", selected_sources=[], sources_without_results=[], retrieved_chunks=1, insufficient_evidence=False
    )
    rpt_prompt = build_report_prompt(topic="Topic", analysis=analysis, chunks=[c1])
    assert "<personal_memory>" not in rpt_prompt


def test_source_findings_summary_scoped_to_own_source_only() -> None:
    """Source A's narrative summary must NOT be approved using evidence only in Source B."""
    import re

    user_id = uuid4()
    s1 = _make_source(user_id, "Source A", "https://a.example.com")
    s2 = _make_source(user_id, "Source B", "https://b.example.com")
    c1 = _make_chunk(user_id, s1, "Source A discusses keyboard navigation.")
    c2 = _make_chunk(user_id, s2, "Source B reports 99% adoption in Europe.")

    retrieval = ComparisonRetrievalService(
        source_repo=_StubSourceRepo([s1, s2]),  # type: ignore[arg-type]
        chunk_repo=_StubChunkRepo({s1.id: [c1], s2.id: [c2]}),  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )
    comp_gen = MagicMock()
    comp_gen.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "agreements": [],
                "contradictions": [],
                "contextual_differences": [],
                "research_gaps": [],
                "overall_summary": "Both sources cover accessibility topics.",
            }
        )
    )
    rpt_gen = MagicMock()
    rpt_gen.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "title": "Accessibility Report",
                "topic_and_objective": "Compare Source A and Source B",
                "executive_summary": "Source A discusses keyboard navigation.",
                "introduction_and_background": "Source B reports 99% adoption in Europe.",
                "individual_source_findings": [
                    {
                        "source_id": str(s1.id),
                        "summary": "Source A discusses keyboard navigation. Source B reports 99% adoption in Europe.",
                        "key_findings": [
                            {"statement": "Source A discusses keyboard navigation.", "chunk_indices": [0]},
                        ],
                    },
                    {
                        "source_id": str(s2.id),
                        "summary": "Source B reports 99% adoption in Europe.",
                        "key_findings": [
                            {"statement": "Source B reports 99% adoption in Europe.", "chunk_indices": [1]},
                        ],
                    },
                ],
                "overall_analysis": "Source A discusses keyboard navigation.",
                "conclusion": "Source B reports 99% adoption in Europe.",
            }
        )
    )

    def _evidence_scoped_verifier(prompt: str):
        results = []
        pattern = re.compile(
            r'<claim_item id="([^"]+)">(.*?)</claim_item>',
            re.DOTALL,
        )
        for m in pattern.finditer(prompt):
            cid, block = m.group(1), m.group(2)
            claim_match = re.search(r"Claim:\s*([^\n]+)", block)
            claim = claim_match.group(1) if claim_match else ""
            if "keyboard navigation" in claim and "Source A discusses keyboard navigation." in block:
                results.append(
                    {
                        "claim_id": cid,
                        "verdict": "SUPPORTED",
                        "supporting_quote": "Source A discusses keyboard navigation.",
                        "reason": "Supported in assigned evidence",
                    }
                )
            elif "99% adoption" in claim and "Source B reports 99% adoption in Europe." in block:
                results.append(
                    {
                        "claim_id": cid,
                        "verdict": "SUPPORTED",
                        "supporting_quote": "Source B reports 99% adoption in Europe.",
                        "reason": "Supported in assigned evidence",
                    }
                )
            else:
                results.append(
                    {
                        "claim_id": cid,
                        "verdict": "INSUFFICIENT",
                        "supporting_quote": None,
                        "reason": "Not in assigned source evidence",
                    }
                )
        return results

    verifier, _ = _verifier_from_handler(_evidence_scoped_verifier)
    analysis_svc = ComparisonAnalysisService(retrieval_service=retrieval, client=comp_gen, grounding_verifier=verifier)
    report_svc = ReportGenerationService(analysis_service=analysis_svc, client=rpt_gen, grounding_verifier=verifier)

    out = report_svc.generate(user_id=user_id, topic="Accessibility", source_ids=[s1.id, s2.id])
    s1_summary = out.report.individual_source_findings[0].summary
    s2_summary = out.report.individual_source_findings[1].summary

    assert "Source A discusses keyboard navigation." in s1_summary
    assert "99% adoption" not in s1_summary
    assert "omitted due to insufficient source evidence" in s1_summary
    assert "Source B reports 99% adoption in Europe." in s2_summary
    # Cross-source sections still retain Source B's evidence
    assert "Source B reports 99% adoption in Europe." in out.report.introduction_and_background


def test_atomic_claim_decomposition_rules() -> None:
    from app.services.grounding_validator import split_into_atomic_sentences

    assert split_into_atomic_sentences("WCAG 2.2 adds focus appearance, and it is ISO/IEC 40500.") == [
        "WCAG 2.2 adds focus appearance",
        "it is ISO/IEC 40500.",
    ]
    assert split_into_atomic_sentences("WCAG 2.2 adds focus appearance; WCAG 2.1 did not.") == [
        "WCAG 2.2 adds focus appearance",
        "WCAG 2.1 did not.",
    ]
    assert split_into_atomic_sentences(
        "WCAG 2.2 was published in 2023, and it mandates 100% automated compliance."
    ) == [
        "WCAG 2.2 was published in 2023",
        "it mandates 100% automated compliance.",
    ]
    # Negation, conditionals, comparisons, and abbreviations preserved
    assert split_into_atomic_sentences("WCAG 2.2 does not replace WCAG 2.1.") == [
        "WCAG 2.2 does not replace WCAG 2.1."
    ]
    assert split_into_atomic_sentences(
        "Not only does WCAG 2.2 add criteria, but it also updates guidance."
    ) == ["Not only does WCAG 2.2 add criteria, but it also updates guidance."]
    assert split_into_atomic_sentences(
        "If a site meets WCAG 2.2, then it satisfies Level AA."
    ) == ["If a site meets WCAG 2.2, then it satisfies Level AA."]
    assert split_into_atomic_sentences(
        "WCAG 2.2 has more criteria than WCAG 2.1, and it is newer."
    ) == ["WCAG 2.2 has more criteria than WCAG 2.1, and it is newer."]
    assert split_into_atomic_sentences(
        "WCAG 2.2 adds criteria, e.g. focus appearance. See U.S. rules vs. EU rules."
    ) == [
        "WCAG 2.2 adds criteria, e.g. focus appearance.",
        "See U.S. rules vs. EU rules.",
    ]


def test_multi_batch_verification_boundaries_and_failures() -> None:
    import re

    def _echo_verifier(prompt: str):
        return [
            {
                "claim_id": m.group(1),
                "verdict": "SUPPORTED",
                "supporting_quote": "Valid excerpt text.",
                "reason": "Ok",
            }
            for m in re.finditer(r'<claim_item id="([^"]+)">', prompt)
        ]

    # 0 claims -> 0 API calls
    v0, c0 = _verifier_from_handler(_echo_verifier)
    assert v0.verify_claims([]) == {}
    assert c0.models.generate_content.call_count == 0

    # 30, 31, 65 claims -> 1, 2, 3 batches
    for count, expected_calls in [(30, 1), (31, 2), (65, 3)]:
        v, client = _verifier_from_handler(_echo_verifier)
        reqs = [
            ClaimVerificationRequest(claim_id=f"c_{i}", claim=f"Claim {i}", excerpts=["Valid excerpt text."])
            for i in range(count)
        ]
        res = v.verify_claims(reqs)
        assert len(res) == count
        assert client.models.generate_content.call_count == expected_calls

    # Duplicate input claim_id rejected before API call
    with pytest.raises(ValueError, match="Duplicate claim_id"):
        v0.verify_claims(
            [
                ClaimVerificationRequest(claim_id="dup", claim="A", excerpts=["Valid excerpt text."]),
                ClaimVerificationRequest(claim_id="dup", claim="B", excerpts=["Valid excerpt text."]),
            ]
        )

    # Batch 1 succeeds, Batch 2 fails -> GenerationError, no partial result returned
    c_fail = MagicMock()
    call_idx = {"n": 0}

    def _fail_batch2(*, model, contents, config):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return SimpleNamespace(text=json.dumps({"results": _echo_verifier(contents)}))
        raise genai_errors.APIError(503, {"error": {"message": "unavailable"}})

    c_fail.models.generate_content.side_effect = _fail_batch2
    v_fail = GroundingVerificationService(client=c_fail, max_retries=0, retry_base_delay=0.0)
    reqs_31 = [
        ClaimVerificationRequest(claim_id=f"c_{i}", claim=f"Claim {i}", excerpts=["Valid excerpt text."])
        for i in range(31)
    ]
    with pytest.raises(GenerationError):
        v_fail.verify_claims(reqs_31)

    # Batch 2 missing a claim result -> GenerationError
    c_miss = MagicMock()
    miss_idx = {"n": 0}

    def _miss_batch2(*, model, contents, config):
        miss_idx["n"] += 1
        rows = _echo_verifier(contents)
        if miss_idx["n"] == 2:
            rows = rows[:-1]
        return SimpleNamespace(text=json.dumps({"results": rows}))

    c_miss.models.generate_content.side_effect = _miss_batch2
    v_miss = GroundingVerificationService(client=c_miss, max_retries=0, retry_base_delay=0.0)
    with pytest.raises(GenerationError, match="omitted one or more requested claim_ids"):
        v_miss.verify_claims(reqs_31)


def test_production_wiring_always_attaches_grounding_verifier(monkeypatch) -> None:
    from app.api.v1 import comparisons as comp_api
    from app.api.v1 import reports as rpt_api
    from app.core.config import Settings
    from app.core.security import AuthenticatedUser

    settings = Settings(
        gemini_api_key="test-key",
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-key",
    )
    fake_client = MagicMock()
    monkeypatch.setattr("app.services.comparison_analysis_service._get_gemini_client", lambda _s: fake_client)
    monkeypatch.setattr("app.services.report_generation_service._get_gemini_client", lambda _s: fake_client)
    monkeypatch.setattr("app.services.grounding_validator._get_gemini_client", lambda _s: fake_client)
    monkeypatch.setattr("app.api.v1.comparisons.get_supabase_user_client", lambda _t, _s: MagicMock())
    monkeypatch.setattr("app.api.v1.reports.get_supabase_user_client", lambda _t, _s: MagicMock())

    user = AuthenticatedUser(user_id=uuid4(), access_token="tok")
    retrieval = comp_api.get_comparison_service(current_user=user, settings=settings)
    analysis_svc = comp_api.get_comparison_analysis_service(retrieval_service=retrieval, settings=settings)
    report_svc = rpt_api.get_report_generation_service(analysis_service=analysis_svc, settings=settings)
    persist_svc = rpt_api.get_report_persistence_service(
        current_user=user, settings=settings, generation_service=report_svc
    )

    assert isinstance(analysis_svc._grounding_verifier, GroundingVerificationService)
    assert isinstance(report_svc._grounding_verifier, GroundingVerificationService)
    assert persist_svc._generation_service is report_svc


def test_quote_normalization_and_cross_chunk_short_quote_rejection() -> None:
    from app.services.grounding_validator import _quote_exists_in_excerpts

    excerpt = "WCAG 2.2 — “Focus\u00a0Appearance” (ﬁnal draft)  was\npublished in 2023."
    # Curly quotes, em-dash, NBSP, NFKC ligature, and whitespace differences normalize cleanly
    assert _quote_exists_in_excerpts(
        'WCAG 2.2 - "Focus Appearance" (final draft) was published in 2023.',
        [excerpt],
    )
    # Cross-chunk quote spanning chunk 1 + chunk 2 must be rejected
    assert not _quote_exists_in_excerpts(
        "end of chunk one start of chunk two",
        ["This is the end of chunk one", "start of chunk two continues here."],
    )
    # Short (< 6 chars) and irrelevant quotes rejected
    assert not _quote_exists_in_excerpts("WCAG", [excerpt])
    assert not _quote_exists_in_excerpts("ISO/IEC 40500", [excerpt])
