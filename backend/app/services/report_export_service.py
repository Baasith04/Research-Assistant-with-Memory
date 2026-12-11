"""Phase 9G: On-demand PDF and Markdown export for saved research reports."""

import io
import re
from datetime import datetime, timedelta, timezone
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from app.schemas.comparisons import ComparisonChunkItem
from app.schemas.reports import SavedReportResponse

_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


_IST = timezone(timedelta(hours=5, minutes=30), name="IST")


def _get_generated_datetime(saved_report: SavedReportResponse) -> datetime:
    """Return the report creation time as a timezone-aware IST datetime.

    Database timestamps are expected to be UTC. Naive datetimes are therefore
    interpreted as UTC rather than using the server's local timezone.
    """
    generated_dt = saved_report.created_at

    if generated_dt is None:
        generated_dt = datetime.now(timezone.utc)
    elif isinstance(generated_dt, str):
        value = generated_dt.strip()
        if value.endswith(("Z", "z")):
            value = value[:-1] + "+00:00"
        generated_dt = datetime.fromisoformat(value)

    if generated_dt.tzinfo is None:
        generated_dt = generated_dt.replace(tzinfo=timezone.utc)

    return generated_dt.astimezone(_IST)


def _format_generated_label(saved_report: SavedReportResponse) -> str:
    """Format the saved report timestamp consistently in Indian Standard Time."""
    return _get_generated_datetime(saved_report).strftime("%Y-%m-%d %I:%M %p IST")


def sanitize_export_filename(title: str, extension: str) -> str:
    """Build a safe attachment filename from a report title."""
    ext = extension.lstrip(".").lower()
    cleaned = _FILENAME_SAFE_RE.sub("-", (title or "").strip()).strip("-._").lower()
    if not cleaned:
        cleaned = "research-report"
    cleaned = cleaned[:80].rstrip("-._") or "research-report"
    return f"{cleaned}.{ext}"


def _format_ref_markdown(ref: ComparisonChunkItem, index: int) -> str:
    title = ref.source_title or ref.source_url
    excerpt = " ".join(ref.excerpt.split())
    return (
        f"- **[{index}] [{title}]({ref.source_url})** "
        f"(Chunk #{ref.chunk_index}, similarity {ref.similarity:.2%})\n"
        f"  > \"{excerpt}\""
    )


def render_report_markdown(saved_report: SavedReportResponse) -> str:
    """Render a saved 12-section research report into clean Markdown."""
    report = saved_report.report
    title = saved_report.title or report.title
    lines: list[str] = [f"# {title}", ""]

    generated_label = _format_generated_label(saved_report)
    lines.append(f"*Generated: {generated_label}*")
    lines.append("")

    if saved_report.insufficient_evidence:
        reason = (
            saved_report.insufficient_evidence_reason
            or "The retrieved source excerpts did not establish sufficient evidence for a complete report."
        )
        lines.append(f"> **Insufficient Evidence Notice:** {reason}")
        lines.append("")

    lines.extend(
        [
            "## 2. Topic and Objective",
            "",
            report.topic_and_objective,
            "",
            "## 3. Executive Summary",
            "",
            report.executive_summary,
            "",
            "## 4. Introduction and Background",
            "",
            report.introduction_and_background,
            "",
            "## 5. Individual Source Findings",
            "",
        ]
    )

    if not report.individual_source_findings:
        lines.append("No individual source findings were established.")
        lines.append("")
    else:
        for sec in report.individual_source_findings:
            src_title = sec.source_title or sec.source_url
            lines.append(f"### [{src_title}]({sec.source_url})")
            lines.append("")
            lines.append(sec.summary)
            lines.append("")
            if sec.key_findings:
                for finding in sec.key_findings:
                    lines.append(f"- **{finding.statement}**")
                    for idx, ref in enumerate(finding.references, start=1):
                        lines.append("  " + _format_ref_markdown(ref, idx).replace("\n", "\n  "))
                lines.append("")

    lines.extend(["## 6. Areas of Agreement", ""])
    if not report.areas_of_agreement:
        lines.append("No cross-source agreements were established by the retrieved excerpts.")
        lines.append("")
    else:
        for item in report.areas_of_agreement:
            lines.append(f"- **{item.claim}** — {item.summary}")
            for idx, ref in enumerate(item.supporting_references, start=1):
                lines.append("  " + _format_ref_markdown(ref, idx).replace("\n", "\n  "))
        lines.append("")

    lines.extend(["## 7. Direct Contradictions", ""])
    if not report.direct_contradictions:
        lines.append("No direct contradictions were established under comparable conditions.")
        lines.append("")
    else:
        for item in report.direct_contradictions:
            lines.append(f"### {item.topic}")
            lines.append("")
            lines.append(item.summary)
            lines.append("")
            lines.append(f"- **Side A:** {item.side_a_position}")
            for idx, ref in enumerate(item.side_a_references, start=1):
                lines.append("  " + _format_ref_markdown(ref, idx).replace("\n", "\n  "))
            lines.append(f"- **Side B:** {item.side_b_position}")
            for idx, ref in enumerate(item.side_b_references, start=1):
                lines.append("  " + _format_ref_markdown(ref, idx).replace("\n", "\n  "))
            lines.append("")

    lines.extend(["## 8. Contextual Differences", ""])
    if not report.contextual_differences:
        lines.append("No contextual differences were established by the retrieved excerpts.")
        lines.append("")
    else:
        for item in report.contextual_differences:
            lines.append(f"### {item.topic}")
            lines.append("")
            lines.append(item.summary)
            lines.append(f"*Basis:* {item.distinction_reason}")
            lines.append("")
            lines.append(f"- **Side A:** {item.side_a_position}")
            for idx, ref in enumerate(item.side_a_references, start=1):
                lines.append("  " + _format_ref_markdown(ref, idx).replace("\n", "\n  "))
            lines.append(f"- **Side B:** {item.side_b_position}")
            for idx, ref in enumerate(item.side_b_references, start=1):
                lines.append("  " + _format_ref_markdown(ref, idx).replace("\n", "\n  "))
            lines.append("")

    lines.extend(["## 9. Research Gaps", ""])
    if not report.research_gaps:
        lines.append("No research gaps were identified.")
        lines.append("")
    else:
        for gap in report.research_gaps:
            lines.append(f"- **{gap.gap}** — {gap.reason}")
            for idx, ref in enumerate(gap.related_references, start=1):
                lines.append("  " + _format_ref_markdown(ref, idx).replace("\n", "\n  "))
        lines.append("")

    lines.extend(
        [
            "## 10. Overall Analysis",
            "",
            report.overall_analysis,
            "",
            "## 11. Conclusion",
            "",
            report.conclusion,
            "",
            "## 12. References",
            "",
        ]
    )

    refs = report.references or saved_report.source_references
    if not refs:
        lines.append("No source chunk references attached.")
    else:
        for idx, ref in enumerate(refs, start=1):
            lines.append(_format_ref_markdown(ref, idx))
    lines.append("")

    return "\n".join(lines)


def _escape_url_attr(url: str) -> str:
    return escape(url, {'"': "&quot;"})


def render_report_pdf(saved_report: SavedReportResponse) -> bytes:
    """Render a saved 12-section research report into an A4 academic PDF."""
    report = saved_report.report
    title = saved_report.title or report.title
    generated_label = _format_generated_label(saved_report)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title=title,
        author="Research Assistant With Memory",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AcademicTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=23,
        textColor=colors.HexColor("#292929"),
        spaceAfter=6,
        alignment=0,
    )
    meta_style = ParagraphStyle(
        "AcademicMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#737373"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "AcademicH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=17,
        textColor=colors.HexColor("#536B5B"),
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    h3_style = ParagraphStyle(
        "AcademicH3",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#292929"),
        spaceBefore=8,
        spaceAfter=3,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "AcademicBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.8,
        leading=14.5,
        textColor=colors.HexColor("#292929"),
        spaceAfter=5,
    )
    quote_style = ParagraphStyle(
        "AcademicQuote",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.8,
        leading=12.5,
        leftIndent=12,
        rightIndent=8,
        textColor=colors.HexColor("#4A4A4A"),
        backColor=colors.HexColor("#F8F7F4"),
        borderPadding=4,
        spaceAfter=5,
    )
    warn_style = ParagraphStyle(
        "AcademicWarn",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.2,
        leading=13,
        textColor=colors.HexColor("#7A4F01"),
        backColor=colors.HexColor("#FEF6E7"),
        borderPadding=6,
        spaceAfter=8,
    )

    story: list = []

    # 1. Title
    story.append(Paragraph(escape(title), title_style))
    story.append(
        Paragraph(
            escape(f"Generated: {generated_label}  |  Research Assistant With Memory"),
            meta_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=0.75, color=colors.HexColor("#E8E5DF")))
    story.append(Spacer(1, 6))

    if saved_report.insufficient_evidence:
        reason = (
            saved_report.insufficient_evidence_reason
            or "The retrieved source excerpts did not establish sufficient evidence."
        )
        story.append(Paragraph(escape(f"Insufficient Evidence Notice: {reason}"), warn_style))

    def _add_ref_block(ref: ComparisonChunkItem, idx: int) -> None:
        src_title = escape(ref.source_title or ref.source_url)
        href = _escape_url_attr(ref.source_url)
        story.append(
            Paragraph(
                f'<b>[{idx}]</b> <link href="{href}" color="#536B5B"><u>{src_title}</u></link> '
                f"(Chunk #{ref.chunk_index}, similarity {ref.similarity:.2%})",
                body_style,
            )
        )
        excerpt = escape(" ".join(ref.excerpt.split()))
        story.append(Paragraph(f'&ldquo;{excerpt}&rdquo;', quote_style))

    # 2. Topic and Objective
    story.append(Paragraph("2. Topic and Objective", h2_style))
    story.append(Paragraph(escape(report.topic_and_objective), body_style))

    # 3. Executive Summary
    story.append(Paragraph("3. Executive Summary", h2_style))
    story.append(Paragraph(escape(report.executive_summary), body_style))

    # 4. Introduction and Background
    story.append(Paragraph("4. Introduction and Background", h2_style))
    story.append(Paragraph(escape(report.introduction_and_background), body_style))

    # 5. Individual Source Findings
    story.append(Paragraph("5. Individual Source Findings", h2_style))
    if not report.individual_source_findings:
        story.append(Paragraph("No individual source findings were established.", body_style))
    else:
        for sec in report.individual_source_findings:
            src_title = escape(sec.source_title or sec.source_url)
            href = _escape_url_attr(sec.source_url)
            story.append(
                Paragraph(
                    f'<link href="{href}" color="#536B5B"><u>{src_title}</u></link>',
                    h3_style,
                )
            )
            story.append(Paragraph(escape(sec.summary), body_style))
            for finding in sec.key_findings:
                story.append(Paragraph(f"&bull; <b>{escape(finding.statement)}</b>", body_style))
                for idx, ref in enumerate(finding.references, start=1):
                    _add_ref_block(ref, idx)

    # 6. Areas of Agreement
    story.append(Paragraph("6. Areas of Agreement", h2_style))
    if not report.areas_of_agreement:
        story.append(
            Paragraph("No cross-source agreements were established by the retrieved excerpts.", body_style)
        )
    else:
        for item in report.areas_of_agreement:
            story.append(
                Paragraph(
                    f"&bull; <b>{escape(item.claim)}</b> — {escape(item.summary)}",
                    body_style,
                )
            )
            for idx, ref in enumerate(item.supporting_references, start=1):
                _add_ref_block(ref, idx)

    # 7. Direct Contradictions
    story.append(Paragraph("7. Direct Contradictions", h2_style))
    if not report.direct_contradictions:
        story.append(
            Paragraph(
                "No direct contradictions were established under comparable conditions.",
                body_style,
            )
        )
    else:
        for item in report.direct_contradictions:
            story.append(Paragraph(escape(item.topic), h3_style))
            story.append(Paragraph(escape(item.summary), body_style))
            story.append(Paragraph(f"<b>Side A:</b> {escape(item.side_a_position)}", body_style))
            for idx, ref in enumerate(item.side_a_references, start=1):
                _add_ref_block(ref, idx)
            story.append(Paragraph(f"<b>Side B:</b> {escape(item.side_b_position)}", body_style))
            for idx, ref in enumerate(item.side_b_references, start=1):
                _add_ref_block(ref, idx)

    # 8. Contextual Differences
    story.append(Paragraph("8. Contextual Differences", h2_style))
    if not report.contextual_differences:
        story.append(
            Paragraph(
                "No contextual differences were established by the retrieved excerpts.",
                body_style,
            )
        )
    else:
        for item in report.contextual_differences:
            story.append(Paragraph(escape(item.topic), h3_style))
            story.append(Paragraph(escape(item.summary), body_style))
            story.append(
                Paragraph(f"<i>Basis:</i> {escape(item.distinction_reason)}", body_style)
            )
            story.append(Paragraph(f"<b>Side A:</b> {escape(item.side_a_position)}", body_style))
            for idx, ref in enumerate(item.side_a_references, start=1):
                _add_ref_block(ref, idx)
            story.append(Paragraph(f"<b>Side B:</b> {escape(item.side_b_position)}", body_style))
            for idx, ref in enumerate(item.side_b_references, start=1):
                _add_ref_block(ref, idx)

    # 9. Research Gaps
    story.append(Paragraph("9. Research Gaps", h2_style))
    if not report.research_gaps:
        story.append(Paragraph("No research gaps were identified.", body_style))
    else:
        for gap in report.research_gaps:
            story.append(
                Paragraph(
                    f"&bull; <b>{escape(gap.gap)}</b> — {escape(gap.reason)}",
                    body_style,
                )
            )
            for idx, ref in enumerate(gap.related_references, start=1):
                _add_ref_block(ref, idx)

    # 10. Overall Analysis
    story.append(Paragraph("10. Overall Analysis", h2_style))
    story.append(Paragraph(escape(report.overall_analysis), body_style))

    # 11. Conclusion
    story.append(Paragraph("11. Conclusion", h2_style))
    story.append(Paragraph(escape(report.conclusion), body_style))

    # 12. References
    story.append(Paragraph("12. References", h2_style))
    refs = report.references or saved_report.source_references
    if not refs:
        story.append(Paragraph("No source chunk references attached.", body_style))
    else:
        for idx, ref in enumerate(refs, start=1):
            _add_ref_block(ref, idx)

    header_title = title if len(title) <= 75 else f"{title[:72]}..."

    def _draw_chrome(canvas, doc_obj):
        canvas.saveState()
        width, height = A4
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#737373"))
        if doc_obj.page > 1:
            canvas.drawString(18 * mm, height - 12 * mm, header_title)
        canvas.drawString(
            18 * mm,
            10 * mm,
            f"Research Assistant With Memory  |  {generated_label}",
        )
        canvas.drawRightString(width - 18 * mm, 10 * mm, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)
    return buffer.getvalue()
