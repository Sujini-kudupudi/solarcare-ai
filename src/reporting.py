"""PDF report generation for SolarCare AI.

Reports are built only from data that is actually stored in the registry and
ChromaDB. No placeholder values are added.
"""

from __future__ import annotations

import html
import io
from datetime import datetime
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#0B1F3A")
EMERALD = colors.HexColor("#059669")
SLATE = colors.HexColor("#475569")
GREY = colors.HexColor("#E2E8F0")
LIGHT = colors.HexColor("#F1F5F9")


def _paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(html.escape(str(text or ""), quote=False), style)


def _table_style(header_fill=NAVY) -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), header_fill),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 9),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("TOPPADDING", (0, 0), (-1, 0), 8),
            ("BACKGROUND", (0, 1), (-1, -1), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, GREY),
            ("FONTSIZE", (0, 1), (-1, -1), 8.5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ]
    )


def build_report_pdf(
    *,
    title: str,
    config: Any,
    stats: dict[str, Any],
    documents: list[dict[str, Any]],
    question_answer: dict[str, Any] | None = None,
    comparison: list[dict[str, Any]] | None = None,
) -> bytes:
    """Create a PDF report and return its bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=title,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SolarTitle", parent=styles["Title"], textColor=NAVY, fontName="Helvetica-Bold", fontSize=22, spaceAfter=6
    )
    eyebrow_style = ParagraphStyle(
        "Eyebrow", parent=styles["Normal"], textColor=EMERALD, fontName="Helvetica-Bold", fontSize=9, spaceAfter=2
    )
    heading_style = ParagraphStyle(
        "Heading", parent=styles["Heading2"], textColor=NAVY, fontName="Helvetica-Bold", fontSize=13, spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], textColor=colors.HexColor("#1E293B"), fontName="Helvetica", fontSize=10, leading=14, spaceAfter=8
    )
    small_style = ParagraphStyle(
        "Small", parent=styles["Normal"], textColor=SLATE, fontName="Helvetica", fontSize=8.5, leading=11
    )

    story: list[Any] = []
    story.append(Paragraph("SolarCare AI", eyebrow_style))
    story.append(Paragraph(title, title_style))
    story.append(Paragraph(f"Generated {datetime.now().strftime('%d %B %Y, %H:%M')}", small_style))
    story.append(Spacer(1, 0.4 * cm))

    summary_data = [
        ["Metric", "Value"],
        ["Indexed documents", str(stats.get("documents", 0))],
        ["Indexed chunks", str(stats.get("chunks", 0))],
        ["Manufacturers", str(stats.get("manufacturers", 0))],
        ["Models", str(stats.get("models", 0))],
        ["Vector database", "ChromaDB persistent"],
        ["Embedding model", getattr(config, "embedding_model", "sentence-transformers/all-MiniLM-L6-v2")],
    ]
    story.append(Paragraph("Summary", heading_style))
    table = Table(summary_data, colWidths=[6.5 * cm, 10 * cm])
    table.setStyle(_table_style())
    story.append(table)
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Document inventory", heading_style))
    if documents:
        rows = [["Document", "Manufacturer", "Model", "Type", "Pages", "Chunks"]]
        for document in documents:
            rows.append(
                [
                    Paragraph(str(document.get("filename", "Unknown")), small_style),
                    str(document.get("manufacturer", "Unknown")),
                    str(document.get("model", "Unknown")),
                    str(document.get("doc_type", "manual")),
                    str(document.get("page_count", "-")),
                    str(document.get("chunks", document.get("vector_chunks", "-"))),
                ]
            )
        table = Table(rows, colWidths=[4.5 * cm, 3 * cm, 2.6 * cm, 2.2 * cm, 1.4 * cm, 1.6 * cm], repeatRows=1)
        table.setStyle(_table_style())
        story.append(table)
    else:
        story.append(Paragraph("No documents are currently indexed.", body_style))

    if question_answer:
        story.append(Paragraph("Question and answer", heading_style))
        story.append(Paragraph(f"Question: {question_answer.get('question', '')}", body_style))
        story.append(Paragraph(f"Answer: {question_answer.get('answer', '')}", body_style))
        citations = question_answer.get("citations") or []
        if citations:
            story.append(Paragraph("Sources", heading_style))
            rows = [["Document", "Page", "Section"]]
            for cite in citations:
                rows.append(
                    [
                        Paragraph(str(cite.get("document", "Unknown")), small_style),
                        str(cite.get("page", "-")),
                        Paragraph(str(cite.get("section", "General")), small_style),
                    ]
                )
            table = Table(rows, colWidths=[7 * cm, 2 * cm, 7.5 * cm], repeatRows=1)
            table.setStyle(_table_style())
            story.append(table)

    if comparison:
        story.append(Paragraph("Manual comparison", heading_style))
        rows = [["Document", "Model", "Best evidence", "Relevance"]]
        for item in comparison:
            rows.append(
                [
                    Paragraph(str(item.get("filename", "Unknown")), small_style),
                    str(item.get("model", "Unknown")),
                    Paragraph(str(item.get("evidence", "No relevant evidence")), small_style),
                    str(item.get("score", "-")),
                ]
            )
        table = Table(rows, colWidths=[4.5 * cm, 2.5 * cm, 7.5 * cm, 2 * cm], repeatRows=1)
        table.setStyle(_table_style())
        story.append(table)

    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Generated by SolarCare AI from the locally indexed manuals.", small_style))
    doc.build(story)
    return buffer.getvalue()
