from __future__ import annotations
from pathlib import Path
try:
    from reportlab.platypus import SimpleDocTemplate, Paragraph
except ImportError as e:
    raise ImportError(
        "PDF reporting requires optional dependency 'reportlab'. "
        "Install with: pip install slcas[reporting]"
    ) from e
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4


def html_to_pdf(html_string: str, output_path: str | Path):
    """
    Basic HTML-to-PDF using ReportLab.
    This does NOT interpret full HTML; we treat it as simple paragraphs.
    Good enough for diagnostics & reporting layer tests.
    """
    output_path = Path(output_path)

    styles = getSampleStyleSheet()
    story = [Paragraph(html_string, styles["Normal"])]

    doc = SimpleDocTemplate(str(output_path), pagesize=A4)
    doc.build(story)

