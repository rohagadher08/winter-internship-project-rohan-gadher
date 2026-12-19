"""Generate static offline PDF booklets served at /resources/Guide.pdf and /resources/FAQ.pdf."""

from __future__ import annotations

from datetime import datetime, timezone
import io
from pathlib import Path
import re
from typing import Any
from xml.sax.saxutils import escape

from src.nlp_genai_engine import (
    enrich_handwriting_report_defaults,
    enrich_signature_report_defaults,
)
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

GUIDE_STEPS = [
    ("01. Letter Size (Akshar ka Aakaar)", "Large (>4.2 mm): Expressive, outgoing, attention-seeking. Medium (3.0-4.2 mm): Balanced, adaptable. Small (<3.0 mm): High concentration, analytical precision."),
    ("02. Slant (Jhukaav)", "Right Slant (>+5 deg): Emotionally open, social, future-driven. Vertical: Logical, pragmatic. Left Slant (<-4 deg): Reflective, independent, self-protective."),
    ("03. Spacing (Antaraal)", "Word spacing reflects personal social boundaries; line spacing reflects mental clarity and long-range planning capacity."),
    ("04. Pressure (Dabaav)", "Heavy pressure indicates emotional intensity, strong memory, and persistence (watch for exam fatigue). Light pressure shows sensitivity and adaptability."),
    ("05. Baseline (Aadhaar Rekha)", "Ascending baseline reveals optimism and ambition; level baseline indicates steadiness; descending baseline signals temporary fatigue or stress."),
    ("06. Margins (Haashiya)", "Balanced left margin reflects planning & respect for boundaries; narrowing margins signal caution or hurried time management."),
    ("07. Speed & Flow (Lekhan Gati)", "Fast rhythmic flow shows quick cognitive synthesis; deliberate steady pacing reflects careful verification and accuracy."),
    ("08. Loops, Strokes & Joins (Paash aur Jod)", "Full upper/lower loops reflect imagination and conversational warmth; narrow/retraced loops indicate analytical selectivity."),
    ("09. Capitals & Signature (Bade Akshar aur Hastakshar)", "Compare private handwriting against your public signature to measure confidence alignment and formal presence."),
    ("10. Final Interpretation (Antim Vyaakhya)", "Synthesize all traits holistically alongside Devanagari/regional script structure and current academic or career context."),
]

FAQ_ITEMS = [
    ("1. How accurate is Shubh Lekhan's AI handwriting and signature analysis?", "Our hybrid pipeline pairs computer vision & PyTorch deep learning stroke extraction with a Scikit-Learn Random Forest classifier verified across 1,200 multi-script samples (89.17% SRS benchmark accuracy) plus structured Generative AI synthesis."),
    ("2. Is Shubh Lekhan 100% free and does it require login?", "Yes. Every core handwriting analysis, signature check, 10-step guide, and PDF booklet is completely free with zero login or registration walls."),
    ("3. What happens to my uploaded handwriting or signature photo?", "All uploaded photos (PNG, JPG, WEBP up to 5 MB) are processed strictly in volatile server memory (RAM) and discarded immediately after inference. 0 MB of image data is stored on disk."),
    ("4. Does Shubh Lekhan support Hindi (Devanagari) and regional Indian scripts?", "Yes. It incorporates Devanagari shirorekha top-bar continuity rules alongside context for Marathi, Gujarati, Bengali, and Tamil scripts as well as English."),
    ("5. Why do you ask for 'Your full name' before analyzing a signature?", "Many handwritten initials look visually similar (for example, cursive R vs P, or M vs N). Your full name provides NLP disambiguation context for accurate first-letter analysis."),
    ("6. How should I photograph my handwriting for best results?", "Write 3-5 natural sentences in dark blue or black pen on plain unruled white A4 paper, photographed squarely in bright natural lighting without shadows or flash glare."),
    ("7. How fast do results appear?", "Signature reports return in 5-15 seconds and full 15+ trait handwriting reports complete in 10-20 seconds (under 0.5 seconds for the Python ML engine)."),
    ("8. How can Indian Class 10/12 CBSE/ICSE students benefit?", "Students and parents can spot exam stress indicators (heavy pressure, descending baselines, crowded spacing), discover primary learning styles (Visual, Reading-Writing, Kinesthetic, Auditory), and build calmer penmanship habits."),
    ("9. Can HR or corporate teams use Shubh Lekhan?", "HR teams may use our Certified Expert Consultation desk for supplementary personality awareness and corporate handwriting workshops, while observing ethical non-discriminatory hiring guidelines."),
    ("10. What Indian banking or legal signature tips should I follow?", "For PAN, Aadhaar, cheques, and property papers, maintain a consistent, reasonably legible signature—avoid erratic scribbles or loops that obscure your first initial."),
    ("11. Is this a medical, psychological, or legal forensic service?", "No. All content is strictly for educational and self-awareness purposes. It is not a medical, psychological, or legal forensic diagnosis service."),
    ("12. How do I book a 1-on-1 certified expert consultation?", "Use the Expert Consultation form on the website, or reach us Mon-Sat 9 AM-7 PM IST via +91 76210 68606 (Call/WhatsApp) or shubhlekhan.help@gmail.com (24-hr SLA)."),
]


def _styles():
    base = getSampleStyleSheet()
    title = ParagraphStyle(
        "SLTitle",
        parent=base["Title"],
        fontSize=20,
        leading=25,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    subtitle = ParagraphStyle(
        "SLSubtitle",
        parent=base["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#B45309"),
        spaceAfter=14,
    )
    heading = ParagraphStyle(
        "SLHeading",
        parent=base["Heading2"],
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#3730A3"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body = ParagraphStyle(
        "SLBody",
        parent=base["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#334155"),
        spaceAfter=6,
    )
    note = ParagraphStyle(
        "SLNote",
        parent=base["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#64748B"),
    )
    return title, subtitle, heading, body, note


def generate_guide_pdf(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm)
    title_s, sub_s, head_s, body_s, note_s = _styles()

    story = [
        Paragraph("Shubh Lekhan — Complete Handwriting & Signature Analysis Guide", title_s),
        Paragraph("India-Focused AI Graphology Companion | Educational Edition | Zero-Login & Privacy-First", sub_s),
        Paragraph(
            "Welcome to Shubh Lekhan. This guide summarizes the 10-step handwriting walkthrough, key graphology features, "
            "Indian script & signature conventions, and our 5-pillar AI technology stack (Machine Learning, Deep Learning, "
            "Prompt Engineering, Natural Language Processing, and Generative AI).",
            body_s,
        ),
        Paragraph("1. The 10-Step Guided Handwriting Walkthrough", head_s),
    ]

    for step_title, step_desc in GUIDE_STEPS:
        story.append(Paragraph(f"<b>{step_title}:</b> {step_desc}", body_s))

    story.append(Spacer(1, 6))
    story.append(Paragraph("2. Indian Script & Signature Reference", head_s))
    table_data = [
        ["Context / Style", "Key Visual Signal & Educational Interpretation"],
        ["Devanagari (Hindi / Marathi)", "Shirorekha top-bar continuity reflects mental discipline, structure, and rhythmic pacing."],
        ["Gujarati / Bengali / Tamil", "Evaluates hanging unbarred curves (Gujarati), matra bars (Bengali), and rounded loops (Tamil)."],
        ["Underlined / With a Dot", "Signals confidence, pride in execution, and decisive commitment on formal records."],
        ["Simple & Clear", "Recommended benchmark for Indian PAN, Aadhaar, cheques, and property registration."],
    ]
    tbl = Table(table_data, colWidths=[52 * mm, 120 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "Disclaimer: All content is for educational purposes. Not a medical, legal, or psychological diagnosis service. "
            "Support: shubhlekhan.help@gmail.com | +91 76210 68606.",
            note_s,
        )
    )
    doc.build(story)


def generate_faq_pdf(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm)
    title_s, sub_s, head_s, body_s, note_s = _styles()

    story = [
        Paragraph("Shubh Lekhan — Official FAQ Booklet", title_s),
        Paragraph("12 Essential Answers on AI Handwriting & Signature Analysis in India", sub_s),
    ]
    for q, a in FAQ_ITEMS:
        story.append(Paragraph(q, head_s))
        story.append(Paragraph(a, body_s))

    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Disclaimer: All content is for educational purposes. Not a medical, legal, or psychological diagnosis service. "
            "Contact: +91 76210 68606 | shubhlekhan.help@gmail.com.",
            note_s,
        )
    )
    doc.build(story)


def _pdf_safe(text: object) -> str:
    """Escape XML and strip non-Latin script runs unsupported by built-in Helvetica."""
    raw = str(text or "")
    # Remove parenthetical Devanagari/Indic runs like ' (अक्षर का आकार)' cleanly
    cleaned = re.sub(r"\s*\([^\x00-\x7F]+\)", "", raw)
    # Replace remaining non-ASCII punctuation nicely
    cleaned = (
        cleaned.replace("—", "-")
        .replace("–", "-")
        .replace("°", " deg")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )
    cleaned = cleaned.encode("latin-1", "ignore").decode("latin-1")
    return escape(re.sub(r"\s+", " ", cleaned).strip())


def _draw_page_chrome(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 13 * mm, 192 * mm, 13 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(18 * mm, 9 * mm, "Shubh Lekhan AI Master Graphology Dossier | Educational Use Only | +91 76210 68606")
    canvas.drawRightString(192 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _styled_table(rows: list[list[Any]], col_widths: list[float], header_hex: str = "#1E293B", zebra_hex: str = "#F8FAFC") -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_hex)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9.2),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(zebra_hex), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return tbl


def _build_banner_and_kpi(title_label: str, full_name: str, subtitle: str, kpis: list[tuple[str, str]]) -> list[Any]:
    generated_utc = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    hdr_style = ParagraphStyle("Hdr", fontSize=11.5, leading=14, textColor=colors.white, fontName="Helvetica-Bold")
    hdr_r_style = ParagraphStyle("HdrR", fontSize=8.5, leading=12, textColor=colors.HexColor("#FDE68A"), alignment=2)
    header_tbl = Table(
        [[Paragraph(title_label, hdr_style), Paragraph(f"Generated: {generated_utc}<br/>RAM-Only (0 MB Stored)", hdr_r_style)]],
        colWidths=[116 * mm, 58 * mm],
    )
    header_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#3730A3")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )

    _, sub_s, _, body_s, _ = _styles()
    name_s = ParagraphStyle("RepName", fontSize=18, leading=22, fontName="Helvetica-Bold", textColor=colors.HexColor("#0F172A"), spaceAfter=4)

    kpi_cells = []
    for lbl, val in kpis:
        kpi_cells.append(
            Paragraph(
                f"<font size='8' color='#64748B'><b>{_pdf_safe(lbl).upper()}</b></font><br/>"
                f"<font size='10.5' color='#1E293B'><b>{_pdf_safe(val)}</b></font>",
                body_s,
            )
        )
    kpi_tbl = Table([kpi_cells], colWidths=[43.5 * mm] * len(kpi_cells))
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EEF2FF")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#A5B4FC")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C7D2FE")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return [header_tbl, Spacer(1, 10), Paragraph(f"Subject: {_pdf_safe(full_name)}", name_s), Paragraph(_pdf_safe(subtitle), sub_s), kpi_tbl, Spacer(1, 8)]


def _append_master_and_correction(story: list[Any], enriched: dict[str, Any], section_start_idx: int) -> None:
    _, _, head_s, body_s, note_s = _styles()
    bold_body = ParagraphStyle("BoldBody", parent=body_s, fontName="Helvetica-Bold", textColor=colors.HexColor("#0F172A"))

    conf = enriched["confidence_assessment"]
    story.append(Paragraph(f"{section_start_idx}. Master Decoder Evaluation: Confidence &amp; Fearlessness", head_s))
    story.append(
        Paragraph(
            f"<b>Confidence Level:</b> {conf['confidence_score']}/100 ({_pdf_safe(conf['confidence_level'])}) &nbsp;|&nbsp; "
            f"<b>Fearless Index:</b> {conf['fearless_score']}/100 ({_pdf_safe(conf['fearless_status'])})",
            bold_body,
        )
    )
    story.append(Paragraph(_pdf_safe(conf["explanation"]), body_s))
    for sec in enriched["master_decoder_sections"]:
        story.append(Paragraph(f"<b>{_pdf_safe(sec['heading'])}:</b> {_pdf_safe(sec['detail'])}", body_s))

    story.append(Paragraph(f"{section_start_idx + 1}. Detected Mistakes &amp; Immediate Corrections", head_s))
    m_rows = [["Observed Mistake / Pattern", "Practical Impact", "Exact Correction Step"]]
    for m in enriched["detected_mistakes"]:
        m_rows.append([Paragraph(_pdf_safe(m["mistake"]), bold_body), Paragraph(_pdf_safe(m["impact"]), body_s), Paragraph(_pdf_safe(m["fix"]), body_s)])
    story.append(_styled_table(m_rows, [48 * mm, 60 * mm, 66 * mm], header_hex="#991B1B", zebra_hex="#FEF2F2"))

    story.append(Paragraph(f"{section_start_idx + 2}. 21-Day Step-by-Step Correction Roadmap &amp; Do's / Don'ts", head_s))
    for step in enriched["correction_roadmap"]:
        story.append(Paragraph(f"• <b>{_pdf_safe(step['phase'])}:</b> {_pdf_safe(step['action'])}", body_s))

    dd_rows = [["Recommended Practice (DO)", "Habit to Avoid (DON'T)"]]
    for pair in enriched["dos_and_donts"]:
        dd_rows.append([Paragraph(_pdf_safe(pair["do"]), body_s), Paragraph(_pdf_safe(pair["dont"]), body_s)])
    story.append(Spacer(1, 4))
    story.append(_styled_table(dd_rows, [87 * mm, 87 * mm], header_hex="#065F46", zebra_hex="#ECFDF5"))

    cal = enriched.get("real_world_calibration") or {}
    comps = cal.get("comparisons") or []
    if comps:
        story.append(Paragraph(f"{section_start_idx + 3}. Real-World Corpus Benchmark Calibration", head_s))
        story.append(Paragraph(f"Reference Benchmark: {_pdf_safe(cal.get('corpus_label', ''))}", body_s))
        c_rows = [["Stroke Measurement", "Your Value", "Real Corpus Median", "Real-World Percentile"]]
        for c in comps:
            c_rows.append([
                _pdf_safe(c.get("metric", "")),
                str(c.get("user_value", "")),
                str(c.get("real_median", "")),
                f"{c.get('percentile', 50)}th percentile",
            ])
        story.append(_styled_table(c_rows, [62 * mm, 34 * mm, 38 * mm, 40 * mm], header_hex="#1E293B", zebra_hex="#F8FAFC"))

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "Disclaimer: All content is for educational purposes. Not a medical, legal, or psychological diagnosis service. "
            "Certified Graphology Support: +91 76210 68606 | shubhlekhan.help@gmail.com.",
            note_s,
        )
    )


def generate_signature_report_pdf_bytes(report: dict[str, Any]) -> bytes:
    """Generate a structured executive Signature Analysis PDF strictly in memory."""
    enriched = enrich_signature_report_defaults(report)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=18 * mm)
    _, _, head_s, body_s, _ = _styles()

    conf = enriched["confidence_assessment"]
    story = _build_banner_and_kpi(
        title_label="SHUBH LEKHAN - MASTER SIGNATURE ANALYSIS REPORT",
        full_name=enriched["full_name"],
        subtitle=f"Detected Signature Style: {enriched['detected_style']} | Bilingual AI Graphology Decoder",
        kpis=[
            ("Signature Style", enriched["detected_style"]),
            ("Confidence Level", f"{conf['confidence_score']}/100 ({conf['confidence_level']})"),
            ("Fearless Index", f"{conf['fearless_score']}/100 ({conf['fearless_status']})"),
            ("Privacy Mode", "Stateless RAM (0 MB)"),
        ],
    )

    story.append(Paragraph(_pdf_safe(enriched["summary"]), body_s))
    story.append(Paragraph(f"<b>First-Letter NLP Disambiguation:</b> {_pdf_safe(enriched['first_letter_disambiguation'])}", body_s))

    story.append(Paragraph("1. Behavioral Signature Traits &amp; Indian Context", head_s))
    for idx, trait in enumerate(enriched["key_traits"], start=1):
        story.append(Paragraph(f"• <b>Insight {idx}:</b> {_pdf_safe(trait)}", body_s))

    ctx = enriched["indian_context"]
    ctx_rows = [
        ["Indian Professional & Legal Dimension", "Master Evaluation & Advice"],
        ["Legal Weight (PAN / Aadhaar / Cheques)", Paragraph(_pdf_safe(ctx["legal_weight"]), body_s)],
        ["First Impression (Offer Letters & Clients)", Paragraph(_pdf_safe(ctx["first_impression"]), body_s)],
        ["Mirror of Your Mind (Public vs Private)", Paragraph(_pdf_safe(ctx["mirror_of_mind"]), body_s)],
    ]
    story.append(Spacer(1, 4))
    story.append(_styled_table(ctx_rows, [56 * mm, 118 * mm], header_hex="#1E293B", zebra_hex="#F8FAFC"))

    sig_m = enriched["signature_metrics"]
    dl_m = enriched["dl_metrics"]
    story.append(Paragraph("2. PyTorch Deep Learning &amp; Geometric Measurements", head_s))
    m_rows = [
        ["Metric", "Measured Value", "Metric", "Measured Value"],
        ["Aspect Ratio", str(sig_m.get("aspect_ratio", "-")), "Ink Density", str(sig_m.get("ink_density", "-"))],
        ["Underline Score", str(sig_m.get("underline_score", "-")), "Enclosure Score", str(sig_m.get("enclosure_score", "-"))],
        ["Terminal Dot Score", str(sig_m.get("terminal_dot_score", "-")), "1st-Letter Ratio", f"{sig_m.get('first_letter_dominance', '-')}x"],
        ["Slant Angle", f"{sig_m.get('slant_angle_deg', '-')} deg", "DL Stroke Sharpness", str(dl_m.get("dl_stroke_sharpness", "-"))],
    ]
    story.append(_styled_table(m_rows, [42 * mm, 45 * mm, 42 * mm, 45 * mm], header_hex="#3730A3", zebra_hex="#EEF2FF"))

    _append_master_and_correction(story, enriched, section_start_idx=3)
    doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)
    return buf.getvalue()


def generate_handwriting_report_pdf_bytes(report: dict[str, Any]) -> bytes:
    """Generate a structured multi-page Handwriting Analysis PDF strictly in memory."""
    enriched = enrich_handwriting_report_defaults(report)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=18 * mm)
    _, _, head_s, body_s, _ = _styles()

    conf = enriched["confidence_assessment"]
    story = _build_banner_and_kpi(
        title_label="SHUBH LEKHAN - MASTER HANDWRITING ANALYSIS DOSSIER",
        full_name=enriched["full_name"],
        subtitle=f"Script: {enriched['script_type']} | Personality Archetype: {enriched['archetype']}",
        kpis=[
            ("Archetype", enriched["archetype"]),
            ("Confidence Level", f"{conf['confidence_score']}/100 ({conf['confidence_level']})"),
            ("Fearless Index", f"{conf['fearless_score']}/100 ({conf['fearless_status']})"),
            ("Stress Load", enriched["stress_indicator"]),
        ],
    )

    story.append(Paragraph(_pdf_safe(enriched.get("executive_summary", "")), body_s))
    story.append(
        Paragraph(
            f"<b>Learning Style:</b> {_pdf_safe(enriched.get('learning_style', 'Visual & Structured Notes'))} &nbsp;|&nbsp; "
            f"<b>Career Alignment:</b> {_pdf_safe(', '.join(enriched.get('careers') or ['Engineering', 'Management', 'Research']))}",
            body_s,
        )
    )

    if enriched.get("class_probabilities"):
        story.append(Paragraph("1. Scikit-Learn Personality Probability Breakdown", head_s))
        p_rows = [["Personality Archetype Class", "Model Probability"]]
        for cls_name, pct in enriched["class_probabilities"].items():
            p_rows.append([_pdf_safe(cls_name), f"{pct}%"])
        story.append(_styled_table(p_rows, [120 * mm, 54 * mm], header_hex="#3730A3", zebra_hex="#EEF2FF"))

    if enriched.get("traits"):
        story.append(Paragraph("2. Complete 15+ Graphology Trait Evaluation", head_s))
        t_rows = [["Graphology Trait", "Measured", "Level", "Psychological Meaning"]]
        for t in enriched["traits"][:16]:
            t_rows.append([
                Paragraph(_pdf_safe(t.get("trait", "")), body_s),
                Paragraph(_pdf_safe(t.get("measurement", "")), body_s),
                Paragraph(_pdf_safe(t.get("level", "")), body_s),
                Paragraph(_pdf_safe(t.get("meaning", "")), body_s),
            ])
        story.append(_styled_table(t_rows, [45 * mm, 30 * mm, 26 * mm, 73 * mm], header_hex="#1E293B", zebra_hex="#F8FAFC"))

    _append_master_and_correction(story, enriched, section_start_idx=3)
    doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)
    return buf.getvalue()


def generate_all_pdfs(resources_dir: str | Path | None = None) -> tuple[Path, Path]:
    base = Path(resources_dir) if resources_dir else Path(__file__).resolve().parent.parent / "static" / "resources"
    guide = base / "Guide.pdf"
    faq = base / "FAQ.pdf"
    generate_guide_pdf(guide)
    generate_faq_pdf(faq)
    return guide, faq


if __name__ == "__main__":
    g, f = generate_all_pdfs()
    print(f"Generated {g} ({g.stat().st_size} bytes) and {f} ({f.stat().st_size} bytes)")
