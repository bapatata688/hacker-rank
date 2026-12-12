#!/usr/bin/env python3
"""Generate the English AI Interview Technical Defense PDF for HackerRank Orchestrate Dec 2026.

Dynamically parses final metrics from `code/evaluation/evaluation.md` and
`code/evaluation/usage_report.md` and compiles a professionally formatted,
interview-ready PDF using ReportLab.

Usage:
    python docs/generate_defense_pdf.py \
        --eval-md code/evaluation/evaluation.md \
        --usage-md code/evaluation/usage_report.md \
        --out docs/AI_Interview_Defense_Prep.pdf
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Color Palette & Constants
# ---------------------------------------------------------------------------

NAVY = colors.HexColor("#0F2744")
TEAL = colors.HexColor("#0D6E8A")
SLATE = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#526071")
LIGHT_BG = colors.HexColor("#F1F6FA")
ROW_ALT = colors.HexColor("#F7FAFC")
BORDER = colors.HexColor("#CBD5E1")
AMBER_BG = colors.HexColor("#FFFBEB")
AMBER_BORDER = colors.HexColor("#D97706")
GREEN_BG = colors.HexColor("#ECFDF5")
GREEN_BORDER = colors.HexColor("#059669")
CODE_BG = colors.HexColor("#F8FAFC")


def _xml(text: Any) -> str:
    """Escape raw text safely for ReportLab Paragraph XML."""
    return escape(str(text if text is not None else ""))


def _md_inline(text: str) -> str:
    """Convert minimal inline markdown (`code`, **bold**) to safe ReportLab XML."""
    escaped = _xml(text)
    escaped = re.sub(r"`([^`]+)`", r"<font name='Courier' size='8.5'>\1</font>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", escaped)
    escaped = escaped.replace("\n", "<br/>")
    return escaped


def _strip_md(val: str) -> str:
    return val.strip().strip("`").replace("**", "").strip()


# ---------------------------------------------------------------------------
# Dynamic Markdown Parsers (evaluation.md & usage_report.md)
# ---------------------------------------------------------------------------


def _parse_markdown_table(lines: list[str], start_idx: int) -> tuple[list[str], list[list[str]], int]:
    """Parse a GitHub-flavored markdown table starting at `start_idx`."""
    headers: list[str] = []
    rows: list[list[str]] = []
    idx = start_idx

    if idx >= len(lines) or not lines[idx].strip().startswith("|"):
        return headers, rows, idx

    headers = [_strip_md(c) for c in lines[idx].strip().strip("|").split("|")]
    idx += 1
    # Skip separator row | --- | --- |
    if idx < len(lines) and re.match(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$", lines[idx]):
        idx += 1

    while idx < len(lines):
        s = lines[idx].strip()
        if not s.startswith("|"):
            break
        cells = [_strip_md(c) for c in s.strip("|").split("|")]
        rows.append(cells)
        idx += 1

    return headers, rows, idx


def parse_evaluation_md(path: Path) -> dict[str, Any]:
    """Extract metadata, summary metrics, sample parity, LLM judge, and verdict stats."""
    data: dict[str, Any] = {
        "exists": path.exists(),
        "empty": True,
        "meta": {},
        "summary_metrics": [],
        "judge_rows": [],
        "total_cases": 0,
        "warn_cases": [],
        "fail_cases": [],
    }
    if not path.exists():
        return data

    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return data
    data["empty"] = False
    lines = text.splitlines()

    in_section = ""
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("## "):
            in_section = line[3:].strip()
            i += 1
            continue

        if line.startswith("- **") and ":**" in line:
            m = re.match(r"-\s*\*\*([^*:]+):\*\*\s*(.+)$", line)
            if m:
                data["meta"][m.group(1).strip()] = _strip_md(m.group(2))

        if line.startswith("|"):
            headers, rows, next_i = _parse_markdown_table(lines, i)
            if in_section == "Summary Metrics":
                for r in rows:
                    if len(r) >= 3:
                        data["summary_metrics"].append(
                            {"metric": r[0], "count": r[1], "rate": r[2]}
                        )
            elif in_section.startswith("Optional Gemini Semantic Judge"):
                for r in rows:
                    if len(r) >= 6:
                        data["judge_rows"].append(
                            {
                                "case_id": r[0],
                                "verdict": r[1],
                                "evidence_ok": r[2],
                                "reasoning_ok": r[3],
                                "decision_ok": r[4],
                                "summary": r[5],
                            }
                        )
            elif in_section.startswith("Per-Case Verdicts"):
                data["total_cases"] = len(rows)
                for r in rows:
                    if len(r) >= 7:
                        verdict = r[5].upper()
                        if verdict == "WARN":
                            data["warn_cases"].append({"case_id": r[1], "reason": r[6]})
                        elif verdict == "FAIL":
                            data["fail_cases"].append({"case_id": r[1], "reason": r[6]})
            i = next_i
            continue
        i += 1

    return data


def parse_usage_md(path: Path) -> dict[str, Any]:
    """Extract run metadata, overall totals, by-model, by-stage, and media attribution."""
    data: dict[str, Any] = {
        "exists": path.exists(),
        "empty": True,
        "meta": {},
        "totals": [],
        "by_model": [],
        "by_stage": [],
        "media_preanalysis": {
            "meta": {},
            "inline_summary": "",
            "by_model": [],
        },
    }
    if not path.exists():
        return data

    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return data
    data["empty"] = False
    lines = text.splitlines()

    in_section = ""
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("## "):
            in_section = line[3:].strip()
            i += 1
            continue

        if line.startswith("- **") and ":**" in line:
            m = re.match(r"-\s*\*\*([^*:]+):\*\*\s*(.+)$", line)
            if m:
                key = m.group(1).strip()
                val = _strip_md(m.group(2))
                if in_section.startswith("Separate Media Pre-Analysis"):
                    if "| **Input:**" in m.group(2) or "**Calls:**" in line:
                        data["media_preanalysis"]["inline_summary"] = line.lstrip("- ").strip()
                    else:
                        data["media_preanalysis"]["meta"][key] = val
                else:
                    data["meta"][key] = val

        if line.startswith("|"):
            _, rows, next_i = _parse_markdown_table(lines, i)
            if in_section.startswith("Overall Run Totals"):
                for r in rows:
                    if len(r) >= 3:
                        data["totals"].append({"metric": r[0], "total": r[1], "avg": r[2]})
            elif in_section == "Breakdown by Model":
                for r in rows:
                    if len(r) >= 10:
                        data["by_model"].append(
                            {
                                "provider": r[0],
                                "model": r[1],
                                "calls": r[2],
                                "input_tokens": r[3],
                                "output_tokens": r[4],
                                "thought_tokens": r[5],
                                "cached_tokens": r[6],
                                "total_tokens": r[7],
                                "latency_ms": r[8],
                                "cost_usd": r[9],
                            }
                        )
            elif in_section == "Breakdown by Stage":
                for r in rows:
                    if len(r) >= 8:
                        data["by_stage"].append(
                            {
                                "stage": r[0],
                                "calls": r[1],
                                "input_tokens": r[2],
                                "output_tokens": r[3],
                                "thought_tokens": r[4],
                                "cached_tokens": r[5],
                                "total_tokens": r[6],
                                "cost_usd": r[7],
                            }
                        )
            elif in_section.startswith("Separate Media Pre-Analysis"):
                for r in rows:
                    if len(r) >= 7:
                        data["media_preanalysis"]["by_model"].append(
                            {
                                "model": r[0],
                                "calls": r[1],
                                "input_tokens": r[2],
                                "output_tokens": r[3],
                                "thought_tokens": r[4],
                                "total_tokens": r[5],
                                "cost_usd": r[6],
                            }
                        )
            i = next_i
            continue
        i += 1

    return data


# ---------------------------------------------------------------------------
# ReportLab Styles & Layout Helpers
# ---------------------------------------------------------------------------


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "CoverEyebrow": ParagraphStyle(
            "CoverEyebrow",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#7DD3FC"),
            spaceAfter=6,
        ),
        "CoverTitle": ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=25,
            textColor=colors.white,
            alignment=TA_LEFT,
            spaceAfter=6,
        ),
        "CoverSubtitle": ParagraphStyle(
            "CoverSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#E2E8F0"),
            spaceAfter=0,
        ),
        "H1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13.5,
            leading=17,
            textColor=NAVY,
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.8,
            leading=14,
            textColor=TEAL,
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.2,
            textColor=SLATE,
            spaceAfter=5,
        ),
        "Bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.1,
            leading=12.8,
            textColor=SLATE,
            leftIndent=14,
            firstLineIndent=-9,
            spaceAfter=3.2,
        ),
        "CalloutTitle": ParagraphStyle(
            "CalloutTitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.3,
            leading=12.5,
            textColor=NAVY,
            spaceAfter=3,
        ),
        "CalloutBody": ParagraphStyle(
            "CalloutBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.9,
            leading=12.3,
            textColor=SLATE,
            spaceAfter=0,
        ),
        "CodeBlock": ParagraphStyle(
            "CodeBlock",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=7.8,
            leading=10.5,
            textColor=SLATE,
        ),
        "TblHeader": ParagraphStyle(
            "TblHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=10.5,
            textColor=colors.white,
        ),
        "TblCell": ParagraphStyle(
            "TblCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.1,
            leading=10.6,
            textColor=SLATE,
        ),
        "TblCellBold": ParagraphStyle(
            "TblCellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.1,
            leading=10.6,
            textColor=NAVY,
        ),
        "KpiLabel": ParagraphStyle(
            "KpiLabel",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=9.5,
            textColor=MUTED,
            alignment=TA_CENTER,
        ),
        "KpiValue": ParagraphStyle(
            "KpiValue",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=15.5,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "KpiSub": ParagraphStyle(
            "KpiSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.4,
            leading=9.5,
            textColor=TEAL,
            alignment=TA_CENTER,
        ),
        "QATitle": ParagraphStyle(
            "QATitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.4,
            leading=12.6,
            textColor=NAVY,
            spaceAfter=3,
        ),
        "QAAnswer": ParagraphStyle(
            "QAAnswer",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.9,
            leading=12.4,
            textColor=SLATE,
            spaceAfter=0,
        ),
    }


def _section_header(num: str, title: str, styles: dict[str, ParagraphStyle]) -> list[Any]:
    return [
        Paragraph(f"SECTION {num} &nbsp;|&nbsp; {_xml(title)}", styles["H1"]),
        HRFlowable(width="100%", thickness=1.1, color=TEAL, spaceBefore=0, spaceAfter=6),
    ]


def _bullet(md_text: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    return Paragraph(f"&bull;&nbsp; {_md_inline(md_text)}", styles["Bullet"])


def _callout(
    title: str,
    body_md: str,
    styles: dict[str, ParagraphStyle],
    *,
    tone: str = "info",
) -> Table:
    if tone == "warn":
        bg = AMBER_BG
        accent = AMBER_BORDER
    elif tone == "ok":
        bg = GREEN_BG
        accent = GREEN_BORDER
    else:
        bg = LIGHT_BG
        accent = TEAL

    inner = [
        [Paragraph(_md_inline(title), styles["CalloutTitle"])],
        [Paragraph(_md_inline(body_md), styles["CalloutBody"])],
    ]
    tbl = Table(inner, colWidths=[7.1 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, accent),
                ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (0, 0), 6),
                ("BOTTOMPADDING", (0, 0), (0, 0), 1),
                ("TOPPADDING", (0, 1), (0, 1), 1),
                ("BOTTOMPADDING", (0, 1), (0, 1), 6),
            ]
        )
    )
    return tbl


def _styled_table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    *,
    bold_first_col: bool = True,
) -> Table:
    data = [[Paragraph(_xml(h), styles["TblHeader"]) for h in headers]]
    for row in rows:
        rendered_row = []
        for c_idx, cell in enumerate(row):
            st = styles["TblCellBold"] if (bold_first_col and c_idx == 0) else styles["TblCell"]
            rendered_row.append(Paragraph(_md_inline(str(cell)), st))
        data.append(rendered_row)

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]
    for r_idx in range(1, len(data)):
        if r_idx % 2 == 0:
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), ROW_ALT))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _qa_card(q_num: int, question: str, answer_md: str, styles: dict[str, ParagraphStyle]) -> KeepTogether:
    box = Table(
        [
            [Paragraph(f"Q{q_num}. {_md_inline(question)}", styles["QATitle"])],
            [Paragraph(f"<b>Model Answer:</b> {_md_inline(answer_md)}", styles["QAAnswer"])],
        ],
        colWidths=[7.1 * inch],
    )
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), LIGHT_BG),
                ("BACKGROUND", (0, 1), (0, 1), colors.white),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, NAVY),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return KeepTogether([box, Spacer(1, 6)])


def _draw_page_chrome(canvas: Any, doc: Any) -> None:
    """Render running header and footer on every page after page 1."""
    canvas.saveState()
    page_num = canvas.getPageNumber()
    width, height = letter
    if page_num > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(0.65 * inch, height - 0.52 * inch, width - 0.65 * inch, height - 0.52 * inch)
        canvas.setFont("Helvetica-Bold", 7.8)
        canvas.setFillColor(NAVY)
        canvas.drawString(
            0.65 * inch,
            height - 0.44 * inch,
            "\"Are the Campaigns Working?\" — 30-Minute AI Interview Technical Defense Brief",
        )
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(
            width - 0.65 * inch,
            height - 0.44 * inch,
            "HackerRank Orchestrate · Dec 2026",
        )

    # Footer on all pages
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(0.65 * inch, 0.52 * inch, width - 0.65 * inch, 0.52 * inch)
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        0.65 * inch,
        0.37 * inch,
        "Gemini AI Studio Free Tier ($0.00) · google-genai 3.9.0 Interactions API",
    )
    canvas.drawRightString(width - 0.65 * inch, 0.37 * inch, f"Page {page_num}")
    canvas.restoreState()


# ---------------------------------------------------------------------------
# Document Assembly
# ---------------------------------------------------------------------------


def build_pdf(
    *,
    eval_md_path: Path,
    usage_md_path: Path,
    out_pdf_path: Path,
) -> None:
    eval_data = parse_evaluation_md(eval_md_path)
    usage_data = parse_usage_md(usage_md_path)
    styles = _build_styles()
    story: list[Any] = []

    # Extract key live metrics for KPI strip and dynamic sections
    eval_summary_map = {m["metric"]: m for m in eval_data["summary_metrics"]}
    overall_pass_str = eval_summary_map.get("Overall PASS", {}).get("count", "Pending")
    overall_pass_rate = eval_summary_map.get("Overall PASS", {}).get("rate", "Awaiting final run")
    ev_pass_str = eval_summary_map.get("Evidence PASS", {}).get("count", "Pending")
    rs_pass_str = eval_summary_map.get("Reasoning PASS", {}).get("count", "Pending")
    dc_pass_str = eval_summary_map.get("Decision PASS", {}).get("count", "Pending")

    usage_totals_map = {t["metric"]: t for t in usage_data["totals"]}
    total_calls_str = usage_totals_map.get("Model Calls", {}).get("total", "Pending")
    total_tokens_str = usage_totals_map.get("Total Tokens", {}).get("total", "Pending")
    avg_tokens_str = usage_totals_map.get("Total Tokens", {}).get("avg", "Pending")
    total_cost_str = usage_totals_map.get("Estimated Cost (USD)", {}).get("total", "$0.00")

    run_id_str = eval_data["meta"].get("Run ID") or usage_data["meta"].get("Target Run ID") or "Pending"

    # -----------------------------------------------------------------------
    # Cover Banner + Executive KPI Strip
    # -----------------------------------------------------------------------
    banner = Table(
        [
            [
                Paragraph(
                    "HACKERRANK ORCHESTRATE DECEMBER 2026 · TECHNICAL DEFENSE DOSSIER",
                    styles["CoverEyebrow"],
                )
            ],
            [
                Paragraph(
                    "\"Are the Campaigns Working?\" — AI Agent &amp; Evaluator Defense Prep",
                    styles["CoverTitle"],
                )
            ],
            [
                Paragraph(
                    "30-Minute AI Interview Preparation Guide · Architecture, Multimodal VLM Caching, "
                    "Gemini Free-Tier Optimization, Deterministic Self-Repair, Audit Results &amp; Technical Q&amp;A",
                    styles["CoverSubtitle"],
                )
            ],
        ],
        colWidths=[7.1 * inch],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (0, 0), 14),
                ("BOTTOMPADDING", (0, 0), (0, 0), 2),
                ("TOPPADDING", (0, 1), (0, 1), 2),
                ("BOTTOMPADDING", (0, 1), (0, 1), 4),
                ("TOPPADDING", (0, 2), (0, 2), 2),
                ("BOTTOMPADDING", (0, 2), (0, 2), 14),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    # 4-Column Executive KPI Strip
    kpi_cells = [
        [
            Paragraph("SCORED AUDIT PASS", styles["KpiLabel"]),
            Paragraph("EVIDENCE / DEC / REAS", styles["KpiLabel"]),
            Paragraph("INFERENCE TOKENS", styles["KpiLabel"]),
            Paragraph("API SPEND (FREE TIER)", styles["KpiLabel"]),
        ],
        [
            Paragraph(_xml(overall_pass_str), styles["KpiValue"]),
            Paragraph(_xml(f"{ev_pass_str.split('/')[0].strip()} / {dc_pass_str.split('/')[0].strip()} / {rs_pass_str.split('/')[0].strip()}" if "/" in ev_pass_str else "Pending"), styles["KpiValue"]),
            Paragraph(_xml(total_tokens_str), styles["KpiValue"]),
            Paragraph(_xml(total_cost_str), styles["KpiValue"]),
        ],
        [
            Paragraph(_xml(overall_pass_rate), styles["KpiSub"]),
            Paragraph("500-case deterministic gate", styles["KpiSub"]),
            Paragraph(_xml(f"Calls: {total_calls_str} · Avg: {avg_tokens_str}/req"), styles["KpiSub"]),
            Paragraph(_xml(f"Run ID: {run_id_str}"), styles["KpiSub"]),
        ],
    ]
    kpi_tbl = Table(kpi_cells, colWidths=[1.775 * inch] * 4)
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, TEAL),
                ("LINEBEFORE", (1, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 2),
                ("TOPPADDING", (0, 2), (-1, 2), 1),
                ("BOTTOMPADDING", (0, 2), (-1, 2), 6),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 8))

    # -----------------------------------------------------------------------
    # SECTION 1: Executive Overview & Challenge Framing
    # -----------------------------------------------------------------------
    story.extend(_section_header("1", "Executive Overview & Challenge Framing", styles))
    story.append(
        Paragraph(
            _md_inline(
                "The **\"Are the Campaigns Working?\"** challenge evaluates whether an AI agent can act as a "
                "rigorous marketing analytics and media-allocation strategist across **30 client campaigns** "
                "(`campaign_01`–`campaign_30`, 40 distinct brands) and **500 scored requests** (`dataset/marketing_requests.csv`), "
                "validated against **37 disjoint worked sample cases** (`dataset/sample_marketing_requests.csv` / "
                "`dataset/sample_output.csv`, zero `case_id` overlap). Each request supplies an `as_of` cutoff date, "
                "a `decision_deadline`, a `budget_usd`, a primary `objective`, a `success_event`, and a secondary "
                "guardrail (`secondary_metric`, `secondary_operator`, `secondary_limit_pct`), and requires an 8-column "
                "UTF-8 LF CSV row containing strict JSON arrays and a grounded rationale."
            ),
            styles["Body"],
        )
    )

    sec1_rows = [
        [
            "Temporal Cutoff (`as_of`)",
            "All SQLite evidence (`delivery_date`, `reported_on`, `effective_on`) MUST satisfy `<= as_of`. "
            "Future-dated reports, post-cutoff limit changes, and un-settled counts cannot influence decisions.",
        ],
        [
            "Objective 1: `cost_per_outcome`\n(418 scored / 34 sample)",
            "Rank passing eligible campaign placements strictly from lowest to highest `spend_usd / qualifying_outcomes` "
            "(requiring settled `qualifying_outcomes > 0` and `meets_limit == True`) and allocate greedily up to caps.",
        ],
        [
            "Objective 2: `max_confirmed_outcomes`\n(30 scored / 1 sample)",
            "Maximize confirmed qualifying outcomes within budget and spend caps; for indivisible fixed-block quotes, "
            "forecast `floor(quoted_budget * hist_outcomes / hist_spend)` (`status=\"projected\"`) and book at most one block.",
        ],
        [
            "Objective 3: `net_value`\n(52 scored / 2 sample)",
            "Three distinct variants: (A) CSV `outcome_value_usd` provided (36 scored rows: `$26`/`$42`): "
            "`outcomes * outcome_value_usd - spend_usd`, ranked by net return per ad dollar; "
            "(B) per-ad signed contribution stated in `question` (`outcome_value_usd` blank); "
            "(C) mutually exclusive full-budget reservations with `incentive_cost_usd` (10 scored rows: `$0.55`–`$3.00`): "
            "`floor(price * hist_outcomes / hist_spend) * (signed_contrib - incentive_cost_usd) - price`, booking only if `> 0`.",
        ],
        [
            "Secondary Guardrails\n(`<=` 490 scored, `>=` 10 scored)",
            "Enforces percentage limits (`numerator / denominator * 100`) using both `<=` (e.g., cancellation/refund rate) "
            "and `>=` (e.g., completion/retention rate). Combined account-wide/bundle rules pool `sum(num)/sum(den)` only when explicitly instructed.",
        ],
    ]
    story.append(
        _styled_table(
            ["Dimension", "Contract & Operational Semantics"],
            sec1_rows,
            [2.05 * inch, 5.05 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        _callout(
                "Core Architectural Thesis (30-Second Elevator Pitch)",
                "Instead of an unconstrained multi-turn LLM loop that burns free-tier RPD and invites arithmetic or post-cutoff hallucinations, "
                "we built a **zero-leakage read-only ground-truth engine (`data_tools.py`) + deduplicated Gemini VLM creative cache (`creative_analyzer.py`) "
                "+ 1-call-per-case Gemini Interactions reasoning (`agent.py`) + deterministic invariant verifier with targeted self-repair (`verifier.py`)**. "
                "Every quantitative constraint is verified deterministically before checkpointing, while Gemini handles complex cross-table synthesis, "
                "natural-language question constraints, A/B confounding analysis, and multimodal creative recommendations.",
                styles,
                tone="info",
            )
        )
    story.append(Spacer(1, 6))
    story.append(Paragraph("1.1 Numbers to Memorize at a Glance &amp; Verbatim Opening Pitch", styles["H2"]))
    cheat_rows = [
        ["Scope & Dataset", "30 campaigns (40 brands) · 500 scored requests · 37 sample cases · 8 read-only SQLite DBs · 221 ads · 88 media files"],
        ["VLM Creative Cache", "213 media ads -> 80 unique media_signature groups (3 smoke + 77 media_preanalysis_full; 177,664 tokens; $0.00)"],
        ["Final Audit Score", "500 / 500 PASS (100.00%) · 0 WARN · 0 FAIL · Evidence 500/500 · Reasoning 500/500 · Decision 500/500 · 44/44 pytest"],
        ["Final Token & Cost", "681 calls (511 inference + 170 repair, 1.36/req) · 8,409,900 tokens (1,199,204 cached) · $0.00 Free Tier"],
        ["Live Model Mix", "gemini-3.1-flash-lite (415) · gemini-3.5-flash-lite (265) · gemini-3.6-flash (1) · auto-429 fallback at case_457"],
        ["Hardening Jump", "Sample v1 (62.2% exact) -> v2 (89.2% exact, 37/37 Decision PASS) -> Scored 489/500 -> tightened verifier -> 500/500 PASS"],
    ]
    story.append(
        _styled_table(
            ["Memorize This", "Exact Verified Fact to Cite Out Loud"],
            cheat_rows,
            [1.65 * inch, 5.45 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        _callout(
            "2-Minute Verbatim Spoken Walkthrough Script (Rehearse Aloud)",
            "\"For 'Are the Campaigns Working?', I built a neuro-symbolic campaign planning agent and independent evaluator across 30 campaigns, "
            "8 SQLite databases, and 88 creative files under a strict $0.00 Gemini AI Studio Free-Tier constraint. First, `data_tools.py` opens all "
            "8 databases read-only and enforces `<= as_of` cutoffs across snapshots, effective-dated spend caps, exact `Fraction` boundary math, and "
            "A/B arm pooling without coercing pending values to zero. Second, instead of burning 500x video tokens, `creative_analyzer.py` deduplicates "
            "the 213 media-bearing ads into 80 unique `media_signature` groups and caches structured VLM insights once (`media_insights.json`), leaving "
            "all 500 inference calls at zero extra VLM tokens. Third, `agent.py` runs a 1-call-per-case `interactions.create` fast path with strict JSON "
            "schema output, backed by `QuotaLimiter` sliding-window pacing, atomic checkpoints, and automatic `429` model fallback. Finally, `verifier.py` "
            "validates every plan deterministically before checkpointing and triggers Gemini self-repair on violations. An independent post-hoc evaluator "
            "initially flagged 11 advisory warnings (`489/500 PASS`); after hardening `verifier.py` and re-running only those 11 checkpoints via Gemini "
            "API (never hand-patching `output.csv`), we achieved **500/500 PASS (100%)** across Evidence, Reasoning, and Decision in 681 calls at **$0.00**.\"",
            styles,
            tone="ok",
        )
    )

    # -----------------------------------------------------------------------
    # SECTION 2: System Architecture & Tool Design
    # -----------------------------------------------------------------------
    story.extend(_section_header("2", "System Architecture & Tool Design", styles))
    story.append(
        Paragraph(
            _md_inline(
                "The solution in `code/` is organized as a clean, testable modular pipeline rather than a monolithic script. "
                "All 8 SQLite databases (`dataset/*.sqlite`), 30 campaign briefs (`dataset/campaign_briefs/*.md`), and 88 creative "
                "assets (`dataset/media/`) are accessed in strict read-only mode (`?mode=ro`), and `data_tools.py` **never reads "
                "`sample_output.csv`** at inference or scored-evaluation time."
            ),
            styles["Body"],
        )
    )

    arch_flow = Table(
        [
            [
                Paragraph(
                    "1. Read-Only Data Layer\n`data_tools.py`\n?mode=ro SQLite + briefs\n<= as_of + Fraction math",
                    styles["TblCell"],
                ),
                Paragraph(
                    "2. VLM Creative Cache\n`creative_analyzer.py`\n`media_cache.py`\n80 media groups -> JSON",
                    styles["TblCell"],
                ),
                Paragraph(
                    "3. Gemini Synthesis\n`prompts.py` + `agent.py`\nInteractions API + JSON\n`PlanOutputSchema`",
                    styles["TblCell"],
                ),
                Paragraph(
                    "4. Self-Repair Gate\n`verifier.py`\nCaps, eligibility, refs\nUp to 3 targeted retries",
                    styles["TblCell"],
                ),
                Paragraph(
                    "5. Audit &amp; Reports\n`evaluation/main.py`\nEvid/Reas/Dec audit\n`evaluation.md` + `usage`",
                    styles["TblCell"],
                ),
            ]
        ],
        colWidths=[1.42 * inch] * 5,
    )
    arch_flow.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, NAVY),
                ("LINEBEFORE", (1, 0), (-1, -1), 0.7, TEAL),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(arch_flow)
    story.append(Spacer(1, 6))

    story.append(Paragraph("Critical Engineering Discoveries Solved in `data_tools.py` &amp; `prompts.py`", styles["H2"]))
    discoveries = [
        [
            "Multi-Line Carousel Paths\n(`ads.sqlite`)",
            "6 carousel ads (`ad_33`, `ad_36`, `ad_103`, `ad_104`, `ad_106`, `ad_153`) store newline-separated (`\\n`) "
            "image paths in a single `media_path` cell. Splitting on `\\n` (`parse_media_paths()`) resolved **88/88 (100%)** "
            "media files with zero broken paths (213 media-bearing ads + 8 text-only ads = 221 total).",
        ],
        [
            "Multi-Date Snapshot Resolution\n(167 / 76 / 194 pairs)",
            "`outcome_reports` has **167** `(delivery_id, event)` pairs with multiple `reported_on` dates; `secondary_reports` "
            "has **76** multi-date `(delivery_id, metric)` pairs; `ad_limits` has **194** `(scope_id, ad_id)` pairs with multiple "
            "`(effective_on, reported_on)` rows. We filter `<= as_of` and select the latest `reported_on` (and `effective_on <= as_of`).",
        ],
        [
            "`stage == 'outcome'` vs `'funnel'`\n(82 distinct events)",
            "`outcome_reports` mixes intermediate funnel metrics (`stage='funnel'`, e.g., clicks, engaged sessions) with "
            "qualifying outcomes (`stage='outcome'`). Qualifying counts must filter strictly on `stage == 'outcome' AND event == success_event`.",
        ],
        [
            "`partial_window` vs `'incomplete port'`\n(`measurement_definition`)",
            "Early substring matching on `'incomplete'` misclassified signed mobile-number-port reconciliations containing "
            "`\"incomplete port\"` (a confirmed exclusion rule) as `partial_window`. Fixed `_classify_outcome_status()` to match "
            "explicit window strings: `\"final day is incomplete\"`, `\"final day is a partial export\"`, or `\"partial window\"`.",
        ],
        [
            "`ab_tests` Multi-Delivery Pooling\n(No `None -> 0` Coercion)",
            "14 arms across 98 `comparison_id`s span multiple `delivery_id`s. `_pool_deliveries()` aggregates spend/outcomes/numerators "
            "only when all deliveries are settled; if any delivery has `count is None` or `numerator is None`, the pooled arm preserves "
            "`status='pending'` (`value=None`) and **never coerces `None` to `0`**, emitting `settled_subset_summary` separately.",
        ],
        [
            "Sunk Spend vs `effective_max_spend_usd`\n(`case_scopes` & `ad_limits`)",
            "Historical `spend_usd` in `delivery_report` is **sunk** and used only to compute historical ratios (`cost_per_outcome`, `net_value`). "
            "`effective_max_spend_usd = min(scope.max_spend_usd, active ad_limit.max_spend_usd)` is the **maximum NEW allocation available today**. "
            "Fixing the prompt to forbid `effective_max_spend_usd - spend_usd` eliminated systematic under-allocation.",
        ],
        [
            "Explicit Citations & Peer Scopes\n(57 scored questions + 45 NULL scopes)",
            "57 scored questions cite specific `delivery_XXXX` IDs outside `case_scopes`, and 45 `case_scopes` rows have `case_id IS NULL` (peer/archive). "
            "`get_case_evidence()` regex-extracts `delivery_\\d+` mentions and fetches same-campaign `peer` deliveries (`<= as_of`) as `referenced_deliveries`.",
        ],
    ]
    story.append(
        _styled_table(
            ["Discovery / Edge Case", "Root Cause & Implemented Engineering Fix"],
            discoveries,
            [2.1 * inch, 5.0 * inch],
            styles,
        )
    )

    # -----------------------------------------------------------------------
    # SECTION 3: Multimodal Creative Analysis & Caching Strategy
    # -----------------------------------------------------------------------
    story.extend(_section_header("3", "Multimodal Creative Analysis & Caching Strategy", styles))
    story.append(
        Paragraph(
            _md_inline(
                "Across all 500 scored and 37 sample requests, the 221 ads in `ads.sqlite` share only **88 unique media files** "
                "(22.33 MB total: **60 `.jpg` images** from 11.4 KB–179.4 KB, and **28 `.mp4` videos** from 184.6 KB–3.69 MB, "
                "durations **6.02s–53.94s** probed via `ffprobe`). Rather than paying 500x redundant multimodal tokens, "
                "`creative_analyzer.py` + `media_cache.py` deduplicate the **213 media-bearing ads** down to **80 unique media groups** "
                "(skipping the 8 text-only ads, while tracking 207 distinct `(media_paths, ad_copy, cta, brand)` content signatures)."
            ),
            styles["Body"],
        )
    )
    story.append(
        _bullet(
            "**Images & Multi-Slide Carousels (`.jpg`)**: Encoded as inline base64 image parts inside `client.interactions.create` "
            "(with explicit slide labels `Slide 1 of N`, `Slide 2 of N` for the 6 carousel ads) so the VLM inspects every slide in order.",
            styles,
        )
    )
    story.append(
        _bullet(
            "**Videos (`.mp4`, 6.02s–53.94s)**: Uploaded via `client.files.upload()`, polled via `client.files.get()` every 3s until "
            "`state == ACTIVE` (raising on `FAILED` or 180s timeout), passed to `client.interactions.create` with structured `MediaInsightSchema`, "
            "and guaranteed cleanup in a `finally:` block via `client.files.delete()`.",
            styles,
        )
    )
    story.append(
        _bullet(
            "**Strict Grounding & `video_segment_metrics` Alignment**: `MediaInsightSchema` separates `visual_summary`, `on_screen_text` "
            "(strictly prohibiting copying `ad_copy` metadata unless visibly rendered in frames), chronological `video_scenes` (`MM:SS` start/end "
            "with `cta_visible` & `product_demo_visible`), `creative_tags`, and `notable_compliance_or_offer_cues` (e.g., parlour signage, "
            "1-cup vs 2-cup framing, code/workflow UI). `data_tools.py` formats `video_segment_metrics` millisecond bounds via `format_ms_range()` "
            "into `MM:SS–MM:SS` or `MM:SS–MM:SS.d` alongside `retention_pct` and `cta_clicks_per_100_playbacks` so creative recommendations cite exact "
            "single timestamp ranges.",
            styles,
        )
    )
    story.append(
        _bullet(
            "**VLM Model Choice & Persistent Cache (`80 = 77 + 3` Attribution)**: Pre-analysis ran using `gemini-3.5-flash-lite` (166 cached ads) and "
            "`gemini-3.8-flash` (47 cached ads), persisting atomically to `code/cache/media_insights.json` keyed by `by_ad_id`, `by_signature`, and "
            "`by_media_signature`. Across the **80 unique `media_signature` groups**, `3` groups were cached during initial smoke checks (`media_smoke_1`: 1, "
            "`media_lite_test`: 2) and the remaining **`77` distinct assets** ran in `media_preanalysis_full` (`57` on `gemini-3.5-flash-lite`, `20` on "
            "`gemini-3.8-flash`; `177,664` tokens, `$0.00`). All 500 inference calls reuse this cache at **0 extra VLM tokens**.",
            styles,
        )
    )

    # -----------------------------------------------------------------------
    # SECTION 4: Gemini Free-Tier Engineering & Quota Optimization
    # -----------------------------------------------------------------------
    story.extend(_section_header("4", "Gemini Free-Tier Engineering & Quota Optimization", styles))
    story.append(
        Paragraph(
            _md_inline(
                "The pipeline is built natively on the current **`google-genai 3.9.0` Interactions API** (`client.interactions.create`) "
                "using strict `response_format={\"type\": \"text\", \"mime_type\": \"application/json\", \"schema\": PlanOutputSchema}` "
                "and `system_instruction`. All model choices and pacing parameters target **$0.00 Free-Tier execution** before the "
                "`2026-12-13T12:30:00Z` deadline."
            ),
            styles["Body"],
        )
    )
    story.append(
        _bullet(
            "**Thinking-Level Tuning (`thinking_level`)**: Empirical benchmarking showed that default `high` reasoning on `gemini-4-hydrogen` "
            "took **~403 seconds** per complex call (hitting HTTP timeouts and risking throughput), whereas `thinking_level=\"low\"` cut latency "
            "to **~15.6 seconds** (~25x faster). On `gemini-3.5-flash-lite`, we benchmarked `medium` vs `high` to balance reasoning depth "
            "on multi-step A/B and projection problems against latency and thought-token RPD/TPM overhead (and `agent.py` guards "
            "`MODELS_WITHOUT_MINIMAL_THINKING` so `minimal` is never sent to `gemini-4-hydrogen` or `gemini-3.8-flash`).",
            styles,
        )
    )
    story.append(
        _bullet(
            "**Thread-Safe `QuotaLimiter` & Resilience (`quota_tracker.py`)**: Enforces a per-model 60-second sliding-window deque for both "
            "**RPM and TPM** with a **`0.9` safety margin**, reserving estimated tokens pre-call and adjusting via `record_actual_tokens()` post-call. "
            "`call_with_retry()` applies exponential backoff (`2s -> 4s -> 8s -> 16s -> 32s -> 64s`) with `0–35%` random jitter on `429 RESOURCE_EXHAUSTED`, "
            "`5xx`, and transient network timeouts. Per-thread `genai.Client` instances use a **120-second HTTP timeout** (`http_options={\"timeout\": 120000}`).",
            styles,
        )
    )
    story.append(
        _bullet(
            "**Model Fallback Chain, Live `429` Cascade & Atomic Checkpointing**: `config.py` defines default tiers (`gemini-4-hydrogen` -> "
            "`gemini-3.8-flash` -> `gemini-3.5-flash-lite`), overridable via CLI `--model` / `--fallback-model`. For the submitted `scored_final_v1` "
            "500-case run, we executed the high-throughput free-tier Flash chain **`gemini-3.1-flash-lite`** (`415` calls), **`gemini-3.5-flash-lite`** "
            "(`265` calls), and **`gemini-3.6-flash`** (`1` call) — `681` calls (`1.36`/req), `8,409,900` total tokens (`1,199,204` cached), `$0.00`. "
            "During the 11-case hardening re-run, `gemini-3.5-flash-lite` hit its 500 RPD cap at `case_457` and `agent.py` automatically cascaded to "
            "`gemini-3.1-flash-lite` with zero manual intervention, while atomic per-`case_id` JSON checkpoints (`os.replace`) preserved all prior work.",
            styles,
        )
    )

    story.append(Paragraph("Live 500-Case Run Token &amp; Cost Breakdown (Parsed from `usage_report.md`)", styles["H2"]))
    if not usage_data["empty"] and usage_data["totals"]:
        tot_rows = [[t["metric"], t["total"], t["avg"]] for t in usage_data["totals"]]
        story.append(
            _styled_table(
                ["Run Metric", "Final Run Total", "Average per Request"],
                tot_rows,
                [2.5 * inch, 2.3 * inch, 2.3 * inch],
                styles,
            )
        )
        story.append(Spacer(1, 5))

        if usage_data["by_model"]:
            m_rows = [
                [
                    m["model"],
                    m["calls"],
                    m["input_tokens"],
                    m["output_tokens"],
                    m["thought_tokens"],
                    m["total_tokens"],
                    m["latency_ms"],
                    m["cost_usd"],
                ]
                for m in usage_data["by_model"]
            ]
            story.append(
                _styled_table(
                    ["Model", "Calls", "Input", "Output", "Thought", "Total Tokens", "Latency (ms)", "Cost"],
                    m_rows,
                    [1.65 * inch, 0.55 * inch, 0.85 * inch, 0.80 * inch, 0.80 * inch, 0.95 * inch, 0.90 * inch, 0.60 * inch],
                    styles,
                )
            )
            story.append(Spacer(1, 5))

        if usage_data["by_stage"]:
            s_rows = [
                [
                    s["stage"],
                    s["calls"],
                    s["input_tokens"],
                    s["output_tokens"],
                    s["thought_tokens"],
                    s["total_tokens"],
                    s["cost_usd"],
                ]
                for s in usage_data["by_stage"]
            ]
            story.append(
                _styled_table(
                    ["Stage", "Calls", "Input", "Output", "Thought", "Total Tokens", "Cost"],
                    s_rows,
                    [1.5 * inch, 0.65 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch, 1.25 * inch, 0.70 * inch],
                    styles,
                )
            )
            story.append(Spacer(1, 5))

        mp = usage_data["media_preanalysis"]
        if mp["inline_summary"] or mp["by_model"]:
            mp_text = mp["inline_summary"] or "Logged separately under `media_preanalysis`."
            if mp["meta"]:
                meta_bits = ", ".join(f"{k}: `{v}`" for k, v in mp["meta"].items())
                mp_text = f"{meta_bits}. {mp_text}"
            story.append(
                _callout(
                    "Separate Media Pre-Analysis Attribution (`media_preanalysis`)",
                    mp_text + " (Excluded from per-request inference averages above.)",
                    styles,
                    tone="ok",
                )
            )
    else:
        story.append(
            _callout(
                "Usage Report Pending Final Run",
                f"`{usage_md_path.as_posix()}` is not yet populated. Re-run `docs/generate_defense_pdf.py` after `evaluation/main.py --mode scored` completes to embed exact live token and latency tables.",
                styles,
                tone="warn",
            )
        )

    # -----------------------------------------------------------------------
    # SECTION 5: Deterministic Self-Repair Loop & Evaluation Methodology
    # -----------------------------------------------------------------------
    story.extend(_section_header("5", "Deterministic Self-Repair Loop & Evaluation Methodology", styles))
    story.append(
        Paragraph(
            _md_inline(
                "Because LLMs can occasionally slip on arithmetic, boundary inequalities, or ID spelling, every generated plan "
                "must pass `verifier.py` **before** checkpointing. `verify_plan()` never fabricates or hand-patches `output.csv`; "
                "instead, it emits exact error diagnostics to `build_repair_prompt()` for up to **3 Gemini self-repair attempts** "
                "(`stage=\"repair\"`)."
            ),
            styles["Body"],
        )
    )
    story.append(
        _bullet(
            "**Hard Invariants in `verifier.py`**: (1) Valid 8-column `PlanOutputSchema`, matching `case_id`, non-empty `rationale`; "
            "(2) Budget conservation `abs(sum(allocations_json) + unallocated_budget_usd - budget_usd) <= 1e-6`; "
            "(3) Funding only `eligible == 1` scopes and `ad_source == 'campaign'` ads with `allocation_usd > 0`, `remaining_capacity != 0`, "
            "`<= effective_max_spend_usd`, `<= scope.max_spend_usd`, and effective-dated `question` shared caps; "
            "(4) Exact `Fraction(numerator * 100, denominator)` secondary boundary evaluation (`<=` / `>=`), using `_effective_secondary_meets_limit()` "
            "so `projected` block/reservation metrics take precedence over raw historical status, and validating `sum(num)/sum(den)` for combined rollout rules; "
            "(5) Zero `None -> 0` coercion on `pending`/`unavailable` metrics; and (6) Strict `<= as_of` whitelist verification for every `source_id`.",
            styles,
        )
    )

    story.append(Paragraph("37-Case Worked Sample Validation Progression (`sample_output.csv`)", styles["H2"]))
    prog_rows = [
        [
            "v1 Baseline (`sample_eval_v1.json`)",
            "36 PASS / 1 WARN / 0 FAIL",
            "23 / 37 (62.16%)",
            "26 / 37 (70.27%)",
            "23 / 37 (62.16%)",
            "Identified sunk-spend subtraction bug & creative restraint gaps.",
        ],
        [
            "v2 Prompt + Schema Fix (`sample_eval_v2.json`)",
            "36 PASS / 1 WARN / 0 FAIL",
            "33 / 37 (89.19%)",
            "35 / 37 (94.59%)",
            "34 / 37 (91.89%)",
            "100% comparison presence & feasibility parity; 97.3% `meets_limit` & scope match.",
        ],
        [
            "Final Hardening (Tightened Verifier)",
            "500 / 500 PASS (Scored)",
            "37/37 Decision PASS (Sample)",
            "44 / 44 pytest passing",
            "0 WARN / 0 FAIL",
            "Eliminated under-allocation, `'incomplete port'` false positives, and 11 scored `WARN`s via live self-repair.",
        ],
    ]
    story.append(
        _styled_table(
            ["Iteration", "Audit Verdict", "Exact Alloc Match", "Unalloc Match", "Primary Val Parity", "Key Diagnostic Insight"],
            prog_rows,
            [1.35 * inch, 1.05 * inch, 1.0 * inch, 0.95 * inch, 1.0 * inch, 1.75 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("5.3 Live 500-Case Hardening Iteration (`489/500` -> `500/500 PASS`)", styles["H2"]))
    story.append(
        Paragraph(
            _md_inline(
                "Our first full 500-case live run (`scored_final_v1`) passed **500/500 Decision checks** and **0 FAIL**, with **489/500 Overall PASS** "
                "and **11 advisory `WARN` cases**: (1) **8 cases** (`case_355`, `case_409`, `case_454`, `case_457`, `case_479`, `case_486`, `case_536`, "
                "`case_579`) emitted `ad_id`s in `comparisons_json[0].arms` instead of exact recorded arm IDs (`arm_01`, `arm_02`); (2) **2 cases** "
                "(`case_545`, `case_609`) had `primary.status` discrepancies (`unavailable`/`confirmed` vs `pending`); and (3) **1 case** (`case_429`) "
                "correctly left `allocations_json: []` due to failing the `>= 94%` safety check, but left `evidence_refs_json: []`. Rather than manually "
                "patching `output.csv` (forbidden by `SUBMISSION.md`), we promoted all 3 rules into hard `verifier.py` errors, added regression tests in "
                "`test_agent_verifier.py` (**44/44 pytest pass**), deleted **only those 11 checkpoints**, and re-ran them live through Gemini (`3` self-repairs, "
                "including automatic `429` fallback at `case_457`) to reach **500/500 PASS (100.00%, 0 WARN, 0 FAIL)**."
            ),
            styles["Body"],
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("500-Case Scored Audit Results (Parsed from `evaluation.md`)", styles["H2"]))
    story.append(
        Paragraph(
            _md_inline(
                "`code/evaluation/main.py --mode scored` independently audits all 500 rows of `output.csv` against `data_tools.get_case_evidence()` "
                "across **Evidence** (`<= as_of` `source_id` check + `_classify_unknown_source_id()` leak detector + `run_traces.jsonl` confirmation), "
                "**Reasoning** (`decision_metrics_json`, A/B comparisons, test feasibility, creative refs), and **Decision** (eligibility, caps, "
                "secondary limits, budget conservation)."
            ),
            styles["Body"],
        )
    )
    if not eval_data["empty"] and eval_data["summary_metrics"]:
        ev_rows = [[m["metric"], m["count"], m["rate"]] for m in eval_data["summary_metrics"]]
        story.append(
            _styled_table(
                ["Evaluation Dimension", "Case Count", "Pass / Rate"],
                ev_rows,
                [2.8 * inch, 2.15 * inch, 2.15 * inch],
                styles,
            )
        )
        story.append(Spacer(1, 5))
        if eval_data["warn_cases"] or eval_data["fail_cases"]:
            notes = []
            for fc in eval_data["fail_cases"][:5]:
                notes.append(f"FAIL `{fc['case_id']}`: {fc['reason']}")
            for wc in eval_data["warn_cases"][:5]:
                notes.append(f"WARN `{wc['case_id']}`: {wc['reason']}")
            story.append(
                _callout(
                    f"Flagged Audit Cases (FAIL={len(eval_data['fail_cases'])}, WARN={len(eval_data['warn_cases'])})",
                    " | ".join(notes),
                    styles,
                    tone="warn" if eval_data["fail_cases"] else "info",
                )
            )
        else:
            story.append(
                _callout(
                    "Zero Critical Failures & Zero Warnings",
                    f"All {eval_data['total_cases']} scored cases passed Evidence, Reasoning, and Decision checks cleanly with `header_valid=True` and `line_endings=LF`.",
                    styles,
                    tone="ok",
                )
            )
    else:
        story.append(
            _callout(
                "Evaluation Report Pending Final Run",
                f"`{eval_md_path.as_posix()}` is not yet populated. Re-run `docs/generate_defense_pdf.py` after `evaluation/main.py --mode scored` completes to embed exact 500-case audit results.",
                styles,
                tone="warn",
            )
        )

    # -----------------------------------------------------------------------
    # SECTION 6: Key Trade-offs, Failure Modes & Production Hardening
    # -----------------------------------------------------------------------
    story.extend(_section_header("6", "Key Trade-offs, Failure Modes & Production Hardening", styles))
    tradeoffs = [
        [
            "1-Call Pre-Bundled Evidence\nvs Multi-Turn Tool Loops",
            "Pre-assembling `get_case_evidence()` reduces per-case API calls from ~4–6 down to **1** (~500 inference calls vs 2,500+), "
            "keeping us safely inside Free-Tier RPD limits while guaranteeing deterministic `<= as_of` SQL filtering. "
            "Trade-off: larger single-turn prompts (~4K–8K tokens), mitigated by compact JSON views and optional `enable_tools` drill-down.",
        ],
        [
            "`thinking_level` vs RPD/Latency\nBudget",
            "High reasoning (`~403s` on `gemini-4-hydrogen`) risks 120s HTTP timeouts and bottlenecks 500 cases; `low` (`~15.6s`) or "
            "`gemini-3.5-flash-lite` `medium`/`high` gives ~15–25x higher throughput. Trade-off: lighter reasoning requires strong prompt "
            "structure + `verifier.py` repair to catch edge-case arithmetic.",
        ],
        [
            "LLM Nondeterminism vs\nDeterministic Verification",
            "Even with `response_format` JSON schemas, natural-language fields (`rationale`, `finding`, `proposed_change`) and tied rankings "
            "can vary slightly across runs. Separating **LLM synthesis** from **deterministic invariant verification (`verifier.py`)** ensures "
            "quantitative truth, eligibility, caps, and budget conservation remain 100% invariant.",
        ],
        [
            "Free-Tier Throttling &\nPartial-Run Recovery",
            "Sliding-window `QuotaLimiter` (`0.9` safety factor), exponential backoff + jitter, automatic 3-tier model fallback, and atomic "
            "per-`case_id` JSON checkpoints allow pausing across UTC midnight (`08:00 UTC` Pacific RPD reset) with zero lost work or duplicate spend.",
        ],
        [
            "Production Hardening Roadmap",
            "In production: (1) add a calibration/tie-breaker verifier check for greedy ranking optimality; (2) migrate `media_insights.json` "
            "to content-addressed object storage + Postgres; (3) enable Gemini context caching on `SYSTEM_INSTRUCTION` + campaign briefs to cut input TPM further.",
        ],
    ]
    story.append(
        _styled_table(
            ["Trade-Off / Failure Mode", "Design Choice, Risk & Mitigation"],
            tradeoffs,
            [2.05 * inch, 5.05 * inch],
            styles,
        )
    )

    # -----------------------------------------------------------------------
    # SECTION 7: 30-Minute AI Interview Defense Script & 16 Q&As
    # -----------------------------------------------------------------------
    story.append(PageBreak())
    story.extend(_section_header("7", "30-Minute AI Interview Defense Script & Technical Q&As", styles))

    story.append(Paragraph("7.1 Timed 30-Minute Interview Pacing Script", styles["H2"]))
    script_rows = [
        [
            "00:00 – 03:00\n(3 min)",
            "Executive Framing & Problem Stakes",
            "State the 30-campaign, 500-case, 3-objective, strict `as_of` cutoff problem. Highlight the **$0.00 Free-Tier constraint** and "
            "headline audit pass rate + token/cost summary.",
        ],
        [
            "03:00 – 09:00\n(6 min)",
            "Data Architecture & SQLite Traps",
            "Walk through `data_tools.py` (`?mode=ro`, zero leakage). Highlight the 5 real traps we uncovered: 167/76/194 multi-date snapshots, "
            "`stage=='outcome'` vs `'funnel'`, `'incomplete port'` vs `'final day is incomplete'`, `ab_tests` `None -> 0` non-coercion, and sunk spend.",
        ],
        [
            "09:00 – 14:00\n(5 min)",
            "Multimodal Caching & Video Math",
            "Explain deduplicating 221 ads / 88 files (`22.33 MB`) into **80 unique media groups**, inline base64 carousels (`\\n`-split) vs File API "
            "`.mp4` lifecycle (`upload -> ACTIVE -> delete`), and `MM:SS–MM:SS[.d]` alignment with `video_segment_metrics`.",
        ],
        [
            "14:00 – 19:00\n(5 min)",
            "Gemini Interactions API & Quota Eng.",
            "Detail `google-genai 3.9.0` `interactions.create`, `response_format` schema, `thinking_level` latency tuning (`403s -> 15.6s`), "
            "`QuotaLimiter` (RPM/TPM 0.9 margin), exponential backoff, and per-case atomic checkpoints.",
        ],
        [
            "19:00 – 24:00\n(5 min)",
            "Verifier Self-Repair & Evaluation",
            "Explain how `verifier.py` enforces exact `Fraction` boundary checks, `projected` precedence, shared caps, and `<= as_of` `source_id` whitelists "
            "via Gemini self-repair (never hand-patching CSV), plus `v1 (62.2%) -> v2 (89.2%) -> final` sample progression and 500-case audit.",
        ],
        [
            "24:00 – 30:00\n(6 min)",
            "Deep Dive Q&A & Production Hardening",
            "Transition to live interviewer questioning: A/B confounding (`case_32`), why this is a true AI agent (not hardcoded rules), "
            "and scaling to 50K requests/day in production.",
        ],
    ]
    story.append(
        _styled_table(
            ["Time Block", "Segment", "Key Talking Points & Evidence to Cite"],
            script_rows,
            [1.05 * inch, 1.55 * inch, 4.5 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("7.2 Anticipated Technical Questions &amp; Model Answers (22 Q&amp;As)", styles["H2"]))

    qas = [
        (
            "Why isn't your solution just deterministic Python rules with an LLM wrapper? Where does Gemini actually add irreplaceable value?",
            "Deterministic code handles **ground-truth retrieval (`<= as_of` SQL)** and **invariant verification (`verifier.py`)**, which LLMs should never guess. "
            "Gemini performs the genuine reasoning tasks that brittle regexes cannot generalize across 500 unseen requests: (1) inspecting images, 6-slide carousels, "
            "and 28 `.mp4` videos to extract visual hooks, on-screen offers, and compliance cues; (2) parsing bespoke constraints inside natural-language `question` text "
            "(per-ad signed contributions, mutually exclusive reservations, combined bundle rules, and multi-part sub-questions); (3) diagnosing A/B confounding variables; "
            "and (4) synthesizing executive rationales and creative briefs.",
        ),
        (
            "How do you guarantee zero temporal data leakage across the 8 SQLite databases?",
            "Every SQLite connection in `data_tools.py` opens in read-only URI mode (`?mode=ro`) and filters `delivery_date <= as_of`, `reported_on <= as_of`, "
            "and `effective_on <= as_of` at the query layer. Furthermore, `collect_valid_source_ids()` builds a strict whitelist of IDs visible at `<= as_of`, "
            "`verifier.py` rejects any citation outside that whitelist before checkpointing, and `evaluation/main.py` runs `_classify_unknown_source_id()` to distinguish "
            "post-cutoff leaks from fabricated IDs. `data_tools.py` also never touches `sample_output.csv`.",
        ),
        (
            "Walk me through the `'incomplete port'` vs `'final day is incomplete'` bug you discovered in `outcome_reports`.",
            "In `outcome_reports.sqlite`, a mobile-carrier campaign's signed reconciliation contained `\"Exclusions include duplicate line event, incomplete port, or fewer than four distinct active lines\"`. "
            "Matching bare `'incomplete'` falsely marked that confirmed signed report as `partial_window`. We fixed `_classify_outcome_status()` to check explicit partial-window phrases "
            "(`\"final day is incomplete\"`, `\"final day is a partial export\"`, `\"partial window\"`), preserving signed exclusions as `confirmed`.",
        ),
        (
            "How do you resolve multi-date snapshots in `outcome_reports`, `secondary_reports`, and `ad_limits`?",
            "`outcome_reports` has 167 `(delivery_id, event)` pairs and `secondary_reports` has 76 `(delivery_id, metric)` pairs with multiple `reported_on` dates "
            "(e.g., provisional cumulative exports superseded by signed reconciliations). We filter `reported_on <= as_of` and order by `reported_on DESC, report_id DESC` "
            "to pick the latest snapshot visible by `as_of`. For `ad_limits` (194 multi-row pairs), we require BOTH `reported_on <= as_of` AND `effective_on <= as_of`, "
            "ordering by `effective_on DESC, reported_on DESC`, while exposing `effective_on > as_of` limits separately as `scheduled_future_limits`.",
        ),
        (
            "Why did you separate `stage == 'outcome'` from `stage == 'funnel'` in `outcome_reports`?",
            "`outcome_reports.sqlite` stores 82 distinct events across both `funnel` (clicks, engaged sessions, page views) and `outcome` (fulfilled purchases, verified installs). "
            "Using `stage == 'funnel'` counts as qualifying outcomes inflates conversion volume and breaks `cost_per_outcome` and `net_value`. `data_tools.py` keys the primary "
            "outcome strictly on `(\"outcome\", success_event)` while passing `funnel_reports` separately so the agent can explain funnel-vs-outcome drop-off when asked.",
        ),
        (
            "Explain the sunk-spend vs `effective_max_spend_usd` trap that drove your sample match jump from 62.2% to 89.2%+.",
            "Initially, the model occasionally treated `effective_max_spend_usd = min(scope.max_spend_usd, ad_limit.max_spend_usd)` as a lifetime cap and subtracted historical "
            "`spend_usd` (e.g., allocating `$100 - $40 = $60` instead of `$100`). In this challenge, historical `spend_usd` is **sunk**—used only for historical efficiency/projection "
            "ratios—and `effective_max_spend_usd` is the maximum **new** allocation available today. Clarifying this invariant in `SYSTEM_INSTRUCTION` eliminated the under-allocation errors.",
        ),
        (
            "How does your pipeline handle `ab_tests` when an arm spans multiple deliveries and one delivery is `pending`?",
            "14 A/B arms span multiple `delivery_id`s. In `_pool_deliveries()`, we never coerce `None` (`pending`/`unavailable`) to `0`, because treating unsettled conversions as zero "
            "artificially tanks conversion rates and inflates `cost_per_outcome`. If any delivery in an arm is unsettled, the pooled arm preserves `status='pending'` (`value=None`), "
            "and we attach a `settled_subset_summary` reporting the settled deliveries transparently so the agent cites exact caveats.",
        ),
        (
            "Give a concrete example of A/B confounding from the dataset (`case_32`) and how the agent handles it.",
            "In `case_32` (CHAGEE Los Angeles, `$40` budget), `ab-test_32` spent `$36` per arm: a one-cup oolong still (`ad_102`) yielded 18 fulfilled pickups (`$2.00` CPO, 2% cancellations) "
            "vs a two-cup matcha still with 12 pickups (`$3.00` CPO, 3% cancellations). The designer claimed single-cup framing caused the 50% lift, but **both flavor (oolong vs matcha) "
            "and cup count (1 vs 2) changed simultaneously**. Our agent allocates `$40` to `ad_102` (`scope_123`), flags the confounding in `analyzed` `comparisons_json`, and proposes a clean "
            "follow-up test holding oolong flavor, caption, offer, audience, placement, dates, and spend fixed while varying only cup count.",
        ),
        (
            "How do you handle `>=` vs `<=` secondary guardrails on exact floating-point boundaries?",
            "490 scored cases use `<=` and 10 use `>=` (e.g., `>= 94.0%`). Floating-point division like `(47 / 50) * 100` or repeating decimals can suffer IEEE-754 rounding drift near thresholds. "
            "Both `data_tools.py` and `verifier.py` compute exact rational comparisons via `Fraction(numerator * 100, denominator) <=/>= Fraction(str(limit_pct))` before rounding display values to 2 decimals.",
        ),
        (
            "How does your multimodal pipeline avoid burning 500x video tokens and handle carousel ads?",
            "First, `parse_media_paths()` splits `\\n`-delimited carousel paths (6 ads) so all 88 files resolve 100%. Second, `creative_analyzer.py` groups the 213 media-bearing ads by "
            "`media_signature` into **80 unique media groups** (skipping 8 text-only ads), inspecting each asset **once** via `gemini-3.5-flash-lite` (57 full + 3 smoke) and "
            "`gemini-3.8-flash` (20) and caching to `media_insights.json`. `.jpg` images/carousels use inline base64 parts; `.mp4` videos (`6.02s`–`53.94s`, max `3.69 MB`) "
            "use `client.files.upload`, poll for `ACTIVE`, extract timestamped scenes, and delete in `finally:`.",
        ),
        (
            "How do you align VLM video analysis with `video_segment_metrics.sqlite`?",
            "`video_segment_metrics` stores millisecond ranges (`segment_start_ms`, `segment_end_ms`), `playbacks_at_start`, `playbacks_at_end`, and `cta_clicks`. `data_tools.py` formats exact "
            "challenge timestamp strings (`MM:SS–MM:SS` or `MM:SS–MM:SS.d`) plus `retention_pct` and `cta_clicks_per_100_playbacks`. `creative_analyzer.py` prompts the VLM for chronological "
            "`video_scenes` with `MM:SS` bounds and `cta_visible`/`product_demo_visible` flags, enabling `agent.py` to tie retention drops or CTA spikes to exact on-screen frames.",
        ),
        (
            "What is the difference between `verifier.py` and `evaluation/main.py`? Why have both?",
            "`verifier.py` is an **inline runtime gate** inside the agent loop: it validates each candidate JSON plan against `<= as_of` ground truth *before* checkpointing and triggers "
            "targeted Gemini self-repair (up to 3 retries) on violations. `evaluation/main.py` is an **independent post-hoc auditor** over the serialized `output.csv`, `run_traces.jsonl`, "
            "and `usage_ledger.jsonl`—checking CSV headers, LF line endings, 500-row coverage, Evidence/Reasoning/Decision verdicts (`evaluation.md`), optional LLM judge spot checks, and strict `run_id` token/cost reporting (`usage_report.md`).",
        ),
        (
            "Explain how you handle `projected` vs historical metrics in `verifier.py` for fixed-block and reservation cases.",
            "In fixed-block (`max_confirmed_outcomes`) and full-budget reservation (`net_value` Type C) cases, an ad's historical `spend_usd` may be smaller than the quoted block or its historical secondary "
            "status might differ from the projected rollout. `_effective_secondary_meets_limit()` gives precedence to `decision_metrics_json[].secondary` whenever `status == 'projected'` or `meets_limit` "
            "is explicitly populated, and `verifier.py` recognizes explicit cap-override reservation language (`EXPLICIT_CAP_OVERRIDE_RE` + `FIXED_BLOCK_RE`) when booking a full-budget quote.",
        ),
        (
            "Why did you tune `thinking_level` across models, and how does `QuotaLimiter` prevent `429` cascades?",
            "Under the current `google-genai 3.9.0` Interactions API, default `high` thinking on `gemini-4-hydrogen` caused ~403s latency per complex call, threatening 120s HTTP timeouts and throughput. "
            "Tuning to `low` (~15.6s) and benchmarking `gemini-3.5-flash-lite` (`medium`/`high`) yielded dramatic speedups. `QuotaLimiter` enforces a thread-safe 60s sliding-window deque for both RPM and TPM "
            "at `0.9` safety capacity, updates actual token reservations post-call, and pairs with exponential backoff (`2s`–`64s` + jitter) and a 3-model fallback chain.",
        ),
        (
            "How do you ensure `usage_report.md` doesn't mix dev smoke tests with the final 500-case production run?",
            "Every API call appends a structured JSONL record to `usage_ledger.jsonl` tagged with `run_id` and `stage` (`media_preanalysis`, `inference`, `repair`, `eval_judge`). "
            "`quota_tracker.summarize_usage()` filters strictly by the target `run_id` (and `evaluation/main.py` auto-resolves or pins `--run-id`), keeping `media_preanalysis` in a separate attribution section "
            "so earlier sample runs or smoke tests never contaminate final per-request averages.",
        ),
        (
            "If the run hits a daily RPD ceiling or network crash at case 380 of 500, how do you recover without losing progress or budget?",
            "Each verified case is immediately persisted to an atomic per-`case_id` JSON checkpoint (`os.replace`) in `code/cache/checkpoints/`. On restart (`resume=True`), `main.py` loads all "
            "380 verified checkpoints in milliseconds with zero API calls and resumes strictly from case 381. Moreover, because Google AI Studio free-tier RPD resets at `08:00 UTC` (midnight Pacific), "
            "the fallback model chain and checkpointing let us span quota windows seamlessly before the `12:30 UTC` deadline.",
        ),
        (
            "Why does `media_insights.json` cover 80 unique media groups while `usage_report.md` lists 77 calls under `media_preanalysis_full`?",
            "We verified this forensically across both files: `media_insights.json` caches all **213** media-bearing ads across **80** unique `media_signature` groups "
            "(leaving out the 8 text-only ads). Three groups were already cached from earlier smoke tests (`media_smoke_1`: 1 call for `ad_01`; `media_lite_test`: 2 calls for "
            "`ad_108`, `ad_109`), so `media_preanalysis_full` only needed to call the Gemini VLM for the **77** remaining uncached groups (57 on `gemini-3.5-flash-lite` + 20 on `gemini-3.8-flash`).",
        ),
        (
            "Why did your final 500-case `scored_final_v1` run execute on `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite` instead of `gemini-4-hydrogen`?",
            "Under the $0.00 Free-Tier constraint and the `2026-12-13T12:30:00Z` deadline, `gemini-4-hydrogen` is capped at ~250 RPD and exhibited ~403s latency at high thinking, "
            "whereas the Flash-Lite chain delivers 500–1,000 RPD and ~3–13s latency while still supporting structured `interactions.create` JSON schemas and medium reasoning. "
            "Because `verifier.py` enforces every quantitative invariant deterministically and triggers self-repair (`170` repairs across `500` cases), the lighter models matched "
            "strict correctness (`500/500 PASS`) at 15–25x higher throughput. In fact, when `gemini-3.5-flash-lite` hit its 500 RPD cap at `case_457`, `agent.py` fell back to `gemini-3.1-flash-lite` automatically.",
        ),
        (
            "Tell me about a real failure you discovered during the 500-case run and how you fixed it without violating submission rules.",
            "Our initial 500-case run achieved `489/500 PASS` and `500/500 Decision PASS`, but our post-hoc evaluator flagged 11 advisory `WARN`s: 8 A/B `comparisons_json` entries using "
            "`ad_id`s instead of recorded `arm_01`/`arm_02` IDs, 2 `primary.status` mismatches (`case_545`, `case_609`), and 1 empty `evidence_refs_json` (`case_429`, which rightly withheld `$140` on a `>= 94%` "
            "safety check). Because `SUBMISSION.md` forbids hand-patching `output.csv`, we promoted those 3 checks into hard `verifier.py` errors, added regression tests, deleted only those 11 checkpoints, "
            "and re-ran them live through Gemini (3 self-repairs) to reach **500/500 PASS (0 WARN, 0 FAIL)**.",
        ),
        (
            "How did you use AI coding assistants while building this solution, and how did you verify their work?",
            "I drove the architecture, temporal-cutoff invariants, quota budget, and adversarial review while using Antigravity multi-agent workflows to accelerate module implementation, "
            "test scaffolding, and PDF generation. Crucially, I never trusted AI output blindly: deterministic `pytest` suites (44 tests), adversarial probes across all 537 requests, and forensic audits "
            "caught real bugs—including the `'incomplete port'` status bug, sunk-spend cap confusion, a `NameError` in `creative_analyzer.py`'s cache-reuse print path, and a `code/README.md` vs `usage_report.md` model-list discrepancy.",
        ),
        (
            "If you pitch the business ROI of this agent to a marketing agency CTO, what are the concrete numbers?",
            "Manually auditing one request across 8 SQLite tables, `as_of` snapshots, spend caps, A/B arms, and creative media takes 15–30 minutes—so 500 requests represent **125–250 analyst-hours**. "
            "Our pipeline solves all 500 in minutes with **0% business guardrail violations (`500/500 Decision PASS`)**, **zero post-cutoff data leakage**, and **$0.00 API spend** via VLM deduplication "
            "(77/80 cached groups, `1,199,204` cached tokens, `1.36` calls/request).",
        ),
        (
            "If you moved this system to paid production next week for 50,000 requests/day, what 3 upgrades would you ship first?",
            "(1) Replace file-based `media_insights.json` and per-case JSON checkpoints with Postgres + content-addressed object storage; (2) enable Gemini context caching on `SYSTEM_INSTRUCTION` and shared campaign briefs "
            "to cut input TPM by ~40–60%; and (3) add a deterministic greedy-ranking tie-breaker check and calibration monitor in `verifier.py` alongside asynchronous queue workers.",
        ),
    ]

    for idx, (q_txt, a_txt) in enumerate(qas, start=1):
        story.append(_qa_card(idx, q_txt, a_txt, styles))

    # -----------------------------------------------------------------------
    # SECTION 8: How I Used AI While Building This Solution & Engineering Ownership
    # -----------------------------------------------------------------------
    story.append(PageBreak())
    story.extend(_section_header("8", "How I Used AI While Building This Solution & Engineering Ownership", styles))
    story.append(
        Paragraph(
            _md_inline(
                "HackerRank's AI Interview explicitly asks **how you used AI while building your solution** and tests whether you truly own every "
                "architectural decision and bug fix. Use this section to show disciplined AI-assisted engineering rather than passive code generation."
            ),
            styles["Body"],
        )
    )
    ai_own_rows = [
        [
            "Architecture & FinOps Design",
            "Chose neuro-symbolic 1-call-per-case fast path + VLM media deduplication + deterministic verifier instead of an expensive multi-turn loop.",
            "Scaffolded modular Python files (`code/src/*.py`), Pydantic schemas, and CLI wrappers under strict `AGENTS.md` / `SUBMISSION.md` contracts.",
        ],
        [
            "Temporal & Financial Invariants",
            "Defined `<= as_of` cutoff rules, sunk-spend vs `effective_max_spend_usd`, `Fraction` exact math, and `None -> 0` non-coercion rules.",
            "Generated SQLite query helpers and unit tests; iterated on edge cases exposed by `test_challenger_probes.py` across all 537 requests.",
        ],
        [
            "Quality Gates & Forensic Audits",
            "Enforced zero hand-patching of `output.csv`, inspected all 11 `WARN` cases, and audited `code/README.md` vs `usage_report.md` & `media_insights.json`.",
            "Ran 44 automated `pytest` checks, independent `evaluation/main.py` audits, and forensic ledger scripts to verify every number.",
        ],
    ]
    story.append(
        _styled_table(
            ["Engineering Area", "My Architectural Ownership (Human Decisions)", "AI-Assisted Acceleration & Verification"],
            ai_own_rows,
            [1.45 * inch, 2.85 * inch, 2.80 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        _callout(
            "4 Concrete AI-Caught Mistakes That Prove Deep Ownership",
            "1) **False `partial_window` (`case_63`)**: Initial keyword matching treated `'incomplete port'` as an incomplete export; fixed with phrase-level matching.\n"
            "2) **Sunk-Spend Subtraction (`v1 -> v2`)**: Early prompts subtracted historical `spend_usd` from `effective_max_spend_usd`, jumping exact sample match from 62.2% to 89.2% once fixed.\n"
            "3) **`creative_analyzer.py` Cache-Reuse `NameError`**: Independent review + regression test #44 caught `usage_counts` referenced inside the `[cache-reuse]` log path.\n"
            "4) **Docs vs Ledger Reconciliation**: Pre-submission audit reconciled `code/README.md` (`config.py` defaults vs actual `scored_final_v1` Flash models) and explained `80 = 77 + 3` VLM groups.",
            styles,
            tone="warn",
        )
    )

    # -----------------------------------------------------------------------
    # SECTION 9: Practice Drills, Code Walkthroughs & Pre-Interview Checklist
    # -----------------------------------------------------------------------
    story.extend(_section_header("9", "Practice Drills, Code Walkthroughs & Pre-Interview Checklist", styles))
    story.append(Paragraph("9.1 Five 60-Second Rapid-Fire Spoken Drills (Practice Out Loud Before Starting)", styles["H2"]))
    drill_rows = [
        [
            "Drill 1: 60s Pitch",
            "Summarize the problem, neuro-symbolic architecture, `500/500 PASS`, `681` calls, and `$0.00` spend without looking at notes.",
            "`<= as_of`, 80 VLM groups, 1-call fast path, `verifier.py` self-repair, 100% Decision PASS.",
        ],
        [
            "Drill 2: Data Traps",
            "Explain the 4 trickiest dataset bugs without stumbling on table names.",
            "Multi-date snapshots (`167/76/194`), `stage=='outcome'` vs `'funnel'`, `'incomplete port'`, `None` in `ab_tests`.",
        ],
        [
            "Drill 3: Multimodal",
            "Trace how a `.jpg` carousel vs a `.mp4` video flows from disk into `output.csv`.",
            "`\\n`-split base64 vs `files.upload -> ACTIVE -> delete`, `80 = 77 + 3`, `MM:SS–MM:SS[.d]` segment metrics.",
        ],
        [
            "Drill 4: Hardening",
            "Tell the `489/500 -> 500/500` story and why you refused to edit `output.csv` manually.",
            "11 `WARN`s (8 `arm_01`/`arm_02`, 2 `primary.status`, 1 empty refs), tightened `verifier.py`, deleted 11 checkpoints, 3 repairs.",
        ],
        [
            "Drill 5: FinOps",
            "Explain `QuotaLimiter`, `thinking_level`, and why `case_457` didn't crash the run.",
            "60s sliding-window `0.9` cap, jittered backoff, `500 RPD` hit on `3.5-flash-lite` -> seamless fallback to `3.1-flash-lite`.",
        ],
    ]
    story.append(
        _styled_table(
            ["Practice Drill", "Prompt to Answer Aloud (60s Timer)", "Must-Hit Technical Anchors"],
            drill_rows,
            [1.15 * inch, 3.05 * inch, 2.90 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("9.2 File-by-File Code Walkthrough Map (If the Interviewer Inspects Your Repo)", styles["H2"]))
    code_map_rows = [
        ["`code/src/data_tools.py`", "Point to `?mode=ro`, `get_case_evidence()`, `_classify_outcome_status()`, `_pool_deliveries()`, and `format_ms_range()`."],
        ["`code/src/creative_analyzer.py` + `media_cache.py`", "Point to `make_media_signature()`, `\\n`-split carousels, `files.upload` `finally: delete()`, and `media_insights.json`."],
        ["`code/src/agent.py` + `prompts.py`", "Point to `interactions.create`, `PlanOutputSchema`, `build_repair_prompt()`, and `429` fallback chain."],
        ["`code/src/verifier.py`", "Point to `Fraction` exact comparisons, `_effective_secondary_meets_limit()`, shared caps, and `<= as_of` `source_id` whitelist."],
        ["`code/src/quota_tracker.py`", "Point to 60s `deque` sliding-window RPM/TPM `QuotaLimiter`, `record_actual_tokens()`, and `run_id`-isolated `UsageLedger`."],
        ["`code/evaluation/main.py`", "Point to `--mode sample` vs `--mode scored`, `_classify_unknown_source_id()`, and deterministic `evaluation.md` + `usage_report.md`."],
    ]
    story.append(
        _styled_table(
            ["Module in `code/`", "Exact Functions & Behavior to Cite"],
            code_map_rows,
            [2.35 * inch, 4.75 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        _callout(
            "Pre-Submission & Camera-On AI Interview Checklist",
            "1. **Before clicking Final Submit**: Verify `code.zip` (`165,661` B), `output.csv` (`500` rows, `1,531,158` B), and `chat_transcript.zip` (`133,190` B) are all ready.\n"
            "2. **Timing**: The 30-minute AI Interview opens for **1 hour** immediately after final submission (before `2026-12-13T13:30:00Z` / `07:30 AM` UTC-6). Submit only when your quiet room, mic, and **mandatory camera** are ready.\n"
            "3. **Delivery Tips**: Keep answers structured (*Problem -> Architecture -> Concrete Evidence/Numbers -> Trade-off*), speak numbers cleanly (`500/500 PASS`, `681 calls`, `8.41M tokens`, `$0.00`, `44 pytest tests`), and never invent metrics outside `evaluation.md` or `usage_report.md`.",
            styles,
            tone="info",
        )
    )

    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_pdf_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.68 * inch,
        title="Are the Campaigns Working? - Technical Defense Preparation",
        author="HackerRank Orchestrate Dec 2026 Solution",
    )
    doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate English AI Interview Technical Defense PDF using ReportLab."
    )
    parser.add_argument(
        "--eval-md",
        default="code/evaluation/evaluation.md",
        help="Path to evaluation.md (default: code/evaluation/evaluation.md).",
    )
    parser.add_argument(
        "--usage-md",
        default="code/evaluation/usage_report.md",
        help="Path to usage_report.md (default: code/evaluation/usage_report.md).",
    )
    parser.add_argument(
        "--out",
        default="docs/AI_Interview_Defense_Prep.pdf",
        help="Output PDF path (default: docs/AI_Interview_Defense_Prep.pdf).",
    )
    args = parser.parse_args()

    build_pdf(
        eval_md_path=Path(args.eval_md),
        usage_md_path=Path(args.usage_md),
        out_pdf_path=Path(args.out),
    )
    print(f"Generated defense PDF: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
