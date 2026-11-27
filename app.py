from pathlib import Path
import base64
import json
from datetime import datetime
import io
import html
import os
import re
import sys
import tempfile

# Keep numerical libraries stable on Windows and constrained PyCharm environments.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="MDC Student Academic Risk Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

import streamlit.components.v1 as components

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model_bundle.joblib"
LOGO_PATH = PROJECT_DIR / "logo_mdc.png"
DEFAULT_DATA_PATH = PROJECT_DIR / "ISPAS_3000_Students_One_Subject_By_Year_UPDATED_Pass_Fail.xlsx"

sys.path.insert(0, str(PROJECT_DIR))
from prediction_model_framework import ModelConfig, design_matrix, train_and_evaluate, validate_input_frame  # noqa: E402

PASSING_MARK = 75.0
RISK_ORDER = ["High Risk", "At-Risk", "Low Risk"]
ACTION_RISKS = RISK_ORDER[:2]
RISK_COLORS = {
    "High Risk": "#c9232a",
    "At-Risk": "#c58a00",
    "Low Risk": "#1769a8",
}


def build_print_report_html(title: str, scored: pd.DataFrame, source_name: str) -> str:
    """Build a self-contained, printable report from the current scored records."""
    risk_col = _nav_risk_column(scored)
    dept_col = _nav_department_column(scored)
    pass_col = _nav_first_column(scored, ["observed_pass", "Pass_Fail", "pass_label", "target_label"])
    priority = int(scored[risk_col].astype(str).isin(ACTION_RISKS).sum()) if risk_col else 0
    pass_rate = pd.to_numeric(scored[pass_col], errors="coerce").mean() * 100 if pass_col else float("nan")
    metrics = pd.DataFrame({
        "Metric": ["Students reviewed", "Priority students", "Observed pass rate", "Risk threshold", "Source"],
        "Value": [f"{len(scored):,}", f"{priority:,}", f"{pass_rate:.2f}%" if pd.notna(pass_rate) else "Not available", f"{float(st.session_state.get('navigation_threshold', st.session_state.get('score_threshold', 0.50))):.2f}", source_name],
    })
    sections = [f"<h1>{html.escape(title)}</h1>", f"<p class='muted'>Generated from the current scored records on {datetime.now().strftime('%Y-%m-%d %H:%M')}.</p>", metrics.to_html(index=False, border=0, classes="report-table")]
    if risk_col:
        risk_summary = scored[risk_col].astype(str).value_counts().rename_axis("Risk level").reset_index(name="Students")
        sections.extend(["<h2>Risk distribution</h2>", risk_summary.to_html(index=False, border=0, classes="report-table")])
    if dept_col:
        sections.extend(["<h2>Department summary</h2>", build_department_summary(scored).to_html(index=False, border=0, classes="report-table")])
    return """<!doctype html><html><head><meta charset='utf-8'><title>{}</title><style>
body{{font-family:Arial,sans-serif;color:#202733;margin:32px;}}h1{{color:#1769a8;margin-bottom:4px;}}h2{{margin-top:28px;color:#1769a8;}}.muted{{color:#667085;}}.report-table{{border-collapse:collapse;width:100%;margin:10px 0 18px;}}.report-table th,.report-table td{{border:1px solid #d0d5dd;padding:7px;text-align:left;}}.report-table th{{background:#eaf3fa;}}.print-action{{background:#1769a8;color:white;border:0;border-radius:6px;padding:10px 16px;font-weight:700;cursor:pointer;margin-bottom:18px;}}@media print{{.print-action{{display:none;}}body{{margin:12mm;}}}}
</style></head><body><button class='print-action' onclick='window.print()'>Print this actual report</button>{}</body></html>""".format(html.escape(title), "".join(sections))


def render_browser_print_button(label: str, key: str, report_html: str | None = None) -> None:
    """Navigate directly to a printable report from a user-activated button."""
    safe_label = html.escape(label, quote=True)
    safe_key = html.escape(key, quote=True)
    encoded_report = base64.b64encode((report_html or "<h1>Report</h1>").encode("utf-8")).decode("ascii")
    components.html(
        f"""
        <style>
            body {{ margin: 0; background: transparent; }}
            .direct-print-button {{ display:block; width:100%; padding:.65rem .9rem; border:0; border-radius:.45rem; background:#1769a8; color:#fff; font:600 14px sans-serif; cursor:pointer; }}
            .direct-print-button:hover {{ background:#0d4f82; }}
            @media print {{ body {{ display:none !important; }} }}
        </style>
        <button id="{safe_key}" class="direct-print-button" type="button"
            onclick="try {{ window.top.location.href='data:text/html;base64,{encoded_report}'; }} catch (e) {{ window.parent.location.href='data:text/html;base64,{encoded_report}'; }}">
            {safe_label}
        </button>
        """,
        height=50,
        scrolling=False,
    )

# Hide only the requested global charts while retaining department-specific workspaces.
_HIDDEN_CHARTS_REMAINING = 0
_DASHBOARD_CHART_COUNT = 0
_ORIGINAL_SUBHEADER = st.subheader
_ORIGINAL_MARKDOWN = st.markdown
_ORIGINAL_PLOTLY_CHART = st.plotly_chart


def _dashboard_subheader(body, *args, **kwargs):
    global _HIDDEN_CHARTS_REMAINING
    label = str(body)
    if label == "Risk mix within each department (%)":
        _HIDDEN_CHARTS_REMAINING = 1
        return None
    if label == "Program and year-level analytics":
        _HIDDEN_CHARTS_REMAINING = 2
        return None
    return _ORIGINAL_SUBHEADER(body, *args, **kwargs)


def _dashboard_markdown(body, *args, **kwargs):
    global _HIDDEN_CHARTS_REMAINING
    label = str(body)
    lower_label = label.lower()
    if "risk mix within each department (%)" in lower_label or "program and year-level analytics" in lower_label:
        return None
    if "intervention rate by program" in lower_label or "intervention rate by year level" in lower_label:
        _HIDDEN_CHARTS_REMAINING = 1
        return None
    return _ORIGINAL_MARKDOWN(body, *args, **kwargs)


def _dashboard_plotly_chart(*args, **kwargs):
    global _HIDDEN_CHARTS_REMAINING, _DASHBOARD_CHART_COUNT
    _DASHBOARD_CHART_COUNT += 1
    # Global chart order: risk distribution, grade progression, department totals,
    # department rate, risk mix, program rate, year-level rate, subject hotspots.
    if _DASHBOARD_CHART_COUNT in {5, 6, 7}:
        return None
    if _HIDDEN_CHARTS_REMAINING > 0:
        _HIDDEN_CHARTS_REMAINING -= 1
        return None
    return _ORIGINAL_PLOTLY_CHART(*args, **kwargs)


st.subheader = _dashboard_subheader
st.markdown = _dashboard_markdown
st.plotly_chart = _dashboard_plotly_chart

# Print controls are rendered as native PDF downloads in each workspace.


def sort_intervention_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Order intervention records by priority, risk tier, and failure probability."""
    ordered = frame.copy()
    risk_rank = {"High Risk": 0, "At-Risk": 1, "Low Risk": 2}
    priority_rank = {
        "Immediate": 0,
        "High": 0,
        "Follow-up": 1,
        "Follow Up": 1,
        "Monitor": 1,
        "Support": 1,
        "Routine": 2,
    }
    ordered["_risk_sort"] = ordered.get("risk_tier", pd.Series(index=ordered.index)).map(risk_rank).fillna(9)
    if "priority" in ordered.columns:
        ordered["_priority_sort"] = ordered["priority"].astype(str).map(priority_rank).fillna(1)
    else:
        ordered["_priority_sort"] = ordered["_risk_sort"]
    if "failure_probability" in ordered.columns:
        ordered["_failure_probability_sort"] = pd.to_numeric(
            ordered["failure_probability"], errors="coerce"
        ).fillna(-1.0)
    else:
        ordered["_failure_probability_sort"] = -1.0
    ordered = ordered.sort_values(
        ["_risk_sort", "_priority_sort", "_failure_probability_sort"],
        ascending=[True, True, False],
        kind="stable",
    )
    return ordered.drop(columns=["_risk_sort", "_priority_sort", "_failure_probability_sort"])


def render_intervention_insight_highlights(scored: pd.DataFrame, action_view: pd.DataFrame):
    """Show the most actionable risk and workload signals near the top of the dashboard."""
    if scored.empty:
        return

    high_risk_count = int((scored["risk_tier"] == "High Risk").sum())
    at_risk_count = int((scored["risk_tier"] == "At-Risk").sum())
    action_count = int(len(action_view))
    action_rate = (action_count / len(scored) * 100.0) if len(scored) else 0.0

    department_text = "No department"
    if not action_view.empty and "department_code" in action_view.columns:
        department_counts = action_view["department_code"].astype(str).value_counts()
        department_text = f"{department_counts.index[0]} ({int(department_counts.iloc[0]):,})"

    subject_text = "No subject"
    if not action_view.empty and "subject_code" in action_view.columns:
        subject_counts = action_view["subject_code"].astype(str).value_counts()
        subject_text = f"{subject_counts.index[0]} ({int(subject_counts.iloc[0]):,})"

    st.markdown('<div class="section-label">Intervention and insight highlights</div>', unsafe_allow_html=True)
    st.caption("Use these signals to prioritize teacher and adviser follow-up. Recommendations remain advisory and require human review.")

    metric_cols = st.columns(4)
    metric_cols[0].metric("Students requiring follow-up", f"{action_count:,}", f"{action_rate:.1f}% of scored records")
    metric_cols[1].metric("Immediate High Risk", f"{high_risk_count:,}", "Contact within 3 days")
    metric_cols[2].metric("At-Risk monitoring", f"{at_risk_count:,}", "Consultation and support plan")
    metric_cols[3].metric("Largest action workload", department_text, "Department")

    insight_col, focus_col = st.columns(2)
    with insight_col:
        st.markdown(
            f'<div style="background:#fff4f4;border-left:5px solid #c9232a;border-radius:10px;padding:14px 16px;min-height:96px;"><strong>Priority insight</strong><br>'
            f'{high_risk_count:,} students are classified as High Risk and should receive immediate review. '
            f'The largest department workload is <strong>{department_text}</strong>.</div>',
            unsafe_allow_html=True,
        )
    with focus_col:
        st.markdown(
            f'<div class="insight-card insight-card--focus"><strong>Teaching focus</strong><br>'
            f'The subject with the most action students is <strong>{subject_text}</strong>. '
            f'Use the department tabs and student table to verify attendance, missing work, and support needs.</div>',
            unsafe_allow_html=True,
        )




@st.cache_resource(show_spinner=False)
def load_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model bundle not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "Student ID": "record_id",
        "Academic Unit": "department_code",
        "Program": "program",
        "Year Level": "year_level",
        "Subject Code": "subject_code",
        "Prelim Grade": "Prelim",
        "Pre-Midterm Grade": "Pre_Midterm",
        "Midterm Grade": "Midterm",
        "Average Grade": "Final_Rating",
        "Dataset Split": "source_split",
    }
    renamed = frame.rename(columns=mapping).copy()
    if "record_id" not in renamed.columns:
        renamed["record_id"] = [f"UPLOAD-{i + 1:05d}" for i in range(len(renamed))]
    if "department_code" not in renamed.columns:
        renamed["department_code"] = "Unspecified"
    for column in ("program", "year_level", "subject_code"):
        if column not in renamed.columns:
            renamed[column] = "—"
        renamed[column] = renamed[column].fillna("—").astype(str).str.strip()
    renamed["department_code"] = renamed["department_code"].fillna("Unspecified").astype(str).str.strip()
    return renamed


def read_uploaded(uploaded_file) -> pd.DataFrame:
    if uploaded_file.name.lower().endswith(".xlsx"):
        try:
            frame = pd.read_excel(uploaded_file, sheet_name="Student Records", engine="openpyxl")
        except ValueError:
            uploaded_file.seek(0)
            frame = pd.read_excel(uploaded_file, sheet_name=0, engine="openpyxl")
    else:
        frame = pd.read_csv(uploaded_file)
    return normalize_columns(frame)


def read_default_workbook() -> pd.DataFrame:
    return normalize_columns(
        pd.read_excel(DEFAULT_DATA_PATH, sheet_name="Student Records", engine="openpyxl")
    )


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "record_id": ["DEMO-001", "DEMO-002", "DEMO-003", "DEMO-004"],
            "department_code": ["CCSIT", "CCJE", "CBA", "CCSIT"],
            "program": ["Demo Program"] * 4,
            "year_level": ["1", "2", "3", "4"],
            "subject_code": ["DEMO101"] * 4,
            "Prelim": [72.0, 82.0, 76.0, 90.0],
            "Pre_Midterm": [73.5, 80.0, 74.0, 88.0],
            "Midterm": [74.0, 84.0, 75.0, 91.0],
        }
    )


def risk_tier(predicted_rating, failure_probability, threshold):
    return np.select(
        [
            (predicted_rating < PASSING_MARK) | (failure_probability >= threshold),
            (predicted_rating >= PASSING_MARK) & (predicted_rating < 80.0),
        ],
        RISK_ORDER[:2],
        default=RISK_ORDER[2],
    )


def intervention_for(row):
    if row["risk_tier"] == "High Risk":
        return pd.Series(
            {
                "priority": "Immediate",
                "recommended_intervention": (
                    "Meet the student within 3 days; verify attendance and missing work; "
                    "refer urgent concerns to the adviser; create a recovery plan."
                ),
                "follow_up": "Reassess after the next learning activity",
            }
        )
    if row["risk_tier"] == "At-Risk":
        return pd.Series(
            {
                "priority": "This week",
                "recommended_intervention": (
                    "Schedule a consultation; review weak assessments; assign targeted practice; "
                    "monitor the next assessment."
                ),
                "follow_up": "Check progress after the next assessment",
            }
        )
    return pd.Series(
        {
            "priority": "Routine",
            "recommended_intervention": "Continue routine monitoring and make normal support available.",
            "follow_up": "Review at the next scheduled cycle",
        }
    )


def score_records(frame: pd.DataFrame, bundle, threshold: float) -> pd.DataFrame:
    config = bundle["config"]
    validate_input_frame(frame, config, require_target=False)
    features = design_matrix(frame, config)
    predicted_rating = bundle["stage1_model"].predict(features)
    failure_probability = bundle["stage2_model"].predict_proba(predicted_rating.reshape(-1, 1))[:, 1]
    result = frame.copy()
    result["predicted_final_rating"] = np.clip(predicted_rating, 0, 100)
    result["failure_probability"] = failure_probability
    result["predicted_fail"] = (failure_probability >= threshold).astype(int)
    result["risk_tier"] = risk_tier(predicted_rating, failure_probability, threshold)
    actions = result.apply(intervention_for, axis=1)
    return pd.concat([result, actions], axis=1)


def _numeric_mean(frame: pd.DataFrame, column: str) -> float:
    if column not in frame.columns:
        return np.nan
    values = pd.to_numeric(frame[column], errors="coerce")
    return float(values.mean()) if values.notna().any() else np.nan


def build_group_summary(scored: pd.DataFrame, group_column: str) -> pd.DataFrame:
    if group_column not in scored.columns:
        return pd.DataFrame()
    grouped = scored.groupby(group_column, dropna=False)
    summary = grouped.agg(
        students=("record_id", "count"),
        high_risk=("risk_tier", lambda values: int((values == "High Risk").sum())),
        at_risk=("risk_tier", lambda values: int((values == "At-Risk").sum())),
        average_predicted_grade=("predicted_final_rating", "mean"),
        average_failure_probability=("failure_probability", "mean"),
        lowest_predicted_grade=("predicted_final_rating", "min"),
    ).reset_index()
    summary["action_total"] = summary["high_risk"] + summary["at_risk"]
    summary["action_rate_percent"] = np.where(
        summary["students"] > 0,
        100 * summary["action_total"] / summary["students"],
        0,
    )
    for column in ["Prelim", "Pre_Midterm", "Midterm"]:
        if column in scored.columns:
            values = pd.to_numeric(scored[column], errors="coerce")
            means = (
                scored.assign(_value=values)
                .groupby(group_column, dropna=False, as_index=False)["_value"]
                .mean()
                .rename(columns={"_value": f"average_{column.lower()}"})
            )
            summary = summary.merge(means, on=group_column, how="left")
    return summary.sort_values(["action_rate_percent", "action_total"], ascending=[False, False])


def build_department_summary(scored: pd.DataFrame) -> pd.DataFrame:
    return build_group_summary(scored, "department_code")


def build_grade_progression(scored: pd.DataFrame) -> pd.DataFrame:
    grade_columns = [
        ("Prelim", "Average Prelim"),
        ("Pre_Midterm", "Average Pre-Midterm"),
        ("Midterm", "Average Midterm"),
        ("predicted_final_rating", "Average Predicted Final"),
    ]
    rows = []
    for column, label in grade_columns:
        if column in scored.columns:
            value = _numeric_mean(scored, column)
            if not np.isnan(value):
                rows.append({"Assessment": label, "Average grade": value})
    return pd.DataFrame(rows)


def build_risk_mix(scored: pd.DataFrame) -> pd.DataFrame:
    counts = scored.groupby(["department_code", "risk_tier"], dropna=False).size().reset_index(name="Students")
    totals = counts.groupby("department_code")["Students"].transform("sum")
    counts["Percent"] = 100 * counts["Students"] / totals
    counts["risk_tier"] = pd.Categorical(counts["risk_tier"], categories=RISK_ORDER, ordered=True)
    return counts.sort_values(["department_code", "risk_tier"])


def _build_mdc_pdf(title, subtitle, metrics, table_headers, table_rows, notes):
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        from xml.sax.saxutils import escape
    except ImportError as exc:
        raise RuntimeError("PDF export requires ReportLab. Install the project requirements first.") from exc

    navy = colors.HexColor("#102a43")
    blue = colors.HexColor("#005b9a")
    gold = colors.HexColor("#f4c430")
    red = colors.HexColor("#c9232a")
    ink = colors.HexColor("#1d2939")
    muted = colors.HexColor("#667085")
    line = colors.HexColor("#e4e9f0")
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.55 * inch,
        title=title,
        author="Metro Dumaguete College",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MDCReportTitle", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=17, leading=20, textColor=navy, spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "MDCReportSubtitle", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=8.5, leading=11, textColor=muted, spaceAfter=10,
    )
    body_style = ParagraphStyle(
        "MDCReportBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=8, leading=10, textColor=ink,
    )
    metric_style = ParagraphStyle(
        "MDCReportMetric", parent=body_style, alignment=TA_CENTER, fontSize=7.5, leading=10,
    )
    header_style = ParagraphStyle(
        "MDCReportHeader", parent=body_style, fontName="Helvetica-Bold",
        fontSize=7.2, leading=8.5, textColor=colors.white, alignment=TA_CENTER,
    )
    cell_style = ParagraphStyle(
        "MDCReportCell", parent=body_style, fontSize=6.7, leading=8,
    )
    story = [Paragraph(escape(title), title_style), Paragraph(escape(subtitle), subtitle_style)]

    metric_cells = []
    for label, value in metrics:
        metric_cells.append(
            Paragraph(
                f"<font color='{blue.hexval()}' size='15'><b>{escape(str(value))}</b></font><br/>"
                f"<font color='{muted.hexval()}'>{escape(str(label))}</font>",
                metric_style,
            )
        )
    metric_rows = [metric_cells[index:index + 3] for index in range(0, len(metric_cells), 3)]
    if metric_rows:
        while len(metric_rows[-1]) < 3:
            metric_rows[-1].append(Paragraph("", metric_style))
        metrics_table = Table(metric_rows, colWidths=[2.35 * inch] * 3, rowHeights=0.58 * inch)
        metrics_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.white),
            ("BOX", (0, 0), (-1, -1), 0.6, line),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, line),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.extend([metrics_table, Spacer(1, 12)])

    table_data = [[Paragraph(escape(str(header)), header_style) for header in table_headers]]
    for row in table_rows:
        table_data.append([Paragraph(escape(str(value)), cell_style) for value in row])
    if len(table_data) == 1:
        table_data.append([Paragraph("No High Risk or At-Risk students were found.", cell_style)] + [Paragraph("", cell_style)] * (len(table_headers) - 1))
    table = Table(table_data, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, line),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(table)
    story.append(Spacer(1, 12))
    story.append(Paragraph("Interpretation and safeguards", ParagraphStyle(
        "MDCReportNotesTitle", parent=body_style, fontName="Helvetica-Bold", fontSize=9, textColor=navy,
    )))
    for note in notes:
        story.append(Paragraph(f"• {escape(str(note))}", body_style))

    def draw_page(canvas, document_obj):
        width, height = letter
        canvas.saveState()
        canvas.setFillColor(navy)
        canvas.rect(0, height - 48, width, 48, fill=1, stroke=0)
        canvas.setFillColor(gold)
        canvas.rect(0, height - 52, width, 4, fill=1, stroke=0)
        if LOGO_PATH.exists():
            canvas.drawImage(str(LOGO_PATH), 28, height - 43, width=30, height=30, preserveAspectRatio=True, mask="auto")
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(66, height - 27, "METRO DUMAGUETE COLLEGE, INC.")
        canvas.setFillColor(muted)
        canvas.setFont("Helvetica", 7)
        canvas.drawRightString(width - 28, 24, f"MDC academic risk dashboard • Page {document_obj.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    return buffer.getvalue()


def build_department_pdf(department_rows: pd.DataFrame, department: str) -> bytes:
    department_rows = sort_intervention_rows(department_rows)
    action_rows = department_rows[department_rows["risk_tier"].isin(ACTION_RISKS)].copy()
    high_count = int((department_rows["risk_tier"] == "High Risk").sum())
    at_count = int((department_rows["risk_tier"] == "At-Risk").sum())
    action_rate = 100 * len(action_rows) / len(department_rows) if len(department_rows) else 0
    metrics = [
        ("Department students", f"{len(department_rows):,}"),
        ("High Risk", f"{high_count:,}"),
        ("At-Risk", f"{at_count:,}"),
        ("Action rate", f"{action_rate:.1f}%"),
        ("Avg predicted grade", f"{department_rows['predicted_final_rating'].mean():.2f}" if len(department_rows) else "—"),
        ("Avg failure probability", f"{100 * department_rows['failure_probability'].mean():.1f}%" if len(department_rows) else "—"),
    ]
    table_headers = ["Student", "Program", "Year", "Subject", "Predicted grade", "Failure probability", "Risk", "Priority", "Teacher recommendation"]
    table_rows = []
    for _, row in action_rows.iterrows():
        table_rows.append([
            row.get("record_id", "—"), row.get("program", "—"), row.get("year_level", "—"), row.get("subject_code", "—"),
            f"{float(row['predicted_final_rating']):.2f}", f"{100 * float(row['failure_probability']):.1f}%",
            row.get("risk_tier", "—"), row.get("priority", "—"), row.get("recommended_intervention", "—"),
        ])
    notes = [
        "This report lists only High Risk and At-Risk students for department follow-up.",
        "Recommendations are advisory; authorized teachers must verify records, attendance, assessments, and student circumstances.",
        "Do not automatically change grades, academic standing, or disciplinary status based on a model flag.",
    ]
    return _build_mdc_pdf(
        f"MDC Department Intervention Summary — {department}",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} • Two-stage academic-risk model • Department-only workspace",
        metrics, table_headers, table_rows, notes,
    )


def build_overall_pdf(scored: pd.DataFrame) -> bytes:
    scored = sort_intervention_rows(scored)
    risk_counts = scored["risk_tier"].value_counts().reindex(RISK_ORDER, fill_value=0)
    action_total = int(risk_counts["High Risk"] + risk_counts["At-Risk"])
    action_rate = 100 * action_total / len(scored) if len(scored) else 0
    metrics = [
        ("Students scored", f"{len(scored):,}"),
        ("High Risk", f"{int(risk_counts['High Risk']):,}"),
        ("At-Risk", f"{int(risk_counts['At-Risk']):,}"),
        ("Action rate", f"{action_rate:.1f}%"),
        ("Avg predicted grade", f"{scored['predicted_final_rating'].mean():.2f}"),
        ("Avg failure probability", f"{100 * scored['failure_probability'].mean():.1f}%"),
    ]
    summary = build_department_summary(scored)
    table_headers = ["Department", "Students", "High Risk", "At-Risk", "Action rate", "Avg predicted grade", "Avg failure probability"]
    table_rows = []
    for _, row in summary.iterrows():
        table_rows.append([
            row.get("department_code", "—"), f"{int(row['students']):,}", f"{int(row['high_risk']):,}", f"{int(row['at_risk']):,}",
            f"{float(row['action_rate_percent']):.1f}%", f"{float(row['average_predicted_grade']):.2f}",
            f"{100 * float(row['average_failure_probability']):.1f}%",
        ])
    notes = [
        "This overview compares workload counts and intervention rates across all academic departments.",
        "The department PDF summaries provide the student-level High Risk and At-Risk intervention lists.",
        "Recommendations are advisory and require human review before any academic action.",
    ]
    return _build_mdc_pdf(
        "MDC Student Academic Risk Dashboard — Overall Report",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} • Six department workspaces • Two-stage academic-risk model",
        metrics, table_headers, table_rows, notes,
    )


def intervention_table(frame: pd.DataFrame) -> pd.DataFrame:
    display_columns = {
        "record_id": "Student",
        "department_code": "Academic unit",
        "program": "Program",
        "year_level": "Year level",
        "subject_code": "Subject",
        "predicted_final_rating": "Predicted final grade",
        "failure_probability": "Failure probability",
        "risk_tier": "Risk classification",
        "priority": "Priority",
        "recommended_intervention": "What the teacher should do",
        "follow_up": "Follow-up",
    }
    available_columns = [column for column in display_columns if column in frame.columns]
    table = frame[available_columns].rename(columns=display_columns).copy()
    if "Failure probability" in table.columns:
        table["Failure probability"] = 100 * table["Failure probability"]
    sort_order = {"Immediate": 0, "This week": 1, "Routine": 9}
    table["_sort"] = frame["priority"].map(sort_order).fillna(9).to_numpy()
    table = table.sort_values(["_sort", "Predicted final grade"], ascending=[True, True]).drop(columns="_sort")
    return table


def summary_display(summary: pd.DataFrame, group_label: str) -> pd.DataFrame:
    if summary.empty:
        return summary
    rename = {
        summary.columns[0]: group_label,
        "students": "Students",
        "high_risk": "High Risk",
        "at_risk": "At-Risk",
        "action_total": "Action total",
        "action_rate_percent": "Action rate (%)",
        "average_predicted_grade": "Avg predicted grade",
        "average_failure_probability": "Avg failure probability",
        "lowest_predicted_grade": "Lowest predicted grade",
    }
    return summary.rename(columns=rename)


def render_group_table(summary: pd.DataFrame, group_label: str, key_suffix: str):
    if summary.empty:
        return
    display = summary_display(summary, group_label).copy()
    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Action rate (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "Avg predicted grade": st.column_config.NumberColumn(format="%.2f"),
            "Avg failure probability": st.column_config.NumberColumn(format="%.1f%%"),
            "Lowest predicted grade": st.column_config.NumberColumn(format="%.2f"),
        },
        key=f"table_{key_suffix}",
    )


def inject_styles():
    st.markdown(
        """
        <style>
        /* =====================================================================
           MDC Academic Risk Dashboard — unified visual system
           One responsive layer for every workspace and native Streamlit control.
           ===================================================================== */
        :root {
            --mdc-navy: #102a43;
            --mdc-navy-2: #173f63;
            --mdc-blue: #0b6aa9;
            --mdc-blue-dark: #075583;
            --mdc-sky: #edf6fc;
            --mdc-ink: #172b4d;
            --mdc-body: #31445f;
            --mdc-muted: #6b7c93;
            --mdc-soft: #8b9ab0;
            --mdc-line: #dbe5ef;
            --mdc-line-strong: #c7d5e3;
            --mdc-bg: #f4f7fb;
            --mdc-surface: #ffffff;
            --mdc-gold: #f4c430;
            --mdc-green: #15805f;
            --mdc-red: #c9232a;
            --mdc-amber: #c98500;
            --mdc-shadow-sm: 0 4px 14px rgba(16, 42, 67, .06);
            --mdc-shadow-md: 0 12px 30px rgba(16, 42, 67, .10);
            --mdc-radius: 14px;
            --mdc-radius-sm: 10px;
        }

        *, *::before, *::after { box-sizing: border-box; }
        html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
        body { color: var(--mdc-body); background: var(--mdc-bg); }
        [data-testid="stAppViewContainer"], .stApp { background: var(--mdc-bg); color: var(--mdc-body); }
        [data-testid="stAppViewContainer"] main { background: transparent; }
        .block-container { width: min(100%, 1500px); max-width: 1500px; padding: 1.35rem clamp(1rem, 3vw, 2.5rem) 3rem; }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { background: transparent; }
        .stDeployButton { display: none !important; }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #102a43 0%, #173f63 58%, #0f243a 100%);
            border-right: 1px solid rgba(255,255,255,.12);
            box-shadow: 8px 0 26px rgba(16,42,67,.10);
        }
        section[data-testid="stSidebar"] .block-container { padding: 1.15rem .95rem 2rem; }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 { color: #fff !important; letter-spacing: -.02em; }
        section[data-testid="stSidebar"] h1 { font-size: 1.35rem; font-weight: 800; margin: .3rem 0 1.35rem; }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color: #d7e5f2; }
        section[data-testid="stSidebar"] [data-testid="stRadio"] > label { color: #f5f9fd !important; font-weight: 750; font-size: .82rem; margin-bottom: .38rem; }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap: .2rem; }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
            padding: .42rem .5rem; border-radius: 9px; transition: background .18s ease, color .18s ease;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover { background: rgba(255,255,255,.10); }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) { background: rgba(244,196,48,.16); color: #fff; }
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] { margin-top: .55rem; }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.08); border: 1px dashed rgba(255,255,255,.35); border-radius: 11px; }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button { background: #fff; color: var(--mdc-navy); border: 0; }
        section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div:first-child { background: rgba(255,255,255,.25); }
        section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div:nth-child(2) { background: var(--mdc-gold); }
        section[data-testid="stSidebar"] [data-testid="stSlider"] div[role="slider"] { background: var(--mdc-gold); border-color: var(--mdc-gold); }
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #b9cde0; }
        section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.14); }

        /* Global typography and page structure */
        h1, h2, h3, h4, h5, h6 { color: var(--mdc-ink); font-weight: 800; letter-spacing: -.025em; }
        h1 { font-size: clamp(1.7rem, 3vw, 2.35rem); }
        h2 { font-size: clamp(1.2rem, 2vw, 1.6rem); }
        h3 { font-size: 1.12rem; }
        p, li { color: var(--mdc-body); }
        [data-testid="stCaptionContainer"], .stCaption { color: var(--mdc-muted); }
        .mdc-header { background: linear-gradient(135deg, var(--mdc-navy) 0%, var(--mdc-navy-2) 100%); border-bottom: 4px solid var(--mdc-gold); border-radius: 0 0 var(--mdc-radius) var(--mdc-radius); padding: 1.25rem clamp(1rem, 3vw, 1.75rem); color: #fff; margin: -.35rem 0 1.2rem; box-shadow: var(--mdc-shadow-md); }
        .mdc-kicker { text-transform: uppercase; letter-spacing: .14em; font-size: .7rem; font-weight: 800; color: var(--mdc-gold); margin-bottom: .3rem; }
        .mdc-title { font-size: clamp(1.55rem, 3vw, 2.3rem); line-height: 1.12; font-weight: 850; letter-spacing: -.04em; margin: 0; }
        .mdc-subtitle { margin: .48rem 0 0; color: #d7e5f2; font-size: .9rem; line-height: 1.55; max-width: 900px; }
        .mdc-header-note { color: #c4d4e4; text-align: right; font-size: .7rem; line-height: 1.55; letter-spacing: .08em; text-transform: uppercase; padding: .4rem .3rem; }
        .section-label { color: var(--mdc-navy); font-weight: 850; letter-spacing: .01em; font-size: 1rem; margin: 1.35rem 0 .4rem; }
        .section-label .sub { color: var(--mdc-muted); font-size: .75rem; font-weight: 450; margin-left: .25rem; }
        .help-card, .reference-dashboard-notice { background: #fff9ea; border: 1px solid #f0d79c; border-left: 4px solid var(--mdc-gold); color: #73531d; border-radius: var(--mdc-radius-sm); padding: .82rem 1rem; margin: .5rem 0 1.1rem; font-size: .82rem; line-height: 1.55; box-shadow: var(--mdc-shadow-sm); }
        .help-card strong { color: #604415; }
        .muted { color: var(--mdc-muted); }

        /* Workspace-specific page headers, KPI cards, notices and panels */
        .workspace-page-header, .reference-main-header { background: linear-gradient(135deg, #fff 0%, #f2f7fc 100%); border: 1px solid var(--mdc-line); border-radius: var(--mdc-radius); padding: 1rem 1.2rem; margin: .1rem 0 1rem; box-shadow: var(--mdc-shadow-sm); }
        .workspace-eyebrow { color: var(--mdc-blue); font-size: .68rem; font-weight: 850; letter-spacing: .14em; text-transform: uppercase; margin-bottom: .28rem; }
        .workspace-title, .reference-main-title { color: var(--mdc-ink); font-size: clamp(1.55rem, 3vw, 2.35rem); line-height: 1.08; letter-spacing: -.045em; font-weight: 850; margin: 0; }
        .workspace-subtitle, .reference-main-subtitle { color: var(--mdc-muted); font-size: .83rem; line-height: 1.55; margin-top: .45rem; max-width: 1050px; }
        .workspace-kpi, .reference-kpi { min-height: 96px; background: var(--mdc-surface); border: 1px solid var(--mdc-line); border-radius: 12px; padding: .85rem .95rem; box-shadow: var(--mdc-shadow-sm); }
        .workspace-kpi-label, .reference-kpi-label { color: var(--mdc-muted); font-size: .72rem; font-weight: 750; line-height: 1.3; }
        .workspace-kpi-value, .reference-kpi-value { color: var(--mdc-ink); font-size: 1.6rem; font-weight: 850; line-height: 1.1; margin-top: .3rem; letter-spacing: -.035em; }
        .workspace-kpi-note, .reference-kpi-note { color: var(--mdc-soft); font-size: .69rem; line-height: 1.35; margin-top: .25rem; }
        .workspace-notice { background: #eaf4ff; border: 1px solid #c5dcf4; border-left: 4px solid var(--mdc-blue); border-radius: var(--mdc-radius-sm); color: #145284; padding: .76rem .9rem; margin: .8rem 0 1rem; font-size: .79rem; line-height: 1.55; box-shadow: var(--mdc-shadow-sm); }
        .workspace-section-heading { color: var(--mdc-ink); font-size: 1.16rem; font-weight: 850; letter-spacing: -.02em; margin: 1.15rem 0 .3rem; padding-bottom: .4rem; border-bottom: 2px solid var(--mdc-line); }
        .workspace-section-note { color: var(--mdc-muted); font-size: .74rem; line-height: 1.5; margin: 0 0 .6rem; }
        .analytics-insight-card { min-height: 118px; height: 100%; background: linear-gradient(145deg, #ffffff 0%, #f4f8fc 100%); border: 1px solid var(--mdc-line); border-top: 4px solid var(--mdc-blue); border-radius: 12px; padding: .85rem .95rem; box-shadow: var(--mdc-shadow-sm); }
        .analytics-insight-label { color: var(--mdc-muted); font-size: .7rem; font-weight: 800; letter-spacing: .04em; text-transform: uppercase; }
        .analytics-insight-value { color: var(--mdc-ink); font-size: 1.42rem; font-weight: 850; letter-spacing: -.03em; line-height: 1.15; margin-top: .32rem; }
        .analytics-insight-detail { color: var(--mdc-body); font-size: .74rem; line-height: 1.45; margin-top: .3rem; }
        .analytics-panel-title { color: var(--mdc-ink); font-size: .78rem; font-weight: 800; letter-spacing: .03em; text-transform: uppercase; margin: .1rem 0 .35rem; }
        .workspace-table-card, .workspace-report-actions, .reference-panel, .reference-result, .reference-insight-card, .reference-action { background: var(--mdc-surface); border: 1px solid var(--mdc-line); border-radius: 12px; box-shadow: var(--mdc-shadow-sm); }
        .workspace-table-card { padding: .45rem .5rem .25rem; }
        .workspace-report-actions { padding: .8rem .85rem .15rem; margin-top: .9rem; }
        .reference-panel { padding: 1rem; }
        .reference-panel-body { padding-top: .35rem; }
        .reference-panel-title, .reference-insight-title { color: var(--mdc-ink); font-weight: 850; font-size: 1rem; }
        .reference-insight-grid, .reference-action-grid, .reference-result-grid { gap: .8rem; }
        .reference-insight-card, .reference-action { padding: .9rem; }
        .reference-insight-body { color: var(--mdc-body); font-size: .8rem; line-height: 1.55; }
        .reference-action-icon, .reference-kpi-icon { color: var(--mdc-blue); }
        .reference-action h4 { color: var(--mdc-ink); margin: 0 0 .35rem; }
        .reference-action p { color: var(--mdc-muted); font-size: .78rem; line-height: 1.5; }
        .reference-result-head { background: var(--mdc-sky); border: 1px solid #cfe3f3; border-radius: 10px 10px 0 0; padding: .7rem .8rem; }
        .reference-result-label { color: var(--mdc-muted); font-size: .72rem; font-weight: 750; }
        .reference-result-value { color: var(--mdc-ink); font-size: 1.3rem; font-weight: 850; }
        .reference-risk-badge, .reference-status, .reference-notify-badge { display: inline-flex; align-items: center; gap: .25rem; border-radius: 999px; padding: .25rem .55rem; font-size: .69rem; font-weight: 800; }
        .reference-at-risk-table { border: 1px solid var(--mdc-line); border-radius: 10px; overflow: hidden; }
        .reference-disclaimer { color: var(--mdc-muted); font-size: .74rem; line-height: 1.5; }
        .reference-sidebar-caption { color: #b9cde0; font-size: .72rem; }
        .reference-sidebar-divider { border-color: rgba(255,255,255,.15); }

        /* Native Streamlit controls */
        [data-testid="stMetric"] { background: var(--mdc-surface); border: 1px solid var(--mdc-line); border-radius: 12px; padding: .9rem 1rem; box-shadow: var(--mdc-shadow-sm); }
        [data-testid="stMetricLabel"] { color: var(--mdc-muted); font-size: .72rem; font-weight: 700; }
        [data-testid="stMetricValue"] { color: var(--mdc-ink); font-size: 1.65rem; font-weight: 850; letter-spacing: -.035em; }
        .stButton > button, .stDownloadButton > button, button[data-testid="baseButton-secondary"], button[data-testid="baseButton-primary"], form button {
            min-height: 2.55rem; border-radius: 9px; padding: .55rem .95rem; border: 1px solid var(--mdc-blue); background: var(--mdc-blue); color: #fff !important; font-size: .82rem; font-weight: 750; line-height: 1.25; letter-spacing: .005em; box-shadow: 0 4px 10px rgba(11,106,169,.15); transition: background .18s ease, border-color .18s ease, transform .18s ease, box-shadow .18s ease;
        }
        .stButton > button *, .stDownloadButton > button *, button[data-testid="baseButton-secondary"] *, button[data-testid="baseButton-primary"] *, form button * { color: inherit !important; font-weight: inherit; line-height: inherit; }
        .stButton > button:hover, .stDownloadButton > button:hover, button[data-testid="baseButton-secondary"]:hover, button[data-testid="baseButton-primary"]:hover, form button:hover { background: var(--mdc-blue-dark); border-color: var(--mdc-blue-dark); color: #fff !important; transform: translateY(-1px); box-shadow: 0 7px 16px rgba(11,106,169,.20); }
        .stButton > button:disabled, .stDownloadButton > button:disabled, form button:disabled { background: #d7e1ea; border-color: #c7d5e3; color: #6b7c93 !important; box-shadow: none; transform: none; cursor: not-allowed; }
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible, input:focus-visible, textarea:focus-visible { outline: 3px solid rgba(244,196,48,.55); outline-offset: 2px; }
        .stButton > button[kind="secondary"], button[data-testid="baseButton-secondary"] { background: #fff; border-color: var(--mdc-line-strong); color: var(--mdc-navy) !important; box-shadow: none; }
        .stButton > button[kind="secondary"] *, button[data-testid="baseButton-secondary"] * { color: inherit !important; }
        .stButton > button[kind="secondary"]:hover, button[data-testid="baseButton-secondary"]:hover { background: var(--mdc-sky); color: var(--mdc-navy) !important; border-color: #9fc4df; }
        .stTextInput input, .stNumberInput input, .stTextArea textarea, [data-baseweb="select"] > div, [data-baseweb="input"] > div { background: #fff; border-color: var(--mdc-line-strong); border-radius: 9px; color: var(--mdc-ink); }
        .stTextInput label, .stNumberInput label, .stTextArea label, .stSelectbox label, .stMultiSelect label, .stFileUploader label { color: var(--mdc-ink); font-size: .78rem; font-weight: 750; }
        [data-baseweb="select"] > div:hover, [data-baseweb="input"] > div:hover { border-color: #91b9d5; }
        [data-testid="stFileUploaderDropzone"] { background: #fff; border: 1px dashed #a9c4d8; border-radius: 12px; padding: .75rem; }
        [data-testid="stFileUploaderDropzone"] button { background: var(--mdc-sky); color: var(--mdc-blue) !important; border: 1px solid #c5dceb; border-radius: 8px; font-weight: 750; line-height: 1.2; }
        [data-testid="stFileUploaderDropzone"] button * { color: inherit !important; font-weight: inherit; }
        [data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"], [data-testid="stFileUploaderDropzone"] span { color: var(--mdc-muted); }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.38); }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button { background: #fff; color: var(--mdc-navy) !important; border-color: #fff; }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button * { color: inherit !important; }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small, section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"], section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span { color: #d7e5f2 !important; }
        [data-testid="stFileUploaderDropzone"] button:hover { background: #dceefa; }
        [data-testid="stAlert"] { border-radius: 10px; box-shadow: var(--mdc-shadow-sm); }
        [data-testid="stExpander"] { background: #fff; border: 1px solid var(--mdc-line); border-radius: 11px; overflow: hidden; }
        [data-testid="stExpander"] summary { color: var(--mdc-ink); font-weight: 750; }
        [data-testid="stDataFrame"], div[data-testid="stDataFrame"] { background: #fff; border: 1px solid var(--mdc-line); border-radius: 11px; overflow: hidden; box-shadow: var(--mdc-shadow-sm); }
        [data-testid="stPlotlyChart"] { background: #fff; border: 1px solid var(--mdc-line); border-radius: 12px; padding: .35rem; box-shadow: var(--mdc-shadow-sm); }
        button[data-baseweb="tab"] { color: var(--mdc-muted); font-weight: 750; padding: .65rem .8rem; }
        button[data-baseweb="tab"][aria-selected="true"] { color: var(--mdc-blue); }
        [data-baseweb="tab-highlight"] { background: var(--mdc-blue); }
        .stProgress > div > div > div > div { background: var(--mdc-blue); }
        .stCodeBlock { border: 1px solid var(--mdc-line); border-radius: 10px; }

        /* Dashboard cards and risk flow */
        .workflow-card, .risk-flow { background: var(--mdc-surface); border: 1px solid var(--mdc-line); border-radius: var(--mdc-radius); padding: 1rem; box-shadow: var(--mdc-shadow-sm); }
        .workflow-card { min-height: 135px; }
        .workflow-card h4 { color: var(--mdc-ink); margin: 0 0 .45rem; font-size: .9rem; }
        .workflow-card p { color: var(--mdc-muted); font-size: .78rem; line-height: 1.5; margin: 0 0 .65rem; }
        .workflow-pill { display: inline-block; border-radius: 999px; padding: .27rem .6rem; font-size: .68rem; font-weight: 800; background: var(--mdc-sky); color: var(--mdc-blue); }
        .risk-flow { margin-top: .6rem; }
        .flow-row { display: flex; align-items: stretch; justify-content: center; gap: .6rem; flex-wrap: wrap; }
        .flow-node { min-width: 170px; flex: 1 1 170px; border-radius: 10px; padding: .8rem .7rem; text-align: center; background: #fff; border: 1px solid var(--mdc-line-strong); color: var(--mdc-body); font-size: .8rem; box-shadow: 0 2px 8px rgba(16,42,67,.04); }
        .flow-node .number { display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px; border-radius: 50%; background: var(--mdc-blue); color: #fff; font-weight: 850; margin-bottom: .3rem; }
        .flow-arrow { display: flex; align-items: center; justify-content: center; color: #6f8aa2; font-size: 1.25rem; font-weight: 850; }
        .flow-node.high { border-top: 5px solid var(--mdc-red); }
        .flow-node.medium { border-top: 5px solid var(--mdc-amber); }
        .flow-node.excluded { border-top: 5px solid var(--mdc-green); opacity: .88; }
        .actual-report-print-button { display: inline-block; width: 100%; padding: .7rem .9rem; margin: .55rem 0 1rem; border: 1px solid var(--mdc-blue); border-radius: 9px; background: var(--mdc-blue); color: #fff !important; font-weight: 800; text-align: center; cursor: pointer; box-shadow: 0 4px 10px rgba(11,106,169,.16); }
        .actual-report-print-button:hover { background: var(--mdc-blue-dark); }

        /* Remove the old account/profile chrome if Streamlit injects it. */
        .sidebar-branding { text-align:center; margin:.15rem .1rem 1.05rem; padding:.1rem .15rem .3rem; }
         .sidebar-brand-logo { display:block; width:min(190px,100%); max-height:118px; height:auto; object-fit:contain; margin:0 auto .72rem; }
         .sidebar-brand-title { color:#ffffff; font-size:1.18rem; line-height:1.15; font-weight:850; letter-spacing:-.02em; margin:0; text-align:center; }
         .intervention-hero { background:linear-gradient(135deg,#082f5b 0%,#1267a8 100%); color:#ffffff; border-radius:16px; padding:1.1rem 1.2rem; margin:.2rem 0 1rem; box-shadow:0 8px 22px rgba(8,47,91,.16); }
         .intervention-hero-title { font-size:1.35rem; font-weight:850; letter-spacing:-.02em; margin:0 0 .32rem; }
         .intervention-hero-copy { color:#e7f2ff; font-size:.82rem; line-height:1.52; margin:0; max-width:980px; }
         .intervention-card { background:#ffffff; border:1px solid #d7e3f2; border-radius:13px; padding:.85rem .95rem; min-height:116px; box-shadow:0 5px 16px rgba(39,73,119,.06); }
         .intervention-card-label { color:#687386; font-size:.70rem; font-weight:780; text-transform:uppercase; letter-spacing:.06em; }
         .intervention-card-value { color:#273246; font-size:1.55rem; font-weight:850; line-height:1.1; margin-top:.3rem; }
         .intervention-card-note { color:#748094; font-size:.70rem; line-height:1.35; margin-top:.28rem; }
         .intervention-evidence { background:#f7fbff; border:1px solid #c9def4; border-left:4px solid #1769a8; border-radius:10px; padding:.75rem .9rem; color:#263d5c; font-size:.80rem; line-height:1.5; }
         .intervention-step { background:#ffffff; border:1px solid #d7e3f2; border-radius:10px; padding:.7rem .8rem; color:#263d5c; font-size:.78rem; line-height:1.45; min-height:84px; }
         .intervention-recommendation-list { margin:.45rem 0 .8rem; padding:.8rem 1rem .8rem 2.35rem; background:#f7fbff; border:1px solid #c9def4; border-left:4px solid #1769a8; border-radius:10px; color:#263d5c; font-size:.82rem; line-height:1.55; }
         .intervention-recommendation-list li { padding-left:.35rem; margin:.38rem 0; }
         .intervention-recommendation-list li::marker { color:#1769a8; font-weight:800; }
         .reference-header-user, .reference-user, .reference-user-menu, .reference-profile, .user-profile, .faculty-user, .faculty-user-control, [class*="reference-user"], [class*="reference-profile"], [class*="faculty-user"], [class*="user-profile"], [class*="account-control"] { display: none !important; }
        @media (max-width: 850px) { .block-container { padding-left: 1rem; padding-right: 1rem; } .workspace-title, .reference-main-title { font-size: 1.6rem; } .workspace-kpi, .reference-kpi { min-height: 82px; } .mdc-header-note { text-align: left; padding-left: 0; margin-top: .5rem; } }
        @media (max-width: 700px) { .flow-arrow { transform: rotate(90deg); height: 1.2rem; } .mdc-title { font-size: 1.55rem; } [data-testid="stMetricValue"] { font-size: 1.35rem; } }
        @media print { .stButton, .stDownloadButton, .actual-report-print-button, [data-testid="stSidebar"], [data-testid="stHeader"], [data-testid="stToolbar"], .stDeployButton { display: none !important; } .workspace-page-header, .reference-main-header { box-shadow: none; } }
        </style>
        """,
        unsafe_allow_html=True,
    )



def render_header():
    logo_col, title_col, note_col = st.columns([0.85, 5.8, 1.8], vertical_alignment="center")
    with logo_col:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=92, output_format="PNG")
        else:
            st.markdown("### 🎓")
    with title_col:
        st.markdown(
            """
            <div class="mdc-header">
              <div class="mdc-kicker">Metro Dumaguete College, Inc.</div>
              <div class="mdc-title">Student Academic Prediction Dashboard</div>
              <div class="mdc-subtitle">Department workspaces, student-level interventions, and actionable academic analytics.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with note_col:
        st.markdown(
            """
            <div class="mdc-header-note">
              Thesis model framework<br>
              Live checkpoint · Two-stage model
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_model_workflow():
    st.markdown(
        '<div class="section-label">Two-stage prediction workflow <span class="sub">— live dashboard model</span></div>',
        unsafe_allow_html=True,
    )
    workflow_cols = st.columns(3)
    cards = [
        (
            "Input variables · Midterm checkpoint",
            "Prelim, Pre-Midterm, and Midterm ratings are used to score each student record.",
            "Available in-term ratings",
        ),
        (
            "Stage 1 · Predicted final grade",
            "The regression stage estimates the continuous final rating from the three checkpoint grades.",
            "Grade prediction",
        ),
        (
            "Stage 2 · Risk and intervention",
            "The classification stage estimates failure probability and assigns High Risk, At-Risk, or Low Risk.",
            "Teacher follow-up",
        ),
    ]
    for column, (title, description, pill) in zip(workflow_cols, cards):
        with column:
            st.markdown(
                f"""
                <div class="workflow-card">
                  <h4>{title}</h4>
                  <p>{description}</p>
                  <span class="workflow-pill">{pill}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_decision_diagram():
    st.markdown('<div class="section-label">Decision diagram</div>', unsafe_allow_html=True)
    st.caption("The decision diagram is intentionally the final section, below all analytics and intervention workspaces.")
    st.markdown(
        """
        <div class="risk-flow" role="img" aria-label="Risk classification and intervention decision flow">
          <div class="flow-row">
            <div class="flow-node"><div class="number">1</div><br><strong>Current grades</strong><br>Prelim, Pre-Midterm, Midterm</div>
            <div class="flow-arrow" aria-hidden="true">→</div>
            <div class="flow-node"><div class="number">2</div><br><strong>Predicted final grade</strong><br>Two-stage model score</div>
            <div class="flow-arrow" aria-hidden="true">→</div>
            <div class="flow-node high"><div class="number">3</div><br><strong>High Risk</strong><br>Immediate teacher action</div>
            <div class="flow-arrow" aria-hidden="true">or</div>
            <div class="flow-node medium"><div class="number">3</div><br><strong>At-Risk</strong><br>Support and monitoring</div>
            <div class="flow-arrow" aria-hidden="true">→</div>
            <div class="flow-node excluded"><div class="number">4</div><br><strong>Low Risk</strong><br>Not shown in action lists</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_intervention_table(frame: pd.DataFrame, label: str, download_name: str):
    if frame.empty:
        st.success(f"No High Risk or At-Risk students were found for {label}.")
        return
    table = intervention_table(frame)
    st.write(f"**{len(table):,}** students require follow-up in {label}.")
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Predicted final grade": st.column_config.NumberColumn(
                "Predicted final grade", format="%.2f", help="Model-predicted final rating"
            ),
            "Failure probability": st.column_config.NumberColumn(
                "Failure probability", format="%.1f%%", help="Estimated probability of failing"
            ),
            "Risk classification": st.column_config.TextColumn("Risk classification"),
            "What the teacher should do": st.column_config.TextColumn(
                "What the teacher should do", width="large"
            ),
            "Follow-up": st.column_config.TextColumn("Follow-up", width="medium"),
        },
        key=f"intervention_table_{label}",
    )
    st.download_button(
        f"Download {label} intervention list",
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=download_name,
        mime="text/csv",
        use_container_width=True,
        key=f"download_{download_name}",
    )


def render_analytics(scored: pd.DataFrame, action_view: pd.DataFrame):
    st.markdown('<div class="section-label">Analytics overview</div>', unsafe_allow_html=True)
    summary = scored["risk_tier"].value_counts().reindex(RISK_ORDER, fill_value=0)
    action_rate = 100 * len(action_view) / len(scored) if len(scored) else 0
    metric_cols = st.columns(6)
    metric_cols[0].metric("Students scored", f"{len(scored):,}")
    metric_cols[1].metric("High Risk", f"{int(summary['High Risk']):,}")
    metric_cols[2].metric("At-Risk", f"{int(summary['At-Risk']):,}")
    metric_cols[3].metric("Action rate", f"{action_rate:.1f}%")
    metric_cols[4].metric("Avg predicted grade", f"{scored['predicted_final_rating'].mean():.2f}")
    metric_cols[5].metric("Avg failure probability", f"{100 * scored['failure_probability'].mean():.1f}%")

    left, right = st.columns(2)
    with left:
        risk_data = summary.rename_axis("Risk classification").reset_index(name="Students")
        risk_chart = px.bar(
            risk_data,
            x="Risk classification",
            y="Students",
            color="Risk classification",
            color_discrete_map=RISK_COLORS,
            title="Overall risk distribution",
        )
        risk_chart.update_layout(showlegend=False, margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(risk_chart, use_container_width=True, config={"displayModeBar": False})
    with right:
        progression = build_grade_progression(scored)
        progression_chart = px.line(
            progression,
            x="Assessment",
            y="Average grade",
            markers=True,
            title="Average grade progression",
            color_discrete_sequence=["#1d5b8f"],
        )
        progression_chart.update_yaxes(range=[0, 100])
        progression_chart.update_layout(margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(progression_chart, use_container_width=True, config={"displayModeBar": False})

    department_summary = build_department_summary(scored)
    st.markdown("#### Department comparison")
    st.caption("Use action rate for workload planning; use action total for the number of students each department must contact.")
    render_group_table(department_summary, "Department", "departments")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        dept_long = department_summary.melt(
            id_vars="department_code",
            value_vars=["high_risk", "at_risk"],
            var_name="Risk classification",
            value_name="Students",
        )
        dept_long["Risk classification"] = dept_long["Risk classification"].map(
            {"high_risk": "High Risk", "at_risk": "At-Risk"}
        )
        dept_chart = px.bar(
            dept_long,
            x="department_code",
            y="Students",
            color="Risk classification",
            barmode="group",
            color_discrete_map=RISK_COLORS,
            title="Intervention students by department",
            labels={"department_code": "Department"},
        )
        dept_chart.update_layout(margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(dept_chart, use_container_width=True, config={"displayModeBar": False})
    with chart_right:
        rate_chart = px.bar(
            department_summary.sort_values("action_rate_percent", ascending=True),
            x="action_rate_percent",
            y="department_code",
            orientation="h",
            color="action_rate_percent",
            color_continuous_scale="OrRd",
            title="Department intervention rate",
            labels={"department_code": "Department", "action_rate_percent": "Action rate (%)"},
        )
        rate_chart.update_layout(margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(rate_chart, use_container_width=True, config={"displayModeBar": False})

    mix = build_risk_mix(scored)
    mix_chart = px.bar(
        mix,
        x="department_code",
        y="Percent",
        color="risk_tier",
        category_orders={"risk_tier": RISK_ORDER},
        color_discrete_map=RISK_COLORS,
        barmode="stack",
        title="Risk mix within each department (%)",
        labels={"department_code": "Department", "Percent": "Students (%)", "risk_tier": "Risk classification"},
    )
    mix_chart.update_layout(yaxis_range=[0, 100], margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(mix_chart, use_container_width=True, config={"displayModeBar": False})

    st.markdown("#### Program and year-level analytics")
    program_summary = build_group_summary(scored, "program")
    year_summary = build_group_summary(scored, "year_level")
    program_chart_col, year_chart_col = st.columns(2)
    with program_chart_col:
        top_programs = program_summary.sort_values("action_rate_percent", ascending=False).head(12).sort_values("action_rate_percent")
        program_chart = px.bar(
            top_programs,
            x="action_rate_percent",
            y="program",
            orientation="h",
            color="action_rate_percent",
            color_continuous_scale="OrRd",
            title="Highest program intervention rates",
            labels={"action_rate_percent": "Action rate (%)", "program": "Program"},
        )
        program_chart.update_layout(margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(program_chart, use_container_width=True, config={"displayModeBar": False})
    with year_chart_col:
        year_chart = px.bar(
            year_summary.sort_values("year_level"),
            x="year_level",
            y="action_rate_percent",
            color="action_rate_percent",
            color_continuous_scale="OrRd",
            title="Intervention rate by year level",
            labels={"year_level": "Year level", "action_rate_percent": "Action rate (%)"},
        )
        year_chart.update_layout(margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(year_chart, use_container_width=True, config={"displayModeBar": False})

    subject_summary = build_group_summary(scored, "subject_code")
    subject_summary = subject_summary[subject_summary["students"] >= 10]
    st.markdown("#### Subject hotspots")
    st.caption("Subjects with fewer than 10 records are omitted from the hotspot chart to avoid unstable rates.")
    if not subject_summary.empty:
        hot_subjects = subject_summary.sort_values(
            ["action_rate_percent", "action_total"], ascending=[False, False]
        ).head(15)
        subject_chart = px.bar(
            hot_subjects.sort_values("action_rate_percent"),
            x="action_rate_percent",
            y="subject_code",
            orientation="h",
            color="action_total",
            color_continuous_scale="OrRd",
            hover_data=["students", "high_risk", "at_risk", "average_predicted_grade"],
            title="Top subject intervention hotspots",
            labels={"subject_code": "Subject", "action_rate_percent": "Action rate (%)", "action_total": "Action students"},
        )
        subject_chart.update_layout(margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(subject_chart, use_container_width=True, config={"displayModeBar": False})
        with st.expander("View subject hotspot table"):
            render_group_table(hot_subjects, "Subject", "subjects")

    if "Final_Rating" in scored.columns:
        st.info("The uploaded workbook contains observed Average Grade values. They are retained for reference, while risk labels remain based on model predictions.")

    download_summary = department_summary.copy()
    download_summary["average_failure_probability"] = 100 * download_summary["average_failure_probability"]
    st.download_button(
        "Download department analytics CSV",
        data=download_summary.to_csv(index=False).encode("utf-8"),
        file_name="mdc_department_analytics.csv",
        mime="text/csv",
        key="download_department_analytics",
    )


def render_department_workspace(department_rows: pd.DataFrame, department: str):
    all_rows = department_rows
    action_rows = department_rows[department_rows["risk_tier"].isin(ACTION_RISKS)].copy()
    high_count = int((all_rows["risk_tier"] == "High Risk").sum())
    at_count = int((all_rows["risk_tier"] == "At-Risk").sum())
    action_rate = 100 * len(action_rows) / len(all_rows) if len(all_rows) else 0
    metrics = st.columns(5)
    metrics[0].metric("Department students", f"{len(all_rows):,}")
    metrics[1].metric("High Risk", f"{high_count:,}")
    metrics[2].metric("At-Risk", f"{at_count:,}")
    metrics[3].metric("Action rate", f"{action_rate:.1f}%")
    metrics[4].metric("Avg predicted grade", f"{all_rows['predicted_final_rating'].mean():.2f}" if len(all_rows) else "—")

    st.caption("All analytics below are restricted to this department. The intervention table contains only High Risk and At-Risk students.")
    subgroup_left, subgroup_right = st.columns(2)
    with subgroup_left:
        program_summary = build_group_summary(all_rows, "program")
        if not program_summary.empty:
            program_chart = px.bar(
                program_summary.sort_values("action_rate_percent"),
                x="action_rate_percent",
                y="program",
                orientation="h",
                color="action_rate_percent",
                color_continuous_scale="OrRd",
                title=f"{department}: intervention rate by program",
                labels={"action_rate_percent": "Action rate (%)", "program": "Program"},
            )
            program_chart.update_layout(margin=dict(l=10, r=10, t=55, b=10))
            st.plotly_chart(program_chart, use_container_width=True, config={"displayModeBar": False})
    with subgroup_right:
        year_summary = build_group_summary(all_rows, "year_level")
        if not year_summary.empty:
            year_chart = px.bar(
                year_summary.sort_values("year_level"),
                x="year_level",
                y="action_rate_percent",
                color="action_rate_percent",
                color_continuous_scale="OrRd",
                title=f"{department}: intervention rate by year level",
                labels={"year_level": "Year level", "action_rate_percent": "Action rate (%)"},
            )
            year_chart.update_layout(margin=dict(l=10, r=10, t=55, b=10))
            st.plotly_chart(year_chart, use_container_width=True, config={"displayModeBar": False})

    subject_summary = build_group_summary(all_rows, "subject_code")
    subject_summary = subject_summary[subject_summary["students"] >= 5].head(12)
    if not subject_summary.empty:
        st.markdown(f"**{department}: subject hotspots**")
        subject_chart = px.bar(
            subject_summary.sort_values("action_rate_percent"),
            x="action_rate_percent",
            y="subject_code",
            orientation="h",
            color="action_total",
            color_continuous_scale="OrRd",
            hover_data=["students", "high_risk", "at_risk", "average_predicted_grade"],
            title=f"{department}: highest subject intervention rates",
            labels={"subject_code": "Subject", "action_rate_percent": "Action rate (%)", "action_total": "Action students"},
        )
        subject_chart.update_layout(margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(subject_chart, use_container_width=True, config={"displayModeBar": False})

    render_intervention_table(
        action_rows,
        department,
        f"mdc_{department.lower().replace(' ', '_')}_intervention_list.csv",
    )
    try:
        department_pdf = build_department_pdf(all_rows, department)
        st.download_button(
            f"Download {department} branded PDF summary",
            data=department_pdf,
            file_name=f"mdc_{department.lower().replace(' ', '_')}_summary.pdf",
            mime="application/pdf",
            use_container_width=True,
            key=f"download_pdf_{department.lower().replace(' ', '_')}",
        )
    except RuntimeError as exc:
        st.warning(str(exc))


def main():
    inject_styles()
    render_header()

    try:
        bundle = load_bundle()
    except Exception as exc:
        st.error(str(exc))
        st.info("Train the framework first, then restart the dashboard.")
        return

    default_threshold = float(getattr(bundle["config"], "probability_threshold", 0.50))
    st.markdown(
        '<div class="help-card"><strong>Department-first workflow:</strong> choose a data source, run the prediction, review the cross-department analytics, then open the separate department tab assigned to your team. Each tab contains department-only analytics and a student-level intervention list. Recommendations are decision support; teachers must verify records and context before acting.</div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Dashboard setup")
        uploaded = st.file_uploader("Upload CSV or Excel records", type=["csv", "xlsx"])
        if DEFAULT_DATA_PATH.exists():
            st.success("MDC workbook is ready in this project.")
        use_demo = st.checkbox("Use small demo records instead", value=False)
        threshold = st.slider(
            "High-risk probability threshold",
            min_value=0.10,
            max_value=0.90,
            value=min(max(default_threshold, 0.10), 0.90),
            step=0.05,
            format="%.2f",
            help="A student is High Risk when predicted final grade is below 75 or failure probability reaches this threshold.",
            key="high_risk_threshold_v2",
        )
        run_model = st.button("Run prediction", type="primary", use_container_width=True)
        st.divider()
        st.markdown("**Required model fields**")
        st.code("department_code\nPrelim\nPre_Midterm\nMidterm")
        st.caption("Student ID, program, year level, and subject code are displayed when available.")

    try:
        if uploaded is not None and not use_demo:
            input_frame = read_uploaded(uploaded)
            input_source = uploaded.name
        elif use_demo:
            input_frame = sample_frame()
            input_source = "Built-in demonstration records"
        elif DEFAULT_DATA_PATH.exists():
            input_frame = read_default_workbook()
            input_source = DEFAULT_DATA_PATH.name
        else:
            input_frame = sample_frame()
            input_source = "Built-in demonstration records"
    except Exception as exc:
        st.error(f"Could not read the selected input: {exc}")
        return

    source_key = f"{input_source}:{len(input_frame)}"
    if st.session_state.get("source_key") != source_key:
        st.session_state.source_key = source_key
        st.session_state.scored = None

    st.caption(f"Input: **{input_source}** · Records ready: **{len(input_frame):,}**")

    if run_model:
        try:
            st.session_state.scored = score_records(input_frame, bundle, threshold)
            st.session_state.score_threshold = threshold
            st.success(f"Prediction completed for {len(input_frame):,} records.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
            return

    scored = st.session_state.get("scored")
    if scored is None and uploaded is None and not use_demo and DEFAULT_DATA_PATH.exists():
        try:
            st.session_state.scored = score_records(input_frame, bundle, threshold)
            st.session_state.score_threshold = threshold
            scored = st.session_state.scored
        except Exception:
            scored = None
    if scored is None:
        st.info("Choose your input and click **Run prediction** to create department analytics and intervention workspaces.")
        return

    scored = sort_intervention_rows(scored)
    action_view = scored[scored["risk_tier"].isin(ACTION_RISKS)].copy()
    render_model_workflow()
    render_intervention_insight_highlights(scored, action_view)
    render_analytics(scored, action_view)

    st.markdown('<div class="section-label">Separate department intervention workspaces</div>', unsafe_allow_html=True)
    st.caption("Every department has its own tab. Use the department tab assigned to your teachers or advisers; only that department’s action students appear in its intervention list.")
    departments = sorted(scored["department_code"].astype(str).unique())
    if departments:
        department_tabs = st.tabs(departments)
        for tab, department in zip(department_tabs, departments):
            with tab:
                department_rows = scored[scored["department_code"].astype(str) == department].copy()
                render_department_workspace(department_rows, department)
    else:
        st.success("No departments were found in the current scored input.")

    st.markdown('<div class="section-label">Download all intervention records</div>', unsafe_allow_html=True)
    st.download_button(
        "Download all department intervention records",
        data=action_view.to_csv(index=False).encode("utf-8"),
        file_name="mdc_all_department_intervention_records.csv",
        mime="text/csv",
        use_container_width=True,
        key="download_all_interventions",
    )

    st.markdown('<div class="section-label">Branded report exports</div>', unsafe_allow_html=True)
    report_col, summary_col = st.columns(2)
    with report_col:
        try:
            overall_pdf = build_overall_pdf(scored)
            st.download_button(
                "Download branded overall PDF report",
                data=overall_pdf,
                file_name="mdc_overall_academic_risk_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="download_overall_pdf",
            )
        except RuntimeError as exc:
            st.warning(str(exc))
    with summary_col:
        department_summary = build_department_summary(scored)
        st.download_button(
            "Download department summary CSV",
            data=department_summary.to_csv(index=False).encode("utf-8"),
            file_name="mdc_department_summary.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_department_summary_csv",
        )

    with st.expander("Important implementation notes"):
        st.markdown(
            "- Recommendations are advisory and intended for authorized teachers and advisers.\n"
            "- Verify attendance, assessment records, and student circumstances before intervention.\n"
            "- Do not automatically change grades, academic standing, or disciplinary status.\n"
            "- Replace the demonstration target with a future, independently observed outcome before operational deployment."
        )

    # Keep this as the final dashboard section, below analytics and intervention tables.
    render_decision_diagram()


def inject_reference_styles():
    st.markdown(
        """
        <style>
        :root {
          --ref-navy: #082f5b;
          --ref-navy-2: #0c3769;
          --ref-blue: #1267d6;
          --ref-blue-soft: #dceaff;
          --ref-green: #14ad65;
          --ref-red: #ef4a4a;
          --ref-gold: #f0b51b;
          --ref-purple: #6c45d9;
          --ref-ink: #10264a;
          --ref-muted: #60708a;
          --ref-border: #c8d8ee;
          --ref-bg: #f3f7fd;
        }
        [data-testid="stAppViewContainer"], .stApp { background: var(--ref-bg); color: var(--ref-ink); }
        .block-container { max-width: 1480px; padding: 1.0rem 1.35rem 3.2rem; }
        section[data-testid="stSidebar"] { background: linear-gradient(180deg, #092d56 0%, #0d396d 100%); border-right: 0; }
        section[data-testid="stSidebar"] .block-container { padding: 1.1rem .9rem 1.5rem; }
        section[data-testid="stSidebar"] * { color: #ffffff; }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.12); border: 1px dashed rgba(255,255,255,.55); }
        section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] textarea { color: #10264a !important; background: #ffffff !important; }
        section[data-testid="stSidebar"] [data-baseweb="select"] > div { background: rgba(255,255,255,.96); color: #10264a; }
        section[data-testid="stSidebar"] .stButton > button { background: #1167d8; border: 1px solid rgba(255,255,255,.25); color: #fff; }
        .reference-brand { text-align: center; padding: .15rem .3rem 1rem; border-bottom: 1px solid rgba(255,255,255,.20); margin-bottom: .7rem; }
        .reference-brand img { display: block; max-width: 92px; height: auto; margin: 0 auto .42rem; background: transparent !important; border: 0 !important; box-shadow: none !important; }
        .reference-brand [data-testid='stImage'] img { background: transparent !important; border-radius: 0 !important; }
        .reference-brand-title { font-size: 1.02rem; line-height: 1.12; font-weight: 800; letter-spacing: .015em; }
        .reference-brand-sub { margin-top: .25rem; font-size: .66rem; color: #cfe0f7; letter-spacing: .045em; }
        .reference-nav { display: grid; gap: .32rem; margin: .7rem 0 1.15rem; }
        .reference-nav-item { display: flex; align-items: center; gap: .75rem; padding: .68rem .72rem; border-radius: 9px; color: #f7fbff; font-size: .82rem; font-weight: 650; }
        .reference-nav-item.active { background: linear-gradient(90deg, #1373e3, #0d58b4); box-shadow: 0 4px 14px rgba(0,0,0,.18); }
        .reference-nav-icon { width: 1.3rem; text-align: center; font-size: 1.05rem; }
        .reference-sidebar-caption { color: #b9d0ec; font-size: .68rem; line-height: 1.4; }
        .reference-sidebar-divider { border-top: 1px solid rgba(255,255,255,.18); margin: .8rem 0; }
        .reference-main-header { display: flex; align-items: center; justify-content: space-between; gap: 1rem; margin: .05rem 0 .9rem; padding: 1rem 1.15rem 1.05rem; background: #ffffff; border: 1px solid #d7e3f2; border-radius: 15px; box-shadow: 0 6px 20px rgba(37,70,116,.07); }
        .reference-main-title { color: var(--ref-ink); font-size: clamp(1.20rem, 1.7vw, 1.68rem); line-height: 1.16; letter-spacing: -.018em; font-weight: 800; margin: 0; }
        .reference-main-subtitle { color: var(--ref-muted); font-size: .82rem; line-height: 1.45; margin-top: .42rem; max-width: 880px; }
        .reference-user-box, .reference-user-avatar { display: none !important; }
        div[data-testid='stSelectbox'] > label { color: var(--ref-muted); font-size: .72rem; font-weight: 700; }
        .reference-kpi { min-height: 96px; display: flex; align-items: center; gap: .78rem; padding: .72rem .9rem; border-radius: 12px; border: 1px solid rgba(50,90,150,.08); box-shadow: 0 4px 14px rgba(36,69,113,.07); }
        .reference-kpi.blue { background: linear-gradient(100deg, #d7e9ff, #c5dcfb); }
        .reference-kpi.green { background: linear-gradient(100deg, #d6f8e9, #c6f0df); }
        .reference-kpi.red { background: linear-gradient(100deg, #ffe0e4, #ffd0d6); }
        .reference-kpi.purple { background: linear-gradient(100deg, #e8ddff, #ddd1ff); }
        .reference-kpi-icon { width: 3.45rem; height: 3.45rem; border-radius: 12px; display: flex; align-items: center; justify-content: center; color: white; font-size: 1.85rem; font-weight: 800; flex: 0 0 auto; }
        .reference-kpi.blue .reference-kpi-icon { background: #2679e4; }
        .reference-kpi.green .reference-kpi-icon { background: #12ac62; }
        .reference-kpi.red .reference-kpi-icon { background: #ed4848; }
        .reference-kpi.purple .reference-kpi-icon { background: #6842d8; }
        .reference-kpi-label { font-size: .78rem; font-weight: 700; color: var(--ref-ink); }
        .reference-kpi-value { font-size: 1.45rem; line-height: 1.05; font-weight: 850; color: var(--ref-ink); margin-top: .22rem; }
        .reference-kpi-note { font-size: .74rem; font-weight: 650; color: var(--ref-ink); margin-top: .12rem; }
        .reference-panel { background: #ffffff; border: 1px solid var(--ref-border); border-radius: 11px; overflow: hidden; box-shadow: 0 4px 16px rgba(37,70,116,.05); }
        .reference-panel-title { background: linear-gradient(90deg, var(--ref-navy), #0b3b73); color: white; font-size: 1.04rem; font-weight: 800; padding: .56rem .9rem; }
        .reference-panel-body { padding: .78rem .92rem .95rem; }
        .reference-overview { min-height: 370px; }
        .reference-prediction { min-height: 370px; }
        .reference-input-label { font-size: .76rem; font-weight: 700; color: var(--ref-ink); padding-top: .47rem; }
        .reference-result { border: 1px solid #c6d8f5; border-radius: 11px; background: linear-gradient(135deg, #f3f7ff, #ffffff); margin-top: .72rem; padding: .65rem .5rem .58rem; }
        .reference-result-head { text-align: center; font-size: .85rem; font-weight: 800; color: var(--ref-ink); margin-bottom: .5rem; }
        .reference-result-grid { display: grid; grid-template-columns: 1fr 1fr; text-align: center; }
        .reference-result-grid > div + div { border-left: 1px solid #dce5f3; }
        .reference-result-label { font-size: .68rem; font-weight: 650; color: var(--ref-muted); }
        .reference-result-value { font-size: 1.34rem; font-weight: 850; color: var(--ref-ink); margin-top: .12rem; }
        .reference-status { display: inline-block; padding: .24rem .72rem; border-radius: 99px; font-size: .7rem; font-weight: 800; margin-top: .55rem; }
        .reference-status.pass { background: #13b76c; color: white; }
        .reference-status.action { background: #f5a623; color: #5b3300; }
        .reference-at-risk-table { width: 100%; border-collapse: collapse; font-size: .73rem; }
        .reference-at-risk-table th { color: var(--ref-ink); font-weight: 800; background: #f7faff; text-align: left; padding: .52rem .55rem; border-bottom: 1px solid #d5e0ef; }
        .reference-at-risk-table td { padding: .43rem .55rem; border-bottom: 1px solid #e3ebf5; color: #253854; }
        .reference-risk-badge { display: inline-block; border-radius: 99px; padding: .22rem .52rem; font-weight: 750; font-size: .67rem; }
        .reference-risk-badge.high { background: #ffd6d6; color: #b22b2b; }
        .reference-risk-badge.medium { background: #ffeab6; color: #9c5a00; }
        .reference-notify-badge { display: inline-block; border: 1px solid #bad4f5; background: #edf5ff; color: #1267d6; border-radius: 7px; padding: .21rem .55rem; font-weight: 750; font-size: .67rem; }
        .reference-action-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: .45rem; }
        .reference-action { border: 1px solid #c9daf3; border-radius: 10px; padding: .65rem .32rem .55rem; text-align: center; background: #fbfdff; min-height: 77px; color: var(--ref-ink); font-size: .68rem; font-weight: 700; }
        .reference-action-icon { color: var(--ref-blue); font-size: 1.35rem; display: block; margin-bottom: .24rem; }
        .reference-insight-grid { display: grid; grid-template-columns: 1fr 1fr; gap: .55rem; }
        .reference-insight-card { border: 1px solid #c7d9f1; border-radius: 10px; overflow: hidden; background: #fff; }
        .reference-insight-title { background: linear-gradient(90deg, var(--ref-navy), #0b3b73); color: white; font-weight: 800; padding: .55rem .72rem; font-size: .86rem; }
        .reference-insight-body { padding: .62rem .72rem; font-size: .75rem; color: #253854; line-height: 1.42; }
        .reference-check { color: #12a963; font-weight: 900; margin-right: .42rem; }
        .reference-section-gap { margin-top: .8rem; }
        .reference-disclaimer { color: var(--ref-muted); font-size: .7rem; margin-top: .32rem; }
        .reference-panel .stButton > button, .stButton > button { background: #1267d6; color: white; border: 0; border-radius: 7px; font-weight: 750; }
        .reference-panel .stButton > button:hover, .stButton > button:hover { background: #0a4fae; color: white; }
        [data-testid="stMetric"] { background: #fff; border: 1px solid var(--ref-border); border-radius: 10px; }
        .reference-dashboard-notice { background: #fff9df; border-left: 4px solid var(--ref-gold); color: #72521b; border-radius: 7px; padding: .55rem .75rem; font-size: .75rem; margin: .68rem 0; }
        @media (max-width: 850px) { .reference-action-grid { grid-template-columns: repeat(2, 1fr); } .reference-insight-grid { grid-template-columns: 1fr; } .reference-main-header { align-items: flex-start; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_reference_sidebar():
    with st.sidebar:
        st.markdown('<div class="reference-sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="reference-sidebar-caption"><strong>Data source</strong><br>Upload a CSV or Excel file, or use the bundled MDC workbook.</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload student records", type=["csv", "xlsx"], label_visibility="collapsed")
        use_demo = st.checkbox("Use small demo records", value=False)
        if DEFAULT_DATA_PATH.exists():
            st.success("MDC workbook ready")
        st.markdown('<div class="reference-sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="reference-sidebar-caption"><strong>Prediction settings</strong></div>', unsafe_allow_html=True)
        try:
            default_threshold = float(getattr(load_bundle()["config"], "probability_threshold", 0.50))
        except Exception:
            default_threshold = 0.50
        threshold = st.slider(
            "High-risk probability threshold",
            min_value=0.10,
            max_value=0.90,
            value=min(max(default_threshold, 0.10), 0.90),
            step=0.05,
            format="%.2f",
            help="High Risk is assigned when predicted final grade is below 75 or failure probability reaches this threshold.",
            key="reference_high_risk_threshold",
        )
        run_model = st.button("Run prediction", type="primary", use_container_width=True)
        st.markdown('<div class="reference-sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="reference-sidebar-caption">Empowering Students. Building a Brighter Future.</div>', unsafe_allow_html=True)
    return uploaded, use_demo, threshold, run_model


def reference_model_accuracy(scored: pd.DataFrame) -> str:
    if "Final_Rating" not in scored.columns or scored.empty:
        return "—"
    observed = pd.to_numeric(scored["Final_Rating"], errors="coerce")
    valid = observed.notna() & scored["failure_probability"].notna()
    if not valid.any():
        return "—"
    actual_fail = (observed[valid] < PASSING_MARK).astype(int)
    predicted_fail = (scored.loc[valid, "failure_probability"] >= 0.50).astype(int)
    return f"{100 * float((actual_fail.to_numpy() == predicted_fail.to_numpy()).mean()):.2f}%"


def reference_kpi(label: str, value: str, note: str, theme: str, icon: str):
    st.markdown(
        f'<div class="reference-kpi {theme}"><div class="reference-kpi-icon">{icon}</div><div>'
        f'<div class="reference-kpi-label">{html.escape(label)}</div><div class="reference-kpi-value">{html.escape(value)}</div>'
        f'<div class="reference-kpi-note">{html.escape(note)}</div></div></div>',
        unsafe_allow_html=True,
    )


def render_reference_header():
    left, right = st.columns([5.4, 1.65], vertical_alignment="center")
    with left:
        st.markdown(
            '<div class="reference-main-header"><div><div class="reference-main-title">Student Academic Performance Prediction Dashboard</div>'
            '<div class="reference-main-subtitle">Student Academic Performance Prediction Dashboard · Early Detection. Timely Intervention. Better Academic Outcomes.</div></div></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.selectbox("Academic year", ["AY 2024–2025"], label_visibility="collapsed", key="reference_academic_year")
        # Faculty User icon and dropdown arrow intentionally removed.


def reference_prediction_panel(scored: pd.DataFrame, bundle, threshold: float):
    student_options = scored["record_id"].astype(str).drop_duplicates().tolist() if "record_id" in scored.columns else [str(i) for i in scored.index]
    if not student_options:
        st.info("No student records are available for prediction.")
        return
    action_options = scored[scored["risk_tier"].isin(ACTION_RISKS)]["record_id"].astype(str).drop_duplicates().tolist() if "record_id" in scored.columns else []
    default_id = action_options[0] if action_options else student_options[0]
    current_id = st.session_state.get("reference_student_selector", default_id)
    if current_id not in student_options:
        current_id = default_id
    selected_id = st.selectbox("Select student", student_options, index=student_options.index(current_id), key="reference_student_selector")
    if "record_id" in scored.columns:
        base = scored[scored["record_id"].astype(str) == str(selected_id)].iloc[0].copy()
    else:
        base = scored.iloc[int(selected_id)].copy()
    source_prediction = base
    saved_prediction = st.session_state.get("reference_prediction")
    if isinstance(saved_prediction, dict) and saved_prediction.get("record_id") == str(selected_id):
        source_prediction = pd.Series(saved_prediction)

    st.markdown('<div class="reference-input-label">Prelim Period Rating (X₁)</div>', unsafe_allow_html=True)
    prelim = st.number_input("Prelim", min_value=0.0, max_value=100.0, value=float(base.get("Prelim", 0.0)), step=0.01, format="%.2f", label_visibility="collapsed", key=f"reference_prelim_{selected_id}")
    st.markdown('<div class="reference-input-label">Pre-Midterm Rating (X₂)</div>', unsafe_allow_html=True)
    pre_midterm = st.number_input("Pre-Midterm", min_value=0.0, max_value=100.0, value=float(base.get("Pre_Midterm", 0.0)), step=0.01, format="%.2f", label_visibility="collapsed", key=f"reference_pre_midterm_{selected_id}")
    st.markdown('<div class="reference-input-label">Midterm Rating (X₃)</div>', unsafe_allow_html=True)
    midterm = st.number_input("Midterm", min_value=0.0, max_value=100.0, value=float(base.get("Midterm", 0.0)), step=0.01, format="%.2f", label_visibility="collapsed", key=f"reference_midterm_{selected_id}")
    if st.button("▣  Predict", type="primary", use_container_width=True, key="reference_predict_button"):
        custom = base.copy()
        custom["Prelim"] = prelim
        custom["Pre_Midterm"] = pre_midterm
        custom["Midterm"] = midterm
        predicted = score_records(pd.DataFrame([custom.to_dict()]), bundle, threshold).iloc[0].to_dict()
        predicted["record_id"] = str(selected_id)
        st.session_state.reference_prediction = predicted
        source_prediction = pd.Series(predicted)

    predicted_grade = float(source_prediction.get("predicted_final_rating", 0.0))
    failure_probability = float(source_prediction.get("failure_probability", 0.0))
    pass_probability = max(0.0, min(1.0, 1.0 - failure_probability))
    is_action = str(source_prediction.get("risk_tier", "Low Risk")) in ACTION_RISKS
    status_text = "Needs Intervention" if is_action else "Likely to Pass"
    status_class = "action" if is_action else "pass"
    st.markdown(
        f'<div class="reference-result"><div class="reference-result-head">✓ &nbsp; Predicted Result</div>'
        f'<div class="reference-result-grid"><div><div class="reference-result-label">Final Grade (MLR)</div><div class="reference-result-value">{predicted_grade:.2f}</div></div>'
        f'<div><div class="reference-result-label">Pass Probability (LR)</div><div class="reference-result-value">{100 * pass_probability:.1f}%</div></div></div>'
        f'<div style="text-align:center"><span class="reference-status {status_class}">{html.escape(status_text)}</span></div></div>',
        unsafe_allow_html=True,
    )


def render_reference_dashboard(scored: pd.DataFrame, bundle, threshold: float):
    total = len(scored)
    high_count = int((scored["risk_tier"] == "High Risk").sum())
    pass_count = max(0, total - high_count)
    pass_rate = 100 * pass_count / total if total else 0.0
    fail_rate = 100 * high_count / total if total else 0.0
    accuracy = reference_model_accuracy(scored)
    st.markdown('<div class="reference-dashboard-notice"><strong>Dashboard status:</strong> predictions are ready. Use the department workspaces below for assigned teacher and adviser follow-up. Recommendations are advisory and require human review.</div>', unsafe_allow_html=True)

    kpi_cols = st.columns(4)
    with kpi_cols[0]: reference_kpi("Total Students", f"{total:,}", "records scored", "blue", "♟")
    with kpi_cols[1]: reference_kpi("Pass Rate", f"{pass_rate:.2f}%", f"({pass_count:,})", "green", "✓")
    with kpi_cols[2]: reference_kpi("At-Risk Students", f"{fail_rate:.2f}%", f"({high_count:,})", "red", "!" )
    with kpi_cols[3]: reference_kpi("Model Accuracy", accuracy, "observed target check", "purple", "▥")

    st.markdown('<div class="reference-section-gap"></div>', unsafe_allow_html=True)
    overview_col, prediction_col = st.columns([1.65, 1.0], gap="medium")
    with overview_col:
        st.markdown('<div class="reference-panel reference-overview"><div class="reference-panel-title">Risk Overview</div><div class="reference-panel-body">', unsafe_allow_html=True)
        chart_left, chart_right = st.columns([1.0, 1.28])
        with chart_left:
            risk_data = pd.DataFrame({"Status": ["Pass", "Fail"], "Students": [pass_count, high_count]})
            donut = px.pie(risk_data, names="Status", values="Students", hole=0.64, color="Status", color_discrete_map={"Pass": "#1467d8", "Fail": "#ef4a4a"})
            donut.update_traces(textinfo="none", hovertemplate="%{label}: %{value}<extra></extra>")
            donut.update_layout(showlegend=True, legend=dict(orientation="v", x=1.0, y=.5), margin=dict(l=0, r=0, t=5, b=0), height=235)
            st.plotly_chart(donut, use_container_width=True, config={"displayModeBar": False})
        with chart_right:
            progression = build_grade_progression(scored)
            trend = px.line(progression, x="Assessment", y="Average grade", markers=True, color_discrete_sequence=["#1267d6"])
            trend.update_traces(line=dict(width=3), marker=dict(size=8))
            trend.update_yaxes(range=[0, 100], title="Percentage (%)", gridcolor="#dfe8f4")
            trend.update_xaxes(title="Academic Period", gridcolor="#dfe8f4")
            trend.update_layout(showlegend=False, margin=dict(l=0, r=0, t=5, b=0), height=235, plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
            st.markdown('<div style="font-size:.82rem;font-weight:800;color:#10264a;margin:.1rem 0 .2rem">Prediction Trend</div>', unsafe_allow_html=True)
            st.plotly_chart(trend, use_container_width=True, config={"displayModeBar": False})
        st.markdown(f'<div style="text-align:center;margin-top:-.2rem;color:#10264a;font-size:.82rem"><strong>{fail_rate:.2f}%</strong> At Risk &nbsp;·&nbsp; <strong>{pass_rate:.2f}%</strong> Pass</div></div></div>', unsafe_allow_html=True)
    with prediction_col:
        st.markdown('<div class="reference-panel reference-prediction"><div class="reference-panel-title">Student Prediction</div><div class="reference-panel-body">', unsafe_allow_html=True)
        reference_prediction_panel(scored, bundle, threshold)
        st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="reference-section-gap"></div>', unsafe_allow_html=True)
    table_col, action_col = st.columns([1.65, 1.0], gap="medium")
    action_rows = sort_intervention_rows(scored[scored["risk_tier"].isin(ACTION_RISKS)].copy())
    with table_col:
        st.markdown('<div class="reference-panel"><div class="reference-panel-title">At-Risk Students <span style="float:right;font-size:.72rem;font-weight:600">View All ↓</span></div><div class="reference-panel-body">', unsafe_allow_html=True)
        if action_rows.empty:
            st.success("No High Risk or At-Risk students were found.")
        else:
            rows = []
            for _, row in action_rows.head(8).iterrows():
                student = html.escape(str(row.get("record_id", "—")))
                grade = float(row.get("predicted_final_rating", 0.0))
                probability = 100 * float(row.get("failure_probability", 0.0))
                risk = str(row.get("risk_tier", "At-Risk"))
                badge = "high" if risk == "High Risk" else "medium"
                rows.append(f'<tr><td>{student}</td><td>{grade:.2f}</td><td>{probability:.1f}%</td><td><span class="reference-risk-badge {badge}">{html.escape(risk)}</span></td><td><span class="reference-notify-badge">✈ Notify</span></td></tr>')
            st.markdown('<table class="reference-at-risk-table"><thead><tr><th>Student ID</th><th>Predicted Grade</th><th>Risk Probability</th><th>Status</th><th>Action</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table>', unsafe_allow_html=True)
            st.caption(f"Showing the first {min(8, len(action_rows))} prioritized students of {len(action_rows):,} requiring follow-up.")
        st.markdown('</div></div>', unsafe_allow_html=True)
    with action_col:
        st.markdown('<div class="reference-panel"><div class="reference-panel-title">Intervention Actions</div><div class="reference-panel-body"><div class="reference-action-grid">' +
                    '<div class="reference-action"><span class="reference-action-icon">✉</span>Send Email<br>Notification</div>' +
                    '<div class="reference-action"><span class="reference-action-icon">▣</span>Send SMS<br>Alert</div>' +
                    '<div class="reference-action"><span class="reference-action-icon">♟+</span>Schedule<br>Advising</div>' +
                    '<div class="reference-action"><span class="reference-action-icon">▤</span>Recommend<br>Study Plan</div>' +
                    '</div></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="reference-section-gap"></div>', unsafe_allow_html=True)
        st.markdown('<div class="reference-panel"><div class="reference-panel-title">🔔 Notify Student</div><div class="reference-panel-body">', unsafe_allow_html=True)
        notify_ids = action_rows["record_id"].astype(str).tolist() if not action_rows.empty and "record_id" in action_rows.columns else ["No action students"]
        notify_id = st.selectbox("Recipient", notify_ids, key="reference_notify_student")
        channel = st.radio("Channel", ["Email", "SMS"], horizontal=True, key="reference_notify_channel")
        message = st.text_area("Message", value="Your academic record indicates that additional support may be helpful. Please contact your teacher or adviser.", height=78, key="reference_notify_message")
        if st.button("✈  Send Notification", use_container_width=True, key="reference_send_notification"):
            st.success(f"Notification prepared for {notify_id} via {channel}. No message was sent automatically.")
        st.markdown('</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="reference-section-gap"></div>', unsafe_allow_html=True)
    high_prelim = int((action_rows.get("Prelim", pd.Series(dtype=float)).apply(pd.to_numeric, errors="coerce") < PASSING_MARK).sum()) if not action_rows.empty and "Prelim" in action_rows.columns else 0
    department_text = "—"
    if not action_rows.empty and "department_code" in action_rows.columns:
        counts = action_rows["department_code"].astype(str).value_counts()
        department_text = f"{counts.index[0]} ({int(counts.iloc[0]):,} students)"
    subject_text = "—"
    if not action_rows.empty and "subject_code" in action_rows.columns:
        counts = action_rows["subject_code"].astype(str).value_counts()
        subject_text = f"{counts.index[0]} ({int(counts.iloc[0]):,} students)"
    insight_text = f'<span class="reference-check">✓</span>{fail_rate:.2f}% of students are predicted to fail based on the current risk threshold.<br><span class="reference-check">✓</span>{high_prelim:,} action students have a Prelim rating below {PASSING_MARK:.0f}.<br><span class="reference-check">✓</span>Largest intervention workload: <strong>{html.escape(department_text)}</strong>.'
    recommendation_text = f'<span class="reference-check">✓</span>Provide academic support for High Risk and At-Risk students.<br><span class="reference-check">✓</span>Prioritize subject hotspot <strong>{html.escape(subject_text)}</strong> for review.<br><span class="reference-check">✓</span>Monitor progress after the next assessment and document follow-up.'
    st.markdown('<div class="reference-insight-grid"><div class="reference-insight-card"><div class="reference-insight-title">💡 Key Insights</div><div class="reference-insight-body">' + insight_text + '</div></div><div class="reference-insight-card"><div class="reference-insight-title">★ Recommendations</div><div class="reference-insight-body">' + recommendation_text + '</div></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="reference-disclaimer">Recommendations are advisory. Verify attendance, assessment records, and student circumstances before intervention; do not automatically change grades, academic standing, or disciplinary status.</div>', unsafe_allow_html=True)


def _first_existing_column(frame: pd.DataFrame, candidates):
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    return None


def render_simple_dashboard(scored: pd.DataFrame, action_view: pd.DataFrame, threshold: float) -> None:
    """Render a focused, task-oriented dashboard for everyday users."""
    total = len(scored)
    high_risk = int((scored["risk_tier"] == "High Risk").sum()) if "risk_tier" in scored else 0
    at_risk = int(scored["risk_tier"].isin(ACTION_RISKS).sum()) if "risk_tier" in scored else 0
    pass_count = total - high_risk
    pass_rate = (pass_count / total * 100.0) if total else 0.0

    st.markdown("## Student academic risk overview")
    st.caption("Use the summary first, then review priority students and record the support action taken.")

    metric_cols = st.columns(4)
    metric_cols[0].metric("Students reviewed", f"{total:,}")
    metric_cols[1].metric("Priority students", f"{at_risk:,}", help="High Risk and At-Risk records requiring adviser review.")
    metric_cols[2].metric("Pass rate", f"{pass_rate:.2f}%")
    metric_cols[3].metric("Risk threshold", f"{threshold:.2f}")

    st.info("Predictions are advisory. Review the student record and speak with the student before taking action. Predictions do not change grades, academic standing, or disciplinary status.")

    st.markdown("### Priority student list")
    st.caption("Start with High Risk and At-Risk students. Use the filters to find a student or department quickly.")
    filter_cols = st.columns(2)
    with filter_cols[0]:
        risk_options = ["All risks"] + [risk for risk in RISK_ORDER if risk in scored.get("risk_tier", pd.Series(dtype=str)).astype(str).unique()]
        selected_risk = st.selectbox("Risk level", risk_options, key="simple_ui_risk_filter")
    with filter_cols[1]:
        if "department_code" in scored.columns:
            department_options = ["All departments"] + sorted(scored["department_code"].astype(str).dropna().unique().tolist())
        else:
            department_options = ["All departments"]
        selected_department = st.selectbox("Department", department_options, key="simple_ui_department_filter")

    visible = scored.copy()
    if selected_risk != "All risks" and "risk_tier" in visible.columns:
        visible = visible[visible["risk_tier"].astype(str) == selected_risk]
    if selected_department != "All departments" and "department_code" in visible.columns:
        visible = visible[visible["department_code"].astype(str) == selected_department]

    display_candidates = [
        ("record_id", "Student ID"),
        ("student_id", "Student ID"),
        ("department_code", "Department"),
        ("risk_tier", "Risk level"),
        ("failure_probability", "Failure probability"),
        ("predicted_final_rating", "Predicted final rating"),
        ("predicted_score", "Predicted final rating"),
        ("Prelim", "Prelim"),
        ("Pre_Midterm", "Pre-Midterm"),
        ("Midterm", "Midterm"),
    ]
    display_data = {}
    used_labels = set()
    for source, label in display_candidates:
        if source in visible.columns and label not in used_labels:
            display_data[label] = visible[source]
            used_labels.add(label)
    display_frame = pd.DataFrame(display_data, index=visible.index)
    if "Failure probability" in display_frame.columns:
        display_frame["Failure probability"] = pd.to_numeric(display_frame["Failure probability"], errors="coerce").round(3)
    if "Predicted final rating" in display_frame.columns:
        display_frame["Predicted final rating"] = pd.to_numeric(display_frame["Predicted final rating"], errors="coerce").round(2)

    st.caption(f"Showing {len(visible):,} of {total:,} records")
    if display_frame.empty:
        st.warning("No records match the selected filters.")
    else:
        st.dataframe(display_frame, use_container_width=True, hide_index=True, height=360)

    with st.expander("Intervention list", expanded=True):
        st.caption("These records need human follow-up. Sort by risk and document the support provided.")
        intervention_candidates = [
            ("record_id", "Student ID"),
            ("student_id", "Student ID"),
            ("department_code", "Department"),
            ("risk_tier", "Risk level"),
            ("failure_probability", "Failure probability"),
        ]
        intervention_data = {}
        used_labels = set()
        for source, label in intervention_candidates:
            if source in action_view.columns and label not in used_labels:
                intervention_data[label] = action_view[source]
                used_labels.add(label)
        intervention_frame = pd.DataFrame(intervention_data, index=action_view.index)
        st.dataframe(intervention_frame, use_container_width=True, hide_index=True, height=280)
        st.download_button(
            "Download priority students CSV",
            data=action_view.to_csv(index=False).encode("utf-8"),
            file_name="mdc_priority_students.csv",
            mime="text/csv",
            use_container_width=True,
            key="simple_ui_download_priority",
        )


def main_reference():
    inject_reference_styles()
    uploaded, use_demo, threshold, run_model = render_reference_sidebar()
    render_reference_header()
    try:
        bundle = load_bundle()
    except Exception as exc:
        st.error(str(exc))
        st.info("Train the framework first, then restart the dashboard.")
        return

    try:
        if uploaded is not None and not use_demo:
            input_frame = read_uploaded(uploaded)
            input_source = uploaded.name
        elif use_demo:
            input_frame = sample_frame()
            input_source = "Built-in demonstration records"
        elif DEFAULT_DATA_PATH.exists():
            input_frame = read_default_workbook()
            input_source = DEFAULT_DATA_PATH.name
        else:
            input_frame = sample_frame()
            input_source = "Built-in demonstration records"
    except Exception as exc:
        st.error(f"Could not read the selected input: {exc}")
        return

    source_key = f"{input_source}:{len(input_frame)}"
    if st.session_state.get("reference_source_key") != source_key:
        st.session_state.reference_source_key = source_key
        st.session_state.scored = None
        st.session_state.pop("reference_prediction", None)

    if run_model:
        try:
            st.session_state.scored = score_records(input_frame, bundle, threshold)
            st.session_state.score_threshold = threshold
            st.success(f"Prediction completed for {len(input_frame):,} records.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")
            return

    scored = st.session_state.get("scored")
    if scored is None and uploaded is None and not use_demo and DEFAULT_DATA_PATH.exists():
        try:
            st.session_state.scored = score_records(input_frame, bundle, threshold)
            st.session_state.score_threshold = threshold
            scored = st.session_state.scored
        except Exception:
            scored = None
    if scored is None:
        st.markdown('<div class="reference-panel"><div class="reference-panel-title">Student Prediction</div><div class="reference-panel-body"><strong>Ready to score your records.</strong><br>Select your workbook in the left sidebar and click <strong>Run prediction</strong> to populate the KPI cards, risk overview, at-risk table, and intervention workspaces.</div></div>', unsafe_allow_html=True)
        return

    scored = sort_intervention_rows(scored)
    action_view = scored[scored["risk_tier"].isin(ACTION_RISKS)].copy()
    st.markdown('<div class="top-print-report-control"></div>', unsafe_allow_html=True)
    try:
        st.download_button(
            "🖨️ Print dashboard report (PDF)",
            data=build_overall_pdf(scored),
            file_name="mdc_dashboard_report.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="dashboard_print_report_pdf",
        )
    except RuntimeError as exc:
        st.error(f"The printable dashboard report could not be generated: {exc}")
    render_simple_dashboard(scored, action_view, float(st.session_state.get("score_threshold", threshold)))

    st.markdown("### Generate data report")
    st.caption("Use the PDF button to generate a report file from the current scored data. Use the print button above for a paper/PDF copy of the visible dashboard.")
    report_col, scored_col = st.columns(2)
    with report_col:
        try:
            report_pdf_bytes = build_overall_pdf(scored)
            st.download_button(
                "📄 Generate data report (PDF)",
                data=report_pdf_bytes,
                file_name="mdc_student_academic_risk_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="simple_ui_generate_data_report_pdf",
            )
        except Exception as exc:
            st.error(f"The PDF report could not be generated: {exc}")
    with scored_col:
        st.download_button(
            "⬇️ Download scored data (CSV)",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="mdc_scored_student_predictions.csv",
            mime="text/csv",
            use_container_width=True,
            key="simple_ui_download_scored_data",
        )

    st.markdown('<div class="reference-section-gap"></div>', unsafe_allow_html=True)
    with st.expander("Optional: department details", expanded=False):
        st.caption("Open this section only when you need department-level details. High Risk and At-Risk records appear in intervention lists.")
        departments = sorted(scored["department_code"].astype(str).unique()) if "department_code" in scored.columns else []
        if departments:
            department_tabs = st.tabs(departments)
            for tab, department in zip(department_tabs, departments):
                with tab:
                    render_department_workspace(scored[scored["department_code"].astype(str) == department].copy(), department)
        else:
            st.info("No departments were found in the current scored input.")

    with st.expander("Print and download report", expanded=False):
        st.markdown(
            """
            <style>
            @media print {
                [data-testid="stSidebar"],
                [data-testid="stHeader"],
                [data-testid="stToolbar"],
                .stDeployButton,
                .no-print-report-control {
                    display: none !important;
                }
                [data-testid="stAppViewContainer"],
                [data-testid="stMainBlockContainer"] {
                    margin: 0 !important;
                    padding: 0 !important;
                }
            }
            .print-report-button {
                display: inline-block;
                width: 100%;
                padding: 0.55rem 0.9rem;
                border: 1px solid #1769a8;
                border-radius: 0.45rem;
                background: #1769a8;
                color: white !important;
                font-weight: 600;
                text-align: center;
                cursor: pointer;
                text-decoration: none;
                box-sizing: border-box;
            }
            .print-report-button:hover {
                background: #0d4f82;
            }
            </style>
            <div class="no-print-report-control"></div>
            """,
            unsafe_allow_html=True,
        )
        try:
            st.download_button(
                "🖨️ Print dashboard report (PDF)",
                data=build_overall_pdf(scored),
                file_name="mdc_dashboard_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="dashboard_expander_print_report_pdf",
            )
        except RuntimeError as exc:
            st.error(f"The printable dashboard report could not be generated: {exc}")
        st.caption("Use the print button for a paper/PDF copy of the current dashboard view. Expand relevant panels before printing.")
        st.download_button("Download all intervention records", data=action_view.to_csv(index=False).encode("utf-8"), file_name="mdc_all_department_intervention_records.csv", mime="text/csv", use_container_width=True, key="reference_download_all_interventions")
        report_col, summary_col = st.columns(2)
        with report_col:
            try:
                st.download_button("Download branded overall PDF report", data=build_overall_pdf(scored), file_name="mdc_overall_academic_risk_report.pdf", mime="application/pdf", use_container_width=True, key="reference_download_overall_pdf")
            except RuntimeError as exc:
                st.warning(str(exc))
        with summary_col:
            st.download_button("Download department summary CSV", data=build_department_summary(scored).to_csv(index=False).encode("utf-8"), file_name="mdc_department_summary.csv", mime="text/csv", use_container_width=True, key="reference_download_department_summary")

    with st.expander("Help: how risk categories are used", expanded=False):
        st.caption("Risk categories support adviser review only. They must not automatically change grades, academic standing, or disciplinary status.")
        render_decision_diagram()


def _nav_first_column(frame, candidates, default=None):
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    return default


def _nav_load_scored():
    """Load the selected real input and apply the shipped two-stage model."""
    upload = st.sidebar.file_uploader(
        "Use another workbook or CSV",
        type=["csv", "xlsx", "xls"],
        key="navigation_input_file",
        help="Leave empty to use the project’s supplied workbook.",
    )
    threshold = st.sidebar.slider(
        "Failure-probability threshold",
        min_value=0.10,
        max_value=0.90,
        value=float(st.session_state.get("navigation_threshold", 0.50)),
        step=0.05,
        key="navigation_threshold",
    )
    try:
        source_frame = read_uploaded(upload) if upload is not None else read_default_workbook()
        source_frame = normalize_columns(source_frame)
        scored = score_records(source_frame, load_bundle(), float(threshold))
        return scored, float(threshold), upload.name if upload is not None else "supplied institutional workbook"
    except Exception as exc:
        st.error(f"The selected input could not be scored: {exc}")
        return None, float(threshold), "unavailable"


def _nav_risk_column(frame):
    return _nav_first_column(frame, ["risk_tier", "Risk Tier", "risk_level", "Risk Level"])


def _nav_probability_column(frame):
    return _nav_first_column(frame, ["failure_probability", "Failure Probability", "risk_probability"])


def _nav_id_column(frame):
    return _nav_first_column(frame, ["record_id", "Student ID", "student_id"])


def _nav_department_column(frame):
    return _nav_first_column(frame, ["department_code", "Academic Unit", "academic_unit"])


def _nav_render_student_prediction(scored, threshold, source_name):
    st.title("Student Prediction")
    st.caption(f"Scored from {source_name}. The model uses Prelim, Pre-Midterm, and Midterm grades.")
    risk_col = _nav_risk_column(scored)
    prob_col = _nav_probability_column(scored)
    id_col = _nav_id_column(scored)
    dept_col = _nav_department_column(scored)
    metric_cols = st.columns(4)
    metric_cols[0].metric("Students reviewed", f"{len(scored):,}")
    if risk_col:
        priority = int(scored[risk_col].astype(str).isin(ACTION_RISKS).sum())
    else:
        priority = 0
    metric_cols[1].metric("Priority students", f"{priority:,}")
    if prob_col:
        metric_cols[2].metric("Threshold", f"{threshold:.2f}")
    else:
        metric_cols[2].metric("Threshold", f"{threshold:.2f}")
    pass_col = _nav_first_column(scored, ["observed_pass", "Pass_Fail", "pass_label", "target_label"])
    if pass_col:
        pass_rate = pd.to_numeric(scored[pass_col], errors="coerce").mean() * 100
        metric_cols[3].metric("Observed pass rate", f"{pass_rate:.2f}%")
    else:
        metric_cols[3].metric("Input status", "Scored")

    controls = st.columns(2)
    risk_filter = controls[0].selectbox("Risk level", ["All"] + [risk for risk in RISK_ORDER if risk_col and risk in set(scored[risk_col].astype(str))], key="prediction_risk_filter")
    departments = sorted(scored[dept_col].astype(str).dropna().unique()) if dept_col else []
    department_filter = controls[1].selectbox("Department", ["All"] + departments, key="prediction_department_filter")
    view = scored.copy()
    if risk_col and risk_filter != "All":
        view = view[view[risk_col].astype(str) == risk_filter]
    if dept_col and department_filter != "All":
        view = view[view[dept_col].astype(str) == department_filter]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("Download filtered predictions (CSV)", data=view.to_csv(index=False).encode("utf-8"), file_name="mdc_filtered_student_predictions.csv", mime="text/csv", use_container_width=True, key="nav_prediction_download")


def _nav_intervention_number(row, candidates):
    for column in candidates:
        if column in row.index:
            value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
            if pd.notna(value):
                return float(value)
    return None


def _nav_intervention_evidence(row, threshold):
    evidence = []
    predicted = _nav_intervention_number(row, ["predicted_final_rating", "Predicted final rating", "predicted_final_grade"])
    probability = _nav_intervention_number(row, ["failure_probability", "Failure Probability", "risk_probability"])
    prelim = _nav_intervention_number(row, ["Prelim", "Prelim Grade"])
    pre_midterm = _nav_intervention_number(row, ["Pre_Midterm", "Pre-Midterm Grade"])
    midterm = _nav_intervention_number(row, ["Midterm", "Midterm Grade"])

    if predicted is not None and predicted < PASSING_MARK:
        evidence.append(f"Predicted final grade is {predicted:.2f}, below the {PASSING_MARK:.1f} passing mark.")
    if probability is not None and probability >= threshold:
        evidence.append(f"Failure probability is {probability * 100:.2f}%, at or above the {threshold:.2f} review threshold.")
    if midterm is not None and prelim is not None and midterm <= prelim - 2:
        evidence.append(f"Observed grades show a decline from Prelim ({prelim:.2f}) to Midterm ({midterm:.2f}).")
    elif pre_midterm is not None and prelim is not None and pre_midterm <= prelim - 2:
        evidence.append(f"Observed grades show an early decline from Prelim ({prelim:.2f}) to Pre-Midterm ({pre_midterm:.2f}).")
    if midterm is not None and midterm < PASSING_MARK:
        evidence.append(f"The latest observed Midterm grade is {midterm:.2f}, below the passing mark.")
    if not evidence:
        evidence.append("The current risk tier requires adviser review based on the scored model output.")
    return evidence


def _nav_intervention_steps(risk_tier):
    if risk_tier == "High Risk":
        return (
            "1. Contact the student within 3 days and verify the record, attendance, and missing work. "
            "2. Identify the main barrier with the student; agree on one measurable recovery goal. "
            "3. Coordinate tutoring, consultation, or an authorized support referral. "
            "4. Reassess after the next learning activity and document the support provided."
        )
    return (
        "1. Schedule a consultation this week and review the weakest assessment evidence. "
        "2. Assign targeted practice or a guided study action tied to the next assessment. "
        "3. Confirm the student knows where to obtain academic support. "
        "4. Check progress after the next assessment and adjust support with the student."
    )


def _nav_intervention_focus(risk_tier):
    if risk_tier == "High Risk":
        return "Urgent academic recovery and barrier screening"
    return "Targeted course support and close monitoring"


def _nav_recommendation_items(actions):
    """Split the stored numbered adviser guidance into safely escaped list items."""
    text = str(actions or "").strip()
    if not text:
        return ["Verify the record and agree on a support plan with the student."]
    parts = re.split(r"(?=\b\d+\.\s)", text)
    items = []
    for part in parts:
        cleaned = re.sub(r"^\s*\d+\.\s*", "", part).strip()
        if cleaned:
            items.append(cleaned)
    return items or [text]


def _nav_intervention_detail_table(frame, threshold):
    id_col = _nav_id_column(frame)
    dept_col = _nav_department_column(frame)
    rows = []
    for position, (_, row) in enumerate(frame.iterrows()):
        risk_tier = str(row.get("risk_tier", "Priority review"))
        predicted = _nav_intervention_number(row, ["predicted_final_rating", "Predicted final grade", "predicted_final_grade"])
        probability = _nav_intervention_number(row, ["failure_probability", "Failure Probability", "risk_probability"])
        rows.append(
            {
                "_source_position": position,
                "Student": str(row.get(id_col, f"Record {position + 1}")) if id_col else f"Record {position + 1}",
                "Academic unit": str(row.get(_nav_department_column(frame), "—")) if dept_col else "—",
                "Program": str(row.get("program", "—")),
                "Year level": str(row.get("year_level", "—")),
                "Subject": str(row.get("subject_code", "—")),
                "Predicted final grade": round(predicted, 2) if predicted is not None else None,
                "Failure probability": round(probability * 100, 2) if probability is not None else None,
                "Risk classification": risk_tier,
                "Priority": str(row.get("priority", "This week")),
                "Evidence for review": " ".join(_nav_intervention_evidence(row, threshold)),
                "Intervention focus": _nav_intervention_focus(risk_tier),
                "Recommended adviser actions": _nav_intervention_steps(risk_tier),
                "Follow-up checkpoint": str(row.get("follow_up", "Review after the next assessment")),
            }
        )
    details = pd.DataFrame(rows)
    if details.empty:
        return details
    priority_order = {"Immediate": 0, "This week": 1, "Routine": 2}
    details["_priority_order"] = details["Priority"].map(priority_order).fillna(9)
    details = details.sort_values(["_priority_order", "Predicted final grade"], ascending=[True, True], na_position="last")
    return details.drop(columns=["_priority_order"])


def _nav_show_intervention_dialog(detail, row, evidence):
    student_label = str(detail.get("Student", "selected student"))

    @st.dialog(f"Recommended intervention — {student_label}")
    def show_dialog():
        risk_label = str(detail.get("Risk classification", "High Risk"))
        priority_label = str(detail.get("Priority", "Immediate"))
        st.markdown(f"### {risk_label} · {priority_label}")
        st.markdown(
            "Review this recommendation with the student before taking action. "
            "The recommendation is advisory and does not change grades, academic standing, or discipline."
        )
        st.markdown("**Why this student needs review**")
        st.info(" ".join(evidence))
        metric_cols = st.columns(2)
        with metric_cols[0]:
            st.metric("Predicted final grade", f"{detail.get('Predicted final grade', '—')}")
        with metric_cols[1]:
            st.metric("Failure probability", f"{detail.get('Failure probability', '—')}%")
        st.markdown(f"**Intervention focus:** {detail.get('Intervention focus', 'Academic support review')}")
        st.markdown("**Recommended adviser intervention**")
        recommendation_items = _nav_recommendation_items(detail.get("Recommended adviser actions"))
        recommendation_html = "".join(f"<li>{html.escape(item)}</li>" for item in recommendation_items)
        st.markdown(
            f"<ol class='intervention-recommendation-list'>{recommendation_html}</ol>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**Follow-up checkpoint:** {detail.get('Follow-up checkpoint', 'Review after the next assessment')}")

        if st.button("Close intervention popup", use_container_width=True, key="intervention_dialog_close"):
            st.session_state["intervention_dialog_open"] = False
            st.rerun()

    show_dialog()


def _nav_render_intervention(scored, source_name):
    _nav_workspace_header(
        "Intervention",
        "The study’s primary decision-support workspace: translate risk signals into verified, human-led academic support actions.",
    )
    risk_col = _nav_risk_column(scored)
    threshold = float(st.session_state.get("navigation_threshold", st.session_state.get("score_threshold", 0.50)))
    action_input = scored[scored[risk_col].astype(str).isin(ACTION_RISKS)].copy() if risk_col else scored.iloc[0:0].copy()
    if action_input.empty:
        st.success("No High Risk or At-Risk records were returned for adviser review.")
        return

    high_count = int((action_input[risk_col].astype(str) == "High Risk").sum()) if risk_col else 0
    at_count = int((action_input[risk_col].astype(str) == "At-Risk").sum()) if risk_col else 0
    card_specs = [
        ("Immediate contact", f"{high_count:,}", "High Risk records"),
        ("This-week support", f"{at_count:,}", "At-Risk records"),
        ("Adviser workload", f"{len(action_input):,}", "Priority records"),
    ]
    card_cols = st.columns(3)
    for column, (label, value, note) in zip(card_cols, card_specs):
        with column:
            st.markdown(
                f"<div class='intervention-card'><div class='intervention-card-label'>{html.escape(label)}</div>"
                f"<div class='intervention-card-value'>{html.escape(value)}</div>"
                f"<div class='intervention-card-note'>{html.escape(note)}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div class='workspace-section-heading'>Intervention pathway</div>", unsafe_allow_html=True)
    pathway_cols = st.columns(3)
    pathway = [
        ("1 · Verify", "Confirm the student record, current grades, attendance, missing work, and context with the student."),
        ("2 · Support", "Agree on a specific academic action, connect the student to authorized support, and document the plan."),
        ("3 · Follow up", "Reassess after the next learning activity or assessment and adjust support with the student."),
    ]
    for column, (title, copy) in zip(pathway_cols, pathway):
        with column:
            st.markdown(f"<div class='intervention-step'><strong>{html.escape(title)}</strong><br>{html.escape(copy)}</div>", unsafe_allow_html=True)

    st.markdown("<div class='workspace-section-heading'>Department High Risk review</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='workspace-section-note'>Choose an academic department to show its High Risk students, then select a student ID to view the recommended intervention.</div>",
        unsafe_allow_html=True,
    )
    controls = st.columns(2)
    dept_col = _nav_department_column(action_input)
    departments = sorted(action_input[dept_col].astype(str).dropna().unique()) if dept_col else []
    selected_department = controls[1].selectbox(
        "Select department to show High Risk students",
        ["All academic units"] + departments,
        key="intervention_department_filter",
    )
    risk_values = sorted(action_input[risk_col].astype(str).unique(), key=lambda value: ACTION_RISKS.index(value) if value in ACTION_RISKS else 9) if risk_col else []
    selected_risk = controls[0].selectbox("Priority level", ["All priority"] + risk_values, key="intervention_priority_filter")

    filtered = action_input.copy()
    department_selected = bool(dept_col and selected_department != "All academic units")
    if department_selected:
        filtered = filtered[
            (filtered[dept_col].astype(str) == selected_department)
            & (filtered[risk_col].astype(str) == "High Risk")
        ]
        st.success(f"{len(filtered):,} High Risk student(s) found in {selected_department}.")
    elif risk_col and selected_risk != "All priority":
        filtered = filtered[filtered[risk_col].astype(str) == selected_risk]
    if filtered.empty:
        st.info("No High Risk records were found for the selected department.")
        return

    details = _nav_intervention_detail_table(filtered, threshold)
    compact_columns = [
        "Student", "Academic unit", "Program", "Year level", "Risk classification",
        "Priority", "Predicted final grade", "Failure probability",
    ]
    st.dataframe(details[[column for column in compact_columns if column in details.columns]], use_container_width=True, hide_index=True)
    st.download_button(
        "Download detailed intervention plan (CSV)",
        data=details.drop(columns=["_source_position"], errors="ignore").to_csv(index=False).encode("utf-8"),
        file_name="mdc_detailed_intervention_plan.csv",
        mime="text/csv",
        use_container_width=True,
        key="nav_intervention_detailed_download",
    )

    st.markdown("<div class='workspace-section-heading'>Recommended intervention</div>", unsafe_allow_html=True)
    selection_labels = [
        f"{row['Student']} · {row['Risk classification']} · {row['Priority']}"
        for _, row in details.iterrows()
    ]
    selected_label = st.selectbox(
        "Select a High Risk student ID to view the intervention",
        selection_labels,
        key="intervention_selected_record",
    )
    selected_position = selection_labels.index(selected_label)
    selected_detail = details.iloc[selected_position]
    source_rows = list(filtered.iterrows())
    selected_row = source_rows[int(selected_detail["_source_position"])][1]
    evidence = _nav_intervention_evidence(selected_row, threshold)
    evidence_text = " ".join(evidence)
    st.markdown(
        f"<div class='intervention-evidence'><strong>Why this record is prioritized:</strong> {html.escape(evidence_text)}</div>",
        unsafe_allow_html=True,
    )

    previous_selection = st.session_state.get("intervention_last_selected_record")
    if previous_selection is None:
        st.session_state["intervention_last_selected_record"] = selected_label
    elif previous_selection != selected_label:
        st.session_state["intervention_last_selected_record"] = selected_label
        st.session_state["intervention_dialog_open"] = True

    if st.session_state.get("intervention_dialog_open"):
        _nav_show_intervention_dialog(selected_detail, selected_row, evidence)

    st.caption(
        f"Source: {source_name}. Safeguard: predictions and adviser recommendations are advisory only; they must not change grades, determine academic standing, assign permanent labels, or trigger disciplinary action."
    )

def _nav_workspace_header(title, subtitle, eyebrow="MDC ACADEMIC RISK"):
    st.markdown(
        f"<div class='workspace-page-header'><div class='workspace-eyebrow'>{html.escape(eyebrow)}</div>"
        f"<div class='workspace-title'>{html.escape(title)}</div>"
        f"<div class='workspace-subtitle'>{html.escape(subtitle)}</div></div>",
        unsafe_allow_html=True,
    )


def _nav_metric_card(label, value, note=""):
    return (
        "<div class='workspace-kpi'>"
        f"<div class='workspace-kpi-label'>{html.escape(str(label))}</div>"
        f"<div class='workspace-kpi-value'>{html.escape(str(value))}</div>"
        f"<div class='workspace-kpi-note'>{html.escape(str(note))}</div>"
        "</div>"
    )


def _nav_render_analytics(scored):
    _nav_workspace_header(
        "Analytics & Insights",
        "Descriptive summaries of the current scored records; these views are not causal or prospective validation results.",
    )
    risk_col = _nav_risk_column(scored)
    dept_col = _nav_department_column(scored)
    total_students = len(scored)

    if not risk_col:
        st.warning("Risk-level results are not available for the current scored data.")
        return

    risk_values = scored[risk_col].astype(str)
    counts = risk_values.value_counts()
    risk_summary = pd.DataFrame({"Risk level": RISK_ORDER})
    risk_summary["Students"] = risk_summary["Risk level"].map(counts).fillna(0).astype(int)
    risk_summary["Share"] = (risk_summary["Students"] / total_students * 100).round(2) if total_students else 0.0
    priority_students = int(risk_values.isin(ACTION_RISKS).sum())
    high_risk = int((risk_values == "High Risk").sum())
    at_risk = int((risk_values == "At-Risk").sum())
    predicted_col = _nav_first_column(scored, ["predicted_final_rating", "Predicted final rating", "predicted_final_grade", "Predicted Final Grade"])
    average_predicted = _numeric_mean(scored, predicted_col) if predicted_col else float("nan")

    metric_values = [
        ("Students reviewed", f"{total_students:,}", "Current scored records"),
        ("Priority students", f"{priority_students:,}", "High Risk + At-Risk"),
        ("Priority share", f"{(priority_students / total_students * 100):.2f}%" if total_students else "—", "Requires adviser review"),
        ("Average predicted final", f"{average_predicted:.2f}" if pd.notna(average_predicted) else "—", "Descriptive model output"),
    ]
    metric_cols = st.columns(4)
    for column, (label, value, note) in zip(metric_cols, metric_values):
        with column:
            st.markdown(_nav_metric_card(label, value, note), unsafe_allow_html=True)
    st.markdown(
        f"<div class='workspace-notice'>Current distribution: <strong>{high_risk:,} High Risk</strong> and "
        f"<strong>{at_risk:,} At-Risk</strong> students require adviser review. These results are descriptive and advisory; "
        "they must not automatically change grades, academic standing, or disciplinary status.</div>",
        unsafe_allow_html=True,
    )

    low_risk = int((risk_values == "Low Risk").sum())
    priority_share = (priority_students / total_students * 100) if total_students else 0.0
    high_share = (high_risk / total_students * 100) if total_students else 0.0
    at_share = (at_risk / total_students * 100) if total_students else 0.0
    insight_cards = [
        ("Priority workload", f"{priority_students:,} students", f"{priority_share:.2f}% of all scored records require adviser review."),
        ("High-risk concentration", f"{high_risk:,} students", f"{high_share:.2f}% are classified High Risk; {at_risk:,} ({at_share:.2f}%) are At-Risk."),
        ("Low-risk majority", f"{low_risk:,} students", f"{(low_risk / total_students * 100):.2f}% are classified Low Risk." if total_students else "Share unavailable."),
    ]
    st.markdown("<div class='workspace-section-heading'>Key analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='workspace-section-note'>Plain-language interpretation of the current risk distribution, shown alongside the underlying counts.</div>", unsafe_allow_html=True)
    insight_cols = st.columns(3)
    for column, (label, value, detail) in zip(insight_cols, insight_cards):
        with column:
            st.markdown(
                f"<div class='analytics-insight-card'><div class='analytics-insight-label'>{html.escape(label)}</div>"
                f"<div class='analytics-insight-value'>{html.escape(value)}</div>"
                f"<div class='analytics-insight-detail'>{html.escape(detail)}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div class='workspace-section-heading'>Risk distribution</div>", unsafe_allow_html=True)
    st.markdown("<div class='workspace-section-note'>Counts and shares are ordered consistently from highest advisory priority to lowest.</div>", unsafe_allow_html=True)
    chart_col, table_col = st.columns([1.6, 1], gap="large")
    with chart_col:
        st.markdown("<div class='analytics-panel-title'>Chart view</div>", unsafe_allow_html=True)
        chart = px.bar(
            risk_summary,
            x="Risk level",
            y="Students",
            color="Risk level",
            color_discrete_map=RISK_COLORS,
            category_orders={"Risk level": RISK_ORDER},
            text="Students",
        )
        chart.update_traces(textposition="outside", cliponaxis=False)
        chart.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=24, b=10),
            legend_title_text="Risk level",
            xaxis_title=None,
            yaxis_title="Students",
            showlegend=False,
        )
        _ORIGINAL_PLOTLY_CHART(chart, use_container_width=True, config={"displayModeBar": False})
    with table_col:
        st.markdown("<div class='analytics-panel-title'>Data view</div>", unsafe_allow_html=True)
        display_summary = risk_summary.copy()
        display_summary["Share"] = display_summary["Share"].map(lambda value: f"{value:.2f}%")
        st.dataframe(display_summary, use_container_width=True, height=340, hide_index=True)

    if dept_col:
        dept_summary = build_department_summary(scored)
        st.markdown("<div class='workspace-section-heading'>Department summary</div>", unsafe_allow_html=True)
        st.markdown("<div class='workspace-section-note'>Counts, predicted-grade averages, and failure probabilities are calculated from the current scored records.</div>", unsafe_allow_html=True)
        st.dataframe(dept_summary, use_container_width=True, hide_index=True)
        if not dept_summary.empty:
            largest_priority = dept_summary.assign(priority=dept_summary["high_risk"] + dept_summary["at_risk"]).sort_values("priority", ascending=False).iloc[0]
            lowest_grade = dept_summary.sort_values("average_predicted_grade", ascending=True).iloc[0]
            st.markdown(
                f"<div class='workspace-notice'><strong>Department insight:</strong> {html.escape(str(largest_priority['department_code']))} has the largest priority group "
                f"({int(largest_priority['priority']):,} students), while {html.escape(str(lowest_grade['department_code']))} has the lowest "
                f"average predicted grade ({float(lowest_grade['average_predicted_grade']):.2f}).</div>",
                unsafe_allow_html=True,
            )

    progression = build_grade_progression(scored)
    if not progression.empty:
        st.markdown("<div class='workspace-section-heading'>Grade progression</div>", unsafe_allow_html=True)
        st.markdown("<div class='workspace-section-note'>Average observed grades and the model's average predicted final rating across the current records.</div>", unsafe_allow_html=True)
        progression_chart = px.line(progression, x="Assessment", y="Average grade", markers=True)
        progression_chart.update_layout(height=300, margin=dict(l=10, r=10, t=18, b=10), yaxis_title="Average grade")
        _ORIGINAL_PLOTLY_CHART(progression_chart, use_container_width=True, config={"displayModeBar": False})
        st.dataframe(progression, use_container_width=True, hide_index=True)
        first_grade = float(progression.iloc[0]["Average grade"])
        final_grade = float(progression.iloc[-1]["Average grade"])
        direction = "increased" if final_grade > first_grade else "decreased" if final_grade < first_grade else "remained unchanged"
        st.markdown(
            f"<div class='workspace-notice'><strong>Grade insight:</strong> the average grade {direction} from {first_grade:.2f} at the first assessment to {final_grade:.2f} for the predicted final rating.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("Grade progression is unavailable because the required grade columns are missing.")


def _nav_render_report(scored, source_name):
    _nav_workspace_header(
        "Reports",
        "A printable summary and downloadable exports generated from the same scored DataFrame used across the dashboard.",
    )
    risk_col = _nav_risk_column(scored)
    dept_col = _nav_department_column(scored)
    pass_col = _nav_first_column(scored, ["observed_pass", "Pass_Fail", "pass_label", "target_label"])
    priority = int(scored[risk_col].astype(str).isin(ACTION_RISKS).sum()) if risk_col else 0
    pass_rate = pd.to_numeric(scored[pass_col], errors="coerce").mean() * 100 if pass_col else float("nan")
    threshold = float(st.session_state.get("navigation_threshold", st.session_state.get("score_threshold", 0.50)))
    metric_values = [
        ("Students reviewed", f"{len(scored):,}", "Current scored records"),
        ("Priority students", f"{priority:,}", "High Risk + At-Risk"),
        ("Observed pass rate", f"{pass_rate:.2f}%" if pd.notna(pass_rate) else "Not available", "Present when supplied"),
        ("Risk threshold", f"{threshold:.2f}", "Failure-probability cutoff"),
    ]
    metric_cols = st.columns(4)
    for column, (label, value, note) in zip(metric_cols, metric_values):
        with column:
            st.markdown(_nav_metric_card(label, value, note), unsafe_allow_html=True)
    st.markdown(
        f"<div class='workspace-notice'><strong>Source:</strong> {html.escape(str(source_name))}. "
        "The report is descriptive and advisory. Use the PDF for the complete report, or print the preview below for a clean paper/PDF summary.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='workspace-section-heading'>Actual scored-data report preview</div>", unsafe_allow_html=True)
    st.markdown("<div class='workspace-section-note'>The preview below uses the current scored records, not a placeholder or synthetic summary.</div>", unsafe_allow_html=True)
    if risk_col:
        st.markdown("<div class='workspace-section-heading'>Risk distribution</div>", unsafe_allow_html=True)
        st.dataframe(scored[risk_col].astype(str).value_counts().rename_axis("Risk level").reset_index(name="Students"), use_container_width=True, hide_index=True)
    if dept_col:
        st.markdown("<div class='workspace-section-heading'>Department summary</div>", unsafe_allow_html=True)
        st.dataframe(build_department_summary(scored), use_container_width=True, hide_index=True)

    st.markdown("<div class='workspace-section-heading'>Export options</div>", unsafe_allow_html=True)
    st.markdown("<div class='workspace-section-note'>Download the complete PDF report or the full scored-data CSV.</div>", unsafe_allow_html=True)
    try:
        pdf_bytes = build_overall_pdf(scored)
        st.download_button("🖨️ Print actual report (PDF)", data=pdf_bytes, file_name="mdc_actual_scored_data_report.pdf", mime="application/pdf", use_container_width=True, key="nav_actual_pdf")
    except RuntimeError as exc:
        st.error(str(exc))
    st.download_button("⬇️ Download complete scored data (CSV)", data=scored.to_csv(index=False).encode("utf-8"), file_name="mdc_complete_scored_data.csv", mime="text/csv", use_container_width=True, key="nav_actual_csv")
def _nav_render_training():
    st.title("Model Training")
    st.caption("Upload historical student records with an observed final outcome to train a new two-stage model.")
    st.info(
        "Training data must include Prelim, Pre_Midterm, Midterm, and Final_Rating. "
        "Final_Rating must be a later observed outcome; do not use an Average Grade mathematically derived from the three predictors as an independent future outcome."
    )

    template = pd.DataFrame(
        {
            "record_id": ["STU-0001", "STU-0002"],
            "department_code": ["CCSIT", "CCJE"],
            "Prelim": [78.5, 70.0],
            "Pre_Midterm": [80.0, 72.5],
            "Midterm": [82.0, 74.0],
            "Final_Rating": [84.0, 73.0],
        }
    )
    st.download_button(
        "Download training-data template (CSV)",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="mdc_training_data_template.csv",
        mime="text/csv",
        use_container_width=True,
        key="training_template_download",
    )

    training_upload = st.file_uploader(
        "Upload labeled training data",
        type=["csv", "xlsx"],
        key="training_data_upload",
        help="CSV files are read directly. XLSX files may use the Student Records sheet or the first worksheet.",
    )
    passing_mark = st.number_input(
        "Passing mark",
        min_value=0.0,
        max_value=100.0,
        value=75.0,
        step=0.5,
        key="training_passing_mark",
    )
    probability_threshold = st.slider(
        "Failure-probability threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        format="%.2f",
        key="training_probability_threshold",
    )

    if training_upload is None:
        st.warning("Upload a labeled CSV or XLSX file to enable model training.")
        st.markdown(
            "**Required columns:** `Prelim`, `Pre_Midterm`, `Midterm`, `Final_Rating`, and `department_code`. "
            "`record_id` is recommended and must be unique when provided."
        )
        st.markdown(
            "For the supplied workbook naming convention, the equivalent columns are `Prelim Grade`, "
            "`Pre-Midterm Grade`, `Midterm Grade`, `Average Grade`, and `Academic Unit`."
        )
        return

    try:
        training_frame = read_uploaded(training_upload)
        config = ModelConfig(
            passing_mark=float(passing_mark),
            probability_threshold=float(probability_threshold),
        )
        validate_input_frame(training_frame, config, require_target=True)
    except Exception as exc:
        st.error(f"Training data could not be validated: {exc}")
        return

    st.success(f"Validated {len(training_frame):,} training records from {training_upload.name}.")
    st.dataframe(training_frame.head(10), use_container_width=True, hide_index=True)
    st.caption(f"Showing {min(10, len(training_frame)):,} of {len(training_frame):,} records. Training will use every validated row in the uploaded file.")

    if st.button("Train new model", type="primary", use_container_width=True, key="train_uploaded_model"):
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(prefix="mdc_training_", suffix=".csv", delete=False) as handle:
                temporary_path = Path(handle.name)
            training_frame.to_csv(temporary_path, index=False)
            with st.spinner("Training the two-stage model, running five-fold cascade validation, and evaluating the hold-out records..."):
                train_and_evaluate(temporary_path, PROJECT_DIR, config)
            if temporary_path.exists():
                temporary_path.unlink()
            metrics_path = PROJECT_DIR / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
            st.success("Training completed. The project model_bundle.joblib was updated.")
            metric_cols = st.columns(4)
            metric_cols[0].metric("Training records", f"{metrics.get('n_train', '—'):,}" if isinstance(metrics.get('n_train'), int) else "—")
            metric_cols[1].metric("Hold-out records", f"{metrics.get('n_holdout', '—'):,}" if isinstance(metrics.get('n_holdout'), int) else "—")
            stage1_metrics = metrics.get("stage1", {})
            stage2_metrics = metrics.get("stage2", {})
            metric_cols[2].metric("Stage 1 RMSE", f"{float(stage1_metrics.get('rmse', 0.0)):.4f}" if stage1_metrics else "—")
            metric_cols[3].metric("Stage 2 ROC-AUC", f"{float(stage2_metrics.get('roc_auc', 0.0)):.4f}" if stage2_metrics else "—")
            st.info("Return to Student Prediction or Dashboard to score records with the newly trained model.")
        except Exception as exc:
            st.error(f"Training failed: {exc}")
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def _nav_render_settings():
    st.title("Settings")
    st.caption("Configuration and safeguards for the shipped academic-risk dashboard.")
    st.subheader("Current model settings")
    settings = pd.DataFrame({"Setting": ["Passing mark", "Default probability threshold", "Stage 1", "Stage 2", "Forwarding method", "Training records", "Hold-out records"], "Value": ["75.0", "0.50", "Multiple Linear Regression", "Logistic Regression", "Five-fold out-of-fold predictions", "2,400", "600"]})
    st.dataframe(settings, use_container_width=True, hide_index=True)
    st.subheader("Required safeguards")
    st.info("Predictions are advisory. They must not automatically alter grades, determine academic standing, assign permanent labels, or trigger disciplinary action. Authorized advisers must review the record and speak with the student.")
    st.subheader("Project files")
    st.code(f"Model: {MODEL_PATH}\nDefault input: {DEFAULT_DATA_PATH}")


def main():
    inject_styles()
    logo_markup = ""
    if LOGO_PATH.exists():
        logo_b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        logo_markup = f'<img class="sidebar-brand-logo" src="data:image/png;base64,{logo_b64}" alt="Metro Dumaguete College logo">'
    st.sidebar.markdown(
        f'<div class="sidebar-branding">{logo_markup}<div class="sidebar-brand-title">MDC Academic Risk</div></div>',
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio("Workspace", ["Dashboard", "Student Prediction", "Intervention", "Analytics & Insights", "Reports", "Model Training", "Settings"], key="workspace_navigation")
    if page == "Dashboard":
        main_reference()
        return
    if page == "Model Training":
        _nav_render_training()
        return
    scored, threshold, source_name = _nav_load_scored()
    if scored is None:
        return
    if page == "Student Prediction":
        _nav_render_student_prediction(scored, threshold, source_name)
    elif page == "Intervention":
        _nav_render_intervention(scored, source_name)
    elif page == "Analytics & Insights":
        _nav_render_analytics(scored)
    elif page == "Reports":
        _nav_render_report(scored, source_name)
    elif page == "Settings":
        _nav_render_settings()


if __name__ == "__main__":
    main()
