"""PDF renderer for persisted Drushti Detect analysis records."""

from io import BytesIO
import json
from math import isfinite
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Flowable,
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


NAVY = colors.HexColor("#203858")
TEAL = colors.HexColor("#117C82")
MUTED = colors.HexColor("#586579")
LIGHT = colors.HexColor("#EEF3F8")
RED = colors.HexColor("#B4444B")


def _text(value, missing="Not recorded"):
    if value is None or value == "":
        return missing
    return str(value)


def _paragraph(value, style):
    return Paragraph(escape(_text(value)), style)


def _table(rows, widths, header=True):
    cooked = [[Paragraph(escape(_text(cell)), _HEADER_CELL if header and row_index == 0 else _CELL)
               for cell in row] for row_index, row in enumerate(rows)]
    table = Table(cooked, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E0E9")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        if len(cooked) > 1:
            commands.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]))
    table.setStyle(TableStyle(commands))
    return table


class AttributionPlot(Flowable):
    def __init__(self, values, title, *, labels=None, color=TEAL, max_points=320):
        super().__init__()
        self.original_length = len(values)
        if len(values) > max_points:
            indices = [round(index * (len(values) - 1) / (max_points - 1)) for index in range(max_points)]
            self.values = [values[index] for index in indices]
        else:
            indices = list(range(len(values)))
            self.values = list(values)
        self.first_sample_index = indices[0] if indices else 0
        self.last_sample_index = indices[-1] if indices else 0
        self.title = title
        self.labels = labels
        self.color = color
        self.width = 165 * mm
        self.height = 42 * mm

    def draw(self):
        canvas = self.canv
        width, height = self.width, self.height
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(0, height - 10, self.title)
        left, right, bottom, top = 34, width - 5, 18, height - 22
        canvas.setStrokeColor(colors.HexColor("#B9C5D2"))
        canvas.setLineWidth(0.5)
        canvas.line(left, bottom, right, bottom)
        canvas.line(left, bottom, left, top)
        low, high = min(self.values), max(self.values)
        if low == high:
            low, high = low - 1, high + 1
        zero_y = bottom + (0 - low) / (high - low) * (top - bottom) if low <= 0 <= high else None
        if zero_y is not None:
            canvas.setStrokeColor(colors.HexColor("#9AA7B5"))
            canvas.setDash(2, 2)
            canvas.line(left, zero_y, right, zero_y)
            canvas.setDash()
        canvas.setStrokeColor(self.color)
        canvas.setLineWidth(1)
        n = len(self.values)
        points = []
        for index, value in enumerate(self.values):
            x = left + (right - left) * index / max(n - 1, 1)
            y = bottom + (value - low) / (high - low) * (top - bottom)
            points.extend([x, y])
        if n > 1:
            path = canvas.beginPath()
            path.moveTo(points[0], points[1])
            for point_index in range(2, len(points), 2):
                path.lineTo(points[point_index], points[point_index + 1])
            canvas.drawPath(path, stroke=1, fill=0)
        else:
            canvas.circle(points[0], points[1], 2, stroke=1, fill=1)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 7)
        canvas.drawString(left, 5, f"Sample index {self.first_sample_index}" if not self.labels else self.labels[0])
        canvas.drawRightString(right, 5, f"Sample index {self.last_sample_index}" if not self.labels else self.labels[-1])
        canvas.restoreState()


class FeatureAttributionPlot(Flowable):
    """Readable signed horizontal bars for the largest stored feature values."""

    def __init__(self, pairs):
        super().__init__()
        self.pairs = pairs[:16]
        self.width = 165 * mm
        self.height = 72 * mm

    def draw(self):
        canvas = self.canv
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(0, self.height - 10, "Largest absolute signed feature attributions")
        label_width, bar_left, bar_width = 74 * mm, 76 * mm, 61 * mm
        center = bar_left + bar_width / 2
        max_abs = max((abs(value) for _, value in self.pairs), default=1) or 1
        row_height = 3.65 * mm
        canvas.setStrokeColor(colors.HexColor("#AAB6C4"))
        canvas.setLineWidth(0.45)
        canvas.line(center, 5, center, self.height - 17)
        for index, (name, value) in enumerate(self.pairs):
            y = self.height - 21 - (index + 1) * row_height
            canvas.setFont("Helvetica", 5.8)
            canvas.setFillColor(MUTED)
            label = str(name)
            while label and canvas.stringWidth(label, "Helvetica", 5.8) > label_width - 2 * mm:
                label = label[:-2]
            if label != str(name):
                label = label.rstrip(" _-") + "..."
            canvas.drawRightString(label_width, y + 1.1 * mm, label)
            bar = min(abs(value) / max_abs * (bar_width / 2 - 1), bar_width / 2 - 1)
            canvas.setFillColor(TEAL if value >= 0 else RED)
            canvas.rect(center if value >= 0 else center - bar, y, bar, 2.25 * mm, stroke=0, fill=1)
            canvas.setFillColor(MUTED)
            canvas.setFont("Helvetica", 5.8)
            canvas.drawRightString(self.width - 1, y + 1.1 * mm, f"{value:.4g}")
        canvas.restoreState()


def _finite_numbers(value):
    if not isinstance(value, list):
        return None
    result = []
    for item in value:
        if isinstance(item, list):
            return None
        if not isinstance(item, (int, float)) or not isfinite(item):
            return None
        result.append(float(item))
    return result or None


def _source_group(filename):
    name = str(filename or "").replace("\\", "/").rsplit("/", 1)[-1].upper()
    if name in {"FADHD.MAT", "MADHD.MAT"}:
        return "ADHD (inferred from source filename)"
    if name in {"FC.MAT", "MC.MAT"}:
        return "Control (inferred from source filename)"
    return "Not identified from persisted source filename"


def _channel_mapping(recording):
    if recording is None:
        return "Recording metadata unavailable"
    metadata = recording.get("metadata", {})
    provenance = metadata.get("provenance") or {}
    source = provenance.get("source_metadata") or {}
    filename = metadata.get("original_filename", "")
    if (str(filename).lower().endswith(".mat") and source.get("task_index") == 1
            and metadata.get("n_channels") == 2 and _source_group(filename).startswith(("ADHD", "Control"))):
        return (
            "Documentation-derived from Mendeley Cell 1 (Cz, F4); "
            "MATLAB array slots are unnamed, so this mapping is not independently verified from the array"
        )
    return "Not recorded or not verified"


def _epoch_rows(analysis):
    rows = [["Trial", "Epoch", "Prediction", "Control score", "ADHD score"]]
    trials = analysis.get("result", {}).get("trials") or []
    for trial in trials:
        trial_index = trial.get("trial_index", "Not recorded")
        for epoch in trial.get("epoch_predictions") or []:
            rows.append([
                trial_index, epoch.get("epoch_index"), epoch.get("predicted_class"),
                epoch.get("probability_control"), epoch.get("probability_adhd"),
            ])
    return rows


def _first_baseline(content):
    for trial in content.get("trials") or []:
        baseline = (trial.get("result") or {}).get("baseline_description")
        if baseline:
            return baseline
    return None


def _explanation_plots(explanation, styles):
    if explanation is None:
        return [Paragraph("Persisted explanation is unavailable for this analysis.", styles["missing"])]
    content = explanation.get("content") or {}
    results = []
    trials = content.get("trials") or []
    plotted = 0
    for trial in trials:
        result = trial.get("result") or {}
        trial_index = trial.get("trial_index", "Not recorded")
        raw = result.get("mean_signed_raw_attribution")
        if isinstance(raw, list) and len(raw) == 2:
            channels = [_finite_numbers(channel) for channel in raw]
            if all(channels):
                # Keep temporal charts readable by combining channel slots pointwise only
                # when the persisted values have the expected shared time axis.
                if len(channels[0]) == len(channels[1]):
                    results += [Spacer(1, 5), AttributionPlot(channels[0], f"Trial {trial_index}: temporal attribution, channel slot 1", color=TEAL),
                                AttributionPlot(channels[1], f"Trial {trial_index}: temporal attribution, channel slot 2", color=RED)]
                    plotted += 1
        features = _finite_numbers(result.get("mean_signed_feature_attribution"))
        names = result.get("feature_names")
        if features and isinstance(names, list) and len(names) == len(features):
            pairs = sorted(zip(names, features), key=lambda pair: abs(pair[1]), reverse=True)
            if pairs:
                results.append(Paragraph(f"Trial {trial_index}: Integrated Gradients handcrafted feature branch", styles["small_heading"]))
                results.append(FeatureAttributionPlot(pairs))
                results.append(Paragraph("All persisted mean signed handcrafted feature attribution values", styles["small_heading"]))
                results.append(_table([["Feature", "Signed attribution"]] + [[str(name), f"{value:.8g}"] for name, value in pairs], [105 * mm, 55 * mm]))
                plotted += 1
    if not plotted:
        results.append(Paragraph("Persisted explanation metadata is available, but valid temporal and feature attribution arrays are missing.", styles["missing"]))
    return results


def build_research_pdf(recording, analysis, explanation, generated_at):
    """Render a report solely from the supplied persisted MongoDB documents."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=22 * mm, leftMargin=22 * mm,
                            topMargin=20 * mm, bottomMargin=20 * mm, title="Drushti Detect EEG Research Report",
                            author="Drushti Detect", pageCompression=0)
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle("ReportTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=19, leading=23, textColor=NAVY, alignment=TA_CENTER, spaceAfter=5),
        "subtitle": ParagraphStyle("ReportSubtitle", parent=base["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=MUTED, alignment=TA_CENTER, spaceAfter=14),
        "h1": ParagraphStyle("ReportH1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=NAVY, spaceBefore=12, spaceAfter=7),
        "small_heading": ParagraphStyle("SmallHeading", parent=base["Heading3"], fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=NAVY, spaceBefore=8, spaceAfter=5),
        "body": ParagraphStyle("ReportBody", parent=base["BodyText"], fontName="Helvetica", fontSize=8.5, leading=12, textColor=colors.HexColor("#263445"), spaceAfter=6),
        "missing": ParagraphStyle("Missing", parent=base["BodyText"], fontName="Helvetica-Oblique", fontSize=8.5, leading=12, textColor=RED, spaceBefore=4, spaceAfter=6),
        "small": ParagraphStyle("Small", parent=base["BodyText"], fontName="Helvetica", fontSize=7.5, leading=10, textColor=MUTED),
    }
    global _CELL, _HEADER_CELL
    _CELL = ParagraphStyle("Cell", parent=styles["small"], textColor=colors.HexColor("#263445"))
    _HEADER_CELL = ParagraphStyle("HeaderCell", parent=_CELL, textColor=colors.white, fontName="Helvetica-Bold")
    story = [Paragraph("Drushti Detect", styles["title"]),
             Paragraph("EEG Research Report", styles["subtitle"]),
             HRFlowable(width="100%", thickness=1.2, color=TEAL, spaceAfter=10)]
    result = analysis.get("result") or {}
    rec_meta = (recording or {}).get("metadata") or {}
    source = (rec_meta.get("provenance") or {}).get("source_metadata") or {}
    model = result.get("model_metadata") or {}
    processing = result.get("processing_metadata") or {}
    story += [Paragraph("Report identification", styles["h1"]),
              _table([["Field", "Persisted value"], ["Generated (UTC)", generated_at], ["Analysis reference", analysis.get("id")],
                      ["Recording reference", (recording or {}).get("id")], ["Analysis status", result.get("status", analysis.get("status"))]], [50 * mm, 110 * mm])]
    story += [Paragraph("Recording information", styles["h1"]),
              _table([["Field", "Persisted value"], ["Source MATLAB filename", rec_meta.get("original_filename")],
                      ["Source dataset group", _source_group(rec_meta.get("original_filename")) if recording else "Recording metadata unavailable"],
                      ["Selected task / cell", source.get("task_index")], ["Storage slot", source.get("storage_slot")],
                      ["Sampling frequency", f"{rec_meta['sampling_rate_hz']} Hz" if rec_meta.get("sampling_rate_hz") else None],
                      ["Channel count", rec_meta.get("n_channels")], ["Original sample count", rec_meta.get("n_samples")],
                      ["Duration", f"{rec_meta['duration_seconds']} seconds" if rec_meta.get("duration_seconds") is not None else None],
                      ["Channel mapping source", _channel_mapping(recording)]], [50 * mm, 110 * mm])]
    story += [Paragraph("Model and processing", styles["h1"]),
              _table([["Field", "Persisted value"], ["Architecture", model.get("artifact_type")],
                      ["Checkpoint filename", model.get("checkpoint_filename")],
                      ["Class mapping", model.get("class_mapping")],
                      ["Sampling frequency", f"{processing['sampling_rate_hz']} Hz" if processing.get("sampling_rate_hz") else None],
                      ["Preprocessing configuration", json.dumps(processing.get("preprocessing"), sort_keys=True) if processing.get("preprocessing") is not None else None],
                      ["Complete epochs processed", processing.get("epoch_count")],
                      ["Epoch size", f"{processing['epoch_samples']} samples" if processing.get("epoch_samples") else None],
                      ["Aggregation method", processing.get("aggregation")]], [50 * mm, 110 * mm])]
    story.append(KeepTogether([Paragraph("Persisted analysis results", styles["h1"]),
              _table([["Result", "Persisted value"], ["Model prediction", result.get("predicted_class")],
                      ["ADHD model output score", result.get("adhd_probability")],
                      ["Control model output score", result.get("control_probability")],
                      ["Recording-level decision threshold", result.get("threshold")]], [65 * mm, 95 * mm]),
              Paragraph("Scores are model outputs and are not calibrated clinical probabilities. Source dataset group and model prediction are separate fields.", styles["small"])]))
    epoch_rows = _epoch_rows(analysis)
    story.append(Paragraph("Epoch-level outputs", styles["h1"]))
    if len(epoch_rows) > 1:
        story.append(_table(epoch_rows, [18 * mm, 20 * mm, 32 * mm, 43 * mm, 43 * mm]))
    else:
        story.append(Paragraph("Epoch-level outputs are missing from the persisted analysis document.", styles["missing"]))
    summary_rows = [["Trial", "Valid epochs", "ADHD / Control votes", "Majority vote"]]
    for trial in result.get("trials") or []:
        summary = trial.get("summary") or {}
        counts = summary.get("predicted_epoch_counts") or {}
        summary_rows.append([trial.get("trial_index"), summary.get("valid_epoch_count"),
                             f"{counts.get('ADHD', 'Not recorded')} / {counts.get('Control', 'Not recorded')}",
                             summary.get("majority_vote_class")])
    if len(summary_rows) > 1:
        story += [Spacer(1, 8), _table(summary_rows, [22 * mm, 32 * mm, 55 * mm, 47 * mm])]
    story += [Paragraph("Integrated Gradients explainability", styles["h1"])]
    if explanation:
        exp_content = explanation.get("content") or {}
        story.append(_table([["Field", "Persisted value"], ["Status", exp_content.get("status")],
                             ["Method", exp_content.get("method")], ["Explained target", exp_content.get("target")],
                             ["Integration steps", exp_content.get("integration_steps")],
                             ["Baseline", (exp_content.get("metadata") or {}).get("baseline_description") or _first_baseline(exp_content)]],
                            [50 * mm, 110 * mm]))
    else:
        story.append(Paragraph("Persisted explanation document is missing. No attribution values or charts were generated.", styles["missing"]))
    story.extend(_explanation_plots(explanation, styles))
    limitations = result.get("scientific_limitations") or []
    limitation_items = [Paragraph("Research limitations", styles["h1"]),
                        Paragraph("This is an exploratory EEG research prototype and is not a clinically validated diagnostic system. Independent participant-level generalization has not been established. Model outputs are not calibrated clinical probabilities. Integrated Gradients describes model behavior and does not establish causation or clinical biomarkers. A storage slot is an array index, not a verified participant ID.", styles["body"])]
    if limitations:
        limitation_items.append(Paragraph("Persisted model limitations: " + "; ".join(map(str, limitations)), styles["small"]))
    story.append(KeepTogether(limitation_items))

    def footer(canvas, _document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D8E0E9"))
        canvas.line(22 * mm, 14 * mm, A4[0] - 22 * mm, 14 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(22 * mm, 9 * mm, "Drushti Detect | Research use only")
        canvas.drawRightString(A4[0] - 22 * mm, 9 * mm, f"Page {canvas.getPageNumber()}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
