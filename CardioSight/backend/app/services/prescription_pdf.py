import json
import re
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas


def _pdf_text(value: object) -> str:
    return str(value).encode("latin-1", errors="replace").decode("latin-1")


def _fit_line(value: str, font_name: str, font_size: float, width: float) -> str:
    suffix = "..."
    while value and stringWidth(value + suffix, font_name, font_size) > width:
        value = value[:-1]
    return value.rstrip() + suffix


def _wrapped_lines(
    value: object,
    font_name: str,
    font_size: float,
    width: float,
    max_lines: int,
) -> list[str]:
    lines = simpleSplit(re.sub(r"\s+", " ", _pdf_text(value)).strip(), font_name, font_size, width)
    if not lines:
        return [""]
    truncated = len(lines) > max_lines
    lines = lines[:max_lines]
    for index, line in enumerate(lines):
        if stringWidth(line, font_name, font_size) > width:
            lines[index] = _fit_line(line, font_name, font_size, width)
    if truncated:
        lines[-1] = _fit_line(lines[-1], font_name, font_size, width)
    return lines


def _safety_point(drug_name: str, excerpts: list[dict]) -> str:
    if drug_name.casefold() == "warfarin" and any(
        "vitamin k" in str(excerpt.get("text") or "").casefold()
        for excerpt in excerpts
    ):
        return (
            "Keep your vitamin K intake steady. Do not suddenly eat much more or "
            "cut it out; ask your doctor before changing your diet."
        )

    candidates: list[tuple[int, str]] = []
    for excerpt in excerpts:
        text = re.sub(r"\s+", " ", _pdf_text(excerpt.get("text") or "")).strip()
        if not text:
            continue
        section = str(excerpt.get("source_section") or "").casefold()
        section_score = 4 if any(
            name in section
            for name in ("warning", "precaution", "patient counseling")
        ) else 0
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for sentence in sentences:
            sentence = sentence.strip(" -\u2022")
            if len(sentence) < 30:
                continue
            lowered = sentence.casefold()
            score = section_score
            score += sum(
                weight
                for phrase, weight in (
                    ("seek medical", 5),
                    ("call your doctor", 5),
                    ("contact your doctor", 5),
                    ("tell your doctor", 3),
                    ("do not", 2),
                    ("avoid", 2),
                    ("bleeding", 3),
                    ("allergic", 3),
                    ("vitamin k", 4),
                    ("muscle pain", 3),
                    ("warning", 1),
                )
                if phrase in lowered
            )
            if any(
                phrase in lowered
                for phrase in ("clinical trial", "postmarketing", "placebo", "incidence")
            ):
                score -= 6
            score -= max(0, len(sentence) - 220) // 80
            candidates.append((score, sentence))

    if not candidates:
        return (
            "No matching label warning was found. Ask your doctor or pharmacist "
            "for the leaflet supplied with this medicine."
        )

    selected = max(candidates, key=lambda candidate: candidate[0])[1]
    selected = re.sub(r"\bhealthcare provider\b", "doctor", selected, flags=re.IGNORECASE)
    selected = re.sub(r"\bphysician\b", "doctor", selected, flags=re.IGNORECASE)
    selected = re.sub(r"\bmalaise\b", "feeling unwell", selected, flags=re.IGNORECASE)
    if len(selected) > 220:
        selected = selected[:217].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
    return selected


def build_safety_instructions_pdf(
    prescription,
    retrieval_items: list[dict],
) -> bytes:
    evidence_by_drug = {
        str(item["drug_name"]).casefold(): item.get("evidence", [])
        for item in retrieval_items
    }
    buffer = BytesIO()
    page_width, page_height = A4
    left = 25
    right = page_width - 25
    text_width = right - left
    document = canvas.Canvas(buffer, pagesize=A4, pageCompression=1)
    document.setTitle("CardioGuide medication safety instructions")

    y = page_height - 25
    document.setFillColorRGB(0.06, 0.46, 0.43)
    document.setFont("Helvetica-Bold", 14)
    document.drawString(left, y, "CardioGuide medication safety")
    y -= 18

    document.setFillColorRGB(0.2, 0.24, 0.29)
    document.setFont("Helvetica", 7.7)
    disclaimer = (
        "Follow your doctor's prescription and the medicine leaflet. Do not change "
        "your medicine based on this page. Ask your doctor or pharmacist if unsure."
    )
    for line in _wrapped_lines(disclaimer, "Helvetica", 7.7, text_width, 2):
        document.drawString(left, y, line)
        y -= 9

    document.setFillColorRGB(0.34, 0.38, 0.43)
    document.setFont("Helvetica", 7.1)
    source_note = (
        "Key points use locally retrieved U.S. DailyMed label text; it may not match "
        "your product leaflet and has not been clinically reviewed."
    )
    for line in _wrapped_lines(source_note, "Helvetica", 7.1, text_width, 2):
        document.drawString(left, y, line)
        y -= 8
    y -= 4

    patient_context = json.loads(
        getattr(prescription, "patient_context_json", "{}") or "{}"
    )
    if not isinstance(patient_context, dict):
        raise ValueError("Prescription patient context must be a JSON object.")
    context_fields = (
        ("Age", f"{patient_context['age']} years" if patient_context.get("age") is not None else None),
        ("Known allergies", patient_context.get("known_allergies")),
        ("Current medicines", patient_context.get("current_medicines")),
        ("Relevant conditions", patient_context.get("medical_conditions")),
    )
    populated_context = [
        (label, str(value).strip())
        for label, value in context_fields
        if value is not None and str(value).strip()
    ]
    if populated_context:
        document.setFillColorRGB(0.08, 0.16, 0.22)
        document.setFont("Helvetica-Bold", 7.7)
        document.drawString(left, y, "Patient context recorded (not clinically checked):")
        y -= 9
        document.setFillColorRGB(0.2, 0.24, 0.29)
        document.setFont("Helvetica", 7.2)
        for label, value in populated_context:
            lines = _wrapped_lines(
                f"{label}: {value}", "Helvetica", 7.2, text_width, 2
            )
            for line in lines:
                document.drawString(left, y, line)
                y -= 8
        y -= 3

    for medication in prescription.medications:
        document.setFillColorRGB(0.08, 0.16, 0.22)
        document.setFont("Helvetica-Bold", 8.8)
        prescribed = (
            f"{medication.drug_name} - {medication.dose}; "
            f"{medication.frequency}; {medication.duration}"
        )
        if medication.instructions:
            prescribed += f"; {medication.instructions}"
        prescribed_line = _wrapped_lines(
            prescribed, "Helvetica-Bold", 8.8, text_width, 1
        )[0]
        document.drawString(left, y, prescribed_line)
        y -= 10

        document.setFillColorRGB(0.2, 0.24, 0.29)
        excerpts = evidence_by_drug.get(medication.drug_name.casefold(), [])
        safety_text = _safety_point(medication.drug_name, excerpts)
        document.setFillColorRGB(0.08, 0.33, 0.35)
        document.setFont("Helvetica-Bold", 7.5)
        document.drawString(left, y, "Key point:")
        label_width = stringWidth("Key point: ", "Helvetica-Bold", 7.5)
        document.setFont("Helvetica", 7.5)
        safety_line = _wrapped_lines(
            safety_text, "Helvetica", 7.5, text_width - label_width, 1
        )[0]
        document.drawString(left + label_width, y, safety_line)
        y -= 11

        if excerpts:
            excerpt = excerpts[0]
            source_parts = [
                excerpt.get("citation"),
                excerpt.get("source_section"),
            ]
            source = "Label: " + " | ".join(
                str(part) for part in source_parts if part
            )
            if source != "Label: ":
                document.setFillColorRGB(0.38, 0.41, 0.45)
                document.setFont("Helvetica", 6.2)
                source_line = _wrapped_lines(
                    source, "Helvetica", 6.2, text_width, 1
                )[0]
                document.drawString(left, y, source_line)
                y -= 8

    document.save()
    return buffer.getvalue()
