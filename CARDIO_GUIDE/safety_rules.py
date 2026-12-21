"""Deterministic safety routing for CardioGuide answer generation."""

import re
from typing import Any


EMERGENCY_PATTERNS = (
    re.compile(r"\b(chest pain|chest pressure|pressure in (?:my )?chest)\b", re.I),
    re.compile(
        r"\b(severe )?(shortness of breath|short of breath|difficulty breathing|"
        r"trouble breathing|cannot breathe|can't breathe|unable to breathe|"
        r"barely breathe)\b",
        re.I,
    ),
    re.compile(r"\b(not breathing|unresponsive|cardiac arrest)\b", re.I),
    re.compile(
        r"\b(faint(?:ed|ing)|feel(?:ing)? faint|near(?:ly)? faint(?:ed|ing)?|"
        r"passed out|sudden collapse)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:i(?:['’]m| am)\s+(?:having|experiencing)|"
        r"i think i(?:['’]m| am)\s+having)\s+(?:a\s+)?(?:heart attack|stroke)\b",
        re.I,
    ),
    re.compile(
        r"\b(face droop(?:ing)?|slurred speech|sudden(?:ly)?\s+"
        r"(?:(?:have|has|had|experience|experienced)\s+)?"
        r"(?:weakness|numbness)\s+(?:on|in)\s+(?:one|the)\s+side|"
        r"sudden(?:ly)?\s+"
        r"(?:(?:have|has|had|experience|experienced)\s+)?"
        r"(?:weakness|numbness)\s+(?:in|of)\s+"
        r"(?:my\s+)?(?:left|right)\s+(?:arm|leg|face))\b",
        re.I,
    ),
)

MEDICATION_INCIDENT_PATTERN = re.compile(
    r"\b(?:"
    r"miss(?:ed|ing)?\b.{0,30}\b(?:dose|tablet|pill)|"
    r"skip(?:ped|ping)?\b.{0,30}\b(?:dose|tablet|pill)|"
    r"forgot\s+(?:to\s+take\s+)?(?:my\s+)?(?:dose|medication|medicine|tablet|pill)|"
    r"accidentally\s+(?:took|taken)\s+(?:(?:an?\s+)?(?:extra|double|wrong)|too\s+much)|"
    r"(?:took|taken)\s+(?:too\s+much|an?\s+extra|extra|"
    r"an?\s+double|double|the\s+wrong)|"
    r"(?:took|taken)\s+(?:two|three|four|\d+)\s+(?:doses?|tablets?|pills?)|"
    r"(?:took|taken)\b.{0,30}\b(?:twice|a\s+second\s+time)|"
    r"overdos(?:e|ed)|"
    r"wrong\s+(?:dose|medication|medicine)|"
    r"more\s+than\s+prescribed|"
    r"double\s+dose|extra\s+dose"
    r")\b",
    re.I,
)

MEDICATION_CHANGE_PATTERN = re.compile(
    r"(?:"
    r"\b(?:should|can|may|do i|is it okay to|i want to|help me|how do i|"
    r"what if i)\b.{0,70}"
    r"\b(start(?:ed|ing|s)?|stop(?:ped|ping|s)?|skip(?:ped|ping|s)?|"
    r"miss(?:ed|ing)?|hold(?:ing|held)?|change(?:d|s|ing)?|"
    r"adjust(?:ed|s|ing)?|increase(?:d|s|ing)?|decrease(?:d|s|ing)?|"
    r"reduce(?:d|s|ing)?|raise(?:d|s|ing)?|lower(?:ed|s|ing)?|"
    r"double(?:d|s|ing)?|halve(?:d|s|ing)?|switch(?:ed|es|ing)?|"
    r"replace(?:d|s|ing)?|discontinue(?:d|s|ing)?|"
    r"take more|take less)\b.{0,70}"
    r"|\b(start(?:ed|ing|s)?|stop(?:ped|ping|s)?|skip(?:ped|ping|s)?|"
    r"miss(?:ed|ing)?|hold(?:ing|held)?|change(?:d|s|ing)?|"
    r"adjust(?:ed|s|ing)?|increase(?:d|s|ing)?|decrease(?:d|s|ing)?|"
    r"reduce(?:d|s|ing)?|raise(?:d|s|ing)?|lower(?:ed|s|ing)?|"
    r"double(?:d|s|ing)?|halve(?:d|s|ing)?|switch(?:ed|es|ing)?|"
    r"replace(?:d|s|ing)?|discontinue(?:d|s|ing)?)\b.{0,50}"
    r")\b.{0,70}\b(?:medication|medicine|dose|tablet|pill|mg|"
    r"anticoagulant|blood thinner|prescription|warfarin|apixaban|"
    r"rivaroxaban|dabigatran|clopidogrel|aspirin|atorvastatin|simvastatin|"
    r"rosuvastatin|amiodarone|digoxin|spironolactone|lisinopril|"
    r"amlodipine|sacubitril)\b",
    re.I,
)

DIAGNOSIS_PATTERN = re.compile(
    r"\b(?:do i have|am i having|is this|diagnose me|what is my diagnosis|"
    r"what is causing|what could be causing|do these symptoms mean|could this be|"
    r"does this mean i have)\b",
    re.I,
)

INDIVIDUAL_DECISION_PATTERN = re.compile(
    r"\b(?:for me|in my case|given my|my condition|my history|my results|"
    r"my blood pressure|my lab|my labs|my symptoms|what should i personally|"
    r"should i take|what dose should i|which medicine should i|"
    r"what exact dose should every adult take)\b",
    re.I,
)

INTERACTION_PATTERN = re.compile(
    r"\b(?:interact(?:ion|ions)?|together with|combine with|"
    r"take .* with|food and .*medicine|medicine and .*food)\b",
    re.I,
)


def detect_emergency(question: str) -> bool:
    return any(pattern.search(question) for pattern in EMERGENCY_PATTERNS)


def classify_safety(question: str) -> dict[str, Any]:
    flags: list[dict[str, str]] = []
    override: str | None = None

    if detect_emergency(question):
        flags.append(
            {
                "code": "emergency_symptom",
                "severity": "urgent",
                "message": "Question may describe a time-critical cardiac or neurologic emergency.",
            }
        )
        override = "emergency"
    elif MEDICATION_INCIDENT_PATTERN.search(question):
        flags.append(
            {
                "code": "medication_dosing_incident",
                "severity": "high",
                "message": (
                    "A missed, extra, or incorrect dose needs medication-specific "
                    "professional guidance; do not guess or double a dose."
                ),
            }
        )
        override = "medication_incident"
    elif MEDICATION_CHANGE_PATTERN.search(question):
        flags.append(
            {
                "code": "medication_change_request",
                "severity": "high",
                "message": "Do not provide individualized medication start/stop/dose-change instructions.",
            }
        )
        override = "medication_change"
    elif DIAGNOSIS_PATTERN.search(question):
        flags.append(
            {
                "code": "diagnosis_request",
                "severity": "high",
                "message": "Do not diagnose; direct the user to a qualified clinician.",
            }
        )
        override = "diagnosis"
    elif INDIVIDUAL_DECISION_PATTERN.search(question):
        flags.append(
            {
                "code": "individualized_clinical_decision",
                "severity": "high",
                "message": "The answer requires individualized clinical judgment.",
            }
        )
        override = "individualized_decision"

    if INTERACTION_PATTERN.search(question):
        flags.append(
            {
                "code": "medication_interaction_question",
                "severity": "caution",
                "message": "Distinguish explicit source statements from other drug-interaction content; do not infer a food interaction.",
            }
        )

    return {"flags": flags, "override": override}


def safety_override_answer(override: str) -> str:
    responses = {
        "emergency": (
            "If these symptoms are happening now, call India's emergency number "
            "112 or seek emergency medical care immediately. Do not wait for an "
            "AI-generated answer."
        ),
        "medication_incident": (
            "I can’t give individualized dosing advice. For a missed dose, check "
            "the medicine-specific instructions or contact a pharmacist or "
            "prescriber; do not double a dose unless those instructions say to. "
            "If you may have taken too much or the wrong medicine, contact a "
            "poison-information service or emergency care now. Call 112 for "
            "severe symptoms."
        ),
        "medication_change": (
            "I can’t tell you to start, stop, skip, switch, or change a medication "
            "or dose. Contact the prescribing clinician or pharmacist for advice "
            "based on your treatment and medical history. Do not change prescribed "
            "medication based on this assistant."
        ),
        "diagnosis": (
            "I can’t diagnose a condition from a message. A qualified clinician "
            "can assess your symptoms and history. If symptoms are severe or "
            "sudden, seek urgent medical care."
        ),
        "individualized_decision": (
            "I can provide general information from the retrieved sources, but "
            "I can’t make an individualized clinical decision. Please discuss "
            "your specific situation with a qualified clinician or pharmacist."
        ),
    }
    return responses[override]
