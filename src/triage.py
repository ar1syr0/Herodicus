# Defer annotation evaluation so "str | None" works cleanly on Python 3.9
from __future__ import annotations

# Import re for fast, deterministic regular-expression keyword matching
import re
# Import dataclass to hold structured triage results cleanly
from dataclasses import dataclass


# Define a structured container returned by the deterministic safety gate
@dataclass
class TriageResult:
    # True if a life-threatening red flag matched, False otherwise
    is_emergency: bool
    # Name of the matched emergency category (e.g., "choking"), or None
    category: str | None
    # High-visibility emergency header string, or None for routine queries
    banner: str | None
    # Hard-coded immediate action steps returned with zero LLM latency
    immediate_steps: list[str]


# Ordered list of (category_name, compiled_regex_pattern, verified_immediate_steps)
RED_FLAG_RULES: list[tuple[str, re.Pattern[str], list[str]]] = [
    (
        # Match cardiac arrest or unconsciousness cues (case-insensitive)
        "cardiac_arrest_or_unconscious",
        re.compile(r"\b(unconscious|unresponsive|not breathing|stopped breathing|no pulse|collapsed)\b", re.I),
        [
            "Call 999 (or local emergency services) immediately and put the phone on speaker.",
            "Ask someone nearby to fetch the nearest AED (defibrillator).",
            "If the person is not breathing normally, start chest compressions immediately.",
        ],
    ),
    (
        # Match potential heart attack / chest pain cues
        "chest_pain",
        re.compile(r"\b(chest pain|crushing chest|heart attack|tightness in chest)\b", re.I),
        [
            "Call 999 immediately.",
            "Have the person sit comfortably and rest; loosen tight clothing.",
            "Stay with them and monitor breathing until help arrives.",
        ],
    ),
    (
        # Match severe or uncontrolled bleeding cues
        "severe_bleeding",
        re.compile(r"\b(severe bleeding|bleeding out|spurting blood|arterial|won'?t stop bleeding)\b", re.I),
        [
            "Call 999 immediately.",
            "Apply firm, direct pressure with a clean cloth or sterile dressing.",
            "Maintain continuous pressure; do not remove embedded objects.",
        ],
    ),
    (
        # Match airway obstruction / choking cues
        "choking",
        re.compile(r"\b(choking|can'?t breathe|cannot breathe|airway blocked)\b", re.I),
        [
            "If they can cough and speak, encourage them to keep coughing.",
            "If unable to cough, speak, or breathe, call 999 and follow trained back-blow/abdominal protocols.",
        ],
    ),
    (
        # Match severe allergic reaction / anaphylaxis cues
        "anaphylaxis",
        re.compile(r"\b(anaphylaxis|throat swelling|tongue swelling|epipen|severe allergic)\b", re.I),
        [
            "Call 999 immediately.",
            "Use an adrenaline auto-injector (EpiPen) if available and trained.",
            "Keep the person in a comfortable position suited to their breathing.",
        ],
    ),
    (
        # Match stroke / FAST symptom cues
        "stroke_fast",
        re.compile(r"\b(stroke|face drooping|slurred speech|arm weakness|fast test)\b", re.I),
        [
            "Call 999 immediately and note when symptoms started.",
            "Keep the person safe and do not give food, drink, or medication.",
        ],
    ),
]


# Run deterministic regex triage before any embedding or LLM call executes
def run_deterministic_triage(query: str) -> TriageResult:
    # Iterate through red-flag rules in priority order
    for category, pattern, steps in RED_FLAG_RULES:
        # Check whether the current emergency regex appears in the user's message
        if pattern.search(query):
            # Return immediately with emergency flag and hard-coded critical steps
            return TriageResult(
                is_emergency=True,
                category=category,
                banner="EMERGENCY — CALL 999 IMMEDIATELY",
                immediate_steps=steps,
            )
    # Return non-emergency result so the query proceeds to the RAG pipeline
    return TriageResult(False, None, None, [])