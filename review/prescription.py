"""What must be true before anything can be printed, and what the printed page says."""
from dataclasses import dataclass
from datetime import date
from html import escape

ADULT = 18


@dataclass(frozen=True)
class Visit:
    doctor: str
    registration: str
    patient: str
    age: float | None  # years
    weight: float | None  # kg
    note: str
    medicines: list[tuple[str, str]]  # (name, dose, frequency and duration)
    confirmed: bool  # the doctor ticked "I checked every medicine and dose"


def filled(rows) -> list[tuple[str, str]]:
    """Table rows as text, without the blank ones."""
    pairs = [tuple("" if v is None else str(v).strip() for v in row[:2]) for row in rows or []]
    return [p for p in pairs if any(p)]


def problems_with(visit: Visit) -> list[str]:
    """Why this cannot be approved. Empty list means it can."""
    reasons = []
    if not visit.note.strip():
        reasons.append("There is no note yet.")
    if "[CHECK" in visit.note:
        reasons.append("The note has [CHECK] lines. Correct them and remove the marker.")
    if not visit.doctor.strip() or not visit.registration.strip():
        reasons.append("Enter the doctor's name and registration number.")
    if not visit.patient.strip():
        reasons.append("Enter the patient's name.")
    if not visit.age or visit.age < 0:
        reasons.append("Enter the patient's age.")
    if any(not name or not dose for name, dose in visit.medicines):
        reasons.append("Every medicine needs both a name and a dose.")
    if visit.medicines and visit.age and visit.age < ADULT and not (visit.weight and visit.weight > 0):
        reasons.append("This is a child: record the weight before approving any medicine.")
    if visit.medicines and not visit.confirmed:
        reasons.append("Tick the box to confirm you checked every medicine and dose.")
    return reasons


def for_print(note: str) -> str:
    """The note without its medicine list (the table is what gets printed) and without empty sections."""
    kept, skipping = [], False
    for line in note.splitlines():
        if line.strip() == "Medicines:":
            skipping = True
            continue
        if skipping and line.startswith("    "):
            continue
        skipping = False
        if line.strip() not in ("", "Not discussed."):
            kept.append(line)
    # A heading is a line without indent; drop it when nothing is left under it.
    out = [line for line, after in zip(kept, [*kept[1:], ""]) if line.startswith(" ") or after.startswith(" ")]
    return "\n".join(out)


def render_page(visit: Visit, today: date) -> str:
    """Self-contained HTML. Everything typed or heard is escaped."""
    e = escape
    weight = f" &nbsp; Weight: {visit.weight:g} kg" if visit.weight else ""
    cell = "border:1px solid #444;padding:6px;text-align:left"
    rows = "".join(
        f"<tr><td style='{cell};text-transform:uppercase'>{e(name)}</td><td style='{cell}'>{e(dose)}</td></tr>"
        for name, dose in visit.medicines
    )
    table = (
        f"<table style='border-collapse:collapse;width:100%'><tr><th style='{cell}'>Medicine</th>"
        f"<th style='{cell}'>Dose, frequency, duration</th></tr>{rows}</table>"
        if rows else "<p>No medicines prescribed.</p>"
    )
    return (
        "<div class='rx' style='background:#fff;color:#000;padding:24px;font-family:sans-serif'>"
        f"<h2 style='color:#000;margin:0'>{e(visit.doctor)}</h2><div>Reg. no. {e(visit.registration)}</div><hr>"
        f"<div>Patient: <b>{e(visit.patient)}</b> &nbsp; Age: {visit.age:g} years{weight} &nbsp; "
        f"Date: {today:%d-%m-%Y}</div>"
        f"<h3 style='color:#000'>Rx</h3>{table}"
        f"<pre style='white-space:pre-wrap;font-family:inherit;color:#000;background:none'>"
        f"{e(for_print(visit.note))}</pre>"
        "<div style='margin-top:48px;text-align:right'>Signature: ______________</div></div>"
    )
