"""Builds data/nfi.json from the National Formulary of India 2011 PDF. Run once:

    pip install pypdf
    python -m rag.ingest path/to/nfi2011.pdf
"""
import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "nfi.json"
FIELDS = {
    "Indications": "indications",
    "Availability": "availability",
    "Dose": "dose",
    "Contraindications": "contraindications",
    "Precautions": "precautions",
    "Adverse Effects": "adverse_effects",
    "Storage": "storage",
}
HEADING = re.compile(rf"^({'|'.join(FIELDS)})\b\s*(.*)")
PAGE_HEADER = re.compile(r"^(\d+\s*NFI-2011|NFI-2011\s*\d+)\s*$")
BEFORE_NAME = re.compile(r"^(Pregnancy|Schedule|CAUTION|\(|Category)", re.I)


def _clean(text: str) -> str:
    # Rejoin words the PDF hyphenated across lines ("dysmenor- rhoeal").
    return re.sub(r"(?<=[a-z])- (?=[a-z])", "", text).strip()[:2000]


def split(pages: list[str]) -> list[dict]:
    """Each entry is: name, pregnancy category, schedule, then the headed sections."""
    lines = []  # (pdf page number, text)
    for number, page in enumerate(pages, 1):
        rows = [r.strip() for r in page.splitlines() if r.strip()]
        if rows and PAGE_HEADER.match(rows[0]):
            rows = rows[2:]  # page number and chapter title
        lines += [(number, r) for r in rows]

    starts = []  # (line index of the name, line index of "Indications")
    for i, (_, line) in enumerate(lines):
        if line.startswith("Indications"):
            j = i - 1
            while j > 0 and i - j < 8 and BEFORE_NAME.match(lines[j][1]):
                j -= 1
            starts.append((j, i))

    records = []
    for n, (name_at, body_at) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        name = re.sub(r"\(Refer[^)]*\)", "", lines[name_at][1].replace("*", "")).strip()
        header = " ".join(text for _, text in lines[name_at + 1:body_at])
        category = re.search(r"Category\s*-?\s*([ABCDX])\b", header)
        record = {"name": name, "page": lines[name_at][0], "pregnancy": category[1] if category else ""}
        current = None
        for _, text in lines[body_at:end]:
            found = HEADING.match(text)
            if found and FIELDS[found[1]] not in record:
                current = FIELDS[found[1]]
                record[current] = found[2]
            elif current:
                record[current] += " " + text
        # A real entry has a short name and a dose. Anything else is a parsing slip.
        if 2 < len(name) <= 80 and name[0].isalpha() and record.get("dose"):
            record.pop("storage", None)
            record.pop("adverse_effects", None)
            records.append({k: _clean(v) if isinstance(v, str) else v for k, v in record.items()})
    return records


def main(pdf: str) -> None:
    from pypdf import PdfReader  # only needed to rebuild the data

    records = split([page.extract_text() or "" for page in PdfReader(pdf).pages])
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(records)} entries -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
