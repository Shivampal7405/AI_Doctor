"""Loads the formulary and uploaded files as passages."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
FORMULARY = "National Formulary of India 2011"
MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 200
SIZE, OVERLAP = 1200, 200


class DocumentError(Exception):
    """Message is safe to show to the user."""


@dataclass(frozen=True)
class Passage:
    id: str
    source: str
    page: int
    title: str  # drug name for formulary entries, file name for uploads
    text: str
    drug: str = ""  # lower-case drug name; empty for uploaded documents


def formulary(path: Path = DATA / "nfi.json") -> list[Passage]:
    passages = []
    for n, r in enumerate(json.loads(path.read_text(encoding="utf-8"))):
        parts = [r["name"]]
        if r.get("pregnancy"):
            parts.append(f"Pregnancy category {r['pregnancy']}.")
        for field in ("indications", "dose", "contraindications", "precautions", "availability"):
            if r.get(field):
                parts.append(f"{field.title()}: {r[field]}")
        passages.append(Passage(f"nfi{n}", FORMULARY, r["page"], r["name"], "\n".join(parts), r["name"].lower()))
    return passages


def chunks(text: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text).strip()
    out, start = [], 0
    while start < len(text):
        end = min(start + SIZE, len(text))
        if end < len(text):
            space = text.rfind(" ", start + SIZE // 2, end)
            end = space if space > 0 else end
        out.append(text[start:end].strip())
        start = end if end == len(text) else end - OVERLAP
    return out


def upload(path: str) -> list[Passage]:
    """Read a PDF or text file. The content decides the type, not only the extension."""
    file = Path(path)
    if file.stat().st_size > MAX_BYTES:
        raise DocumentError("The file is larger than 10 MB.")
    raw = file.read_bytes()
    try:
        if raw.startswith(b"%PDF"):
            from pypdf import PdfReader

            reader = PdfReader(file)
            if len(reader.pages) > MAX_PAGES:
                raise DocumentError(f"The PDF has more than {MAX_PAGES} pages.")
            pages = [page.extract_text() or "" for page in reader.pages]
        elif file.suffix.lower() in (".txt", ".md"):
            pages = [raw.decode("utf-8-sig")]
        else:
            raise DocumentError("Upload a PDF, TXT or MD file.")
    except DocumentError:
        raise
    except Exception as error:  # a damaged or encrypted file can fail in many ways
        raise DocumentError("The file could not be read.") from error
    found = [
        Passage(f"{file.stem}-{number}-{n}", f"Uploaded: {file.name}", number, file.name, part)
        for number, page in enumerate(pages, 1)
        for n, part in enumerate(chunks(page))
        if part
    ]
    if not found:
        raise DocumentError("No text found. Scanned pages are not supported.")
    return found
