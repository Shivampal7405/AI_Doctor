"""The screen section that shows what was found in the consultation."""
import gradio as gr

from llm import LLMError
from problems import extract_findings

from .context import Screen

# section -> (title, {field: column header}). Warnings come first so they are seen first.
SECTIONS = {
    "warnings": ("⚠️ Warning signs", {"text": "Sign", "urgency": "Urgency", "source": "From"}),
    "problems": ("Patient's problems", {"name": "Problem", "kind": "Type", "duration": "Duration"}),
    "tests": ("Tests and reports", {"name": "Test", "status": "Status", "result": "Result"}),
    "instructions": ("Doctor's instructions", {"text": "Instruction"}),
}


def headers(fields: dict) -> list[str]:
    return [*fields.values(), "Heard words", "Check"]


def empty(fields: dict) -> list[list[str]]:
    return [[""] * len(headers(fields))]


def rows(items, fields: dict) -> list[list[str]]:
    return [
        [*(i.values[f] for f in fields), i.values["quote"], "ok" if i.verified else "⚠️ words not found, check"]
        for i in items
    ] or empty(fields)


def problem_panel(screen: Screen, extract=extract_findings) -> None:
    """Adds the section below the transcript. Call inside a gr.Blocks."""
    providers, transcript, choice = screen.providers, screen.transcript, screen.choice
    blank = [empty(fields) for _, fields in SECTIONS.values()]

    async def find(text, name):
        p = providers[name]
        try:
            found = await extract(text, p.api_key, p.model, url=p.url)
        except LLMError as error:
            return [f"⚠️ {error}", *[gr.update(value=b, visible=False) for b in blank]]
        counts = ", ".join(f"{len(getattr(found, name))} {name}" for name in SECTIONS)
        # Empty tables are hidden; the counts above still say that nothing was found.
        tables = [gr.update(value=rows(getattr(found, name), fields), visible=bool(getattr(found, name)))
                  for name, (_, fields) in SECTIONS.items()]
        return [f"Found {counts}. Check them against the conversation.", *tables]

    status = gr.Markdown()
    tables = []
    for name, (title, fields) in SECTIONS.items():
        if name == "warnings":
            gr.Markdown("Warning signs can be missed. None listed does not mean the patient is safe.")
        tables.append(gr.Dataframe(value=empty(fields), headers=headers(fields), label=title, show_label=True,
                                   visible=False, interactive=False, wrap=True))

    screen.process.click(find, [transcript, choice], [status, *tables])
    # Old results must never sit beside a different transcript.
    for source in (transcript, choice):
        source.change(lambda: ["", *[gr.update(value=b, visible=False) for b in blank]], None, [status, *tables],
                      queue=False)
