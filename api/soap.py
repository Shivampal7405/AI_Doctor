"""The screen section that shows the SOAP note."""
import gradio as gr

from llm import LLMError
from soap import SECTIONS, render, write_note

from .context import Screen

HEADERS = ["Note line", "Heard words", "Check"]
EMPTY = [[""] * len(HEADERS)]
LABELS = {key: label for _, subs in SECTIONS.values() for key, label in subs.items()}


def evidence(note) -> list[list[str]]:
    return [
        [f"{LABELS[key]}: {line.text}", line.quote, "ok" if line.verified else "⚠️ words not found, check"]
        for key, lines in note.items()
        for line in lines
    ] or EMPTY


def soap_panel(screen: Screen, write=write_note) -> None:
    """Adds the section below the transcript. Call inside a gr.Blocks."""
    providers, transcript, choice = screen.providers, screen.transcript, screen.choice

    async def make(text, name):
        p = providers[name]
        try:
            note = await write(text, p.api_key, p.model, url=p.url)
        except LLMError as error:
            return f"⚠️ {error}", "", EMPTY
        return "Draft ready. Read it and correct it before use.", render(note), evidence(note)

    gr.Markdown("## SOAP note")
    status = gr.Markdown()
    note_box = gr.Textbox(label="Draft note (you can edit it)", lines=18, max_lines=40, interactive=True, buttons=["copy"])
    with gr.Accordion("Where each line came from", open=False):
        table = gr.Dataframe(value=EMPTY, headers=HEADERS, interactive=False, wrap=True)

    screen.note = note_box
    screen.process.click(make, [transcript, choice], [status, note_box, table])
    # A note must never sit beside a different transcript.
    for source in (transcript, choice):
        source.change(lambda: ("", "", EMPTY), None, [status, note_box, table], queue=False)
