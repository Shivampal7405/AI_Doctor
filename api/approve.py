"""The screen section where the doctor approves and prints."""
from datetime import datetime, timedelta, timezone

import gradio as gr

from review import Visit, problems_with, render_page
from review.prescription import filled

from .context import Screen

IST = timezone(timedelta(hours=5, minutes=30))  # the server may run in another time zone

# Prints exactly the approved preview, so nothing unapproved can reach paper.
PRINT_JS = """() => {
  const page = document.querySelector('#rx .rx');
  if (!page) { alert('Approve first. Any change cancels the approval.'); return; }
  const w = window.open('', '_blank');
  if (!w) { alert('Allow pop-ups to print.'); return; }
  w.document.write('<title>Prescription</title>' + page.outerHTML);
  w.document.close(); w.focus(); w.print();
}"""


def approve_panel(screen: Screen) -> None:
    gr.Markdown("## Approve and print")
    with gr.Row():
        doctor = gr.Textbox(label="Doctor's name")
        registration = gr.Textbox(label="Registration number")
    with gr.Row():
        patient = gr.Textbox(label="Patient's name")
        age = gr.Number(label="Age (years)", value=None, minimum=0)
        weight = gr.Number(label="Weight (kg)", value=None, minimum=0)
    confirmed = gr.Checkbox(label="I have checked every medicine and dose")
    with gr.Row():
        approve_button = gr.Button("Approve", variant="primary")
        print_button = gr.Button("Print")
        next_button = gr.Button("Next patient")
    status = gr.Markdown()
    preview = gr.HTML(elem_id="rx")
    saved = gr.BrowserState(["", ""])  # the doctor's details stay in this browser, not on the server

    def approve(doctor_, registration_, patient_, age_, weight_, note, rows, confirmed_):
        visit = Visit(doctor_, registration_, patient_, age_, weight_, note, filled(rows), confirmed_)
        reasons = problems_with(visit)
        if reasons:
            return "⚠️ **Not approved.**\n" + "\n".join(f"- {r}" for r in reasons), ""
        return "✅ Approved. Any change cancels this.", render_page(visit, datetime.now(IST).date())

    inputs = [doctor, registration, patient, age, weight, screen.note, screen.medicines, confirmed]
    approve_button.click(approve, inputs, [status, preview])
    print_button.click(None, js=PRINT_JS)

    for part in [*inputs, screen.transcript]:
        part.change(lambda: ("", ""), None, [status, preview], queue=False)
    # A tick belongs to the medicines that were on screen when it was made.
    for part in (screen.medicines, screen.transcript):
        part.change(lambda: False, None, confirmed, queue=False)

    next_button.click(lambda: ("", False, "", None, None), None,
                      [screen.transcript, screen.consent, patient, age, weight])
    for part in (doctor, registration):
        part.blur(lambda d, r: [d, r], [doctor, registration], saved)
    screen.page.load(lambda s: (s[0], s[1]), saved, [doctor, registration])
