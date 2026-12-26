"""What the screen sections share."""
from dataclasses import dataclass

import gradio as gr

from .providers import Provider


@dataclass
class Screen:
    page: gr.Blocks
    providers: dict[str, Provider]
    consent: gr.Checkbox  # asked again for every patient
    transcript: gr.Textbox
    choice: gr.Radio
    process: gr.Button  # one button: every section listens to it
    note: gr.Textbox | None = None  # set by the SOAP section
    medicines: gr.Dataframe | None = None  # set by the drug section
