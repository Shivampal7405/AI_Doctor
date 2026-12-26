"""Run with: python main.py"""
import logging
import os
import secrets

# A medical app should not send usage data to third parties. Must be set before gradio is imported.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import uvicorn
from fastapi import FastAPI

from api.approve import approve_panel
from api.drugs import drug_panel
from api.problems import problem_panel
from api.soap import soap_panel
from api.transcript import build_screen, router
from config import load_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

settings = load_settings()
app = FastAPI(title="OPD Scribe", docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(router)


def check_access(_username: str, password: str) -> bool:
    return secrets.compare_digest(password.encode(), settings.access_code.encode())


app = gr.mount_gradio_app(
    app,
    build_screen(settings, panels=[problem_panel, soap_panel, drug_panel, approve_panel]),
    path="",
    auth=check_access if settings.access_code else None,
    auth_message="Type any username. The password is the access code.",
)

if __name__ == "__main__":
    uvicorn.run(app, host=settings.host, port=settings.port)
