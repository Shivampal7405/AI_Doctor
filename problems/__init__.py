"""Extraction logic only. Nothing here knows about the web or the screen."""
from .extractor import Findings, extract_findings

__all__ = ["Findings", "extract_findings"]
