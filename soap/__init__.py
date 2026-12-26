"""SOAP note logic only. Nothing here knows about the web or the screen."""
from .writer import SECTIONS, Line, render, write_note

__all__ = ["SECTIONS", "Line", "render", "write_note"]
