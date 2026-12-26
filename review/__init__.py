"""Doctor approval and the printed page. No web or UI imports."""
from .prescription import Visit, problems_with, render_page

__all__ = ["Visit", "problems_with", "render_page"]
