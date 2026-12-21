"""Entry point: `make demo` / `uvicorn app.main:app`."""
from .api import create_app

app = create_app()
