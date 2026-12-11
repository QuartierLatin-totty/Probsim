"""HTTP layer (Flask). Thin: parse JSON, call the service, map errors."""
from .app import create_app

__all__ = ["create_app"]
