"""Production entry point:  gunicorn -w 4 'wsgi:app'  (from the backend/ directory, with src/ on PYTHONPATH)."""
from probsim.web import create_app

app = create_app()
