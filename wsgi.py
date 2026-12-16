"""WSGI entry point for production servers:  gunicorn wsgi:app   |   waitress-serve wsgi:app"""
from canteeniq.app import create_app
app = create_app()
