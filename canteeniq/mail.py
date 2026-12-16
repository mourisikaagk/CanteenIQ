"""Tiny SMTP sender used only for password-reset links. Configure with environment variables:
CANTEENIQ_SMTP_HOST, CANTEENIQ_SMTP_PORT (587), CANTEENIQ_SMTP_USER, CANTEENIQ_SMTP_PASSWORD,
CANTEENIQ_SMTP_FROM, CANTEENIQ_SMTP_TLS (1 = STARTTLS, default)."""
import os
import smtplib
from email.message import EmailMessage


def configured():
    return bool(os.environ.get("CANTEENIQ_SMTP_HOST") and os.environ.get("CANTEENIQ_SMTP_FROM"))


def send_email(to, subject, body):
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = os.environ["CANTEENIQ_SMTP_FROM"], to, subject
    msg.set_content(body)
    with smtplib.SMTP(os.environ["CANTEENIQ_SMTP_HOST"], int(os.environ.get("CANTEENIQ_SMTP_PORT", "587")), timeout=15) as s:
        if os.environ.get("CANTEENIQ_SMTP_TLS", "1") == "1":
            s.starttls()
        if os.environ.get("CANTEENIQ_SMTP_USER"):
            s.login(os.environ["CANTEENIQ_SMTP_USER"], os.environ.get("CANTEENIQ_SMTP_PASSWORD", ""))
        s.send_message(msg)
