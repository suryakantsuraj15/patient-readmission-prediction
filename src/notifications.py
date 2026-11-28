"""
Notification and Patient Reminder Dispatcher.
Supports configurable SMS / WhatsApp dispatch via Twilio with automatic
fallback to zero-cost, persistent In-App reminders stored in SQLite.
"""
import logging
from typing import Dict, Any, Optional
from datetime import datetime

from src.config import (
    TWILIO_ACCOUNT_SID,
    TWILIO_AUTH_TOKEN,
    TWILIO_PHONE_NUMBER,
    WHATSAPP_ENABLED,
)
from src.database.connection import get_db_context

logger = logging.getLogger(__name__)


def is_external_sms_configured() -> bool:
    """Checks if external SMS provider credentials are configured in environment."""
    return bool(TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN and TWILIO_PHONE_NUMBER)


def send_patient_reminder(
    patient_id: int,
    reminder_type: str,
    due_date: str,
    message_text: str,
    contact_number: Optional[str] = None,
    preferred_channel: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Dispatches a reminder to the patient.
    If SMS/WhatsApp credentials are configured and a phone number is present,
    dispatches via external API.
    Otherwise, seamlessly delivers as a persistent In-App reminder in SQLite.
    """
    channel = "In-App"
    delivery_status = "Delivered"
    external_error = None

    # Determine desired channel
    can_send_external = is_external_sms_configured() and bool(contact_number)
    
    if can_send_external:
        target_channel = "WhatsApp" if WHATSAPP_ENABLED or preferred_channel == "WhatsApp" else "SMS"
        try:
            from twilio.rest import Client
            client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            
            from_addr = f"whatsapp:{TWILIO_PHONE_NUMBER}" if target_channel == "WhatsApp" else TWILIO_PHONE_NUMBER
            to_addr = f"whatsapp:{contact_number}" if target_channel == "WhatsApp" else contact_number
            
            client.messages.create(
                body=message_text,
                from_=from_addr,
                to=to_addr
            )
            channel = target_channel
            delivery_status = "Sent"
            logger.info("Dispatched %s reminder to patient %s", channel, patient_id)
        except Exception as exc:
            external_error = str(exc)
            logger.warning("External dispatch failed (%s), falling back to In-App notification: %s", target_channel, exc)
            channel = "In-App"
            delivery_status = "Delivered"

    # Persist the reminder in SQLite database
    reminder_id = None
    try:
        with get_db_context(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO reminders (patient_id, reminder_type, due_date, channel, delivery_status, message_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (patient_id, reminder_type, due_date, channel, delivery_status, message_text)
            )
            reminder_id = cursor.lastrowid
    except Exception as exc:
        logger.error("Failed to store reminder in SQLite: %s", exc)

    return {
        "success": True,
        "reminder_id": reminder_id,
        "channel": channel,
        "delivery_status": delivery_status,
        "message": message_text,
        "external_error": external_error,
    }
