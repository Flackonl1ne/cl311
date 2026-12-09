"""Read SMS input and persist reports and conversational follow-ups atomically."""
import json
import os
import re
import tempfile
from pathlib import Path

from llm.utils import DATA_FOLDER

TICKETS_PATH = DATA_FOLDER / "tickets.json"
SMS_FIELDS = ("time", "sender", "location", "message")
DETAIL_FIELDS = ("location", "when", "crew_needs")


def load_messages(path):
    """Validate the whole input before changing the ticket file."""
    messages = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(messages, list):
        raise ValueError("Expected a JSON array of SMS messages.")
    for index, sms in enumerate(messages, start=1):
        if not isinstance(sms, dict) or any(key not in sms for key in SMS_FIELDS):
            raise ValueError(f"SMS {index} must have time, sender, location and message.")
        for key in ("time", "sender", "message"):
            if not isinstance(sms[key], str):
                raise ValueError(f"SMS {index}: {key} must be a string.")
        phone_location = sms["location"]
        if phone_location is not None:
            keys = ("latitude", "longitude", "accuracy_m")
            if not isinstance(phone_location, dict) or any(
                type(phone_location.get(key)) not in (int, float) for key in keys
            ):
                raise ValueError(f"SMS {index}: expected a phone location or null.")
    return messages


def load_tickets():
    if not TICKETS_PATH.exists():
        return []
    tickets = json.loads(TICKETS_PATH.read_text(encoding="utf-8-sig"))
    if not isinstance(tickets, list):
        raise ValueError("tickets.json must contain a JSON array.")
    seen = set()
    for ticket in tickets:
        ticket_id = ticket.get("id") if isinstance(ticket, dict) else None
        if not isinstance(ticket_id, str) or ticket_id in seen:
            raise ValueError("tickets.json contains a missing or duplicate ticket ID.")
        seen.add(ticket_id)
        if "reports" in ticket and not isinstance(ticket["reports"], list):
            raise ValueError(f"{ticket_id}: reports must be a JSON array.")
    return tickets


def new_ticket(tickets, team, details):
    numbers = (
        int(ticket["id"][2:]) for ticket in tickets
        if re.fullmatch(r"T-[0-9]+", ticket["id"])
    )
    number = max(numbers, default=0) + 1
    return {
        "id": f"T-{number:04d}",
        "team": team,
        **{key: details.get(key) for key in DETAIL_FIELDS},
        "report_count": 0,
        "reports": [],
    }


def duplicate_candidates(tickets):
    """Give the matcher problem summaries, never the raw reports or senders."""
    return [
        {
            "id": ticket["id"],
            "status": ticket.get("status", "open"),
            "team": ticket.get("team"),
            "location": ticket.get("location"),
            "text": ticket.get("crew_needs"),
        }
        for ticket in tickets
        # Old CLI tickets have no recoverable original SMS records. Preserve them
        # as-is instead of adding reports to an incomplete history.
        if ticket.get("reports") and ticket.get("crew_needs")
    ]


def fill_missing_details(ticket, details):
    merged = dict(ticket)
    for key in DETAIL_FIELDS:
        if merged.get(key) is None:
            merged[key] = details.get(key)
    return merged


def record_reply(tickets, ticket, sms, reply):
    """Keep the input fields exactly as received and store the reply as sent."""
    report = {key: sms[key] for key in SMS_FIELDS}
    reports = [*ticket["reports"], {**report, "reply": reply}]
    updated = {**ticket, "reports": reports, "report_count": len(reports)}
    next_tickets = list(tickets)
    for index, existing in enumerate(next_tickets):
        if existing["id"] == ticket["id"]:
            next_tickets[index] = updated
            break
    else:
        next_tickets.append(updated)
    save_tickets(next_tickets)
    tickets[:] = next_tickets


def save_tickets(tickets):
    """Replace the old file only after writing the complete JSON to disk."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=TICKETS_PATH.parent,
            prefix=".tickets-", suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(tickets, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(TICKETS_PATH)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def record_follow_up(tickets, ticket, report_index, sms, reply):
    """Attach a conversation turn to its original report without counting a new report."""
    reports = list(ticket["reports"])
    original = reports[report_index]
    if original["sender"] != sms["sender"]:
        raise ValueError("A follow-up must belong to the original sender.")
    reports[report_index] = {
        **original,
        "follow_ups": [*original.get("follow_ups", []),
                       {**{key: sms[key] for key in SMS_FIELDS}, "reply": reply}],
    }
    updated = {**ticket, "reports": reports, "report_count": len(reports)}
    next_tickets = list(tickets)
    for index, existing in enumerate(next_tickets):
        if existing["id"] == updated["id"]:
            next_tickets[index] = updated
            break
    else:
        raise ValueError("The conversation ticket no longer exists.")
    save_tickets(next_tickets)
    tickets[:] = next_tickets
    return updated
