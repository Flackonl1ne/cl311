"""CityLink 311: joins the five tools into one assistant.

Run from the project folder: python main.py messages.json for batch intake,
or python main.py --chat for a local conversation with follow-up questions.
Tickets are saved in data/tickets.json.
"""
from llm.details import extract_details
from llm.duplicates import find_duplicate
from llm.fact_check import check_reply
from llm.language import translate_inbound, translate_reply
from llm.privacy import redact
from llm.reply import fixed_reply, write_reply
from llm.sorter import sort_report
from llm.utils import load_data, save_data

import argparse
import re
import sys
from collections import Counter

import ollama

from llm.details import stated_landmark
from llm.language import detect_and_translate
from llm.privacy import EMAIL_PATTERN, PHONE_PATTERN
from llm.reply import (
    add_missing_note,
    fallback_reply,
    general_reply,
    location_is_missing,
    privacy_reply,
    recorded_policy,
    service_scope_reply,
)
from llm.special_cases import classify_message
from ticket_store import (
    duplicate_candidates,
    fill_missing_details,
    load_messages,
    load_tickets,
    new_ticket as new_sms_ticket,
    record_reply,
)


def find_ticket(tickets, ticket_id):
    found = None
    for ticket in tickets:
        if ticket["id"] == ticket_id:
            found = ticket
    return found


def new_ticket(tickets, text, language, sorted_report, details):
    ticket_number = len(tickets) + 1
    ticket = {
        "id": "T-" + str(ticket_number).zfill(4),
        "status": "open",
        "text": text,
        "language": language,
        "team": sorted_report["team"],
        "urgency": sorted_report["urgency"],
        "location": details["location"],
        "when": details["when"],
        "crew_needs": details["crew_needs"],
        "report_count": 1,
        "related_reports": [],
    }
    return ticket


def checked_reply(ticket, already_reported):
    """Writes a reply and fact checks it. Tries once more, then uses the fixed reply."""
    reply = write_reply(ticket, already_reported)
    result = check_reply(reply, ticket)
    if not result["supported"]:
        unsupported = []
        for claim in result["claims"]:
            if claim["source"] is None:
                unsupported.append(claim["claim"])
        reply = write_reply(ticket, already_reported, unsupported)
        result = check_reply(reply, ticket)
        if not result["supported"]:
            reply = fixed_reply(ticket)
    return reply


def resident_confirms(inbound):
    """Shows the resident their message in their own language and asks if it is right. English skips this."""
    confirmed = True
    if inbound["back_translation"] is not None:
        print('Is this your message? "' + inbound["back_translation"] + '" (y/n)')
        answer = input("> ").strip().lower()
        confirmed = answer in ("y", "yes")
    return confirmed


def handle_report(inbound):
    """Runs one report through every tool. The ticket is saved only if every step works."""
    # Step 1: understand the report
    redacted = redact(inbound["english"])
    text = redacted["redacted_text"]
    sorted_report = sort_report(text)
    details = extract_details(text)

    # Step 2: make a new ticket, or add the report to an open ticket
    tickets = load_data("tickets.json")
    duplicate = find_duplicate(text, sorted_report["team"], details["location"], tickets)
    duplicate_of = duplicate["duplicate_of"]
    if duplicate_of:
        ticket = find_ticket(tickets, duplicate_of)
        ticket["report_count"] += 1
        ticket["related_reports"].append(text)
    else:
        ticket = new_ticket(tickets, text, inbound["language"], sorted_report, details)
        tickets.append(ticket)

    # Step 3: write the reply in the resident's language
    reply = checked_reply(ticket, duplicate_of is not None)
    translated = translate_reply(reply, inbound["language"])

    # Step 4: save, now that every step has worked
    save_data("tickets.json", tickets)
    print(f"[{ticket['id']} | {ticket['team']} | {ticket['urgency']} | {ticket['location']}]")
    return translated["translated_reply"]


def run(message):
    try:
        inbound = translate_inbound(message)
        if resident_confirms(inbound):
            print(handle_report(inbound))
        else:
            print("Please type your message again.")
    except NotImplementedError as error:
        print("Not ready yet:", error)
    except (ValueError, ConnectionError) as error:
        print("Sorry, we couldn't process this. Please try again.", error)


# Phase 2 JSON processing. The starter console helpers above remain intact.
CONTACT_DETAILS = re.compile(
    rf"{EMAIL_PATTERN}|{PHONE_PATTERN}|(?<!\d)(?:\+1[ .-]?)?[2-9]\d{{9}}(?!\d)"
)
TICKET_ID = re.compile(r"(?<![A-Za-z0-9])T-[0-9]+(?![0-9])")
REDACTION_MARKER = re.compile(r"\[(?:NAME|PHONE|EMAIL)\]", re.I)


def translate_message(message):
    """Reuse the Phase 1 translator without the interactive back-translation."""
    if not message.strip():
        return {"language": "English", "english": ""}
    language, english = detect_and_translate(message)
    return {"language": language, "english": english}


def _model_step(label, operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except (ValueError, ConnectionError, TimeoutError, ollama.ResponseError):
        # Diagnostics are for the operator and must not quote resident data.
        print(f"{label} unavailable; continuing with the information available.", file=sys.stderr)
        return None


def _translate_and_verify(reply, language, translator=None):
    translator = translator or translate_reply
    # The translation module can fall back to a syntactically valid answer after
    # retries. Check ticket IDs, policy numbers and obvious contact details again.
    numbers = Counter(re.findall(r"[0-9]+", reply))
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", reply)
    for _ in range(3):
        try:
            local = " ".join(translator(reply, language)["translated_reply"].split())
        except ValueError:
            continue
        if (not local or Counter(re.findall(r"[0-9]+", local)) != numbers
                or re.findall(r"\b\d{4}-\d{2}-\d{2}\b", local) != dates
                or TICKET_ID.findall(local) != TICKET_ID.findall(reply)
                or any(url not in local for url in re.findall(r"tacoma\.gov/[0-9]+", reply))
                or CONTACT_DETAILS.search(local) or REDACTION_MARKER.search(local)
                or (not language.lower().startswith("en") and local == reply)):
            continue
        return local
    raise ValueError("The translated reply did not preserve the verified content.")


def _prepare_city_ticket(tickets, text):
    routed = _model_step("Department routing", sort_report, text) or {}
    details = _model_step("Problem details", extract_details, text) or {}
    if location_is_missing(details.get("location")):
        details["location"] = stated_landmark(text)

    duplicate_id = None
    if routed.get("team") and details["location"]:
        selection = _model_step(
            "Duplicate matching", find_duplicate, text, routed["team"],
            details["location"], duplicate_candidates(tickets),
        )
        if selection:
            duplicate_id = selection["duplicate_of"]

    if duplicate_id is not None:
        ticket = find_ticket(tickets, duplicate_id)
        if ticket is not None:
            return fill_missing_details(ticket, details), True
    return new_sms_ticket(tickets, routed.get("team"), details), False


def _reply_for(ticket, text, kind, missing, already_reported, reported_at):
    first_report = ticket["reports"][0] if already_reported else {}
    # Deliberately pass a small view; no stored SMS, sender, or phone location
    # can be copied into a model prompt by any reply branch.
    view = {
        "id": ticket["id"],
        "team": ticket["team"],
        "location": ticket["location"],
        "text": text,
        "crew_needs": ticket.get("crew_needs"),
        "recorded_policy": recorded_policy(ticket["team"], first_report.get("reply")),
        "opened_at": first_report.get("time"),
        "reported_at": reported_at,
    }
    if kind == "private_data_request":
        return privacy_reply(view)
    if kind in ("out_of_scope", "city_question"):
        reply = _model_step("City information reply", general_reply, view,
                            city_question=kind == "city_question")
        return reply or service_scope_reply(view, out_of_scope=kind == "out_of_scope")
    if kind is None:
        return service_scope_reply(view)
    reply = _model_step("Service reply", write_reply, view, already_reported)
    reply = reply or fallback_reply(view, already_reported)
    if view["team"] is None and "problem" not in missing:
        missing = [*missing, "problem"]
    return add_missing_note(reply, view, missing)


def prepare_message(sms, inbound_translator=None):
    """Translate and redact once, before any downstream tool sees the message."""
    inbound = _model_step("Incoming translation", inbound_translator or translate_message,
                          sms["message"])
    text = ""
    classification = None
    if inbound is not None:
        english = inbound["english"]
        redacted = (
            _model_step("Privacy redaction", redact, english)
            if english else {"redacted_text": ""}
        )
        if redacted is not None:
            text = CONTACT_DETAILS.sub("[CONTACT]", redacted["redacted_text"])
            classification = _model_step("Message classification", classify_message, text)
    classification = classification or {"kind": None, "missing": []}
    return inbound, text, classification


def process_message(sms, tickets, prepared=None, translator=None):
    """Shared intake for batch and chat; also return the saved ticket and intent."""
    inbound, text, classification = prepared if prepared is not None else prepare_message(sms)
    kind = classification["kind"]

    if kind == "city_problem":
        ticket, already_reported = _prepare_city_ticket(tickets, text)
    else:
        ticket, already_reported = new_sms_ticket(tickets, None, {}), False

    english = _reply_for(ticket, text, kind, classification["missing"],
                         already_reported, sms["time"])
    language = inbound["language"] if inbound else "English"
    reply = _model_step("Reply translation", _translate_and_verify, english, language,
                        translator=translator) or english
    record_reply(tickets, ticket, sms, reply)
    return reply, find_ticket(tickets, ticket["id"]), classification, text


def handle_message(sms, tickets):
    return process_message(sms, tickets)[0]


def run_batch():
    """Run Phase 2 in the order supplied by the SMS file."""
    parser = argparse.ArgumentParser(description="Process a JSON file of Tacoma 311 SMS reports.")
    parser.add_argument("messages", help="Path to the input JSON array.")
    args = parser.parse_args()
    try:
        messages = load_messages(args.messages)
        tickets = load_tickets()
        for sms in messages:
            print(handle_message(sms, tickets), flush=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"CityLink311: {error}\n")


def run_chat():
    from datetime import datetime
    from conversation import ConversationAssistant

    parser = argparse.ArgumentParser(description="Chat locally with CityLink311.")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--sender", default="local-resident", help="Local conversation identity.")
    args = parser.parse_args()
    assistant = ConversationAssistant(pipeline=sys.modules[__name__])
    print("CityLink311. /new starts another report; /quit exits.")
    print("Conversation context lasts for this session. Tickets are saved locally.")
    while True:
        try:
            message = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() == "/quit":
            break
        if message.lower() == "/new":
            assistant.reset(args.sender)
            print("Ready for a new report.")
            continue
        if not message:
            continue
        sms = {"time": datetime.now().astimezone().isoformat(timespec="minutes"),
               "sender": args.sender, "location": None, "message": message}
        try:
            print(assistant.handle_message(sms), flush=True)
        except (OSError, ValueError, ConnectionError, TimeoutError, ollama.ResponseError):
            print("Could not complete this turn. Please try again.")


def create_web_server(host="127.0.0.1", port=8000):
    """Serve the existing page and one shared, resettable local demo store."""
    import copy
    import json
    from datetime import datetime
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path
    from threading import Lock
    from uuid import uuid4

    import httpx

    from conversation import ConversationAssistant
    from ticket_store import save_tickets

    root = Path(__file__).resolve().parent
    samples = json.loads((root / "data" / "sample_tickets.json").read_text(encoding="utf-8"))
    assistant = ConversationAssistant(tickets=copy.deepcopy(samples), pipeline=sys.modules[__name__])
    lock = Lock()
    session = None

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def current_session(self):
            if session is None or self.headers.get("X-Demo-Session") != session:
                self.respond(409, {"error": "This demo was reset in another page. Reload to start again."})
                return False
            return True

        def do_GET(self):
            if self.path in ("/", "/frontend/index.html"):
                body = (root / "frontend" / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/tickets":
                with lock:
                    if self.current_session():
                        self.respond(200, {"tickets": assistant.tickets})
            else:
                self.respond(404, {"error": "Not found."})

        def do_POST(self):
            nonlocal session
            # Only the locally served page may mutate this demo's ticket store.
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                self.respond(403, {"error": "Open this page from the local CityLink311 server."})
                return
            if self.path not in ("/api/session", "/api/chat", "/api/new"):
                self.respond(404, {"error": "Not found."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("Request body must be 1–16384 bytes.")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object.")
                if self.path != "/api/session":
                    sender = data.get("sender")
                    if not isinstance(sender, str) or not 0 < len(sender.strip()) <= 100:
                        raise ValueError("Enter a sender of 1–100 characters.")
                    if self.path == "/api/chat":
                        message = data.get("message")
                        if not isinstance(message, str) or not 0 < len(message.strip()) <= 4000:
                            raise ValueError("Enter a message of 1–4000 characters.")
            except (ValueError, UnicodeDecodeError) as error:
                self.respond(400, {"error": str(error) if not isinstance(error, json.JSONDecodeError)
                                   else "Invalid JSON."})
                return

            with lock:
                if self.path != "/api/session" and not self.current_session():
                    return
                try:
                    if self.path == "/api/session":
                        tickets = copy.deepcopy(samples)
                        save_tickets(tickets)
                        assistant.tickets[:] = tickets
                        assistant.pending.clear()
                        assistant.last_ticket_id = None
                        session = uuid4().hex
                        self.respond(200, {"session": session, "tickets": assistant.tickets})
                    elif self.path == "/api/new":
                        assistant.reset(sender)
                        self.respond(200, {"ok": True})
                    else:
                        # Do not present a disconnected fallback as a successful LLM turn.
                        try:
                            ollama.Client(timeout=5).show("llama3.2")
                        except (ConnectionError, ollama.ResponseError, httpx.HTTPError):
                            self.respond(503, {"error": "The language model is unavailable. Start Ollama and install llama3.2, then retry."})
                            return
                        sms = {"time": datetime.now().astimezone().isoformat(timespec="seconds"),
                               "sender": sender, "location": None, "message": message}
                        reply = assistant.handle_message(sms)
                        self.respond(200, {"reply": reply, "ticket_id": assistant.last_ticket_id,
                                           "pending": assistant.pending.get(sender),
                                           "tickets": assistant.tickets})
                except OSError:
                    self.respond(500, {"error": "Could not save the ticket. Check the local ticket file and retry."})
                except (ValueError, ConnectionError, TimeoutError, ollama.ResponseError, httpx.HTTPError):
                    self.respond(502, {"error": "Could not complete this conversation turn. Please retry."})

        def log_message(self, format, *args):
            # Log route/status only, never resident text or sender details.
            print("CityLink311:", format % args, file=sys.stderr)

    return ThreadingHTTPServer((host, port), Handler)


def run_web():
    parser = argparse.ArgumentParser(description="Run the integrated local CityLink311 demo.")
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = create_web_server(port=args.port)
    print(f"CityLink311: http://127.0.0.1:{server.server_port}", flush=True)
    print("Opening or reloading the page resets the shared demo to sample tickets.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    if "--web" in sys.argv[1:]:
        return run_web()
    return run_chat() if "--chat" in sys.argv[1:] else run_batch()


if __name__ == "__main__":
    # Windows shells may otherwise use a legacy encoding when output is redirected.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
