"""Session-local multi-turn intake. Raw SMS records stay in the ticket store."""
from llm.follow_up import chat_inbound, chat_reply, is_follow_up, missing_details
from llm.special_cases import requests_private_data
from ticket_store import load_tickets, record_follow_up


class ConversationAssistant:
    def __init__(self, tickets=None, pipeline=None):
        if pipeline is None:
            import main as pipeline
        self.pipeline = pipeline
        self.tickets = load_tickets() if tickets is None else tickets
        self.pending = {}
        self.last_ticket_id = None

    def reset(self, sender):
        self.pending.pop(sender, None)

    def _missing(self, ticket, classification):
        missing = list(classification["missing"])
        if self.pipeline.location_is_missing(ticket.get("location")):
            missing.insert(0, "location")
        if ticket.get("team") is None and "problem" not in missing:
            missing.append("problem")
        return missing

    def _remember(self, sender, ticket, report_index, text, classification):
        missing = self._missing(ticket, classification)
        if missing:
            self.pending[sender] = {"ticket_id": ticket["id"], "report_index": report_index,
                                    "text": text, "missing": missing}
        else:
            self.reset(sender)

    def handle_message(self, sms):
        p = self.pipeline
        prepared = p.prepare_message(sms, inbound_translator=chat_inbound)
        inbound, text, classification = prepared
        if not inbound or not text.strip() or classification["kind"] is None:
            raise ValueError("Could not safely understand this message; please retry.")
        if classification["kind"] == "city_problem":
            missing = p._model_step("Essential details", missing_details, text)
            if missing is None:
                raise ValueError("Could not determine which details are needed; please retry.")
            classification = {**classification, "missing": missing}
            prepared = inbound, text, classification
        state = self.pending.get(sms["sender"])
        ticket = p.find_ticket(self.tickets, state["ticket_id"]) if state else None
        # Private-data requests are never allowed to enter the continuation path.
        if (state and ticket and text and classification["kind"] != "private_data_request"
                and not requests_private_data(text)):
            decision = p._model_step("Conversation matching", is_follow_up,
                                     text, state["text"], state["missing"])
            if decision is None:
                raise ValueError("Could not determine whether this is a follow-up; please retry.")
            if decision:
                return self._supplement(sms, inbound, text, ticket, state)

        reply, ticket, classification, text = p.process_message(
            sms, self.tickets, prepared=prepared, translator=chat_reply,
        )
        if classification["kind"] == "city_problem":
            self._remember(sms["sender"], ticket, len(ticket["reports"]) - 1,
                           text, classification)
        self.last_ticket_id = ticket["id"]
        # An unrelated question or refusal does not discard the pending report.
        return reply

    def _supplement(self, sms, inbound, text, ticket, state):
        p = self.pipeline
        combined = state["text"] + "\nAdditional information: " + text
        classification = p._model_step("Updated report classification", p.classify_message, combined)
        details = p._model_step("Updated problem details", p.extract_details, combined)
        if not classification or classification["kind"] != "city_problem" or not details:
            raise ValueError("Could not safely interpret the additional information; please retry.")
        missing = p._model_step("Updated essential details", missing_details, combined)
        if missing is None:
            raise ValueError("Could not determine which details remain missing; please retry.")
        classification = {**classification, "missing": missing}

        updated = dict(ticket)
        if p.location_is_missing(updated.get("location")):
            location = details.get("location") or p.stated_landmark(combined)
            if not p.location_is_missing(location):
                updated["location"] = location
        if updated.get("when") is None:
            updated["when"] = details.get("when")
        updated["crew_needs"] = details["crew_needs"]
        # Property or asset details can change the department assignment.
        if updated["team"] is None or set(state["missing"]) & {"property", "problem", "asset"}:
            routed = p._model_step("Updated department routing", p.sort_report, combined)
            if not routed or not routed.get("team"):
                raise ValueError("Could not route the updated report; please retry.")
            updated["team"] = routed["team"]
        english = p._reply_for(updated, combined, "city_problem", classification["missing"],
                               True, sms["time"])
        english = english.replace(
            f"Thank you. Your report was added to existing ticket {ticket['id']}.",
            f"Thank you. Your additional information was saved to ticket {ticket['id']}.", 1,
        )
        reply = p._model_step("Chat reply", p._translate_and_verify, english,
                              inbound["language"], translator=chat_reply) or english
        updated = record_follow_up(self.tickets, updated, state["report_index"], sms, reply)
        self._remember(sms["sender"], updated, state["report_index"], combined, classification)
        self.last_ticket_id = updated["id"]
        return reply
