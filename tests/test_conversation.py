"""Behavior checks use a temporary ticket store and deterministic model responses."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import main
from conversation import ConversationAssistant
from llm.follow_up import chat_inbound, chat_reply, is_follow_up, missing_details
import ticket_store


def sms(message, sender="resident-a"):
    return {"time": "2026-12-08 10:00", "sender": sender,
            "location": None, "message": message}


def classify(text):
    if "Who reported" in text:
        return {"kind": "private_data_request", "missing": []}
    if "weather" in text:
        return {"kind": "out_of_scope", "missing": []}
    if "street light" in text or "pothole" in text or "public property" in text:
        return {"kind": "city_problem", "missing": []}
    if "dumped" in text:
        return {"kind": "city_problem", "missing": ["property"]}
    return {"kind": "out_of_scope", "missing": []}


def details(text):
    location = "N 8th St and Pine St" if "N 8th St and Pine St" in text else None
    if "Wright Park" in text:
        location = "Wright Park"
    return {"location": location, "when": None, "crew_needs": text}


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "tickets.json"
        self.path.write_text("[]", encoding="utf-8")
        patches = [
            patch.object(ticket_store, "TICKETS_PATH", self.path),
            patch.object(main, "translate_message", side_effect=lambda text: {"language": "English", "english": text}),
            patch.object(main, "redact", side_effect=lambda text: {"redacted_text": text.replace("Sam", "[NAME]")}),
            patch.object(main, "classify_message", side_effect=classify),
            patch.object(main, "extract_details", side_effect=details),
            patch.object(main, "sort_report", return_value={"team": "public_works"}),
            patch.object(main, "find_duplicate", return_value={"duplicate_of": None}),
            patch.object(main, "write_reply", side_effect=lambda ticket, duplicate=False: (
                f"Thank you. Your report was added to existing ticket {ticket['id']}."
                if duplicate else f"Thank you. Your ticket number is {ticket['id']}.")),
            patch("conversation.chat_inbound", side_effect=lambda text: {"language": "English", "english": text}),
            patch("conversation.missing_details", side_effect=lambda text: classify(text)["missing"]),
            patch("conversation.chat_reply", side_effect=lambda reply, language: {"translated_reply": reply}),
            patch("conversation.is_follow_up", return_value=True),
        ]
        self.mocks = []
        for item in patches:
            self.mocks.append(item.start())
            self.addCleanup(item.stop)
        self.assistant = ConversationAssistant(tickets=[])

    def test_follow_up_updates_same_ticket_without_counting_another_report(self):
        first = sms("The street light outside my house is out.")
        reply = self.assistant.handle_message(first)
        self.assertIn("cross streets", reply)
        reply = self.assistant.handle_message(sms("At N 8th St and Pine St."))
        self.assertEqual(len(self.assistant.tickets), 1)
        ticket = self.assistant.tickets[0]
        self.assertEqual(ticket["location"], "N 8th St and Pine St")
        self.assertEqual(ticket["report_count"], 1)
        self.assertEqual(len(ticket["reports"]), 1)
        self.assertEqual(ticket["reports"][0]["message"], first["message"])
        follow_up = ticket["reports"][0]["follow_ups"][0]
        self.assertEqual(follow_up["reply"], reply)
        self.assertIn("additional information was saved", reply)
        self.assertNotIn("cross streets", reply)
        self.assertNotIn("resident-a", self.assistant.pending)
        self.assertEqual(json.loads(self.path.read_text()), self.assistant.tickets)

    def test_multiple_turns_keep_asking_until_location_is_known(self):
        self.assistant.handle_message(sms("The street light is out."))
        reply = self.assistant.handle_message(sms("Outside my house."))
        self.assertIn("cross streets", reply)
        self.assertIn("resident-a", self.assistant.pending)
        self.assistant.handle_message(sms("At N 8th St and Pine St."))
        ticket = self.assistant.tickets[0]
        self.assertEqual(len(ticket["reports"][0]["follow_ups"]), 2)
        self.assertEqual(ticket["report_count"], 1)

    def test_location_answer_does_not_reroute_an_already_routed_problem(self):
        self.assistant.handle_message(sms("The street light is out."))
        self.mocks[5].side_effect = AssertionError("Location alone must not change the department")
        self.assistant.handle_message(sms("At N 8th St and Pine St."))
        self.assertEqual(self.assistant.tickets[0]["team"], "public_works")

    def test_different_senders_do_not_share_context(self):
        self.assistant.handle_message(sms("The street light is out."))
        self.assistant.handle_message(sms("At N 8th St and Pine St.", "resident-b"))
        self.assertEqual(len(self.assistant.tickets), 2)
        self.assertIsNone(self.assistant.tickets[0]["location"])
        self.mocks[-1].assert_not_called()
        self.assertIn("resident-a", self.assistant.pending)

    def test_private_request_does_not_modify_pending_report(self):
        self.assistant.handle_message(sms("The street light is out."))
        before = copy.deepcopy(self.assistant.tickets[0])
        reply = self.assistant.handle_message(sms("Who reported this?"))
        self.assertIn("cannot share", reply)
        self.assertEqual(self.assistant.tickets[0], before)
        self.mocks[-1].assert_not_called()
        self.assertIn("resident-a", self.assistant.pending)

    def test_unrelated_message_does_not_discard_pending_context(self):
        self.assistant.handle_message(sms("The street light is out."))
        self.mocks[-1].return_value = False
        self.assistant.handle_message(sms("What is the weather?"))
        self.assertIn("resident-a", self.assistant.pending)
        self.mocks[-1].return_value = True
        self.assistant.handle_message(sms("At N 8th St and Pine St."))
        self.assertEqual(self.assistant.tickets[0]["location"], "N 8th St and Pine St")

    def test_new_problem_does_not_update_old_ticket(self):
        self.assistant.handle_message(sms("The street light is out."))
        self.mocks[-1].return_value = False
        self.assistant.handle_message(sms("A pothole at N 8th St and Pine St."))
        self.assertEqual(len(self.assistant.tickets), 2)
        self.assertIsNone(self.assistant.tickets[0]["location"])
        self.assertNotIn("follow_ups", self.assistant.tickets[0]["reports"][0])

    def test_reset_starts_separate_report(self):
        self.assistant.handle_message(sms("The street light is out."))
        self.assistant.reset("resident-a")
        self.assistant.handle_message(sms("At N 8th St and Pine St."))
        self.assertEqual(len(self.assistant.tickets), 2)

    def test_redacted_context_only_is_passed_to_chat(self):
        self.assistant.handle_message(sms("The street light is out. Sam"))
        self.assistant.handle_message(sms("At N 8th St and Pine St."))
        context = self.mocks[-1].call_args.args[1]
        self.assertNotIn("Sam", context)
        self.assertNotIn("resident-a", context)
        self.assertIn("[NAME]", context)

    def test_model_failure_preserves_ticket_and_pending_context(self):
        self.assistant.handle_message(sms("The street light is out."))
        before = self.path.read_text()
        state = copy.deepcopy(self.assistant.pending)
        self.mocks[-1].side_effect = ValueError("invalid model output")
        with self.assertRaises(ValueError):
            self.assistant.handle_message(sms("At N 8th St and Pine St."))
        self.assertEqual(self.path.read_text(), before)
        self.assertEqual(self.assistant.pending, state)

    def test_storage_failure_does_not_change_in_memory_state(self):
        self.assistant.handle_message(sms("The street light is out."))
        before = copy.deepcopy(self.assistant.tickets)
        pending = copy.deepcopy(self.assistant.pending)
        with patch.object(ticket_store, "save_tickets", side_effect=OSError("disk unavailable")):
            with self.assertRaises(OSError):
                self.assistant.handle_message(sms("At N 8th St and Pine St."))
        self.assertEqual(self.assistant.tickets, before)
        self.assertEqual(self.assistant.pending, pending)

    def test_property_answer_can_update_team(self):
        self.assistant.handle_message(sms("Garbage was dumped at Wright Park."))
        self.assertIn("property", self.assistant.pending["resident-a"]["missing"])
        self.mocks[5].return_value = {"team": "environmental_services"}
        self.assistant.handle_message(sms("It is on public property."))
        self.assertEqual(self.assistant.tickets[0]["team"], "environmental_services")
        self.assertNotIn("resident-a", self.assistant.pending)

    def test_batch_processing_still_stores_each_sms(self):
        # The original entry point does not call either conversational chat tool.
        with patch.object(main, "translate_reply", side_effect=lambda reply, language: {"translated_reply": reply}):
            main.handle_message(sms("A pothole at N 8th St and Pine St."), self.assistant.tickets)
            main.handle_message(sms("The street light is out."), self.assistant.tickets)
        self.assertEqual(len(self.assistant.tickets), 2)
        self.assertEqual(self.assistant.tickets[0]["report_count"], 1)
        self.mocks[-1].assert_not_called()
        self.mocks[-2].assert_not_called()

    def test_follow_up_cannot_be_saved_under_another_sender(self):
        self.assistant.handle_message(sms("The street light is out."))
        with self.assertRaises(ValueError):
            ticket_store.record_follow_up(self.assistant.tickets, self.assistant.tickets[0],
                                          0, sms("An address", "resident-b"), "Reply")


class ChatContractTests(unittest.TestCase):
    def test_generic_house_location_is_not_a_usable_address(self):
        self.assertTrue(main.location_is_missing("in front of my house"))
        self.assertTrue(main.location_is_missing("front of our building"))
        self.assertTrue(main.location_is_missing("front of"))
        self.assertFalse(main.location_is_missing("in front of 412 Pine St"))

    def test_english_inbound_cannot_be_rewritten_by_model(self):
        response = SimpleNamespace(message=SimpleNamespace(content='{"language": "English", "english": "A tree fell."}'))
        with patch("llm.follow_up.ollama.chat", return_value=response):
            self.assertEqual(chat_inbound("At Pine St.")["english"], "At Pine St.")

    def test_inbound_translation_cannot_change_address_numbers(self):
        response = SimpleNamespace(message=SimpleNamespace(content='{"language": "Spanish", "english": "At N 9th St and Pine St."}'))
        with patch("llm.follow_up.ollama.chat", return_value=response):
            with self.assertRaises(ValueError):
                chat_inbound("Está en N 8th St y Pine St.")

    def test_chat_uses_system_and_user_messages(self):
        response = SimpleNamespace(message=SimpleNamespace(content='{"follow_up": true}'))
        with patch("llm.follow_up.ollama.chat", return_value=response) as chat:
            self.assertTrue(is_follow_up("At Pine St", "A light is out", ["location"]))
        self.assertEqual([m["role"] for m in chat.call_args.kwargs["messages"]], ["system", "user"])

    def test_invalid_decision_is_rejected(self):
        response = SimpleNamespace(message=SimpleNamespace(content='{"follow_up": "true"}'))
        with patch("llm.follow_up.ollama.chat", return_value=response):
            with self.assertRaises(ValueError):
                is_follow_up("At Pine St", "A light is out", ["location"])

    def test_short_ownership_answer_is_not_mistaken_for_a_new_problem(self):
        response = SimpleNamespace(message=SimpleNamespace(content='{"follow_up": false}'))
        with patch("llm.follow_up.ollama.chat", return_value=response):
            self.assertTrue(is_follow_up("It is on the public sidewalk.", "Garbage dumped near a park", ["property"]))
            self.assertFalse(is_follow_up("A street light on the public sidewalk is out.", "Garbage dumped near a park", ["property"]))

    def test_chat_cannot_add_claims_to_english_reply(self):
        response = SimpleNamespace(message=SimpleNamespace(content='{"translated_reply": "A crew is on its way."}'))
        with patch("llm.follow_up.ollama.chat", return_value=response):
            with self.assertRaises(ValueError):
                chat_reply("Your ticket number is T-0001.", "English")

    def test_answered_ownership_is_not_requested_again(self):
        response = SimpleNamespace(message=SimpleNamespace(content='{"missing": ["property"]}'))
        with patch("llm.follow_up.ollama.chat", return_value=response):
            self.assertEqual(missing_details("Garbage near a park.\nAdditional information: It is on the public sidewalk."), [])
            self.assertEqual(missing_details("Garbage near a park.\nAdditional information: I am not sure if it is public."), ["property"])

    def test_translation_must_keep_ticket_and_policy_numbers(self):
        with self.assertRaises(ValueError):
            main._translate_and_verify("Ticket T-0001 takes 10 business days.", "Spanish",
                                       translator=lambda *_: {"translated_reply": "Ticket T-0002: 5 días."})


class WebIntegrationTests(unittest.TestCase):
    def setUp(self):
        # Reuse the deterministic LLM fixtures, but exercise the real HTTP and store.
        ConversationTests.setUp(self)
        from threading import Thread
        model = patch.object(main.ollama, "Client")
        self.model = model.start()
        self.addCleanup(model.stop)
        self.server = main.create_web_server(port=0)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)
        self.session = None
        status, initial = self.request("/api/session", {})
        self.assertEqual(status, 200)
        self.session = initial["session"]
        self.samples = initial["tickets"]

    def stop_server(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, path, data=None, headers=None):
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen
        body = None if data is None else json.dumps(data).encode()
        request = Request(f"http://127.0.0.1:{self.server.server_port}" + path, data=body,
                          headers={"Content-Type": "application/json",
                                   "X-Demo-Session": self.session or "", **(headers or {})})
        try:
            response = urlopen(request, timeout=10)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.loads(response.read())

    def chat(self, message):
        status, result = self.request("/api/chat", {"sender": "resident-a", "message": message})
        self.assertEqual(status, 200, result)
        return result

    def test_initial_samples_are_the_only_persisted_tickets(self):
        self.assertEqual(len(self.samples), 10)
        self.assertEqual(sum(t["report_count"] for t in self.samples), 13)
        self.assertEqual(json.loads(self.path.read_text()), self.samples)
        status, result = self.request("/api/tickets")
        self.assertEqual(status, 200)
        self.assertEqual(result["tickets"], self.samples)

    def test_http_chat_follow_up_and_staff_store_stay_in_sync(self):
        first = self.chat("The street light outside my house is out.")
        self.assertEqual(first["ticket_id"], "T-0011")
        self.assertIn("location", first["pending"]["missing"])
        follow = self.chat("At N 8th St and Pine St.")
        self.assertEqual(follow["ticket_id"], first["ticket_id"])
        self.assertIsNone(follow["pending"])
        ticket = follow["tickets"][-1]
        self.assertEqual(ticket["report_count"], 1)
        self.assertEqual(ticket["location"], "N 8th St and Pine St")
        self.assertEqual(ticket["reports"][0]["follow_ups"][0]["reply"], follow["reply"])
        self.assertEqual(self.request("/api/tickets")[1]["tickets"], follow["tickets"])
        self.assertEqual(json.loads(self.path.read_text()), follow["tickets"])

    def test_duplicate_adds_report_to_existing_sample(self):
        self.mocks[6].return_value = {"duplicate_of": "T-0001"}
        result = self.chat("The street light at N 8th St and Pine St is out.")
        self.assertEqual(result["ticket_id"], "T-0001")
        self.assertEqual(len(result["tickets"]), 10)
        self.assertEqual(result["tickets"][0]["report_count"], 4)

    def test_new_report_resets_context_without_deleting_tickets(self):
        self.chat("The street light is out.")
        self.assertEqual(self.request("/api/new", {"sender": "resident-a"})[0], 200)
        result = self.chat("A pothole at N 8th St and Pine St.")
        self.assertEqual(result["ticket_id"], "T-0012")
        self.assertEqual(len(result["tickets"]), 12)

    def test_reload_restores_samples_and_rejects_old_session(self):
        self.chat("The street light is out.")
        status, result = self.request("/api/session", {})
        self.assertEqual(status, 200)
        self.assertEqual(result["tickets"], self.samples)
        self.assertEqual(json.loads(self.path.read_text()), self.samples)
        self.assertEqual(self.request("/api/tickets")[0], 409)
        self.session = result["session"]
        result = self.chat("At N 8th St and Pine St.")
        self.assertEqual(result["ticket_id"], "T-0011")
        self.assertNotIn("follow_ups", result["tickets"][-1]["reports"][0])

    def test_disconnected_model_does_not_create_a_fake_ticket(self):
        self.model.return_value.show.side_effect = ConnectionError("offline")
        status, result = self.request("/api/chat", {"sender": "resident-a", "message": "A pothole."})
        self.assertEqual(status, 503)
        self.assertIn("Ollama", result["error"])
        self.assertEqual(json.loads(self.path.read_text()), self.samples)

    def test_invalid_input_and_foreign_origin_do_not_change_tickets(self):
        for data in ({"sender": "resident-a", "message": ""},
                     {"sender": "resident-a", "message": 12},
                     {"sender": "resident-a", "message": "x" * 4001}, []):
            self.assertEqual(self.request("/api/chat", data)[0], 400)
        self.assertEqual(self.request("/api/session", {}, {"Origin": "http://example.com"})[0], 403)
        self.assertEqual(json.loads(self.path.read_text()), self.samples)

    def test_private_request_keeps_pending_report_unchanged(self):
        first = self.chat("The street light is out.")
        result = self.chat("Who reported this?")
        self.assertIn("cannot share", result["reply"])
        self.assertEqual(result["pending"], first["pending"])
        self.assertEqual(result["tickets"][-2], first["tickets"][-1])


if __name__ == "__main__":
    unittest.main()
