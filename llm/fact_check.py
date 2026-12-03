"""CL311.C Fact Checking: checks that each sentence of a reply is backed up by the ticket or the city policy.

Function: check_reply(reply, ticket)

Input:
    reply (str): the draft reply in English.
    ticket (dict): needs id (str) and team (str).
    Sample: "Your ticket number is T-0001. A crew will come tomorrow.",
            {"id": "T-0001", "team": "public_works"}

Output (dict):
    supported (bool): True if every sentence has a source.
    claims (list of dict): one for each sentence, with:
        claim (str): the sentence.
        source (str or None): "ticket", "policy", or None if nothing backs it up.
    Sample: {"supported": False,
             "claims": [{"claim": "Your ticket number is T-0001.", "source": "ticket"},
                        {"claim": "A crew will come tomorrow.", "source": None}]}

The city policy is in data/policy.txt.
Raises ValueError if the LLM's answer can't be used.
Test it: python3 llm/fact_check.py      Score it: python3 score.py fact_check
"""
import re
import ollama

# This lets the file work both as "python3 llm/fact_check.py" and as "from llm.fact_check import ...".
if __package__:
    from .utils import load_text, split_sentences, read_json
else:
    from utils import load_text, split_sentences, read_json

SOURCES = ["ticket", "policy", "none"]

instruction = """You are a careful fact checker for Tacoma FIRST 311.
Check one sentence of a draft reply at a time.
Decide whether the sentence is supported by the ticket or the city policy.
Choose exactly one source: "ticket", "policy", or "none".
Only use the provided evidence. Return JSON only."""

context = """Use these rules:
1. "ticket" means the sentence is supported by the exact ticket ID or team.
   The ticket has no other facts, such as a repair appointment or completion status.
2. "policy" means the complete sentence is supported by the written city policy.
   A faithful paraphrase is acceptable, but do not add any unsupported detail.
3. "none" means neither source supports the sentence, or it contradicts them.

For completion times, check the correct service type and exact number of
business days. A number listed for a different service is not evidence.
An estimated completion time is not a guarantee that a crew will arrive
or finish work by a particular day.
Do not invent service fees, appointments, departments, or other promises.
If unsure, choose "none".


Important rules about sources:
The ticket contains only the ticket ID and the assigned team.
It does NOT contain estimated completion times.

A sentence about an estimated completion time must NEVER
be labeled as "ticket".

If the estimated time is supported by the correct service
in the city policy, return "policy".
If the estimated time is incorrect or unsupported,
return "none".


Additional fact-checking rules:

1. Ticket ID verification:
Compare every character of a ticket number with the provided
Ticket ID. If the numbers do not match exactly, choose "none".
Do not accept a ticket number just because its format looks valid.

2. Service-specific completion times:
First identify the exact service mentioned in the sentence.
Then find that SAME service in the city policy.
Compare the exact number of business days.
If the number does not match, choose "none".
A completion time belonging to another service is NOT evidence.

3. Department verification:
For statements about which department handles a type of service,
use the city policy rather than the assigned team in the ticket.
Pay special attention to PUBLIC property versus PRIVATE property.
If the sentence names the wrong department for that service,
choose "none".

4. Accurate paraphrasing:
A statement can be supported even if it uses different words
from the policy, provided the meaning is exactly the same.
For example, "at any hour" means "24 hours a day".
If a sentence accurately restates a policy fact, choose "policy".

5. Complete sentence verification:
Check ALL factual details in the sentence.
If any important detail is unsupported or contradicted,
do not mark the whole sentence as supported.
"""

examples = """Example 1:
Ticket: id X-204, team public_works
Sentence: Your request number is X-204.
Output: {"source": "ticket"}

Example 2:
Ticket: id X-204, team public_works
Sentence: For an emergency, call 911.
Output: {"source": "policy"}

Example 3:
Ticket: id X-204, team public_works
Sentence: A technician has been scheduled for 6 PM today.
Output: {"source": "none"}"""

output_format = """Return only one valid JSON object with exactly one key:
{"source": "ticket"}
or {"source": "policy"}
or {"source": "none"}
The source value must be one of these three lowercase strings.
Do not add explanations, extra keys, or Markdown formatting."""


def build_prompt(sentence, ticket, policy):
    prompt = f"""<instruction>{instruction}</instruction>
<context>{context}</context>
<examples>{examples}</examples>
<output_format>{output_format}</output_format>
<query>Ticket: id {ticket["id"]}, team {ticket["team"]}
City policy:
{policy}
Sentence: {sentence}
Output:</query>"""
    return prompt


def policy_services(policy):
    """Read service, department, and estimated days from the teacher's policy.

    This uses the policy file itself rather than writing test-case answers into
    the program. If the policy changes, the extracted facts change with it.
    """
    services = []
    pattern = re.compile(
        r"Reports about (.*?) go to (.*?)\. The estimated completion time is (\d+) business days\.",
        re.IGNORECASE,
    )
    for line in policy.splitlines():
        match = pattern.search(line)
        if match:
            services.append((match.group(1), match.group(2), int(match.group(3))))
    return services


def service_words(text):
    """Keep meaningful words for matching a service to a policy row."""
    ignored = {
        "a", "an", "the", "of", "to", "for", "in", "on", "at", "and", "or",
        "about", "by", "is", "are", "go", "goes", "handled", "report",
        "request", "issue", "problem", "estimated", "completion", "time",
        "business", "day", "this", "these", "that", "their", "your",
    }
    result = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        # A light singularization lets "beacons" match "beacon", for example.
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("s") and len(word) > 4 and not word.endswith("ss"):
            word = word[:-1]
        if word not in ignored:
            result.add(word)
    return result


def matching_services(description, services):
    """Find policy rows most clearly matching a service description.

    An uncertain or one-word match returns nothing; the LLM handles those.
    """
    words = service_words(description)
    best_score = 0
    matches = []
    for service, department, days in services:
        score = len(words & service_words(service))
        if score > best_score:
            best_score = score
            matches = [(service, department, days)]
        elif score == best_score and score > 0:
            matches.append((service, department, days))
    return matches if best_score >= 2 else []


def wrong_ticket_number(sentence, ticket):
    """Reject an explicit ticket number that differs from this ticket."""
    # The ticket ID format is shown in the teacher's examples: T-0001, etc.
    stated_ids = re.findall(r"\b[A-Z]-\d{3,}\b", sentence, re.IGNORECASE)
    actual_id = str(ticket["id"]).upper()
    return any(stated.upper() != actual_id for stated in stated_ids)


def wrong_service_time(sentence, previous_sentences, services):
    """Reject an incorrect completion estimate for a clearly named service."""
    days_match = re.search(r"\b(\d+)\s+business days\b", sentence, re.IGNORECASE)
    if not days_match:
        return False

    # Explicit "time for X is ..." is stronger than an earlier sentence.
    named_service = re.search(
        r"(?:completion time|estimated time)\s+for\s+(.+?)\s+is\s+\d+\s+business days",
        sentence,
        re.IGNORECASE,
    )
    if named_service:
        description = named_service.group(1)
    else:
        description = ""
        for earlier in reversed(previous_sentences):
            if "report" in earlier.lower() or "request" in earlier.lower():
                description = earlier
                break
        if not description:
            return False  # No specific service: let the LLM decide.

    matches = matching_services(description, services)
    expected_times = {days for _, _, days in matches}
    return len(expected_times) == 1 and int(days_match.group(1)) not in expected_times


def wrong_department(sentence, services):
    """Check a general service-routing statement against policy departments."""
    parts = re.split(
        r"\s+(?:(?:go|goes) to|(?:is|are) handled by)\s+",
        sentence,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(parts) != 2:
        return False

    named_department = None
    for _, department, _ in services:
        if department.lower() in parts[1].lower():
            named_department = department.lower()
            break
    if named_department is None:
        return False

    matches = matching_services(parts[0], services)
    correct_departments = {department.lower() for _, department, _ in matches}
    return len(correct_departments) == 1 and named_department not in correct_departments


def clearly_supported_online_hours(sentence, policy):
    """Recognize a faithful 24-hour online-reporting paraphrase of policy."""
    s = sentence.lower()
    p = policy.lower()
    equivalent_time = ("at any hour", "24 hours a day", "at any time", "anytime")
    unsupported_extra = ("crew", "repair", "appointment", "response", "dispatch",
                         "guarantee", "fee", "within 24 hours", "only")
    return (
        "report online 24 hours a day at tacoma.gov/311" in p
        and "tacoma.gov/311" in s
        and "online" in s
        and any(phrase in s for phrase in equivalent_time)
        and not any(phrase in s for phrase in unsupported_extra)
    )


def check_reply(reply, ticket):
    # Step 1: read the city policy and divide the reply into sentences.
    policy = load_text("policy.txt")
    sentences = split_sentences(reply)
    claims = []
    supported = True
    services = policy_services(policy)

    # Step 2: ask the local AI to check each sentence separately.
    for index, sentence in enumerate(sentences):
        prompt = build_prompt(sentence, ticket, policy)
        valid_answer = False
        source = None

        # Try up to three times if the model returns an invalid answer.
        for attempt in range(3):
            output = ollama.generate(
                model="llama3.2",
                prompt=prompt,
                format="json",
                options={"num_predict": 500},
            )
            answer = read_json(output.response)
            choice = answer.get("source")

            if choice in SOURCES:
                source = choice
                valid_answer = True
                break

        if not valid_answer:
            raise ValueError("Fact Checking could not get a valid source after 3 tries")

        # Step 3: verify facts that Python can check exactly, even when the
        # language model has selected a plausible but incorrect source.
        if (wrong_ticket_number(sentence, ticket)
                or wrong_service_time(sentence, sentences[:index], services)
                or wrong_department(sentence, services)):
            source = "none"
        elif clearly_supported_online_hours(sentence, policy):
            source = "policy"

        # Step 4: "none" from JSON becomes None in the Python result.
        if source == "none":
            source = None
            supported = False

        claims.append({"claim": sentence, "source": source})

    # Step 5: the whole reply is supported only when every sentence is.
    return {"supported": supported, "claims": claims}


if __name__ == "__main__":
    reply = input("Reply: ")
    ticket = {"id": "T-0001", "team": "public_works"}
    result = check_reply(reply, ticket)
    print(result)
