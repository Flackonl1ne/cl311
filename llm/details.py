"""CL311.D Details: pulls out the details a crew needs from a report.

Function: extract_details(report)

Input:
    report (str): the report in English, with personal details hidden.
    Sample: "Street light out at the corner of Pine and N 3rd since Monday."

Output (dict):
    location (str or None): the street, address, crossing or landmark, copied from the report.
    when (str or None): a time or date copied from the report.
    crew_needs (str): a short phrase that says what work the crew must do.
    Sample: {"location": "corner of Pine and N 3rd", "when": "since Monday", "crew_needs": "street light repair"}

Raises ValueError if the LLM's answer can't be used.
Test it: python3 llm/details.py      Score it: python3 score.py details
"""
import re
import ollama

# This lets the file work both as "python3 llm/details.py" and as "from llm.details import ...".
if __package__:
    from .utils import read_json
else:
    from utils import read_json

instruction = """You extract the details a city crew needs from a resident's report. Return only a specific, identifiable place for location, any stated time, and the work needed. Use only the report text."""

context = """The report is in English and personal details have already been hidden. For location, copy a specific street, address, intersection, or named landmark exactly as written in the report. The location must be a continuous phrase from the report: do not add words, and stop before words describing the problem or its condition. Keep the main street and nearby cross street together when both describe the same problem location. If several unrelated places are mentioned, return only where the reported problem is, not where the resident lives, traveled, or made an earlier request. If the only place information is a generic object such as a sidewalk or utility pole, location is null even if the report says 'at' or 'near' that object. For when, copy only an explicit date, time, or time phrase from the report, including words such as since or for when they give its meaning. Travel or activity descriptions without an explicit time are not time; use null if no time is stated. For crew_needs, briefly describe the reported issue without changing it to a related issue or assuming a particular repair method. Use only the report text."""

examples = """Report: A pothole opened on S Alder St near the library yesterday.
Output: {"location": "S Alder St near the library", "when": "yesterday", "crew_needs": "pothole repair"}

Report: The bench by the south entrance of Wright Park is broken.
Output: {"location": "south entrance of Wright Park", "when": null, "crew_needs": "bench repair"}

Report: The drain has been blocked since last night.
Output: {"location": null, "when": "since last night", "crew_needs": "clear the blocked drain"}

Report: A traffic signal is broken at 412 W Maple Ave.
Output: {"location": "412 W Maple Ave", "when": null, "crew_needs": "traffic signal repair"}

Report: The grass around the utility cabinet has grown too tall.
Output: {"location": null, "when": null, "crew_needs": "cut overgrown grass"}

Report: I live near Grant Ave, but the damaged curb is on Spruce St.
Output: {"location": "Spruce St", "when": null, "crew_needs": "curb repair"}

Report: A streetlight on Cedar Street just past Oak Avenue is flickering.
Output: {"location": "Cedar Street just past Oak Avenue", "when": null, "crew_needs": "streetlight repair"}

Report: The bench on Meadow Road has peeling paint.
Output: {"location": "Meadow Road", "when": null, "crew_needs": "address peeling paint on bench"}"""

output_format = """Return only one valid JSON object with exactly these three keys: {"location": string or null, "when": string or null, "crew_needs": string}. Use JSON null without quotes for a missing location or time. Do not add explanations, markdown, or other keys."""


def build_prompt(report):
    prompt = f"""<instruction>{instruction}</instruction>
<context>{context}</context>
<examples>{examples}</examples>
<output_format>{output_format}</output_format>
<query>Report: {report}
Output:</query>"""
    return prompt


def extract_details(report):
    prompt = build_prompt(report)
    tries = 0
    while tries < 3:
        tries += 1
        output = ollama.generate(model="llama3.2", prompt=prompt, format="json", options={"num_predict": 500, "temperature": 0})
        answer = read_json(output.response)
        if (all(key in answer for key in ("location", "when", "crew_needs"))
                and all(answer[key] is None or isinstance(answer[key], str) for key in ("location", "when"))
                and isinstance(answer["crew_needs"], str) and answer["crew_needs"].strip()):
            for key in ("location", "when"):
                if isinstance(answer[key], str) and answer[key].strip() in ("", "null", "None"):
                    answer[key] = None
            usable = True
            for key in ("location", "when"):
                value = answer[key]
                if value is None:
                    continue
                start = report.lower().find(value.lower())
                if start < 0 and key == "location":
                    words = value.split()
                    while len(words) > 2 and start < 0:
                        words.pop()
                        value = " ".join(words)
                        start = report.lower().find(value.lower())
                if start < 0:
                    if key == "when":
                        answer[key] = None
                        continue
                    usable = False
                    break
                answer[key] = report[start:start + len(value)]
                if key == "when" and not re.search(
                        r"\b(?:since|yesterday|today|tomorrow|tonight|morning|afternoon|evening|night|noon|midnight|now|ago|last|earlier|recently|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|days?|weeks?|months?|years?|hours?|minutes?)\b|\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)\b|\b\d{1,2}/\d{1,2}\b",
                        value, re.I):
                    answer[key] = None
                if key == "location" and " with " in value.lower():
                    before_with = value[:value.lower().find(" with ")]
                    if re.search(r"\b(?:st|street|ave|avenue|rd|road|dr|drive|blvd|boulevard)\b", before_with, re.I):
                        answer[key] = before_with
            if not usable:
                continue
            location = answer["location"]
            if location is not None:
                generic_places = ("sidewalk", "utility pole", "catch basin", "bus stop",
                                  "roundabout", "park", "fire hydrant", "dumpster")
                lower_location = location.lower().strip(" .,!?:;")
                for prefix in ("at ", "near ", "by ", "beside ", "outside ", "the ", "a "):
                    lower_location = lower_location.removeprefix(prefix)
                first_word = location.split()[0].lower()
                if (lower_location in generic_places
                        or (lower_location.endswith(generic_places)
                            and not any(char.isupper() or char.isdigit() for char in location[1:])
                            and (not location[0].isupper() or first_word in ("the", "a", "tree")))):
                    answer["location"] = None
            return {"location": answer["location"], "when": answer["when"], "crew_needs": answer["crew_needs"]}
    raise ValueError("Could not extract usable details from the report")


NAMED_LANDMARK = re.compile(
    r"\b(?i:at|in|near|by|inside|outside|beside)\s+"
    r"(?P<name>(?:[A-Z][\w'’-]*[ \t]+){1,5}"
    r"(?i:park|school|library|bridge|trail|community center|playground))\b"
)
BACKGROUND_LOCATION = re.compile(r"\b(?:i|we)\s+(?:live|work|used to live|used to work)\s*$", re.I)


def named_landmark_spans(report):
    """Find exact spans for landmark names introduced as locations."""
    return [match.span("name") for match in NAMED_LANDMARK.finditer(report)]


def stated_landmark(report):
    """Recover one unambiguous landmark from the redacted report."""
    places = {}
    for match in NAMED_LANDMARK.finditer(report):
        if not BACKGROUND_LOCATION.search(report[:match.start()]):
            name = match["name"]
            places.setdefault(name.casefold(), name)
    return next(iter(places.values())) if len(places) == 1 else None


if __name__ == "__main__":
    report = input("Report: ")
    result = extract_details(report)
    print(result)
