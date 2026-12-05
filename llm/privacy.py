"""CL311.B Privacy: hides names, phone numbers and email addresses before the report is saved.

Function: redact(text)

Input:
    text (str): a report from a resident.
    Sample: "Pothole on N 8th St. Call me, Sam Lee, at 253-555-0199."

Output (dict):
    redacted_text (str): the text with each item replaced by [NAME], [PHONE] or [EMAIL].
                         Street names and places stay, because the crew needs them.
    items_hidden (int): how many items were hidden.
    Sample: {"redacted_text": "Pothole on N 8th St. Call me, [NAME], at [PHONE].", "items_hidden": 2}

Raises ValueError if the LLM's answer can't be used.
Test it: python3 llm/privacy.py      Score it: python3 score.py privacy
"""
import re

import ollama

# This lets the file work both as "python3 llm/privacy.py" and as "from llm.privacy import ...".
if __package__:
    from .utils import read_json
    from .details import named_landmark_spans
else:
    from utils import read_json
    from details import named_landmark_spans

PLACEHOLDERS = {"names": "[NAME]", "phones": "[PHONE]", "emails": "[EMAIL]"}
# The LLM sometimes lists these words as names. They are never names, so never hide them.
NOT_NAMES = ["someone", "somebody", "anyone", "everyone", "nobody", "neighbor", "neighbors",
             "owner", "resident", "residents", "we", "they", "i", "me", "my"]

# Words that come right after a place name, such as "King Jr Way" or "Lincoln Park".
# If a "name" in the text is followed by one of these, it is part of a place, so we keep it.
PLACE_ENDINGS = ["st", "street", "ave", "avenue", "rd", "road", "dr", "drive", "way", "blvd",
                 "boulevard", "ln", "lane", "ct", "court", "pl", "place", "park", "school",
                 "elementary", "middle", "high", "library", "center", "bridge", "jr"]

# Street words. A "name" that ends in one of these is really a street, such as "Fawcett Ave".
STREET_WORDS = ["st", "street", "ave", "avenue", "rd", "road", "dr", "drive", "way", "blvd",
                "boulevard", "ln", "lane", "ct", "court", "pl"]

# Patterns that find phone numbers and emails, in case the LLM misses one.
PHONE_PATTERN = r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]\d{4}"
EMAIL_PATTERN = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"


instruction = """You are a privacy helper for the City of Tacoma 311 service line.
Read the resident's report and LIST the personal details in it: names of people, phone numbers and
email addresses. Also list the places in it (streets, addresses, parks, schools, landmarks).
Do not rewrite or change the report. Only list items, copied exactly as they appear in the report."""

context = """- names: full names of real people, such as the resident who wrote the report or a neighbor
  named in it. Copy the whole name, such as "Maria Lopez".
- NOT names: words like someone, neighbor, owner, resident, the city, a team or a company.
- NOT names: a person's name that is part of a place, such as "Martin Luther King Jr Way" or
  "Lincoln Park". These go in places, not in names.
- phones: phone numbers in any format, copied exactly, such as "253-555-0123" or "(253) 555-0123".
- emails: email addresses, copied exactly. An email always has an @ in it.
- places: streets, addresses, parks, schools and landmarks, such as "S 19th St" or "Wright Park".
- If there is nothing for a key, give an empty list []."""

examples = """Report: Broken streetlight at S 12th St and Pine St. This is Kevin Tran, 253-555-0170.
Output: {"names": ["Kevin Tran"], "phones": ["253-555-0170"], "emails": [], "places": ["S 12th St", "Pine St"]}

Report: Graffiti on the wall of Lincoln Park restroom. Email me at lee.wong@example.com
Output: {"names": [], "phones": [], "emails": ["lee.wong@example.com"], "places": ["Lincoln Park"]}

Report: Someone keeps parking on the sidewalk on Martin Luther King Jr Way.
Output: {"names": [], "phones": [], "emails": [], "places": ["Martin Luther King Jr Way"]}"""

output_format = """Return only JSON with exactly these four keys, each a list of strings:
{"names": [...], "phones": [...], "emails": [...], "places": [...]}"""


def build_prompt(text):
    prompt = f"""<instruction>{instruction}</instruction>
<context>{context}</context>
<examples>{examples}</examples>
<output_format>{output_format}</output_format>
<query>Report: {text}
Output:</query>"""
    return prompt


def ask_llm(text):
    """Asks the LLM to list the names, phones, emails and places. Tries up to 3 times."""
    prompt = build_prompt(text)
    keys = ["names", "phones", "emails", "places"]
    tries = 0
    valid = False
    answer = {}
    while not valid and tries < 3:
        output = ollama.generate(model="llama3.2", prompt=prompt, format="json",
                                 options={"num_predict": 500})
        answer = read_json(output.response)
        tries += 1
        valid = True
        for key in keys:
            if key not in answer or not isinstance(answer[key], list):
                valid = False
    if not valid:
        raise ValueError("The LLM did not give the four lists after 3 tries.")
    return answer


def is_part_of_place(item, text, places):
    """True if the item is (part of) a place, so it must stay in the text."""
    # A resident's name may coincide with a landmark name. Exempt the model's
    # match only when every occurrence is inside a stated landmark.
    spans = named_landmark_spans(text)
    occurrences = list(re.finditer(re.escape(item), text))
    if occurrences and all(
        any(start <= match.start() and match.end() <= end for start, end in spans)
        for match in occurrences
    ):
        return True
    low = item.lower()
    # The item ends in a street word, such as "Fawcett Ave" or "Market St".
    if low.split()[-1].strip(".,") in STREET_WORDS:
        return True
    for place in places:
        place = str(place).lower()
        if not place:
            continue
        # The item has a whole place in it, such as "Pacific Ave".
        if place in low:
            return True
        # The item is the start of a place, such as "Martin Luther King" in "Martin Luther King Jr Way".
        if low in place:
            after = place[place.find(low) + len(low):].split()
            if after and after[0].strip(".,;:!?") in PLACE_ENDINGS:
                return True
    # Look at the word right after the item in the text, such as "Way" in "King Jr Way".
    position = text.find(item)
    if position != -1:
        after = text[position + len(item):].split()
        if after:
            next_word = after[0].strip(".,;:!?").lower()
            if next_word in PLACE_ENDINGS:
                return True
    return False


def should_hide(item, key, text, places):
    """Decides if one item from the LLM is a real personal detail."""
    if not isinstance(item, str):
        return False
    item = item.strip()
    if len(item) <= 1:                      # one letter
        return False
    if item not in text:                    # the LLM made it up or changed it
        return False
    if key == "names":
        if item.lower() in NOT_NAMES:       # "someone", "neighbor", ...
            return False
        words = item.split()
        for word in words:
            if not word[0].isupper():       # every word of a name starts with a capital letter
                return False                # so "The neighbor" is not a name
            if word.lower().strip(".,") in NOT_NAMES:
                return False
        if is_part_of_place(item, text, places):
            return False
    if key == "emails" and "@" not in item:
        return False
    if key == "phones" and len(re.findall(r"\d", item)) < 7:
        return False
    return True


def redact(text):
    answer = ask_llm(text)
    places = answer["places"]

    # 1. Collect the items to hide: (item, placeholder).
    to_hide = []
    for key in PLACEHOLDERS:
        for item in answer[key]:
            if should_hide(item, key, text, places):
                to_hide.append((item.strip(), PLACEHOLDERS[key]))
    # Back-up: find phones and emails with patterns too, in case the LLM missed one.
    for item in re.findall(PHONE_PATTERN, text):
        to_hide.append((item.strip(), "[PHONE]"))
    for item in re.findall(EMAIL_PATTERN, text):
        to_hide.append((item.strip(), "[EMAIL]"))

    # 2. Replace the longest items first, so "Ana Ruiz" goes before "Ana".
    to_hide.sort(key=lambda pair: len(pair[0]), reverse=True)
    redacted = text
    items_hidden = 0
    for item, placeholder in to_hide:
        if item in redacted:
            redacted = redacted.replace(item, placeholder)
            items_hidden += 1

    # 3. Return the result.
    return {"redacted_text": redacted, "items_hidden": items_hidden}


if __name__ == "__main__":
    text = input("Text: ")
    result = redact(text)
    print(result)
