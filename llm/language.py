"""CL311.E Language: lets residents write in their own language, and answers them in it.

Function: translate_inbound(message)

Input:
    message (str): the resident's message, in any language.
    Sample: "Hay un bache enorme en la calle S 38th."

Output (dict):
    language (str): the language name in English, such as "English" or "Spanish".
    english (str): the message in English (the same text if it is already English).
    back_translation (str or None): the English text translated back into the resident's language,
                                    so the resident can confirm it. None if the message is in English.
    Sample: {"language": "Spanish", "english": "There is a huge pothole on S 38th Street.",
             "back_translation": "Hay un bache enorme en la calle S 38th."}

Function: translate_reply(reply, language)

Input:
    reply (str): the reply in English.
    language (str): the resident's language, from translate_inbound.
    Sample: "Your ticket number is T-0001.", "Spanish"

Output (dict):
    translated_reply (str): the reply in that language. Ticket numbers, street names and phone
                            numbers stay exactly the same. English replies are returned unchanged.
    Sample: {"translated_reply": "Su número de ticket es T-0001."}

Raises ValueError if the LLM's answer can't be used.
Test it: python3 llm/language.py      Score it: python3 score.py language
"""
import re  # [CHANGE 1] new line: needed by the helper functions below
import ollama

# This lets the file work both as "python3 llm/language.py" and as "from llm.language import ...".
if __package__:
    from .utils import read_json
else:
    from utils import read_json


# [CHANGE 2] new block: helper functions that check the LLM's answer
ENGLISH_WORDS = {"the", "is", "are", "there", "your", "you", "please",
                 "number", "my", "of", "and", "to", "it", "has", "have", "near"}
CJK_LANGS = ["chinese", "mandarin", "cantonese", "japanese", "korean"]


def looks_english(text):
    """True if the text contains at least 2 common English words."""
    words = re.findall(r"[a-z']+", text.lower())
    return sum(w in ENGLISH_WORDS for w in words) >= 2


def has_cjk(text):
    """True if the text contains Chinese, Japanese or Korean characters."""
    return re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text) is not None


def digit_tokens(text):
    """Words that contain digits, such as T-0001, 38th or 206-555-0147."""
    return [t.strip(".,;:!?()\"'") for t in re.findall(r"\S*\d\S*", text)]


# Words used only to tell English and Spanish apart. Street words (street, calle, avenida...)
# are left out on purpose: "Calle Real" in an English message or "Pine Street" in a Spanish
# message must not decide the language.
EN_HINT_WORDS = ENGLISH_WORDS | {"on", "at", "in", "for", "this", "that", "was", "were", "be",
                                 "been", "with", "from", "by", "up", "out", "still", "isn't",
                                 "can't", "won't", "don't", "a", "an", "we", "our", "will",
                                 "broken", "behind", "since", "hurry", "wall", "trash", "fix"}
ES_HINT_WORDS = {"el", "la", "los", "las", "del", "en", "un", "una", "unos", "unas", "hay", "es",
                 "y", "mi", "mis", "su", "sus", "con", "muy", "grande", "lleva", "hace", "tiene",
                 "tengo", "pero", "porque", "gracias", "favor", "ayuda", "días", "semana", "basura",
                 "luz", "número", "teléfono", "usted", "será", "fue", "esta", "está", "hoyo",
                 "bache", "coche", "carro", "acera", "vecino", "parque", "árbol", "agua"}
EN_HINT_WORDS -= {"a"} | ES_HINT_WORDS  # "a" is a Spanish word too


def hint_words(text):
    return re.findall(r"[a-záéíóúñü']+", text.lower())


def english_score(text):
    return sum(w in EN_HINT_WORDS for w in hint_words(text))


def spanish_score(text):
    return sum(w in ES_HINT_WORDS for w in hint_words(text))


def english_or_spanish(text):
    """Counts English and Spanish words. Returns "English", "Spanish", or None if unclear."""
    en, es = english_score(text), spanish_score(text)
    if en >= 2 and en >= 2 * es:
        return "English"
    if es >= 2 and es >= 2 * en:
        return "Spanish"
    return None


def normalize_language(name):
    """Turns answers like "español", "es", "Spanish (Mexico)" or "Inglés" into one name."""
    clean = name.strip().strip(".").strip()
    low = clean.lower()
    if low in ("en", "eng", "inglés", "ingles") or low.startswith("english"):
        return "English"
    if low in ("es", "spa", "español", "espanol", "castellano", "castilian") or low.startswith("spanish"):
        return "Spanish"
    return clean


def is_english(language):
    return normalize_language(language) == "English"


def fix_language(language, message):
    """The LLM often mixes up English and Spanish. The words of the message decide between them."""
    language = normalize_language(language)
    hint = english_or_spanish(message)
    if language != "English" and (hint == "English" or looks_english(message)) and hint != "Spanish":
        return "English"
    if language == "English" and hint == "Spanish":
        return "Spanish"
    return language


def good_english(text, source):
    """True if `text` is a real English translation of the non-English `source`."""
    if not text.strip() or text.strip() == source.strip():
        return False
    if english_or_spanish(text) == "Spanish" or has_cjk(text):
        return False
    return all(token in text for token in digit_tokens(source))


def good_translation(text, language, source):
    """True if `text` looks like a real translation of `source` into `language`."""
    if looks_english(text) or english_or_spanish(text) == "English":
        return False
    if normalize_language(language) == "Spanish" and spanish_score(text) == 0:
        return False
    if has_cjk(text) and not any(name in language.lower() for name in CJK_LANGS):
        return False
    return all(token in text for token in digit_tokens(source))


instruction = """You are a language assistant for a city 311 service.
Your job is to identify the language of a resident's message
and translate it into English when needed.
You must also translate English replies into the resident's language.
Follow the task instructions carefully and return accurate translations."""

# [CHANGE 3] context: rules 7, 8, 9, 10 are new / rewritten
context = """This is a city 311 service that helps residents report problems.

Rules:
1. Identify the language correctly and give its name in English, such as Spanish, Chinese, Vietnamese.
   Write Chinese as "Chinese", not "Mandarin".
2. Decide the language only from the sentence words, never from street names.
   A sentence with words like the, is, there, are, near is English,
   even if the street name looks Spanish, French or Italian.
3. If the message is not in English, translate the entire message into clear English.
4. Preserve street names, addresses, ticket numbers, phone numbers, email addresses
   and other important names exactly as written.
   Names such as Calle Luna or Via Fiore must keep words like Calle and Via.
5. When translating an English reply, keep all ticket numbers,
   street names, addresses, and phone numbers unchanged.
6. Do not add information that is not in the original message.
7. Write the translation only in the target language and its own script.
   Do not mix in other languages or other writing systems.
8. Never answer in English when the task asks for another language."""

# [CHANGE 4] examples: Example 4 is new (English message with a foreign-looking street)
examples = """Example 1:
Task: Find the language and translate to English.
Message: There is a broken streetlight on Pine Street.
Output: {"language": "English", "text": "There is a broken streetlight on Pine Street."}

Example 2:
Task: Find the language and translate to English.
Message: Hay un bache grande en Pine Street.
Output: {"language": "Spanish", "text": "There is a large pothole on Pine Street."}

Example 3:
Task: Translate to Spanish.
Message: Your ticket number is T-0001.
Output: {"text": "Su número de ticket es T-0001."}

Example 4:
Task: Find the language and translate to English.
Message: There is a fallen branch on Avenida Sol near the school.
Output: {"language": "English", "text": "There is a fallen branch on Avenida Sol near the school."}"""

output_format = """Return valid JSON only.

For the task "Find the language and translate to English",
return exactly these two keys:
{
    "language": "the language name in English",
    "text": "the English translation"
}

For a translation task, return exactly this key:
{
    "text": "the translated text"
}

All values must be strings.
Do not include explanations or additional text outside the JSON."""


def build_prompt(task, message):
    prompt = f"""<instruction>{instruction}</instruction>
<context>{context}</context>
<examples>{examples}</examples>
<output_format>{output_format}</output_format>
<query>Task: {task} Message: {message}
Output:</query>"""
    return prompt


# [CHANGE 5] ask(): new parameter "check", num_predict 500 -> 1000, and a fallback
def ask(task, message, required_keys, check=None):
    last_valid = None
    for attempt in range(3):
        prompt = build_prompt(task, message)

        output = ollama.generate(
            model="llama3.2",
            prompt=prompt,
            format="json",
            options={"num_predict": 1000}
        )

        answer = read_json(output.response)

        if isinstance(answer, dict):
            if all(
                isinstance(answer.get(key), str) and answer[key].strip()
                for key in required_keys
            ):
                last_valid = answer
                if check is None or check(answer):
                    return answer

    # All 3 tries failed the check: use the last usable answer if there is one.
    if last_valid is not None:
        return last_valid

    raise ValueError("The LLM could not provide a valid answer after 3 tries.")


# [CHANGE 6] translate_inbound(): strip the language name, English override, checked back-translation
def detect_and_translate(message):
    """Finds the language of `message` and its English text. Returns (language, english)."""
    def usable(answer):
        language = fix_language(answer["language"], message)
        return language == "English" or good_english(answer["text"], message)

    answer = ask(
        "Find the language and translate to English.",
        message,
        ["language", "text"],
        check=usable
    )

    # An English sentence with a foreign-looking street name is still English,
    # and a Spanish sentence with an English street name is still Spanish.
    language = fix_language(answer["language"], message)

    if language == "English":
        return language, message

    english = answer["text"]
    if not good_english(english, message):
        # The LLM kept the message in Spanish (or another language): ask only for the translation.
        english = ask(
            "Translate to English.",
            message,
            ["text"],
            check=lambda a: good_english(a["text"], message)
        )["text"]
    return language, english


def translate_inbound(message):
    language, english = detect_and_translate(message)

    if language == "English":
        back_translation = None
    else:
        back_answer = ask(
            "Translate to " + language + ".",
            english,
            ["text"],
            check=lambda a: good_translation(a["text"], language, english)
        )

        back_translation = back_answer["text"]

    return {
        "language": language,
        "english": english,
        "back_translation": back_translation
    }


# [CHANGE 7] translate_reply(): checked translation
def translate_reply(reply, language):
    language = normalize_language(language)
    if language == "English":
        translated_reply = reply
    else:
        answer = ask(
            "Translate to " + language + ".",
            reply,
            ["text"],
            check=lambda a: good_translation(a["text"], language, reply)
        )

        translated_reply = answer["text"]

    return {
        "translated_reply": translated_reply
    }


if __name__ == "__main__":
    message = input("Message: ")
    inbound = translate_inbound(message)
    print(inbound)
    print(translate_reply("Your ticket number is T-0001.", inbound["language"]))
