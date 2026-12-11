# CityLink311

**A local, AI-powered assistant for Tacoma city-service reports and follow-up conversations.**

CityLink311 helps residents report city problems in everyday language, receive a ticket number and policy-based guidance, and provide missing details through a continuing conversation. It also gives staff a searchable view of saved tickets and a dashboard of reporting activity.

The project brings together a browser-based resident chat, a staff console, terminal chat, and JSON batch processing. It runs locally using **Ollama** and the **`llama3.2`** model.

> **Demo project:** CityLink311 is a local prototype, **not** an official Tacoma FIRST 311 submission service. For emergencies, call **911**.

## Demo Video

[![CityLink311 Demo Video](https://img.youtube.com/vi/Fqz3Rqc9RE4/hqdefault.jpg)](https://youtu.be/Fqz3Rqc9RE4)

▶️ Watch the explainer video: https://youtu.be/Fqz3Rqc9RE4

## What CityLink311 Can Do

### Understand and route city reports

Residents can describe issues such as potholes, broken street lights, damaged traffic signs, sidewalk problems, illegal dumping, graffiti, overgrown plants, animal concerns, or noise complaints. CityLink311 identifies the message's purpose, extracts useful details such as the location and work needed, and routes city problems to a relevant department when possible.

Supported departments include **Public Works**, **Environmental Services**, **Planning & Development Services**, **Animal Control**, **Tacoma Police Department**, and **Tacoma FIRST 311 customer service**. A report is still recorded when a resident provides only part of the information needed to act on it.

### Recognize duplicate reports

Before making another city-problem ticket, the assistant checks existing open reports for the same department, issue, and compatible location. It considers street names, directions, cross streets, and the problem itself; different wording, dates, or languages do not automatically make an issue new.

When a match is found, the report is added to the **existing ticket** and its `report_count` increases. Reports about different issues or conflicting locations remain separate.

### Ask for missing details and continue the conversation

The assistant can ask for essential details in the same reply as the ticket acknowledgment. For example, “The street light outside my house is out” needs a usable location, while dumped garbage may require clarification about public or private property.

In browser and terminal chat, residents can answer without repeating their original report. The system associates a genuine follow-up with the **same ticket**, saves it in the report's `follow_ups` history, and updates missing information or the assigned department when appropriate. **A follow-up does not increase `report_count`.**

Pending conversations are tracked separately for each sender. An unrelated message does not erase an unfinished report; the browser's **+** button and terminal `/new` command let a resident start a different report.

### Provide grounded service guidance

Replies acknowledge the ticket, identify the responsible department when known, and explain next steps using the included [Tacoma FIRST 311 policy summary](data/policy.txt). Where a matching policy gives an estimated completion time, the system can include it. For repeat reports, it may also calculate an estimated completion date from the original report date, counting business days from Monday through Friday.

The system selects applicable policy text and checks supported claims. If it cannot confirm a deadline, it avoids inventing one. The included policy file is a project reference, not a live city-service status feed.

### Support multiple languages, questions, and special cases

Residents can write in different languages. Messages are translated into English for internal processing, and the assistant attempts to respond in the resident's language. Checks help preserve important details such as street numbers, dates, ticket IDs, and policy information.

CityLink311 also distinguishes **city-service questions** from **unrelated messages** (such as weather questions) and **requests for another resident's private information**. It offers service-scope guidance for unrelated messages and refuses to share someone else's identity, contact details, or report text.

Personal information is redacted before downstream classification and routing tools receive the message. Original incoming messages and their replies are retained in the **local ticket record** for staff review; sender numbers are masked and original text is hidden by default in the staff interface. Non-city messages also have locally saved records and replies.

## Explore the Browser Interface

The browser app presents connected resident and staff views, backed by the same local ticket data.

| View | What users can do |
| --- | --- |
| **Resident phone** | Send a report or question in a mobile-style chat, read the assistant's reply, see the current ticket and outstanding details, answer follow-up questions, try sample messages, and switch demo sender identities. Use **+** to begin another report. |
| **Staff console — Tickets** | Search by ticket ID or location; filter by department; sort by first report date or report count; open a ticket to see its details, reports, replies, and follow-up timeline. Sender numbers and original messages can be revealed for local review. |
| **Staff console — Dashboard** | View ticket and message totals, duplicate reports, follow-up answers, missing locations, department distribution, most-reported issues, and daily message activity. |

The staff views update after chat activity and check for ticket changes every **two seconds**. The interface is built with HTML, CSS, and JavaScript and is served by the local Python application; **no separate front-end build is needed**.

## Try a Complete Conversation

The web demo includes sample tickets so you can try the full workflow:

1. In **Resident phone**, send `The street light outside my house is out.` CityLink311 creates a ticket and asks for a more specific location.
2. Reply `At N 12th St and Pine St.` The answer is saved as a **follow-up on the same ticket**, without increasing its report count.
3. Open **Staff console → Tickets** to inspect that ticket's details and conversation timeline. Visit **Dashboard** to see the updated reporting totals.
4. Return to the resident view, select **+**, and try `The street light at N 8th St and Pine St is out.` This lets you explore matching against the preloaded street-light ticket `T-0001`.
5. For a multilingual follow-up, try `Tiraron basura cerca de Wright Park.` and then `Está en la acera pública.`
6. For other message types, try `Who reported the mattress on S 56th St?` or `What's the weather this weekend?`

These are demonstration scenarios. Actual classifications and replies depend on the local model and should be verified during a live run.

## Getting Started

### Requirements

- **Python 3.10 or later**
- **Ollama** with the **`llama3.2`** model
- A modern web browser

Run the following commands from the project root (the folder containing `main.py`).

### 1. Install Python dependencies

**macOS / Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Prepare the local model

Start the Ollama application, or run `ollama serve` in a separate terminal if Ollama is not already running. Download the model once:

```sh
ollama pull llama3.2
```

### 3. Start the browser app

```sh
python main.py --web
```

Open **http://127.0.0.1:8000** in your browser. Keep the server running while using CityLink311; press **Ctrl+C** in the terminal to stop it.

To run on another port:

```sh
python main.py --web --port 8001
```

Then open **http://127.0.0.1:8001**. Open the page through the running Python server, **not** by double-clicking `frontend/index.html`, because the interface uses the local Python API.

### Other ways to use the assistant

**Interactive terminal chat:**

```sh
python main.py --chat
```

Type a message at the prompt, use `/new` to begin another report, or `/quit` to exit. You can also use a named demo sender: `python main.py --chat --sender resident-a`.

**Process a JSON message file:**

```sh
python main.py data/step3_messages.json
```

Batch messages are read in file order. Each JSON object needs `time`, `sender`, `location`, and `message`; `location` may be `null` or an object with `latitude`, `longitude`, and `accuracy_m` values. Results are saved to `data/tickets.json`.

## Demo Data and Ticket Storage

- [data/sample_tickets.json](data/sample_tickets.json) contains **10 sample tickets with 13 reports** for the browser demo, including ticket `T-0001`.
- [data/tickets.json](data/tickets.json) is the **working local ticket store**. It includes saved incoming messages, replies, and associated follow-ups. Ticket writes use a temporary file before replacing the previous JSON file.
- **Opening or reloading the browser page resets the shared demo** to the sample tickets and clears conversation state. Save a copy of `data/tickets.json` beforehand if you want to keep your results. Other open tabs may need to reload after a reset.
- Terminal chat and JSON batch processing use the existing ticket store without automatically resetting it. The **+** button and `/new` clear pending conversation context but do not delete tickets. Use one running mode at a time with the shared ticket file.

This is a local teaching prototype; do not use it to submit official city requests or store real residents' sensitive information.

## Project Structure

```text
CityLink311/
├── frontend/index.html       # Resident chat, staff console, dashboard
├── main.py                   # Web server, terminal chat, batch entry point
├── conversation.py           # Conversation context and follow-up handling
├── ticket_store.py           # Ticket records and local JSON persistence
├── llm/                      # Classification, translation, privacy,
│                            # routing, extraction, matching, replies
├── data/                     # Policy, demo tickets, example messages
├── tests/test_conversation.py
├── requirements.txt
└── README.md
```

Resident-facing conversational steps use `ollama.chat()`; separate internal language-model tasks may use `ollama.generate()`. Both run through the local Ollama service.

## Testing

The project includes automated tests for conversation state, follow-up behavior, ticket persistence, translation checks, and the local web API. From the project root, run:

```sh
python -m unittest discover -s tests -v
```

The automated tests use controlled model responses; they do **not** establish real-model reliability on their own. Test the browser and terminal workflows with Ollama running before demonstrating or deploying the prototype.

## Data Attribution

Reports in `data/cases.json` are from [SeeClickFix](https://seeclickfix.com/), Tacoma, Washington, under [CC BY-NC-SA 3.0 US](https://creativecommons.org/licenses/by-nc-sa/3.0/us/). The project uses a summary of [Tacoma FIRST 311 service information](https://tacoma.gov/services/tacoma-first-311-services/) in `data/policy.txt`.
