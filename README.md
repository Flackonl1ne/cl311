# CityLink311

CityLink311 is a local AI assistant for Tacoma FIRST 311 service requests. It helps residents report city problems in their own language and helps staff organize those messages into actionable tickets. Residents can describe an issue, receive a ticket number and policy-based next steps, and answer follow-up questions without starting another report.

The project includes a browser-based resident chat, a staff console with ticket details and a dashboard, an interactive terminal chat, and JSON batch processing. All model inference runs locally through Ollama using `llama3.2`.

## Explainer Video

## What CityLink311 can do

### Understand and route resident reports

- Detect the message's language and translate it into English for processing, then translate the reply back into the resident's language.
- Extract the problem location, when it was observed, and the work the crew needs to do.
- Route reports to Public Works, Environmental Services, Planning & Development Services, Animal Control, Tacoma Police Department, or Tacoma FIRST 311 customer service.
- Record individual problems even when only one resident reports them or some details are missing.

The policy covers issues such as potholes, broken street lights, damaged traffic signs, sidewalk problems, illegal dumping, water pollution, overgrown plants, graffiti, animal problems, and noise complaints. Public or private property information helps determine the correct department for issues such as dumped garbage.

### Keep one ticket for the same problem

CityLink311 compares a new report with open tickets for the same department and a compatible location. It considers the specific issue, address, cross streets, and street directions when deciding whether reports describe the same problem.

A matching report is added to the existing ticket and increases its `report_count`. Different wording, languages, or reporting dates can still refer to the same problem. Problems with conflicting locations or clearly different issues are kept separate.

### Ask for missing details and remember the conversation

When a report is missing essential information, the assistant creates the ticket and asks for the needed details in the same reply. These may include a street address or cross streets, public or private property, the affected fixture, or where to find the issue within a site. Vague descriptions such as “outside my house” prompt a request for a more specific location.

In browser and terminal chat, the assistant remembers each sender's pending ticket and outstanding questions. It checks whether the next message supplements that problem, fills in the missing information, and asks again if essential details are still needed. Property or asset details can also update the department assignment.

Follow-up answers are saved under the original report in `follow_ups`. They keep the same ticket number and do **not** increase `report_count`. Different senders have separate conversation contexts, and an unrelated question does not discard a pending report. The browser's **+** button and the terminal's `/new` command clear the selected sender's pending conversation so they can begin another report.

### Explain what happens next using city policy

Each incoming message receives one combined reply containing the acknowledgment, next steps, and any follow-up questions. Service replies identify the ticket number and assigned department, and provide the estimated completion time when a matching policy is available. Service facts come from [data/policy.txt](data/policy.txt); ticket numbers and report history come from the ticket records.

The model selects a relevant policy entry, and the program copies its wording into the English reply. Fact checking and policy membership checks support this process. For repeat reports, the reply identifies the existing ticket and can calculate its estimated completion date from the first report and the policy's business-day estimate, counting Monday through Friday. If an estimate cannot be confirmed, the assistant acknowledges the ticket without inventing a deadline.

### Handle service questions, unusual messages, and privacy requests

- Answer city-service questions using the supplied policy, such as questions about reporting channels or desk hours.
- Recognize unrelated messages, such as weather questions, and provide guidance about the 311 service scope.
- Politely refuse requests for another resident's identity, contact details, or original report text.
- Redact names, phone numbers, and email addresses before passing the translated message to downstream classification, routing, extraction, and matching tools.
- Keep raw messages and sender information in the ticket history for staff review while giving reply generation only the relevant ticket summary and redacted message.

Structured JSON checks validate model output. Translation checks help preserve ticket IDs, address numbers, policy numbers, and policy URLs, and screen outgoing replies for contact details and redaction markers.

## Browser experience

### Resident phone

The **Resident phone** view provides a mobile-style chat connected to the Python assistant. Residents can send reports, answer follow-up questions, and see their current ticket number, department, and outstanding details. The **Sending from** field lets you try separate resident identities, and clickable example messages help demonstrate the workflow.

### Staff console

The **Staff console** reads the same saved tickets used by the resident chat. It includes:

- A ticket list searchable by ticket ID or location, with a department filter and sorting by first report time or report count.
- A detail page showing the assigned department, location, observation time, crew needs, and report count.
- A report timeline containing original reports, outgoing replies, and follow-up answers. Original report text can be revealed for review; sender numbers are masked by default and can also be revealed.
- A dashboard showing total tickets, messages received, duplicate reports merged, follow-up answers, and city tickets missing a location, plus department totals, the most reported problems, and daily message volume.

Chat responses immediately refresh the staff views, and the page also checks for ticket updates every two seconds.

## Setup

Install Python 3.10 or newer and Ollama. Run the following commands from the repository folder containing `main.py`.

### 1. Create a Python environment

On macOS or Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Start the local model service

Start the Ollama application, or run this command in a separate terminal and leave it running:

```sh
ollama serve
```

Download the model if it is not already installed:

```sh
ollama pull llama3.2
```

### 3. Open the web app

In the terminal with the Python environment activated:

```sh
python main.py --web
```

Open **http://127.0.0.1:8000** in a browser. The Python server serves the page and its API; open this address rather than double-clicking `frontend/index.html`. Keep the server terminal open while using the app, and press `Ctrl+C` to stop it.

To use another port:

```sh
python main.py --web --port 8001
```

Then open **http://127.0.0.1:8001**.

The front end uses plain HTML, CSS, and JavaScript, and the HTTP server uses Python's standard library. No npm installation or front-end build step is needed.

## Try the complete workflow

1. In **Resident phone**, send `The street light outside my house is out.` The assistant creates a ticket and asks for a location.
2. Reply `At N 12th St and Pine St.` The location is added to that same ticket as a follow-up, with the report count still at one.
3. Open **Staff console** and inspect the ticket's details and timeline. Open **Dashboard** to see the updated totals.
4. Return to the resident view and use **+** to start another report. Send `The street light at N 8th St and Pine St is out.` This demonstrates matching against the existing street-light sample ticket, `T-0001`.
5. Try `Tiraron basura cerca de Wright Park.` followed by `Está en la acera pública.` to exercise multilingual reporting and property clarification.
6. Send `Who reported the mattress on S 56th St?` to see the privacy refusal, or `What's the weather this weekend?` to see handling of an unrelated question.


## Ticket storage and demo sessions

[data/tickets.json](data/tickets.json) holds the working ticket list.

Unrelated messages, city questions, and privacy requests are also recorded with their replies. Ticket saves write a complete temporary JSON file before replacing the previous file.

The browser demo begins with **10 sample tickets and 13 reports** from [data/sample_tickets.json](data/sample_tickets.json). Sample IDs `T-0001` through `T-0010` follow the first report's chronological order. Opening or reloading the page restores these samples into `data/tickets.json` and clears the shared conversation state. All browser tabs share this demo session; opening a new session asks older tabs to reload before continuing. Copy the working ticket file elsewhere first if you want to keep a browser session's results.

Terminal chat and batch processing load the existing working ticket file without resetting it. The **+** button and `/new` clear conversation context without deleting saved tickets. Keep one running mode at a time when working with the shared ticket file.

## Data attribution

Reports in `data/cases.json` are from SeeClickFix (seeclickfix.com), Tacoma, WA, under [CC BY-NC-SA 3.0 US](https://creativecommons.org/licenses/by-nc-sa/3.0/us/).
