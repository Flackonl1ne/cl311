# CityLink311 front-end prototype

A clickable prototype of the two sides of CityLink311:

- **Resident phone**: a mobile chat. The first message creates a ticket at once. If the crew still needs something (the location, or whether garbage is on public or private property), the same reply asks for it, and the resident's answer is saved to that ticket as a follow-up. The **+** button starts a new report, like `/new` in `python main.py --chat`.
- **Staff console**: a ticket list with search, a department filter and sorting; a ticket detail page with the report timeline and chat follow-ups; and a dashboard. Tickets created in the phone chat appear here right away.

## How to open it

No installation and no build step. Open `frontend/index.html` in any modern browser (Chrome, Edge, Firefox or Safari). Double-clicking the file is enough; no local server is needed.

It also works offline. With internet, it loads the Inter font from Google Fonts; without internet, it falls back to the system font.

## Tech stack

- One HTML file with plain HTML, CSS and JavaScript (ES2020).
- No framework, no npm packages, no build tools.
- The only external resource is the optional Google Fonts stylesheet.

## Limits

- **Replies are simulated in the browser.** The page does not call the Python backend or Ollama. It uses keyword rules and the reply wording from `data/policy.txt` to imitate the Phase 3 conversation flow in `conversation.py`. Messages worded differently from the examples may not be recognised.
- **Nothing is saved.** The page starts from sample tickets based on `data/step3_messages.json`. Reloading the page resets it, and it never reads or writes `data/tickets.json`.

## Try it

The panel next to the phone has example messages. Click one to put it in the message box, then press Enter:

1. `The street light outside my house is out.` creates a ticket and asks where it is.
2. `At N 12th St and Pine St.` saves the location to the same ticket.
3. `Tiraron basura cerca de Wright Park.` (Spanish) asks whether it is public or private property.
4. `Está en la acera pública.` saves the answer.
5. `The street light at N 8th St and Pine St is out.` is added to the existing ticket T-0002.
6. `Who reported the mattress on S 56th St?` is refused, since it asks for private data.

Then switch to **Staff console** to see the new tickets, open one to see its follow-up, or check the **Dashboard**.
