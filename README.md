<div align="center">

# Agentic AI Travel Planner

A travel planning assistant built with LangChain and Streamlit. Describe a trip, and an AI agent
searches flights, picks a hotel, checks the weather, groups attractions into sensible days and
works out the budget, using tools rather than guessing. The result is a day-by-day itinerary you can
read on screen or download as Markdown or JSON.

The app works out of the box with no API key (a rule-based planner drives the same tools), and
switches to an LLM agent as soon as you add a key for OpenAI, Google Gemini, Groq or Anthropic.

**[Live App →](https://atlas-platform.streamlit.app)**

</div>

---

## Why this project

**The problem.** Planning a trip means juggling flights, hotels and attractions while weighing time,
budget, weather and distance. Travellers hop between sites, compare inconsistent information and end
up with itineraries that are inefficient or unrealistic.

**The use case.** Travel agencies, hotel platforms and airline aggregators are moving to AI-driven
self-service planning that can reduce support load, personalise recommendations, automate itinerary
design and save travellers time and money.

**What this system does.** It takes a trip request, calls the right tools in the right order, reasons
over what comes back and produces a complete 3 to 7 day plan: flights, accommodation, weather for each
day, a day-wise itinerary, a budget breakdown and an explanation of why each choice was made, as clean
JSON and as readable text.

---

## Features

- **Three ways to plan.** _Fast_ (the default for AI engines): the tools run in code and the model is
  called once to choose and write the plan, usually in a few seconds. _Autonomous agent_: a LangChain
  agent calls seven tools (flights, hotels, attractions, day grouping, weather, budget, city list) on
  its own, step by step, with a live log. _Rule-based_: no model at all, instant, works without a key.
- **Verified output.** The agent only returns ids and prose. Every fare, time, hotel rate and total
  is re-read from the datasets afterwards, so the numbers on screen cannot be invented by a model.
- **Realistic itineraries.** Sights are grouped by location so each day is compact, ordered morning to
  evening, and shortened on arrival and departure days to match the actual flight times. Far-away
  sights (such as Kumbhalgarh from Udaipur) get a day of their own.
- **Flights.** Cheapest, fastest or best-value ranking, weekday-aware schedules, and one-stop
  connections through the big hubs when a route has no direct flight.
- **Weather.** Live forecast from Open-Meteo for the next ~16 days. Dates further out show the actual
  weather on the same dates last year, clearly labelled. Responses are cached and the plan carries on if
  the service is down.
- **Budget.** Flights, hotel, food and local transport, and entry tickets, all for the whole group. If a
  budget is set, the planner steps down one hotel band at a time, then leaves out paid attractions,
  until the plan fits. If nothing can fit, it shows the cheapest plan and says by how much it is over.
- **Resilient.** If the AI agent fails (bad key, rate limit, malformed answer) the rule-based planner
  takes over and the plan says so.
- **Plain-English requests.** "4 days in Goa from Delhi in March for two, around 60k, we like beaches
  and seafood" is parsed into a structured request first.

---

### Interface and credibility features

- **Light, faded dark and auto themes.** One set of design tokens drives every colour, including
  Streamlit's own widgets, so the two themes cannot drift apart. Dark is a soft charcoal with an
  off-white text colour rather than black on white. The colour pairs are tested for WCAG AA contrast.
- **Independent quality checks.** A panel of nine checks re-derives prices, schedules and timings from the
  datasets instead of trusting the planner: flights match the route and run on the travel day, fares and
  rates match their records, the budget adds up, each day fits the time the flights leave free, no sight is
  repeated, days are compact, weather is covered, the hotel suits the style, and the plan fits the budget.
  The tests show the checks catch a tampered total or price.
- **Other options we considered.** Alternative hotels and flights with the exact effect on the trip total,
  plus a what-if panel: pick another hotel or flight and the plan, checks and totals recalculate instantly
  with no model call and no network request.
- **Trip insights.** Per-day stops, hours and route length (with excursion days flagged), sights and free
  entries, how many of the city's five best-rated sights are included, and cost per person per day.
- **Charts and map.** A budget donut, a temperature and rain chart, and an interactive map with one colour
  per day, a line along each day's route and a tooltip on every stop.
- **One-click examples** that fill the form, for quick demos.
- **No secrets in the browser.** The model API key is read only from your `.env` file. The sidebar shows
  whether a key was found but has no field to type one.

---

## Quick start

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

That is enough to try it with the rule-based engine. To use an AI agent, copy `.env.example` to
`.env` and add one key. The app reads it from the environment, and the sidebar shows whether it was found.
There is no key field in the interface, so nothing secret is ever typed into the browser.

| Provider      | Environment variable | Default model         |
| ------------- | -------------------- | --------------------- |
| OpenAI        | `OPENAI_API_KEY`     | `gpt-5.4-mini`        |
| Google Gemini | `GOOGLE_API_KEY`     | `gemini-flash-latest` |
| Groq          | `GROQ_API_KEY`       | `openai/gpt-oss-120b` |
| Anthropic     | `ANTHROPIC_API_KEY`  | `claude-haiku-5-5`    |

Model names change often. If your account does not have the default, change the model in the sidebar or
set `OPENAI_MODEL`, `GOOGLE_MODEL`, `GROQ_MODEL` or `ANTHROPIC_MODEL` in `.env`. Gemini and Groq have
offered free tiers, which is handy for a student project; check their current limits.

---

## Modes and speed

| Mode             | How it works                                                                                                                                                                                                          | Speed                                                                     |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| Rule-based       | Fixed rules drive the tools. No model.                                                                                                                                                                                | Instant (plus one weather request).                                       |
| Fast             | Flights, hotels, day plan and weather are gathered in code, then **one** model call chooses a flight each way and a hotel from those lists and writes the summary, reasoning and day notes. About 1,300 input tokens. | A few seconds.                                                            |
| Autonomous agent | The model decides which tool to call and when. Each step resends the tool descriptions and the whole conversation, so one trip costs about 17,000 tokens.                                                             | Slower. On free tiers with a tokens-per-minute limit it can take minutes. |

In every mode the same assembler re-reads the choices from the datasets, so a model can choose and
explain but cannot change a price. In Fast mode the model may only pick options that were on the lists
it was shown; anything else is rejected and the rule-based plan is used instead.

Fast mode also makes the AI planner fail fast: its client does not sleep on retries and gives up after
30 seconds, and low reasoning effort is requested on models that support it (gpt-oss, gpt-5). If a
provider is throttled, you get the rule-based plan straight away, with a note saying why.

---

## How it works

```
 Streamlit UI (app.py, ui/)
      |  TripRequest
      v
 planner.plan_trip ---> AI agent (LangChain create_agent) ---> TripDraft (ids + prose)
      |        (or fast mode: tools run in code, one model call chooses and writes)
      |                        | calls
      |                        v
      |        flights | hotels | places | weather | budget      (travel_agent/tools)
      |                        ^
      +---> rule-based planner (same tools, fixed rules) -----> TripDraft
                                         |
                                         v
                      assembler.assemble_plan
          (re-reads ids from the datasets, adds weather, recomputes the budget)
                                         |
                                         v
                       TripPlan ---> UI, Markdown, JSON
```

The agent is built with `langchain.agents.create_agent`, which runs the tool-calling (ReAct) loop on
LangGraph. Its final answer is a `TripDraft` delivered through a tool call (`ToolStrategy`), which every
tool-calling provider supports. The system prompt in `travel_agent/prompts.py` lays out the workflow.

---

### The tools

| Tool                    | What it does                                                                                                              |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `search_flights`        | Ranked flights for a date: direct first, one-stop connections if none. Tags the cheapest, fastest and best-value options. |
| `recommend_hotels`      | Hotels by star band, rating, price and amenities, ranked by value for money.                                              |
| `discover_places`       | Attractions ranked by rating and how well they match the traveller's interests.                                           |
| `group_places_by_day`   | Compact, time-boxed groups of sights per day, with shorter first and last days.                                           |
| `get_weather_forecast`  | Daily condition, temperatures, rain chance, wind and a practical advisory.                                                |
| `estimate_trip_budget`  | Flights + hotel + food and local transport + tickets, and whether it fits the budget.                                     |
| `list_supported_cities` | The cities covered by the data.                                                                                           |

Every tool returns JSON, and failures come back as `{"error": "..."}` so the agent can read the message
and try again instead of crashing.

---

### Day grouping

Each sight is worth something (rating, plus a bonus for matching the traveller's interests) and costs
something (it spreads the day out). A small local search chooses which sights go on which day to maximise
value minus spread, inside each day's time budget. Excursions count their road time, and sights in the
same far-off area share one trip. See `travel_agent/tools/places.py`.

---

## Data

All data lives in `data/` as plain JSON and is rebuilt by `python scripts/build_datasets.py`.

| File           | Records | What is real, what is modelled                                                                                                                                                                                 |
| -------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cities.json`  | 14      | Real cities, coordinates, airport codes and best seasons.                                                                                                                                                      |
| `hotels.json`  | 108     | Real, well-known properties with their neighbourhood and star category. **Guest ratings and nightly rates are indicative**, not live.                                                                          |
| `places.json`  | 167     | Real attractions with approximate coordinates. **Ratings and entry fees (Indian adult) are indicative**; fees change.                                                                                          |
| `flights.json` | 638     | Real airports and carriers, and a realistic hub-and-spoke route network. **Schedules, flight numbers and fares are modelled** from distance, time of day and carrier (there is no free source for real fares). |

Cities: Delhi, Mumbai, Bengaluru, Hyderabad, Chennai, Kolkata, Goa, Jaipur, Udaipur, Kochi, Varanasi,
Amritsar, Ahmedabad and Srinagar. Treat every price in the app as a planning estimate.

No SQL database is used: the brief specifies JSON datasets, so they are loaded once and indexed in memory (by route, city and id) for fast look-ups.

**Using your own files.** Copy your `flights.json`, `hotels.json` and `places.json` into `data/` (or set
`TRAVEL_DATA_DIR`). The loader accepts common alternative field names (`from`/`to`, `fare`,
`star_rating`, `type`, and so on), converts durations such as `2h 30m` and 10-point ratings, and skips
rows it cannot repair. The sidebar shows how many records were loaded. Cities must appear in
`cities.json`.

Canonical record shapes (`operating_days` uses Monday = 0, so the flight below does not run on Fridays):

```json
{"flight_id": "6E2774", "airline": "IndiGo", "flight_number": "6E 2774", "source": "Delhi", "destination": "Goa",
 "departure_time": "12:00", "arrival_time": "14:35", "duration_minutes": 155, "price_inr": 5800, "stops": 0,
 "operating_days": [0, 1, 2, 3, 5, 6]}

{"hotel_id": "H-GOI-02", "name": "The Leela Goa", "city": "Goa", "area": "Cavelossim", "stars": 5, "rating": 4.6,
 "price_per_night_inr": 17000, "category": "resort", "amenities": ["beach", "pool", "spa", "gym", "restaurant", "bar", "wifi"]}

{"place_id": "P-GOI-01", "name": "Baga Beach", "city": "Goa", "category": "beach", "rating": 4.2,
 "avg_visit_hours": 2.5, "entry_fee_inr": 0, "latitude": 15.5551, "longitude": 73.7517,
 "best_time": "afternoon", "description": "Lively beach with shacks, water sports and sunset music."}
```

---

## Project structure

```
app.py                      Streamlit entry point
ui/                         theme.py (tokens and CSS), views.py (components), charts.py (SVG charts)
travel_agent/
  config.py                 settings, cost assumptions, provider defaults
  schemas.py                pydantic models: records, requests, agent output, results
  data_loader.py            JSON loading with field-name normalisation
  tools/                    flights, hotels, places, weather, budget, langchain_tools
  agent.py                  LangChain agent runner and plain-English parser
  fast_planner.py           fast mode: tools in code, one model call
  insights.py               independent quality checks, route metrics, alternatives
  refine.py                 what-if changes (swap hotel or flights) without a model call
  rule_based.py             the no-key planner (same tools, fixed rules)
  assembler.py              turns a draft into a verified TripPlan
  planner.py                entry points and the AI-to-rules fallback
  llm.py, prompts.py        provider factory and prompts
  export.py                 Markdown and JSON output
data/                       the four JSON datasets
scripts/                    build_datasets.py and the curated seed files
tests/                      166 tests, no network or API key needed
```

---

## Configuration

The product name and tagline are two constants at the top of `ui/views.py` (BRAND_NAME and BRAND_TAGLINE).
Colours live in `ui/theme.py` as design tokens, one set for light and one for dark.

Cost assumptions and limits are in `travel_agent/config.py`: food and local transport per person per day
(1,200 / 2,200 / 4,500 rupees for budget / comfort / luxury), the star band for each style, 2 people per
room, 3 to 7 day trips, and the sightseeing time per day.

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite covers the datasets and loader, every tool, the weather client (parsing, forecast horizon,
caching, failure), the rule-based planner across scenarios and budgets, the assembler's validation, the
exports, the quality checks (including proof that they catch a tampered total or price), the what-if
recalculation, the theme tokens (including WCAG contrast for both themes), the SVG charts, and the
Streamlit app through its headless test harness. The agent loop is tested end to end with a scripted model
that makes real tool calls, so no key is needed. A live LLM was not exercised in
testing, so try your provider once and adjust the model name if needed.

---

## Troubleshooting

- **It takes minutes to answer**: use Fast mode (sidebar). The Autonomous agent mode sends the whole
  conversation on every step and can run into free-tier token limits. Also try a smaller model such
  as `openai/gpt-oss-20b`. Rule-based mode is always instant.

- **"The API key was rejected" or "rate limit"**: the plan is built by the rule-based planner instead and
  says so. Fix the key or try another provider.
- **"The provider does not recognise that model name"**: change the model in the sidebar.
- **Weather shows "unavailable"**: the machine could not reach `api.open-meteo.com`. The plan is still
  complete; the forecast appears when the network is back (responses are cached in `.cache/`).
- **A city is not recognised**: use one of the 14 supported cities. Common aliases and spelling slips
  (Bangalore, Cochin, Banaras) are understood.
