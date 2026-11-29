<div align="center">

# Agentic AI Travel Planner

**Tool-Using AI Agent for Flights, Hotels, Weather, Itineraries and Budgets**

An end-to-end travel planning assistant built with LangChain and Streamlit. Describe a trip in plain English and an AI agent searches flights, picks a hotel, checks the weather, groups attractions into sensible days and works out the budget, using tools rather than guessing. The result is a 3 to 7 day itinerary you can read on screen or download as Markdown or JSON. The app works out of the box with no API key (a rule-based planner drives the same tools) and switches to an LLM agent as soon as you add a key for OpenAI, Google Gemini, Groq or Anthropic.

**[Live App →](https://atlas-platform.streamlit.app)**

</div>

> **Disclaimer:** This project is for learning and demonstration only. Hotel rates, entry fees and ratings are indicative, and flight schedules and fares are modelled, not live. Treat every price in the app as a planning estimate. It is **not** a booking system.

---

## Overview

Planning a trip means juggling flights, hotels and attractions while weighing time, budget, weather and distance. This project works on 4 JSON datasets (14 cities, 108 hotels, 167 attractions, 638 flights) to:

1. **Turn a trip request into a complete plan** — flights, accommodation, weather for each day, a day-wise itinerary, a budget breakdown and an explanation of why each choice was made, as clean JSON and as readable text.
2. **Compare three planning engines** (rule-based, fast AI and autonomous agent) on speed, token cost and flexibility, with an automatic fallback to the rule-based planner if the AI fails.
3. **Serve plans through a Streamlit app** where a user types a request, sees the itinerary, charts, map and quality checks, tries what-if changes and downloads the result.

Possible real-world uses: self-service planning for travel agencies, hotel platforms and airline aggregators, which can reduce support load, personalise recommendations, automate itinerary design and save travellers time and money.

---

## Dataset

All data lives in `data/` as plain JSON and is rebuilt by `python scripts/build_datasets.py`. No SQL database is used: the datasets are loaded once and indexed in memory (by route, city and id) for fast look-ups.

| File           | Records | What is real, what is modelled                                                                                                                                       |
| -------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cities.json`  | 14      | Real cities, coordinates, airport codes and best seasons                                                                                                             |
| `hotels.json`  | 108     | Real, well-known properties with neighbourhood and star category. **Guest ratings and nightly rates are indicative**                                                 |
| `places.json`  | 167     | Real attractions with approximate coordinates. **Ratings and entry fees (Indian adult) are indicative**                                                              |
| `flights.json` | 638     | Real airports and carriers, and a realistic hub-and-spoke route network. **Schedules, flight numbers and fares are modelled** from distance, time of day and carrier |

**Cities:** Delhi, Mumbai, Bengaluru, Hyderabad, Chennai, Kolkata, Goa, Jaipur, Udaipur, Kochi, Varanasi, Amritsar, Ahmedabad and Srinagar.

**Using your own files.** Copy your `flights.json`, `hotels.json` and `places.json` into `data/` (or set `TRAVEL_DATA_DIR`). The loader accepts common alternative field names (`from`/`to`, `fare`, `star_rating`, `type`, and so on), converts durations such as `2h 30m` and 10-point ratings, and skips rows it cannot repair. The sidebar shows how many records were loaded. Cities must appear in `cities.json`.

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

## Plan Quality Checks

The agent only returns ids and prose. Every fare, time, hotel rate and total is re-read from the datasets afterwards, so a model can choose and explain but cannot change a price. On top of that, a panel of nine independent checks re-derives prices, schedules and timings instead of trusting the planner:

| #   | Check                | What it verifies                                       |
| --- | -------------------- | ------------------------------------------------------ |
| 1   | Flight route         | Flights match the route                                |
| 2   | Flight day           | Flights run on the travel day                          |
| 3   | Fares and rates      | Fares and hotel rates match their records              |
| 4   | Budget arithmetic    | The budget adds up                                     |
| 5   | Day fit              | Each day fits the time the flights leave free          |
| 6   | No repeats           | No sight is repeated                                   |
| 7   | Compact days         | Days are geographically compact                        |
| 8   | Weather coverage     | Weather is covered for every day                       |
| 9   | Hotel and budget fit | The hotel suits the style and the plan fits the budget |

**Result: the tests show the checks catch a tampered total or price.**

---

## Planning Logic

### Request Parsing and Data Handling

| Step | Action                                                                                                                                                              |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | Parsed a plain-English request into a structured `TripRequest` (e.g. "4 days in Goa from Delhi in March for two, around 60k, we like beaches and seafood")          |
| 2    | Loaded the JSON datasets with field-name normalisation and indexed them in memory                                                                                   |
| 3    | Searched flights: cheapest, fastest or best-value ranking, weekday-aware schedules, and one-stop connections through the big hubs when a route has no direct flight |
| 4    | Recommended hotels by star band, rating, price and amenities, ranked by value for money                                                                             |
| 5    | Ranked attractions by rating and how well they match the traveller's interests                                                                                      |
| 6    | Grouped sights into days (see below)                                                                                                                                |
| 7    | Fetched the weather forecast from Open-Meteo                                                                                                                        |
| 8    | Assembled the plan: re-read all ids from the datasets, added weather and recomputed the budget                                                                      |

### Day Grouping

Each sight is worth something (rating, plus a bonus for matching the traveller's interests) and costs something (it spreads the day out). A small local search chooses which sights go on which day to maximise value minus spread, inside each day's time budget. Sights are ordered morning to evening, and arrival and departure days are shortened to match the actual flight times. Excursions count their road time, sights in the same far-off area share one trip, and far-away sights (such as Kumbhalgarh from Udaipur) get a day of their own. See `travel_agent/tools/places.py`.

### Weather

Live forecast from Open-Meteo for the next ~16 days. Dates further out show the actual weather on the same dates last year, clearly labelled. Responses are cached in `.cache/` and the plan carries on if the service is down.

### Budget

Flights, hotel, food and local transport, and entry tickets, all for the whole group.

| Style   | Food + local transport (per person per day) |
| ------- | ------------------------------------------- |
| Budget  | ₹1,200                                      |
| Comfort | ₹2,200                                      |
| Luxury  | ₹4,500                                      |

If a budget is set, the planner steps down one hotel band at a time, then leaves out paid attractions, until the plan fits. If nothing can fit, it shows the cheapest plan and says by how much it is over. Other defaults: 2 people per room and 3 to 7 day trips.

---

## Planning Engines

### Rule-Based (no model)

Fixed rules drive the same tools. No API key needed, instant (plus one weather request), and the engine used as the fallback.

### Fast Mode (default for AI engines)

Flights, hotels, the day plan and weather are gathered in code, then **one** model call chooses a flight each way and a hotel from those lists and writes the summary, reasoning and day notes. The model may only pick options that were on the lists it was shown; anything else is rejected and the rule-based plan is used instead. Fast mode also fails fast: the client does not sleep on retries, gives up after 30 seconds, and requests low reasoning effort on models that support it (gpt-oss, gpt-5).

### Autonomous Agent

A LangChain agent built with `langchain.agents.create_agent` runs the tool-calling (ReAct) loop on LangGraph and decides which tool to call and when, step by step, with a live log. Its final answer is a `TripDraft` delivered through a tool call (`ToolStrategy`), which every tool-calling provider supports. The system prompt in `travel_agent/prompts.py` lays out the workflow.

### The Tools

| Tool                    | What it does                                                                                                             |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `search_flights`        | Ranked flights for a date: direct first, one-stop connections if none. Tags the cheapest, fastest and best-value options |
| `recommend_hotels`      | Hotels by star band, rating, price and amenities, ranked by value for money                                              |
| `discover_places`       | Attractions ranked by rating and how well they match the traveller's interests                                           |
| `group_places_by_day`   | Compact, time-boxed groups of sights per day, with shorter first and last days                                           |
| `get_weather_forecast`  | Daily condition, temperatures, rain chance, wind and a practical advisory                                                |
| `estimate_trip_budget`  | Flights + hotel + food and local transport + tickets, and whether it fits the budget                                     |
| `list_supported_cities` | The cities covered by the data                                                                                           |

Every tool returns JSON, and failures come back as `{"error": "..."}` so the agent can read the message and try again instead of crashing.

### Supported AI Providers

| Provider      | Environment variable | Default model         |
| ------------- | -------------------- | --------------------- |
| OpenAI        | `OPENAI_API_KEY`     | `gpt-5.4-mini`        |
| Google Gemini | `GOOGLE_API_KEY`     | `gemini-flash-latest` |
| Groq          | `GROQ_API_KEY`       | `openai/gpt-oss-120b` |
| Anthropic     | `ANTHROPIC_API_KEY`  | `claude-haiku-5-5`    |

Model names change often. If your account does not have the default, change the model in the sidebar or set `OPENAI_MODEL`, `GOOGLE_MODEL`, `GROQ_MODEL` or `ANTHROPIC_MODEL` in `.env`. Gemini and Groq have offered free tiers; check their current limits.

---

## Engine Comparison

| Engine           | Model calls                                                           | Approx. tokens per trip | Speed                                                                    | API key    |
| ---------------- | --------------------------------------------------------------------- | ----------------------- | ------------------------------------------------------------------------ | ---------- |
| Rule-based       | None                                                                  | 0                       | Instant (plus one weather request)                                       | Not needed |
| **Fast**         | **One**                                                               | **~1,300 input**        | **A few seconds**                                                        | Needed     |
| Autonomous agent | Many (each step resends tool descriptions and the whole conversation) | ~17,000                 | Slower; on free tiers with a tokens-per-minute limit it can take minutes | Needed     |

**Fast mode is the default for AI engines.** It gives the model real choice and writing work at a fraction of the token cost, while the assembler guarantees the numbers. Autonomous mode is the most flexible but the slowest and most expensive. Rule-based mode is the safest fallback.

**Resilience:** if the AI engine fails (bad key, rate limit, malformed answer, throttled provider), the rule-based planner takes over straight away and the plan says why.

---

## How It Works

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

---

## Streamlit App

The app (`app.py`) lets a user:

- **Describe a trip** in plain English or fill the form, with **one-click examples** for quick demos
- **Choose the engine** (Rule-based, Fast or Autonomous agent) and the AI provider and model from the sidebar
- **Read the day-by-day itinerary** with flights, hotel, weather and a reasoning note for each choice
- **See charts and a map** — a budget donut, a temperature and rain chart, and an interactive map with one colour per day, a line along each day's route and a tooltip on every stop
- **Review trip insights** — per-day stops, hours and route length (excursion days flagged), sights and free entries, how many of the city's five best-rated sights are included, and cost per person per day
- **Check the plan** with the panel of nine independent quality checks
- **Try what-if changes** — alternative hotels and flights show the exact effect on the trip total, and picking another one recalculates the plan, checks and totals instantly with no model call and no network request
- **Switch themes** — light, faded dark (soft charcoal with off-white text) and auto. One set of design tokens drives every colour, including Streamlit's own widgets, and the colour pairs are tested for WCAG AA contrast
- **Download** the plan as Markdown or JSON

**No secrets in the browser.** The model API key is read only from your `.env` file. The sidebar shows whether a key was found but has no field to type one.

---

## Repository Structure

```
Agentic-AI-Travel-Planner/
├── app.py                      Streamlit entry point
├── ui/                         theme.py (tokens and CSS), views.py (components), charts.py (SVG charts)
├── travel_agent/
│   ├── config.py               settings, cost assumptions, provider defaults
│   ├── schemas.py              pydantic models: records, requests, agent output, results
│   ├── data_loader.py          JSON loading with field-name normalisation
│   ├── tools/                  flights, hotels, places, weather, budget, langchain_tools
│   ├── agent.py                LangChain agent runner and plain-English parser
│   ├── fast_planner.py         fast mode: tools in code, one model call
│   ├── insights.py             independent quality checks, route metrics, alternatives
│   ├── refine.py               what-if changes (swap hotel or flights) without a model call
│   ├── rule_based.py           the no-key planner (same tools, fixed rules)
│   ├── assembler.py            turns a draft into a verified TripPlan
│   ├── planner.py              entry points and the AI-to-rules fallback
│   ├── llm.py, prompts.py      provider factory and prompts
│   └── export.py               Markdown and JSON output
├── data/                       the four JSON datasets
├── scripts/                    build_datasets.py and the curated seed files
└── tests/                      166 tests, no network or API key needed
```

---

## Running Locally

Python 3.10 or newer.

```bash
git clone <repository-url>
cd <project-folder>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

That is enough to try it with the rule-based engine. To use an AI agent, copy `.env.example` to `.env` and add one key from the provider table above. The app reads it from the environment, and the sidebar shows whether it was found.

### Configuration

The product name and tagline are two constants at the top of `ui/views.py` (`BRAND_NAME` and `BRAND_TAGLINE`). Colours live in `ui/theme.py` as design tokens, one set for light and one for dark. Cost assumptions and limits (food and local transport rates, the star band for each style, people per room, trip length and sightseeing time per day) are in `travel_agent/config.py`.

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite of 166 tests covers the datasets and loader, every tool, the weather client (parsing, forecast horizon, caching, failure), the rule-based planner across scenarios and budgets, the assembler's validation, the exports, the quality checks (including proof that they catch a tampered total or price), the what-if recalculation, the theme tokens (including WCAG contrast for both themes), the SVG charts, and the Streamlit app through its headless test harness. The agent loop is tested end to end with a scripted model that makes real tool calls, so no key is needed. A live LLM was not exercised in testing, so try your provider once and adjust the model name if needed.

### Troubleshooting

| Problem                                           | What to do                                                                                                                                                                                                       |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| It takes minutes to answer                        | Use Fast mode (sidebar). Autonomous mode sends the whole conversation on every step and can hit free-tier token limits. Also try a smaller model such as `openai/gpt-oss-20b`. Rule-based mode is always instant |
| "The API key was rejected" or "rate limit"        | The plan is built by the rule-based planner instead and says so. Fix the key or try another provider                                                                                                             |
| "The provider does not recognise that model name" | Change the model in the sidebar                                                                                                                                                                                  |
| Weather shows "unavailable"                       | The machine could not reach `api.open-meteo.com`. The plan is still complete; the forecast appears when the network is back                                                                                      |
| A city is not recognised                          | Use one of the 14 supported cities. Common aliases and spelling slips (Bangalore, Cochin, Banaras) are understood                                                                                                |

---

### Future Work

Live flight and hotel data in place of modelled fares and indicative rates, more cities, and testing the agent with a live LLM across all four providers.

---

## Tech Stack

- **Agent framework:** LangChain (`create_agent`, `ToolStrategy`), LangGraph, with OpenAI, Google Gemini, Groq and Anthropic models
- **Data / utilities:** pydantic, plain JSON datasets indexed in memory, Open-Meteo weather API
- **Visualization:** SVG charts (budget donut, temperature and rain) and an interactive route map
- **App:** Streamlit
- **Testing:** pytest

---

# Author

**MOHIT SINGH RAJPUT — AI/ML Engineer**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat-square&logo=linkedin&logoColor=white)](https://linkedin.com/in/13msrajput)
[![GitHub](https://img.shields.io/badge/GitHub-121011?style=flat-square&logo=github&logoColor=white)](https://github.com/13msrajput)
[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/13msrajput)
[![LeetCode](https://img.shields.io/badge/LeetCode-181717?style=flat-square&logo=leetcode&logoColor=FFA116)](https://leetcode.com/u/13msrajput)
[![Email](https://img.shields.io/badge/Email-D14836?style=flat-square&logo=gmail&logoColor=white)](mailto:mohitsinghrajput1307@gmail.com)

---

<div align="center">

_If this project was useful, a ⭐ on the repository is appreciated._

</div>
