<div align="center">

# Agentic AI Travel Planner

**LLM Agents with Tool Calling for Verified, Day-by-Day Trip Itineraries**

An end-to-end agentic AI project that turns a trip request into a complete 3 to 7 day plan — flights, hotel, weather, day-wise itinerary and budget — by letting a LangChain agent call seven tools instead of guessing. Three planning modes (rule-based, fast and autonomous agent) are compared, and every number in the final plan is re-read from the datasets and deployed as an interactive Streamlit app.

**[Live App →](https://atlas-platform.streamlit.app)**

</div>

> **Disclaimer:** This project is for learning and demonstration only. It is **not** a booking tool. Flight schedules and fares are modelled, and hotel rates, ratings and entry fees are indicative, so treat every price in the app as a planning estimate.

---

## Overview

This project works on four JSON datasets (14 cities, 108 hotels, 167 attractions and 638 flights) to:

1. **Plan trips with tools, not guesses** — an AI agent searches flights, picks a hotel, checks the weather, groups attractions into sensible days and works out the budget.
2. **Compare three planning modes** (rule-based, fast and autonomous agent) on speed, token cost and reliability, and make the fast mode the default for AI engines.
3. **Serve plans through a Streamlit app** where a user describes a trip and instantly gets a day-by-day itinerary to read on screen or download as Markdown or JSON.

The app works out of the box with **no API key** (a rule-based planner drives the same tools) and switches to an LLM agent as soon as you add a key for OpenAI, Google Gemini, Groq or Anthropic.

**The problem.** Planning a trip means juggling flights, hotels and attractions while weighing time, budget, weather and distance. Travellers hop between sites, compare inconsistent information and end up with itineraries that are inefficient or unrealistic.

**The use case.** Travel agencies, hotel platforms and airline aggregators are moving to AI-driven self-service planning that can reduce support load, personalise recommendations, automate itinerary design and save travellers time and money.

**What this system does.** It takes a trip request, calls the right tools in the right order, reasons over what comes back and produces a complete plan: flights, accommodation, weather for each day, a day-wise itinerary, a budget breakdown and an explanation of why each choice was made — as clean JSON and as readable text.

---

## Dataset

All data lives in `data/` as plain JSON and is rebuilt by `python scripts/build_datasets.py`. No SQL database is used: the brief specifies JSON datasets, so they are loaded once and indexed in memory (by route, city and id) for fast look-ups.

| File           | Records | What is real, what is modelled                                                                                                                                                                                 |
| -------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cities.json`  | 14      | Real cities, coordinates, airport codes and best seasons.                                                                                                                                                      |
| `hotels.json`  | 108     | Real, well-known properties with their neighbourhood and star category. **Guest ratings and nightly rates are indicative**, not live.                                                                          |
| `places.json`  | 167     | Real attractions with approximate coordinates. **Ratings and entry fees (Indian adult) are indicative**; fees change.                                                                                          |
| `flights.json` | 638     | Real airports and carriers, and a realistic hub-and-spoke route network. **Schedules, flight numbers and fares are modelled** from distance, time of day and carrier (there is no free source for real fares). |

**Supported cities (14):** Delhi, Mumbai, Bengaluru, Hyderabad, Chennai, Kolkata, Goa, Jaipur, Udaipur, Kochi, Varanasi, Amritsar, Ahmedabad and Srinagar. Common aliases and spelling slips (Bangalore, Cochin, Banaras) are understood.

### Canonical Record Shapes

`operating_days` uses Monday = 0, so the flight below does not run on Fridays.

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

### Using Your Own Files

Copy your `flights.json`, `hotels.json` and `places.json` into `data/` (or set `TRAVEL_DATA_DIR`). The loader accepts common alternative field names (`from`/`to`, `fare`, `star_rating`, `type`, and so on), converts durations such as `2h 30m` and 10-point ratings, and skips rows it cannot repair. The sidebar shows how many records were loaded. Cities must appear in `cities.json`.

---

## Verification and Quality Checks

The agent only returns ids and prose. Every fare, time, hotel rate and total is **re-read from the datasets afterwards**, so the numbers on screen cannot be invented by a model.

A panel of **nine independent checks** then re-derives prices, schedules and timings from the datasets instead of trusting the planner:

| #   | Check                                             |
| --- | ------------------------------------------------- |
| 1   | Flights match the route and run on the travel day |
| 2   | Fares and hotel rates match their records         |
| 3   | The budget adds up                                |
| 4   | Each day fits the time the flights leave free     |
| 5   | No sight is repeated                              |
| 6   | Days are compact                                  |
| 7   | Weather is covered                                |
| 8   | The hotel suits the travel style                  |
| 9   | The plan fits the budget                          |

The tests show the checks catch a tampered total or price.

---

## Planning Pipeline

| Step | Action                                                                                                                                                                                               |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | **Parse the request** — plain English such as _"4 days in Goa from Delhi in March for two, around 60k, we like beaches and seafood"_ is parsed into a structured `TripRequest`                       |
| 2    | **Search flights** — cheapest, fastest or best-value ranking, weekday-aware schedules, and one-stop connections through the big hubs when a route has no direct flight                               |
| 3    | **Recommend a hotel** — chosen by star band, rating, price and amenities, ranked by value for money                                                                                                  |
| 4    | **Discover and group attractions** — sights are grouped by location so each day is compact, ordered morning to evening, and shortened on arrival and departure days to match the actual flight times |
| 5    | **Fetch weather** — live forecast from Open-Meteo for the next ~16 days; dates further out show the actual weather on the same dates last year, clearly labelled                                     |
| 6    | **Estimate the budget** — flights, hotel, food and local transport, and entry tickets, all for the whole group                                                                                       |
| 7    | **Assemble and verify** — ids are re-read from the datasets, weather is added and the budget is recomputed                                                                                           |

### Budget Fitting

If a budget is set, the planner steps down one hotel band at a time, then leaves out paid attractions, until the plan fits. If nothing can fit, it shows the cheapest plan and says by how much it is over. Far-away sights (such as Kumbhalgarh from Udaipur) get a day of their own.

### Day Grouping

Each sight is worth something (rating, plus a bonus for matching the traveller's interests) and costs something (it spreads the day out). A small local search chooses which sights go on which day to maximise value minus spread, inside each day's time budget. Excursions count their road time, and sights in the same far-off area share one trip. See `travel_agent/tools/places.py`.

---

## Agent Design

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

The agent is built with `langchain.agents.create_agent`, which runs the tool-calling (ReAct) loop on LangGraph. Its final answer is a `TripDraft` delivered through a tool call (`ToolStrategy`), which every tool-calling provider supports. The system prompt in `travel_agent/prompts.py` lays out the workflow.

### The Tools

| Tool                    | What it does                                                                                                              |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `search_flights`        | Ranked flights for a date: direct first, one-stop connections if none. Tags the cheapest, fastest and best-value options. |
| `recommend_hotels`      | Hotels by star band, rating, price and amenities, ranked by value for money.                                              |
| `discover_places`       | Attractions ranked by rating and how well they match the traveller's interests.                                           |
| `group_places_by_day`   | Compact, time-boxed groups of sights per day, with shorter first and last days.                                           |
| `get_weather_forecast`  | Daily condition, temperatures, rain chance, wind and a practical advisory.                                                |
| `estimate_trip_budget`  | Flights + hotel + food and local transport + tickets, and whether it fits the budget.                                     |
| `list_supported_cities` | The cities covered by the data.                                                                                           |

Every tool returns JSON, and failures come back as `{"error": "..."}` so the agent can read the message and try again instead of crashing.

---

## Planning Modes

| Mode                                | How it works                                                                                                                                                                                                          | Speed                                                                     |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| **Rule-based**                      | Fixed rules drive the tools. No model, no key.                                                                                                                                                                        | Instant (plus one weather request).                                       |
| **Fast** _(default for AI engines)_ | Flights, hotels, day plan and weather are gathered in code, then **one** model call chooses a flight each way and a hotel from those lists and writes the summary, reasoning and day notes. About 1,300 input tokens. | A few seconds.                                                            |
| **Autonomous agent**                | The model decides which tool to call and when. Each step resends the tool descriptions and the whole conversation, so one trip costs about 17,000 tokens.                                                             | Slower. On free tiers with a tokens-per-minute limit it can take minutes. |

In every mode the same assembler re-reads the choices from the datasets, so a model can choose and explain but cannot change a price. In Fast mode the model may only pick options that were on the lists it was shown; anything else is rejected and the rule-based plan is used instead.

### Selected Default

**Fast mode is the default for AI engines.** It uses roughly 13× fewer tokens than the autonomous agent (about 1,300 vs 17,000), finishes in seconds, and still produces model-written reasoning on top of verified numbers.

- Fast mode makes the AI planner fail fast: its client does not sleep on retries and gives up after 30 seconds, and low reasoning effort is requested on models that support it (gpt-oss, gpt-5).
- If a provider is throttled, you get the rule-based plan straight away, with a note saying why.
- **Resilient by design:** if the AI agent fails (bad key, rate limit, malformed answer) the rule-based planner takes over and the plan says so.

### Supported Providers

To use an AI agent, copy `.env.example` to `.env` and add one key. The app reads it from the environment, and the sidebar shows whether it was found.

| Provider      | Environment variable | Default model         |
| ------------- | -------------------- | --------------------- |
| OpenAI        | `OPENAI_API_KEY`     | `gpt-5.4-mini`        |
| Google Gemini | `GOOGLE_API_KEY`     | `gemini-flash-latest` |
| Groq          | `GROQ_API_KEY`       | `openai/gpt-oss-120b` |
| Anthropic     | `ANTHROPIC_API_KEY`  | `claude-haiku-5-5`    |

Model names change often. If your account does not have the default, change the model in the sidebar or set `OPENAI_MODEL`, `GOOGLE_MODEL`, `GROQ_MODEL` or `ANTHROPIC_MODEL` in `.env`. Gemini and Groq have offered free tiers, which is handy for a student project; check their current limits.

---

## Streamlit App

The app (`app.py`) lets a user:

- **Describe a trip** in a form or in plain English, or fill it with **one-click examples** for quick demos
- **Choose a planning mode** and AI provider from the sidebar
- **Read a day-by-day itinerary** with flights, hotel, weather and a budget breakdown, and **download it as Markdown or JSON**
- **See the nine quality checks** that verify the plan independently
- **Explore other options** — alternative hotels and flights with the exact effect on the trip total, plus a **what-if panel**: pick another hotel or flight and the plan, checks and totals recalculate instantly with no model call and no network request
- **Read trip insights** — per-day stops, hours and route length (with excursion days flagged), sights and free entries, how many of the city's five best-rated sights are included, and cost per person per day
- **View charts and a map** — a budget donut, a temperature and rain chart, and an interactive satellite map with one colour per day, a glowing line along each day's route, tooltips on every stop, a 3D tilted view and a Streets option. Imagery is Esri World Imagery; keep the attribution shown under the map.
- **Switch between faded dark (default) and light themes.** One set of design tokens drives every colour, including Streamlit's own widgets, so the two themes cannot drift apart. Dark is a soft charcoal with an off-white text colour rather than black on white, and the colour pairs are tested for WCAG AA contrast.

**No secrets in the browser:** the model API key is read only from your `.env` file. The sidebar shows whether a key was found but has no field to type one.

---

## Repository Structure

```
Agentic-AI-Travel-Planner/
├── app.py                      Streamlit entry point
├── ui/
│   ├── theme.py                design tokens and CSS
│   ├── views.py                components
│   ├── charts.py               SVG charts
│   └── maps.py                 interactive map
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
├── tests/                      180+ tests, no network or API key needed
├── .env.example
├── requirements.txt
└── requirements-dev.txt
```

---

## Running Locally

Python 3.10 or newer.

```bash
git clone https://github.com/13msrajput/Agentic-AI-Travel-Planner.git
cd Agentic-AI-Travel-Planner
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

That is enough to try it with the rule-based engine. To use an AI agent:

1. Copy `.env.example` to `.env`.
2. Add one provider key (see [Supported Providers](#supported-providers)).
3. Restart the app and pick **Fast** or **Autonomous agent** in the sidebar.

### Configuration

The product name and tagline are two constants at the top of `ui/views.py` (`BRAND_NAME` and `BRAND_TAGLINE`). Colours live in `ui/theme.py` as design tokens, one set for light and one for dark.

Cost assumptions and limits are in `travel_agent/config.py`: food and local transport per person per day (1,200 / 2,200 / 4,500 rupees for budget / comfort / luxury), the star band for each style, 2 people per room, 3 to 7 day trips, and the sightseeing time per day.

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

The suite (180+ tests, no network or API key needed) covers:

- the datasets and loader, and every tool
- the weather client (parsing, forecast horizon, caching, failure)
- the rule-based planner across scenarios and budgets
- the assembler's validation and the exports
- the quality checks, including proof that they catch a tampered total or price
- the what-if recalculation
- the theme tokens, including WCAG contrast for both themes, and the SVG charts
- the Streamlit app through its headless test harness

The agent loop is tested end to end with a scripted model that makes real tool calls, so no key is needed. **A live LLM was not exercised in testing**, so try your provider once and adjust the model name if needed.

---

## Troubleshooting

| Problem                                               | Fix                                                                                                                                                                                                                     |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **It takes minutes to answer**                        | Use Fast mode (sidebar). Autonomous agent mode sends the whole conversation on every step and can hit free-tier token limits. Also try a smaller model such as `openai/gpt-oss-20b`. Rule-based mode is always instant. |
| **"The API key was rejected" or "rate limit"**        | The plan is built by the rule-based planner instead and says so. Fix the key or try another provider.                                                                                                                   |
| **"The provider does not recognise that model name"** | Change the model in the sidebar.                                                                                                                                                                                        |
| **Weather shows "unavailable"**                       | The machine could not reach `api.open-meteo.com`. The plan is still complete; the forecast appears when the network is back (responses are cached in `.cache/`).                                                        |
| **A city is not recognised**                          | Use one of the 14 supported cities. Common aliases and spelling slips are understood.                                                                                                                                   |

---

### Future Work

Live flight and hotel data from real APIs, more cities, testing and tuning against live LLM providers, and multi-city trips.

---

## Tech Stack

- **Agent framework:** LangChain (`create_agent`, tool calling) on LangGraph, with `ToolStrategy` structured output
- **LLM providers:** OpenAI, Google Gemini, Groq, Anthropic
- **Data / validation:** JSON datasets, pydantic, Open-Meteo weather API
- **Visualization:** SVG charts, interactive satellite map (Esri World Imagery)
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
