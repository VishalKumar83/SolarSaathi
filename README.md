# SolarSaathi: an AI rooftop-solar advisor for Indian homes

Enter your city and monthly electricity bill; SolarSaathi tells you what size rooftop system
you need, your PM Surya Ghar subsidy, yearly savings, payback years, and a plain
"worth it or not" answer. A built-in assistant answers scheme questions from official documents.

| Layer | What it does | Code |
|---|---|---|
| ML | Predicts power per kW from sunlight + temperature (trained on Indian plant data), then units per kW for each month in the user's city from 3 years of NASA hourly data | `solarsaathi/model.py`, `train.py`, `solarsaathi/nasa.py` |
| Business | Sizing, subsidy (fixed-rupee rules), net-metering savings, payback, 25-year cash flow | `solarsaathi/finance.py`, `solarsaathi/subsidy.py` |
| AI assistant | RAG: TF-IDF retrieval over `knowledge/` + Claude answer with citations | `solarsaathi/rag.py` |
| Product | Streamlit app with three pages | `app.py`, `app_pages/` |

## Run it

```powershell
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

Tests: `.venv\Scripts\python -m pytest -q`

## Train the model on the Kaggle plant data

The data is already in `data/kaggle/` and a trained model in `models/`. To redo it:

```powershell
curl.exe -L -o data\kaggle\archive.zip https://www.kaggle.com/api/v1/datasets/download/anikannal/solar-power-generation-data
tar -xf data\kaggle\archive.zip -C data\kaggle
.venv\Scripts\python train.py
```

Without a trained model the app falls back to the physics formula and says so.

**How it works (two linear regressions):**

1. Panel temperature from air temperature and sunlight: `T_panel = 1.25 × T_air + 28.5 × G − 7.0` (test R² 0.93).
   Needed because NASA gives air temperature, but efficiency depends on panel temperature.
2. Output from sunlight and panel temperature: `y = k1 × G + k2 × G × (T_panel − 25)`.
   Learned heat penalty k2/k1 = **−0.40% per °C**, matching silicon panel datasheets (−0.3 to −0.45%).

Results on the last 7 days, held out by time (May 15 to June 10 train, June 11 to 17 test):
R² 0.991, mean error 1.1% of capacity, the same as the physics formula given its best-fit scale.
**The plant data confirms the textbook physics on Indian conditions**; it doesn't beat it.

**Decisions worth explaining in an interview:**

- *Dates*: the two plants use different date formats. Parsing them loosely turned 2020-06-01
  into 6 January and broke the time-based split; they are now parsed explicitly.
- *Target*: each inverter's output divided by its capacity, estimated as median output per unit
  sunlight at moderate sun (0.3 to 0.7 kW/m², where the inverter never caps output). Using peak
  output instead overstated yield by ~20%, because utility plants have more panel kW than inverter kW.
- *Air temperature directly* gave a **positive** heat effect (hotter = more power): in one summer
  month, sunny hours are also hot hours. The two-stage model fixes this.
- *A G² term* fit slightly better but absorbed the heat effect (sunlight and panel temperature are
  0.91 correlated), pushing it to an unrealistic −0.1%/°C. Dropped for the simpler, physical model.
- *Plant 2 is excluded*: ~8% of its full-sun readings are below half output (faulty or shaded
  inverters), which also flips the heat effect. `python train.py --plants 1 2` to include it.
- *Absolute level*: the plant's nameplate capacity isn't in the data, so output is anchored so that
  1 kW of panels gives 0.95 kW at standard test conditions (1 kW/m², 25 °C).
- Plant 1's DC_POWER column is known to be off by 10×, so only AC_POWER is used.

## Turn on the AI assistant

The assistant uses Claude (`claude-opus-5-5`, low effort). Sign in once with `ant auth login`
or set `ANTHROPIC_API_KEY`, then restart the app. Without credentials it still works in
search-only mode, showing the best-matching passages.

It has server-side refusal fallbacks turned on (`fallbacks="default"`): if a safety classifier
declines a question, the API retries on a fallback model in the same call. Remove those two lines
in `rag.py` if you don't want that.

**Add the official documents:** `knowledge/seed_notes.md` only holds the figures from the project
brief. Download the scheme guidelines and FAQ PDFs from pmsuryaghar.gov.in / mnre.gov.in into
`knowledge/`; every PDF, .md and .txt there is indexed on app start.

## Assumptions you should check

- **Cost per kW** (default Rs 60,000) is a placeholder. Get real installer quotes; the user can edit it.
- **Subsidy**: Rs 30,000/kW for the first 2 kW, Rs 18,000/kW up to 3 kW, capped at Rs 78,000.
  These are the official fixed-rupee amounts; verify on pmsuryaghar.gov.in. Constants are in `subsidy.py`.
- Net metering with surplus credited at Rs 3/kWh, 0.5%/yr panel ageing, 3%/yr tariff rise, 25-year life,
  90% rooftop factor vs a utility plant. All editable in the app or `finance.py`.

## Limitations (good interview material)

- The plant data is 34 days in May–June 2020, so it has no seasons. The model only learns the
  physics (sun + heat → power); NASA's multi-year data supplies the seasons for each city.
- NASA gives sunlight on flat ground; rooftop panels are tilted. The rooftop factor partly offsets this.
- A utility plant isn't a rooftop: different panels, cleaning and shading.

## Project layout

```
app.py                  Streamlit entry point (navigation)
app_pages/              advisor, assistant and model pages
solarsaathi/            model, NASA client, finance, subsidy, RAG, cached helpers
train.py                trains on data/kaggle/, writes models/
knowledge/              documents the assistant answers from
data/nasa_cache/        downloaded NASA data (created automatically)
tests/                  unit tests
```
