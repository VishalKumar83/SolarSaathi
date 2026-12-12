import calendar

import pandas as pd
import streamlit as st

from solarsaathi.cached import get_model, get_monthly_yield
from solarsaathi.model import PhysicsModel
from solarsaathi.nasa import CITIES

st.title("How the model works")
model = get_model()

st.markdown("""
1. **Learn from a real Indian plant.** From 15-minute readings at an Indian solar plant (Kaggle), one
   regression learns how hot the panels get from air temperature and sunlight, and a second learns how
   much power one kW gives for a given sunlight level and panel temperature. More sun means more
   power; hot panels lose a little efficiency.
2. **Apply it to your city.** NASA POWER gives hourly sunlight and temperature for any location. The
   model turns three years of those hours into units per kW for each month.
3. **Do the money.** Size = yearly use ÷ yearly units per kW. Payback = (cost − subsidy) ÷ yearly savings.
""")

if model.trained:
    m = model.metrics
    st.subheader("Model accuracy")
    st.caption(f"Trained on {m['rows_train']:,} readings, tested on the last {m['rows_test']:,} "
               f"(held out by time, {m['test_period'][0][:10]} to {m['test_period'][1][:10]}).")
    c = st.columns(4)
    c[0].metric("R² (regression)", f"{m['r2']:.3f}")
    c[1].metric("R² (physics baseline)", f"{m['physics_r2']:.3f}", help="Physics formula with its best-fit scale")
    c[2].metric("Mean error (regression)", f"{m['mae']:.3f}", help="Fraction of capacity")
    c[3].metric("Mean error (physics)", f"{m['physics_mae']:.3f}")
    f, k = m["module_temp_formula"], m["power_coefficients"]
    st.markdown(
        f"**Stage 1, panel temperature** (test R² {m['module_temp_r2']:.2f}): "
        f"T_panel = {f['t_air']:.2f} × T_air + {f['g']:.1f} × G {f['intercept']:+.1f}  \n"
        f"**Stage 2, output**: y = {k['g']:.3f} × G {k['g_dt']:+.4f} × G × (T_panel − 25), "
        f"scaled so 1 kW of panels gives 0.95 kW at 1 kW/m² and 25 °C  \n"
        f"Heat penalty: **{m['heat_penalty_pct_per_degC']:.2f}% per °C** of panel temperature "
        "(typical silicon panels: about −0.3 to −0.45%). G is sunlight in kW/m².")
    st.caption(f"Trained on plant {', '.join(map(str, m['plants']))}. Plant 2 is left out: about 8% of its "
               "full-sun readings are below half output, a sign of faulty or shaded inverters.")
else:
    st.warning("The Kaggle plant data hasn't been added yet, so the app uses a physics baseline "
               "(standard PV temperature model). See the README to download the data and run `python train.py`.",
               title="Using the physics baseline")

st.subheader("Units per kW by city")
picked = st.multiselect("Cities", list(CITIES), default=["Delhi", "Chennai", "Jodhpur", "Guwahati"])
if picked:
    rows = {}
    for name in picked:
        lat, lon = CITIES[name]
        rows[name] = get_monthly_yield(lat, lon, 0.90)
    df = pd.DataFrame(rows)
    df.insert(0, "month", [calendar.month_abbr[i] for i in range(1, 13)])
    st.echarts_chart({
        "legend": {}, "tooltip": {"trigger": "axis", "valueFormatter": "%,d units"},
        "dataset": {"source": df.round(0)},
        "xAxis": {"type": "category"}, "yAxis": {"name": "kWh per kW"},
        "series": [{"type": "line", "showSymbol": False} for _ in picked],
    }, alt="Monthly solar units per kW for the chosen cities; monsoon months dip")
    st.dataframe(pd.DataFrame({"City": picked, "Units per kW per year": [round(sum(rows[n])) for n in picked]}),
                 hide_index=True)

st.subheader("Known limitations")
st.markdown("""
- The plant data covers only 34 days (May–June 2020), so it misses the seasons. That is why the city
  estimates use three years of NASA data: the model learns the physics, NASA supplies the seasons.
- NASA reports sunlight on flat ground; real panels are tilted. The rooftop-loss setting partly covers this.
- Installed cost per kW and tariffs vary by state and vendor; the app asks for them instead of guessing.
- Subsidy amounts follow the official fixed-rupee rules and can change.
""")
if isinstance(model, PhysicsModel):
    st.caption("Physics baseline: output = G × (1 − 0.4%/°C × (cell temp − 25 °C)) × 95% inverter efficiency.")
