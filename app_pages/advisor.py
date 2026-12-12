import calendar

import pandas as pd
import streamlit as st

from solarsaathi.cached import get_model, get_monthly_yield
from solarsaathi.finance import Inputs, evaluate, inr
from solarsaathi.nasa import CITIES

st.title("Is rooftop solar worth it for your home?")
st.caption("Enter your city and electricity bill. SolarSaathi estimates the right system size, "
           "your PM Surya Ghar subsidy, yearly savings and how many years it takes to pay back.")

# ---------------------------------------------------------------- inputs
with st.container(border=True):
    row = st.container(horizontal=True)
    city = row.selectbox("City", [*CITIES, "Other location"], index=list(CITIES).index("Delhi"), key="city")
    bill = row.number_input("Average monthly electricity bill (Rs)", min_value=200, max_value=100_000,
                            value=2500, step=100, key="bill")
    tariff = row.number_input("Your tariff (Rs per unit)", min_value=2.0, max_value=20.0, value=7.0, step=0.5,
                              help="Find it on your bill: energy charge per kWh. Used to work out how many units you use.")
    cost_per_kw = row.number_input("Installed cost per kW (Rs)", min_value=30_000, max_value=150_000,
                                   value=60_000, step=1_000,
                                   help="Replace with a real quote from a registered vendor. Prices vary by state and brand.")

    if city == "Other location":
        loc = st.container(horizontal=True)
        lat = loc.number_input("Latitude", min_value=6.0, max_value=37.5, value=23.0, step=0.1)
        lon = loc.number_input("Longitude", min_value=68.0, max_value=97.5, value=77.0, step=0.1)
    else:
        lat, lon = CITIES[city]

    with st.expander("More options"):
        adv = st.container(horizontal=True)
        roof = adv.number_input("Shadow-free roof area (m², 0 = no limit)", min_value=0, max_value=1000, value=0,
                                help="Roughly 10 m² is needed per kW.")
        export_rate = adv.number_input("Rate paid for surplus units (Rs/kWh)", min_value=0.0, max_value=10.0,
                                       value=3.0, step=0.25, help="Net-metering credit from your DISCOM.")
        state_subsidy = adv.number_input("Extra state subsidy (Rs)", min_value=0, max_value=200_000, value=0,
                                         step=1_000)
        adv2 = st.container(horizontal=True)
        derate = adv2.slider("Rooftop losses vs a utility plant (dust, shade, wiring)", 0.70, 1.00, 0.90, 0.01,
                             help="Fraction of the model's output you actually get on a typical roof.")
        override = adv2.number_input("Force a system size (kW, 0 = recommend)", min_value=0.0, max_value=10.0,
                                     value=0.0, step=0.5)

# ---------------------------------------------------------------- compute
try:
    monthly_yield = get_monthly_yield(round(lat, 2), round(lon, 2), derate)
except Exception as exc:  # network trouble, NASA outage
    st.error(f"Couldn't fetch sunlight data from NASA POWER: {exc}", title="Data download failed")
    st.stop()

res = evaluate(Inputs(
    monthly_bill=bill, tariff=tariff, cost_per_kw=cost_per_kw,
    annual_yield_per_kw=sum(monthly_yield), monthly_yield_per_kw=monthly_yield,
    export_rate=export_rate, roof_area_m2=roof or None, state_subsidy=state_subsidy,
    override_kw=override or None,
))

# ---------------------------------------------------------------- verdict
place = city if city != "Other location" else f"{lat:.1f}°N, {lon:.1f}°E"
payback = f"{res.payback_years:.1f} years" if res.payback_years else "more than 25 years"
if res.system_kw == 0:
    st.warning("Your roof area is too small for even a 0.5 kW system.", title="No room for panels")
    st.stop()
if res.verdict == "worth_it":
    st.success(f"A {res.system_kw:g} kW system in {place} pays for itself in about {payback}, then keeps "
               f"saving for the rest of its 25-year life.", title="Worth it", icon=":material/check_circle:")
elif res.verdict == "maybe":
    st.info(f"A {res.system_kw:g} kW system pays back in about {payback}. Worth it if you plan to stay "
            "in this home for 10+ years.", title="Probably worth it", icon=":material/help:")
else:
    st.warning(f"Payback takes {payback}. With a small bill, the savings are too low to cover the cost quickly.",
               title="Not worth it yet", icon=":material/do_not_disturb_on:")
if res.roof_limited:
    st.caption(":material/roofing: Size was limited by your roof area.")

cols = st.columns(5)
cols[0].metric("Recommended size", f"{res.system_kw:g} kW")
cols[1].metric("PM Surya Ghar subsidy", inr(res.subsidy))
cols[2].metric("Your cost after subsidy", inr(res.net_cost))
cols[3].metric("Savings in year 1", inr(res.year1_savings))
cols[4].metric("Payback", payback)

st.caption(f"You use about {res.monthly_units:,.0f} units a month. Each kW here makes about "
           f"{sum(monthly_yield):,.0f} units a year, so the system covers ~{res.offset_pct:.0f}% of your use. "
           f"Savings over 25 years: {inr(res.lifetime_savings)} after paying for the system.")

# ---------------------------------------------------------------- charts
left, right = st.columns(2)
with left.container(border=True):
    st.subheader("Solar units vs your use, by month")
    months = pd.DataFrame({
        "month": [calendar.month_abbr[m] for m in range(1, 13)],
        "Solar generation": [round(g) for g in res.monthly_generation],
        "Your consumption": [round(res.monthly_units)] * 12,
    })
    st.echarts_chart({
        "legend": {},
        "tooltip": {"trigger": "axis", "valueFormatter": "%,d units"},
        "dataset": {"source": months},
        "xAxis": {"type": "category"},
        "yAxis": {"name": "kWh"},
        "series": [{"type": "bar"}, {"type": "line", "showSymbol": False}],
    }, alt=f"Monthly solar generation for a {res.system_kw:g} kW system against household use; "
           f"best month {months.loc[months['Solar generation'].idxmax(), 'month']}, "
           f"weakest {months.loc[months['Solar generation'].idxmin(), 'month']}")

with right.container(border=True):
    st.subheader("Money in and out over 25 years")
    cum, running = [], -res.net_cost
    for s in res.yearly_cashflow:
        running += s
        cum.append(round(running))
    cash = pd.DataFrame({"year": [str(y) for y in range(1, len(cum) + 1)], "Net position (Rs)": cum})
    st.echarts_chart({
        "tooltip": {"trigger": "axis", "valueFormatter": "%,d"},
        "dataset": {"source": cash},
        "xAxis": {"type": "category", "name": "Year"},
        "yAxis": {"axisLabel": {"formatter": "compact"}},
        "series": [{"type": "line", "areaStyle": {}, "showSymbol": False,
                    "markLine": {"data": [{"yAxis": 0}], "symbol": "none"}}],
    }, alt=f"Cumulative savings minus system cost; turns positive after {payback}")

model = get_model()
st.caption(f":material/model_training: Yield model: {model.name}. Sunlight: NASA POWER hourly data, 2021–2023. "
           "Assumes net metering, 0.5%/yr panel ageing and 3%/yr tariff rise. Subsidy amounts can change: "
           "check pmsuryaghar.gov.in.")
