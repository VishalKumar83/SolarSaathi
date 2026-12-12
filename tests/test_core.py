import numpy as np
import pandas as pd
import pytest

from solarsaathi.finance import Inputs, evaluate, recommend_size
from solarsaathi.model import PhysicsModel, clean_training_data, monthly_yield_per_kw, train
from solarsaathi.rag import KnowledgeBase
from solarsaathi.subsidy import central_subsidy


@pytest.mark.parametrize("kw, expected", [(0, 0), (1, 30_000), (2, 60_000), (2.5, 69_000),
                                          (3, 78_000), (5, 78_000), (10, 78_000)])
def test_subsidy_rules(kw, expected):
    assert central_subsidy(kw) == expected


def test_size_rounds_up_to_half_kw_and_respects_roof():
    assert recommend_size(300, 1400) == (3.0, False)          # 3600 units / 1400 = 2.57 -> 3.0
    assert recommend_size(300, 1400, roof_area_m2=22) == (2.0, True)


def test_payback_matches_simple_formula_without_escalation():
    yield_m = [120.0] * 12
    r = evaluate(Inputs(monthly_bill=2100, tariff=7, annual_yield_per_kw=1440,
                        monthly_yield_per_kw=yield_m, cost_per_kw=60_000,
                        degradation=0, tariff_escalation=0))
    # 300 units/month -> 2.5 kW; makes 300 units/month exactly; saves 300*7*12 = 25,200 a year
    assert r.system_kw == 2.5
    assert r.subsidy == 69_000
    assert r.net_cost == 150_000 - 69_000
    assert r.year1_savings == pytest.approx(25_200)
    assert r.payback_years == pytest.approx(81_000 / 25_200)


def test_physics_model_is_sensible():
    m = PhysicsModel()
    assert m.predict([0.0], [30])[0] == 0
    hot, cool = m.predict([1.0, 1.0], [45, 15])
    assert 0.7 < hot < cool < 1.0


def test_city_yield_in_realistic_range():
    hours = pd.date_range("2022-01-01", "2022-12-31 23:00", freq="h")
    sun = np.clip(np.sin((hours.hour - 6) / 12 * np.pi), 0, None) * 900  # clear-sky-ish day
    hourly = pd.DataFrame({"time": hours, "ghi_wm2": sun, "temp_c": 28.0})
    annual = monthly_yield_per_kw(hourly, PhysicsModel()).sum()
    assert 1500 < annual < 2200


def test_training_recovers_relationship():
    # Test fixture shaped like the Kaggle table (not real data).
    rng = np.random.default_rng(0)
    t = pd.date_range("2020-05-15", periods=34 * 96, freq="15min")
    g = np.clip(np.sin((t.hour + t.minute / 60 - 6) / 12 * np.pi), 0, None) * 1.0
    temp = 25 + 8 * g + rng.normal(0, 1, len(t))
    t_mod = temp + 30 * g + rng.normal(0, 1, len(t))
    y = g * (1 - 0.004 * (t_mod - 25)) * 0.95 + rng.normal(0, 0.02, len(t))
    df = clean_training_data(pd.DataFrame({"time": t, "IRRADIATION": g, "AMBIENT_TEMPERATURE": temp,
                                           "MODULE_TEMPERATURE": t_mod, "y": np.clip(y, 0, None)}))
    model = train(df)
    assert model.metrics["r2"] > 0.95
    assert model.metrics["module_temp_formula"]["g"] == pytest.approx(30, abs=2)
    assert model.metrics["heat_penalty_pct_per_degC"] == pytest.approx(-0.4, abs=0.1)
    hot, cool = model.predict([1.0, 1.0], [40, 15])
    assert hot < cool
    assert model.predict([0.0], [30])[0] == 0


def test_rag_finds_subsidy_passage():
    kb = KnowledgeBase()
    hits = kb.search("subsidy for 3 kW system")
    assert hits and "78,000" in hits[0][0].text


def test_inr_formatting():
    from solarsaathi.finance import inr
    assert inr(132_000) == "₹1,32,000"
    assert inr(12_345_678) == "₹1,23,45,678"
    assert inr(500) == "₹500"
