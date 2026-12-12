"""Business layer: system sizing, savings and payback.

All money is in rupees. Costs per kW are user inputs: no source gives a reliable
national figure, so the app asks for an installer quote (with an editable default).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .subsidy import central_subsidy

ROOF_AREA_PER_KW_M2 = 10.0   # shadow-free roof area needed per kW (rule of thumb)
SIZE_STEP_KW = 0.5           # installers quote in half-kW steps
MAX_RESIDENTIAL_KW = 10.0


@dataclass
class Inputs:
    monthly_bill: float              # Rs per month
    tariff: float                    # Rs per kWh the household pays
    annual_yield_per_kw: float       # kWh per kW per year (from the ML model)
    monthly_yield_per_kw: list[float]  # 12 values, kWh per kW
    cost_per_kw: float = 60_000.0    # installed cost, Rs per kW (user should replace)
    export_rate: float = 3.0         # Rs per kWh credited for surplus (net metering)
    roof_area_m2: float | None = None
    state_subsidy: float = 0.0       # any extra state top-up, Rs
    degradation: float = 0.005       # panel output loss per year
    tariff_escalation: float = 0.03  # yearly tariff increase
    lifetime_years: int = 25
    override_kw: float | None = None


@dataclass
class Result:
    system_kw: float
    monthly_units: float
    gross_cost: float
    subsidy: float
    net_cost: float
    annual_generation: float
    year1_savings: float
    payback_years: float | None
    lifetime_savings: float
    offset_pct: float
    monthly_generation: list[float] = field(default_factory=list)
    yearly_cashflow: list[float] = field(default_factory=list)
    roof_limited: bool = False

    @property
    def verdict(self) -> str:
        if self.payback_years is None or self.payback_years > 12:
            return "not_worth_it"
        if self.payback_years <= 6:
            return "worth_it"
        return "maybe"


def recommend_size(monthly_units: float, annual_yield_per_kw: float,
                   roof_area_m2: float | None = None) -> tuple[float, bool]:
    """Smallest half-kW size that covers the yearly consumption, within roof limits."""
    if annual_yield_per_kw <= 0 or monthly_units <= 0:
        return 0.0, False
    need = monthly_units * 12 / annual_yield_per_kw
    size = math.ceil(need / SIZE_STEP_KW) * SIZE_STEP_KW
    size = max(1.0, min(size, MAX_RESIDENTIAL_KW))
    limited = False
    if roof_area_m2 is not None and roof_area_m2 > 0:
        roof_max = math.floor(roof_area_m2 / ROOF_AREA_PER_KW_M2 / SIZE_STEP_KW) * SIZE_STEP_KW
        if roof_max < size:
            size, limited = roof_max, True
    return float(size), limited


def evaluate(inp: Inputs) -> Result:
    monthly_units = inp.monthly_bill / inp.tariff if inp.tariff > 0 else 0.0
    if inp.override_kw:
        kw, limited = float(inp.override_kw), False
    else:
        kw, limited = recommend_size(monthly_units, inp.annual_yield_per_kw, inp.roof_area_m2)

    gross = kw * inp.cost_per_kw
    subsidy = min(central_subsidy(kw) + inp.state_subsidy, gross)
    net = gross - subsidy

    monthly_gen = [kw * y for y in inp.monthly_yield_per_kw]

    def year_savings(year: int) -> float:
        """Savings in year `year` (1-based), month by month under net metering."""
        deg = (1 - inp.degradation) ** (year - 1)
        tariff = inp.tariff * (1 + inp.tariff_escalation) ** (year - 1)
        total = 0.0
        for gen in monthly_gen:
            gen *= deg
            used = min(gen, monthly_units)
            surplus = gen - used
            total += used * tariff + surplus * inp.export_rate
        return total

    cashflow = [year_savings(y) for y in range(1, inp.lifetime_years + 1)]
    payback = None
    cumulative = 0.0
    for i, s in enumerate(cashflow):
        if cumulative + s >= net:
            payback = i + (net - cumulative) / s if s > 0 else None
            break
        cumulative += s

    annual_gen = sum(monthly_gen)
    return Result(
        system_kw=kw,
        monthly_units=monthly_units,
        gross_cost=gross,
        subsidy=subsidy,
        net_cost=net,
        annual_generation=annual_gen,
        year1_savings=cashflow[0] if cashflow else 0.0,
        payback_years=payback,
        lifetime_savings=sum(cashflow) - net,
        offset_pct=min(100.0, 100 * annual_gen / (monthly_units * 12)) if monthly_units else 0.0,
        monthly_generation=monthly_gen,
        yearly_cashflow=cashflow,
        roof_limited=limited,
    )


def inr(amount: float) -> str:
    """Format rupees the Indian way: ₹1,32,000 rather than ₹132,000."""
    sign = "-" if amount < 0 else ""
    s = str(int(round(abs(amount))))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups) + "," + tail
    return f"{sign}₹{s}"
