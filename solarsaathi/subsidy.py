"""PM Surya Ghar central financial assistance (CFA) for residential rooftop solar.

Rules (fixed rupee amounts, as published on official pages):
  * Rs 30,000 per kW for the first 2 kW
  * Rs 18,000 per kW for additional capacity up to 3 kW
  * Total capped at Rs 78,000 for systems larger than 3 kW

Amounts can change. Verify against https://pmsuryaghar.gov.in before relying on them,
and edit the constants below if they do.
"""

RATE_FIRST_2KW = 30_000      # Rs per kW, capacity 0-2 kW
RATE_NEXT_1KW = 18_000       # Rs per kW, capacity 2-3 kW
SUBSIDY_CAP = 78_000         # Rs, any system above 3 kW


def central_subsidy(system_kw: float) -> float:
    """Central subsidy in rupees for a residential system of `system_kw` kW."""
    if system_kw <= 0:
        return 0.0
    first = min(system_kw, 2.0) * RATE_FIRST_2KW
    second = max(0.0, min(system_kw, 3.0) - 2.0) * RATE_NEXT_1KW
    return float(min(first + second, SUBSIDY_CAP))
