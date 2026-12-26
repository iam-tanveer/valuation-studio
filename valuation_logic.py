"""
Damodaran-style FCFF valuation engine.

The DCF and helper worksheets mirror `Valuation Course/fcffsimpleginzu.xlsx` cell-for-cell:
  * Revenue growth: year 1 = next-year growth, years 2-5 = CAGR, years 6-10 fade
    linearly to the terminal growth rate (= risk-free rate by default).
  * Operating margin converges linearly from year-1 margin to the target margin
    by the "year of convergence", then stays there.
  * Tax rate: effective rate in years 1-5, linear move to marginal in years 6-10.
  * Losses carry forward as an NOL (no tax refunds on negative EBIT).
  * Reinvestment = change in revenue / sales-to-capital, with a configurable lag (default 1 year).
  * Cost of capital: initial WACC years 1-5 (using synthetic Market Value of Debt from book debt,
    interest expense, pre-tax cost of debt, and average maturity), linear move to the mature
    (terminal) cost of capital in years 6-10.
  * Synthetic rating: uses operating income before R&D adjustment (plus lease adjustment if any).
  * Terminal reinvestment rate = g / ROC (ROC defaults to terminal cost of capital).
  * Failure risk: Value = DCF * (1 - p) + distress proceeds * p  (p defaults to 0; proceeds can be
    tied to 'V' = estimated DCF value or 'B' = book capital).
  * Employee options: dilution-adjusted Black-Scholes with dividend yield (fixed-point on Adjusted S).
  * ROIC in year t = NOPAT_t / Invested_Capital_{t-1} (beginning-of-year invested capital).

See tests/test_engine.py for the regression tests against the course spreadsheets.
"""
from collections.abc import Mapping, Sequence
import dataclasses
from dataclasses import dataclass
import math
import random
from types import MappingProxyType
from typing import Any

__all__ = [
    "CompanySnapshot",
    "OperatingLeases",
    "EmployeeOptions",
    "ValuationPolicy",
    "DEFAULT_POLICY",
    "ScenarioAssumptions",
    "RndAdjustment",
    "LeaseAdjustment",
    "AccountingAdjustments",
    "CostOfCapital",
    "BaseYearSummary",
    "ProjectionYear",
    "TerminalYear",
    "EquityBridge",
    "ValuationResult",
    "IndustryBenchmarks",
    "NarrativeStory",
    "StudyContext",
    "DiagnosticCheck",
    "DiagnosticCard",
    "GrowthMarginGrid",
    "WaccSalesToCapGrid",
    "SensitivityGrids",
    "MonteCarloResult",
    "SimulationResult",
    "ValuationStudy",
    "ValuationModel",
    "capitalize_rnd",
    "shift_legacy_gaap_margin",
    "evaluate_3p_diagnostics",
    "ginzu_demo_study",
    "simulate_what_if",
]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ==========================================
# 1. SYNTHETIC RATINGS (Damodaran, January 2026)
# ==========================================
_RATING_SPREADS = {
    "Aaa/AAA": 0.004000, "Aa2/AA": 0.005506, "A1/A+": 0.007003, "A2/A": 0.007751,
    "A3/A-": 0.008872, "Baa2/BBB": 0.011113, "Ba1/BB+": 0.013828, "Ba2/BB": 0.018395,
    "B1/B+": 0.027531, "B2/B": 0.032098, "B3/B-": 0.050899, "Caa/CCC": 0.088500,
    "Ca2/CC": 0.126101, "C2/C": 0.160000, "D2/D": 0.190000,
}

# (exclusive lower bound, inclusive upper bound, rating) — matches Ginzu's '>' and '<= to' columns
_LARGE_FIRM_COVERAGE = [
    (8.50, math.inf, "Aaa/AAA"), (6.50, 8.50, "Aa2/AA"), (5.50, 6.50, "A1/A+"),
    (4.25, 5.50, "A2/A"), (3.00, 4.25, "A3/A-"), (2.50, 3.00, "Baa2/BBB"),
    (2.25, 2.50, "Ba1/BB+"), (2.00, 2.25, "Ba2/BB"), (1.75, 2.00, "B1/B+"),
    (1.50, 1.75, "B2/B"), (1.25, 1.50, "B3/B-"), (0.80, 1.25, "Caa/CCC"),
    (0.65, 0.80, "Ca2/CC"), (0.20, 0.65, "C2/C"), (-math.inf, 0.20, "D2/D"),
]
_SMALL_FIRM_COVERAGE = [
    (12.5, math.inf, "Aaa/AAA"), (9.5, 12.5, "Aa2/AA"), (7.5, 9.5, "A1/A+"),
    (6.0, 7.5, "A2/A"), (4.5, 6.0, "A3/A-"), (4.0, 4.5, "Baa2/BBB"),
    (3.5, 4.0, "Ba1/BB+"), (3.0, 3.5, "Ba2/BB"), (2.5, 3.0, "B1/B+"),
    (2.0, 2.5, "B2/B"), (1.5, 2.0, "B3/B-"), (1.25, 1.5, "Caa/CCC"),
    (0.80, 1.25, "Ca2/CC"), (0.50, 0.80, "C2/C"), (-math.inf, 0.50, "D2/D"),
]
_SMALL_FIRM_MARKET_CAP = 5_000_000_000


def _estimate_synthetic_rating(
    ebit: float,
    interest_expense: float,
    risk_free_rate: float,
    market_cap: float | None = None,
    country_default_spread: float = 0.0,
) -> tuple[str, float, float, float]:
    """
    Interest-coverage based synthetic rating (Ginzu 'Synthetic rating' sheet).
    Returns (rating, company_spread, interest_coverage, pre_tax_cost_of_debt).
    Note: Ginzu passes unadjusted EBIT (+ lease adjustment if any, NOT R&D adjustment).
    If interest_expense == 0 -> coverage = 1,000,000 (Aaa/AAA); if ebit < 0 -> coverage = -100,000 (D2/D).
    """
    if interest_expense <= 0:
        coverage = 1_000_000.0
    elif ebit < 0:
        coverage = -100_000.0
    else:
        coverage = ebit / interest_expense

    table = _SMALL_FIRM_COVERAGE if (market_cap is not None and market_cap < _SMALL_FIRM_MARKET_CAP) else _LARGE_FIRM_COVERAGE
    rating = next(r for lo, hi, r in table if lo < coverage <= hi)
    company_spread = _RATING_SPREADS[rating]
    return rating, company_spread, coverage, risk_free_rate + company_spread + country_default_spread


# ==========================================
# 2. COST OF CAPITAL & MARKET VALUE OF DEBT
# ==========================================
def _estimate_market_value_of_debt(
    book_debt: float,
    interest_expense: float,
    pre_tax_cost_of_debt: float,
    maturity: float = 3.0,
) -> float:
    """
    Ginzu 'Cost of capital worksheet' cell C53:
        Market Value of Straight Debt = Interest * (1 - (1 + kd)^-n) / kd + Book_Debt / (1 + kd)^n
    Converts book debt and interest expense into an estimated market value by treating all debt
    as a coupon bond with maturity `n` (default 3 years in Ginzu).
    """
    if book_debt <= 0:
        return 0.0
    if pre_tax_cost_of_debt <= 0 or maturity <= 0:
        return float(book_debt)
    kd = pre_tax_cost_of_debt
    pv_coupons = interest_expense * (1.0 - (1.0 + kd) ** (-maturity)) / kd
    pv_principal = book_debt / ((1.0 + kd) ** maturity)
    return pv_coupons + pv_principal


def _relever_beta(
    unlevered_beta: float,
    market_value_equity: float,
    market_value_debt: float,
    marginal_tax_rate: float,
) -> float:
    """Relever bottom-up industry beta using Hamada formula."""
    if market_value_equity <= 0:
        return unlevered_beta
    return unlevered_beta * (1.0 + (1.0 - marginal_tax_rate) * (market_value_debt / market_value_equity))


def _calculate_wacc(
    market_cap: float,
    market_value_debt: float,
    risk_free_rate: float,
    unlevered_beta: float,
    erp: float,
    pre_tax_cost_of_debt: float,
    marginal_tax_rate: float,
) -> tuple[float, float, float, float, float, float]:
    """Bottom-up beta WACC ('Cost of capital worksheet' cells B59:E62). Uses MARGINAL tax rate.

    Returns (levered_beta, cost_of_equity, after_tax_cost_of_debt, equity_weight, debt_weight, wacc).
    """
    total_capital = market_cap + market_value_debt
    if total_capital <= 0:
        raise ValueError("Total capital must be positive to compute WACC.")

    weight_of_equity = market_cap / total_capital
    weight_of_debt = market_value_debt / total_capital
    levered_beta = _relever_beta(unlevered_beta, market_cap, market_value_debt, marginal_tax_rate)
    cost_of_equity = risk_free_rate + levered_beta * erp
    after_tax_cost_of_debt = pre_tax_cost_of_debt * (1.0 - marginal_tax_rate)
    wacc = cost_of_equity * weight_of_equity + after_tax_cost_of_debt * weight_of_debt
    return levered_beta, cost_of_equity, after_tax_cost_of_debt, weight_of_equity, weight_of_debt, wacc


def _value_employee_options(
    current_stock_price: float,
    strike_price: float,
    expiration_years: float,
    volatility: float,
    risk_free_rate: float,
    options_outstanding: float,
    shares_outstanding: float = 0.0,
    dividend_yield: float = 0.0,
) -> float:
    """
    Ginzu 'Option value' worksheet (Dilution-adjusted Black-Scholes with dividend yield).
    Solves the circularity on Adjusted S = (S * Shares + Value_per_option * Options) / (Shares + Options)
    via fixed-point iteration.
    """
    if (options_outstanding <= 0 or strike_price <= 0 or expiration_years <= 0
            or volatility <= 0 or current_stock_price <= 0):
        return 0.0

    sqrt_t = math.sqrt(expiration_years)
    var = volatility ** 2
    div_adj_rate = risk_free_rate - dividend_yield
    exp_div = math.exp(-dividend_yield * expiration_years)
    exp_rf = math.exp(-risk_free_rate * expiration_years)

    def _bs_per_option(adj_s: float) -> float:
        d1 = (math.log(adj_s / strike_price) + (div_adj_rate + var / 2.0) * expiration_years) / (volatility * sqrt_t)
        d2 = d1 - volatility * sqrt_t
        return exp_div * adj_s * _norm_cdf(d1) - strike_price * exp_rf * _norm_cdf(d2)

    adj_s = float(current_stock_price)
    if shares_outstanding and shares_outstanding > 0:
        for _ in range(25):
            val = _bs_per_option(adj_s)
            next_s = (current_stock_price * shares_outstanding + val * options_outstanding) / (shares_outstanding + options_outstanding)
            if abs(next_s - adj_s) < 1e-9:
                adj_s = next_s
                break
            adj_s = next_s

    return _bs_per_option(adj_s) * options_outstanding


def _after_tax_operating_income(ebit: float, tax_rate: float, nol: float) -> tuple[float, float]:
    """Returns (EBIT(1-t), remaining NOL). Losses add to the NOL; profits use it up first."""
    if ebit <= 0:
        return ebit, nol - ebit
    if ebit <= nol:
        return ebit, nol - ebit
    return ebit - (ebit - nol) * tax_rate, 0.0


# ==========================================
# 3. UNIFIED TYPED VALUATION ENGINE
# ==========================================
def _require_finite(value: object, name: str) -> float:
    """Validate and coerce a numeric value (excluding bool, NaN, and inf) to float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return num


def _require_int(value: object, name: str) -> int:
    """Validate that a value is an exact integer (excluding bool and float)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    return value


def _require_positive(value: object, name: str) -> float:
    """Validate a strictly positive finite number."""
    num = _require_finite(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be positive, got {num}.")
    return num


def _require_non_negative(value: object, name: str) -> float:
    """Validate a non-negative finite number."""
    num = _require_finite(value, name)
    if num < 0.0:
        raise ValueError(f"{name} must be non-negative, got {num}.")
    return num


def _require_unit_interval(value: object, name: str) -> float:
    """Validate a finite number within [0, 1]."""
    num = _require_finite(value, name)
    if not 0.0 <= num <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {num}.")
    return num


def _require_bool(value: object, name: str) -> bool:
    """Validate that a value is an exact boolean."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}.")
    return value


def _require_str(value: object, name: str, *, allow_empty: bool = True) -> str:
    """Validate that a value is a string (optionally non-empty)."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a str, got {value!r}.")
    if not allow_empty and not value.strip():
        raise ValueError(f"{name} must not be empty.")
    return value


def _coerce_quartiles(raw: object, name: str) -> tuple[float | None, float | None, float | None]:
    """Coerce a 3-element quartile sequence (elements may be None or finite float) to a 3-tuple."""
    if isinstance(raw, (str, bytes, dict)):
        raise ValueError(f"{name} must be a 3-element sequence.")
    try:
        items = list(raw)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be a 3-element sequence.") from exc
    if len(items) != 3:
        raise ValueError(f"{name} must contain exactly 3 elements, got {len(items)}.")
    return tuple(_opt(_require_finite, item, f"{name}[{idx}]") for idx, item in enumerate(items))  # type: ignore[return-value]


def _opt(validator, value: object, name: str):
    """Run `validator` on `value` when `value` is not None."""
    return None if value is None else validator(value, name)


def _coerce_non_negative_tuple(raw: object, name: str) -> tuple[float, ...]:
    """Coerce an iterable of non-negative finite numbers into an immutable tuple."""
    if isinstance(raw, (str, bytes, dict)):
        raise ValueError(f"{name} must be a sequence of non-negative numbers.")
    try:
        items = list(raw)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable of non-negative numbers.") from exc
    return tuple(_require_non_negative(item, f"{name}[{idx}]") for idx, item in enumerate(items))


@dataclass(frozen=True)
class OperatingLeases:
    """Grouped operating lease commitments and optional expense/discount rate."""
    commitments: tuple[float, ...]
    current_expense: float | None = None
    discount_rate: float | None = None

    def __post_init__(self) -> None:
        commitments = _coerce_non_negative_tuple(self.commitments, "commitments")
        if not commitments or len(commitments) > 6 or sum(commitments) <= 0.0:
            raise ValueError("commitments must contain 1 to 6 entries with a positive sum.")
        object.__setattr__(self, "commitments", commitments)
        object.__setattr__(self, "current_expense", _opt(_require_non_negative, self.current_expense, "current_expense"))
        object.__setattr__(self, "discount_rate", _opt(_require_positive, self.discount_rate, "discount_rate"))


@dataclass(frozen=True)
class EmployeeOptions:
    """Grouped employee stock option disclosure for dilution-adjusted Black-Scholes."""
    options_outstanding: float
    strike_price: float
    expiration_years: float
    volatility: float
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        for field_name in ("options_outstanding", "strike_price", "expiration_years", "volatility"):
            object.__setattr__(self, field_name, _require_positive(getattr(self, field_name), field_name))
        object.__setattr__(self, "dividend_yield", _require_non_negative(self.dividend_yield, "dividend_yield"))


@dataclass(frozen=True)
class ValuationPolicy:
    """House rules applied uniformly across every valuation."""
    equity_risk_premium: float = 0.042
    marginal_tax_rate: float = 0.25
    moat_excess_return: float = 0.04
    young_lossmaker_failure_prob: float = 0.10
    distress_proceeds_pct: float = 0.50
    mega_cap_beta_blend: bool = False
    mega_cap_threshold: float = 500_000_000_000.0
    default_debt_maturity: float = 3.0

    def __post_init__(self) -> None:
        for field_name in ("equity_risk_premium", "moat_excess_return"):
            object.__setattr__(self, field_name, _require_non_negative(getattr(self, field_name), field_name))
        for field_name in ("marginal_tax_rate", "young_lossmaker_failure_prob", "distress_proceeds_pct"):
            object.__setattr__(self, field_name, _require_unit_interval(getattr(self, field_name), field_name))
        _require_bool(self.mega_cap_beta_blend, "mega_cap_beta_blend")
        for field_name in ("mega_cap_threshold", "default_debt_maturity"):
            object.__setattr__(self, field_name, _require_positive(getattr(self, field_name), field_name))


DEFAULT_POLICY = ValuationPolicy()


@dataclass(frozen=True)
class CompanySnapshot:
    """Reported financial statements, share count, and market price at one point in time."""
    base_revenue: float
    base_ebit: float
    shares_outstanding: float
    current_price: float
    risk_free_rate: float
    unlevered_beta: float
    effective_tax_rate: float
    interest_expense: float = 0.0
    total_debt: float = 0.0
    cash: float = 0.0
    book_equity: float = 0.0
    non_operating_assets: float = 0.0
    minority_interests: float = 0.0
    rnd_history: tuple[float, ...] = ()
    rnd_amortization_years: int = 5
    leases: OperatingLeases | None = None
    options: EmployeeOptions | None = None
    starting_nol: float = 0.0
    trapped_cash: float = 0.0
    foreign_tax_rate: float = 0.15
    actual_rating: str | None = None
    pre_tax_cost_of_debt_override: float | None = None
    country_default_spread: float = 0.0
    debt_maturity: float | None = None

    def __post_init__(self) -> None:
        for field_name in ("base_revenue", "shares_outstanding", "current_price"):
            object.__setattr__(self, field_name, _require_positive(getattr(self, field_name), field_name))
        for field_name in ("base_ebit", "risk_free_rate", "book_equity", "non_operating_assets", "minority_interests"):
            object.__setattr__(self, field_name, _require_finite(getattr(self, field_name), field_name))
        for field_name in (
            "unlevered_beta", "interest_expense", "total_debt", "cash",
            "starting_nol", "trapped_cash", "country_default_spread",
        ):
            object.__setattr__(self, field_name, _require_non_negative(getattr(self, field_name), field_name))
        for field_name in ("effective_tax_rate", "foreign_tax_rate"):
            object.__setattr__(self, field_name, _require_unit_interval(getattr(self, field_name), field_name))
        if self.trapped_cash > self.cash:
            raise ValueError("trapped_cash cannot exceed cash.")
        object.__setattr__(self, "rnd_history", _coerce_non_negative_tuple(self.rnd_history, "rnd_history"))
        amort_years = _require_int(self.rnd_amortization_years, "rnd_amortization_years")
        if amort_years <= 0:
            raise ValueError("rnd_amortization_years must be positive.")
        object.__setattr__(self, "rnd_amortization_years", amort_years)
        if self.leases is not None and not isinstance(self.leases, OperatingLeases):
            raise ValueError("leases must be an OperatingLeases instance or None.")
        if self.options is not None and not isinstance(self.options, EmployeeOptions):
            raise ValueError("options must be an EmployeeOptions instance or None.")
        if self.actual_rating is not None and (not isinstance(self.actual_rating, str) or self.actual_rating not in _RATING_SPREADS):
            raise ValueError(f"Unknown actual_rating: {self.actual_rating!r}.")
        object.__setattr__(
            self, "pre_tax_cost_of_debt_override",
            _opt(_require_non_negative, self.pre_tax_cost_of_debt_override, "pre_tax_cost_of_debt_override"),
        )
        object.__setattr__(self, "debt_maturity", _opt(_require_positive, self.debt_maturity, "debt_maturity"))

    @property
    def market_cap(self) -> float:
        return self.current_price * self.shares_outstanding


@dataclass(frozen=True)
class IndustryBenchmarks:
    """Damodaran industry benchmark averages and global quartile anchors."""
    industry: str
    unlevered_beta: float
    operating_margin: float | None = None
    sales_to_capital: float | None = None
    revenue_growth_5y: float | None = None
    growth_quartiles: tuple[float | None, float | None, float | None] = (None, None, None)
    margin_quartiles: tuple[float | None, float | None, float | None] = (None, None, None)
    s2c_quartiles: tuple[float | None, float | None, float | None] = (None, None, None)

    def __post_init__(self) -> None:
        object.__setattr__(self, "industry", _require_str(self.industry, "industry", allow_empty=False))
        object.__setattr__(self, "unlevered_beta", _require_non_negative(self.unlevered_beta, "unlevered_beta"))
        object.__setattr__(self, "operating_margin", _opt(_require_finite, self.operating_margin, "operating_margin"))
        object.__setattr__(self, "sales_to_capital", _opt(_require_positive, self.sales_to_capital, "sales_to_capital"))
        object.__setattr__(self, "revenue_growth_5y", _opt(_require_finite, self.revenue_growth_5y, "revenue_growth_5y"))
        for field_name in ("growth_quartiles", "margin_quartiles", "s2c_quartiles"):
            object.__setattr__(self, field_name, _coerce_quartiles(getattr(self, field_name), field_name))


def _coerce_str_mapping(raw: object, name: str) -> dict[str, str]:
    """Validate and copy a string-to-string mapping."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be a mapping or None.")
    return {
        _require_str(k, f"{name} key"): _require_str(v, f"{name}[{k!r}]")
        for k, v in raw.items()
    }


def _coerce_str_tuple(raw: object, name: str) -> tuple[str, ...]:
    """Coerce an iterable of strings into an immutable tuple."""
    if isinstance(raw, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a sequence of strings.")
    try:
        items = list(raw)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of strings.") from exc
    return tuple(_require_str(x, f"{name}[{idx}]") for idx, x in enumerate(items))


@dataclass(frozen=True)
class NarrativeStory:
    """Qualitative business story classification and quantitative rationale."""
    lifecycle: str = "mature_stable"
    tam_growth: str = "moderate_growth"
    moat_class: str = "strong_moat"
    capital_intensity: str = "moderate_capex"
    reasoning: str = ""
    has_sustainable_advantage: bool = False
    numbers_rationale: str = ""
    driver_hypotheses: Mapping[str, str] | None = None
    signposts: tuple[str, ...] = ()
    scenario_narratives: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        for field_name in ("lifecycle", "tam_growth", "moat_class", "capital_intensity", "reasoning", "numbers_rationale"):
            object.__setattr__(self, field_name, _require_str(getattr(self, field_name), field_name))
        _require_bool(self.has_sustainable_advantage, "has_sustainable_advantage")
        if self.driver_hypotheses is not None:
            object.__setattr__(self, "driver_hypotheses", _coerce_str_mapping(self.driver_hypotheses, "driver_hypotheses"))
        object.__setattr__(self, "signposts", _coerce_str_tuple(self.signposts, "signposts"))
        if self.scenario_narratives is not None:
            object.__setattr__(self, "scenario_narratives", _coerce_str_mapping(self.scenario_narratives, "scenario_narratives"))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "lifecycle": self.lifecycle,
            "tam_growth": self.tam_growth,
            "moat_class": self.moat_class,
            "capital_intensity": self.capital_intensity,
            "reasoning": self.reasoning,
            "has_sustainable_advantage": self.has_sustainable_advantage,
            "numbers_rationale": self.numbers_rationale,
        }
        if self.driver_hypotheses:
            out["driver_hypotheses"] = dict(self.driver_hypotheses)
        if self.signposts:
            out["signposts"] = list(self.signposts)
        if self.scenario_narratives:
            out["scenario_narratives"] = dict(self.scenario_narratives)
        return out


@dataclass(frozen=True)
class StudyContext:
    """Ticker identity, industry anchors, narrative story, and historical statement ratios."""
    ticker: str
    name: str
    industry_benchmarks: IndustryBenchmarks
    narrative: NarrativeStory
    as_of: str | None = None
    anonymized: bool = False
    hist_revenue_cagr: float = 0.0
    hist_avg_margin: float = 0.0
    fcf_margin: float = 0.0
    evidence_dossier: Mapping[str, Any] | None = None
    historical_dna: Mapping[str, Any] | None = None
    consensus_estimates: Mapping[str, Any] | None = None
    critique_revision: Mapping[str, Any] | None = None
    market_story_synthesis: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "ticker", _require_str(self.ticker, "ticker", allow_empty=False))
        object.__setattr__(self, "name", _require_str(self.name, "name"))
        if not isinstance(self.industry_benchmarks, IndustryBenchmarks):
            raise ValueError("industry_benchmarks must be an IndustryBenchmarks instance.")
        if not isinstance(self.narrative, NarrativeStory):
            raise ValueError("narrative must be a NarrativeStory instance.")
        if self.as_of is not None:
            object.__setattr__(self, "as_of", _require_str(self.as_of, "as_of"))
        _require_bool(self.anonymized, "anonymized")
        for field_name in ("hist_revenue_cagr", "hist_avg_margin", "fcf_margin"):
            object.__setattr__(self, field_name, _require_finite(getattr(self, field_name), field_name))
        for field_name in (
            "evidence_dossier",
            "historical_dna",
            "consensus_estimates",
            "critique_revision",
            "market_story_synthesis",
        ):
            val = getattr(self, field_name)
            if val is not None:
                if not isinstance(val, Mapping):
                    raise ValueError(f"{field_name} must be a mapping or None.")
                object.__setattr__(self, field_name, dict(val))


@dataclass(frozen=True)
class ScenarioAssumptions:
    """Operating drivers and optional explicit overrides for a single forecast path."""
    revenue_cagr_2_5: float
    target_operating_margin: float
    sales_to_capital_ratio: float
    revenue_growth_next_year: float | None = None
    operating_margin_next_year: float | None = None
    year_of_convergence: int = 5
    sales_to_capital_6_10: float | None = None
    reinvestment_lag: int = 1
    has_sustainable_advantage: bool | None = None
    lifecycle: str | None = None
    terminal_growth_rate: float | None = None
    initial_cost_of_capital: float | None = None
    terminal_cost_of_capital: float | None = None
    terminal_roc: float | None = None
    probability_of_failure: float | None = None
    distress_proceeds_pct: float | None = None
    distress_proceeds_tie: str = "V"

    def __post_init__(self) -> None:
        cagr = _require_finite(self.revenue_cagr_2_5, "revenue_cagr_2_5")
        if cagr <= -1.0:
            raise ValueError("revenue_cagr_2_5 must exceed -1.0.")
        object.__setattr__(self, "revenue_cagr_2_5", cagr)
        if self.revenue_growth_next_year is not None:
            g_y1 = _require_finite(self.revenue_growth_next_year, "revenue_growth_next_year")
            if g_y1 <= -1.0:
                raise ValueError("revenue_growth_next_year must exceed -1.0.")
            object.__setattr__(self, "revenue_growth_next_year", g_y1)
        object.__setattr__(self, "target_operating_margin", _require_finite(self.target_operating_margin, "target_operating_margin"))
        object.__setattr__(
            self, "operating_margin_next_year",
            _opt(_require_finite, self.operating_margin_next_year, "operating_margin_next_year"),
        )
        object.__setattr__(self, "sales_to_capital_ratio", _require_positive(self.sales_to_capital_ratio, "sales_to_capital_ratio"))
        object.__setattr__(self, "sales_to_capital_6_10", _opt(_require_positive, self.sales_to_capital_6_10, "sales_to_capital_6_10"))
        conv = _require_int(self.year_of_convergence, "year_of_convergence")
        if not 1 <= conv <= 10:
            raise ValueError("year_of_convergence must be between 1 and 10.")
        lag = _require_int(self.reinvestment_lag, "reinvestment_lag")
        if lag not in (0, 1, 2):
            raise ValueError("reinvestment_lag must be 0, 1, or 2.")
        if self.has_sustainable_advantage is not None:
            _require_bool(self.has_sustainable_advantage, "has_sustainable_advantage")
        if self.lifecycle is not None and not isinstance(self.lifecycle, str):
            raise ValueError("lifecycle must be a string or None.")
        object.__setattr__(self, "terminal_growth_rate", _opt(_require_finite, self.terminal_growth_rate, "terminal_growth_rate"))
        for field_name in ("initial_cost_of_capital", "terminal_cost_of_capital", "terminal_roc"):
            object.__setattr__(self, field_name, _opt(_require_positive, getattr(self, field_name), field_name))
        for field_name in ("probability_of_failure", "distress_proceeds_pct"):
            object.__setattr__(self, field_name, _opt(_require_unit_interval, getattr(self, field_name), field_name))
        if self.distress_proceeds_tie not in ("V", "B"):
            raise ValueError("distress_proceeds_tie must be 'V' or 'B'.")

    def with_overrides(self, **overrides: object) -> "ScenarioAssumptions":
        return dataclasses.replace(self, **overrides)


@dataclass(frozen=True)
class RndAdjustment:
    """Capitalized R&D asset, amortization expense, and EBIT adjustment."""
    research_asset: float
    amortization: float
    ebit_adjustment: float
    adjusted_ebit: float


@dataclass(frozen=True)
class LeaseAdjustment:
    """Capitalized operating lease debt, depreciation, and EBIT adjustment."""
    debt_value: float
    depreciation: float
    ebit_adjustment: float
    adjusted_ebit: float


@dataclass(frozen=True)
class AccountingAdjustments:
    """Base-year accounting adjustments and invested capital metrics."""
    rnd: RndAdjustment
    leases: LeaseAdjustment
    adjusted_ebit: float
    ebit_for_rating: float
    total_book_debt: float
    current_gaap_margin: float
    current_adj_margin: float
    rnd_margin_boost: float
    base_nopat: float
    base_invested_capital: float
    base_roic: float | None
    current_sales_to_capital: float | None
    book_capital: float


@dataclass(frozen=True)
class CostOfCapital:
    """Synthetic/actual credit rating, market value of debt, levered beta, and WACC."""
    rating: str
    company_default_spread: float
    interest_coverage: float | None
    pre_tax_cost_of_debt: float
    after_tax_cost_of_debt: float
    debt_maturity: float
    market_value_of_straight_debt: float
    market_value_of_debt: float
    unlevered_beta: float
    levered_beta: float
    cost_of_equity: float
    equity_weight: float
    debt_weight: float
    wacc: float


@dataclass(frozen=True)
class BaseYearSummary:
    """Precompiled company-level valuation inputs reused across scenarios."""
    accounting: AccountingAdjustments
    cost_of_capital: CostOfCapital
    options_value: float
    effective_cash: float
    base_nopat: float
    base_invested_capital: float
    base_roic: float | None
    market_cap: float


@dataclass(frozen=True)
class ProjectionYear:
    """Single projected FCFF year in the 10-year forecast table."""
    year: int
    growth: float
    revenue: float
    margin: float
    ebit: float
    tax_rate: float
    ebit_after_tax: float
    reinvestment: float
    fcff: float
    nol: float
    wacc: float
    discount_factor: float
    pv_fcff: float
    ending_invested_capital: float
    roic: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "year": self.year,
            "growth": self.growth,
            "revenue": self.revenue,
            "margin": self.margin,
            "ebit": self.ebit,
            "tax_rate": self.tax_rate,
            "ebit_after_tax": self.ebit_after_tax,
            "reinvestment": self.reinvestment,
            "fcff": self.fcff,
            "nol": self.nol,
            "wacc": self.wacc,
            "discount_factor": self.discount_factor,
            "pv_fcff": self.pv_fcff,
            "ending_invested_capital": self.ending_invested_capital,
            "roic": self.roic,
        }


@dataclass(frozen=True)
class TerminalYear:
    """Terminal steady-state cash flow and rate assumptions."""
    revenue: float
    ebit: float
    tax_rate: float
    ebit_after_tax: float
    reinvestment: float
    fcff: float
    roc: float
    cost_of_capital: float
    growth: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "revenue": self.revenue,
            "ebit": self.ebit,
            "tax_rate": self.tax_rate,
            "ebit_after_tax": self.ebit_after_tax,
            "reinvestment": self.reinvestment,
            "fcff": self.fcff,
            "roc": self.roc,
            "cost_of_capital": self.cost_of_capital,
            "growth": self.growth,
        }


@dataclass(frozen=True)
class EquityBridge:
    """Complete enterprise-to-common-equity reconciliation waterfall."""
    pv_cash_flows: float
    pv_terminal_value: float
    sum_of_pv: float
    failure_risk_adjustment: float
    operating_assets: float
    book_debt: float
    lease_debt: float
    debt: float
    minority_interests: float
    effective_cash: float
    non_operating_assets: float
    value_of_equity: float
    employee_options: float
    common_equity: float
    shares_outstanding: float
    raw_value_per_share: float
    value_per_share: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pv_cash_flows": self.pv_cash_flows,
            "pv_terminal_value": self.pv_terminal_value,
            "sum_of_pv": self.sum_of_pv,
            "failure_risk_adjustment": self.failure_risk_adjustment,
            "operating_assets": self.operating_assets,
            "book_debt": self.book_debt,
            "lease_debt": self.lease_debt,
            "debt": self.debt,
            "minority_interests": self.minority_interests,
            "effective_cash": self.effective_cash,
            "non_operating_assets": self.non_operating_assets,
            "value_of_equity": self.value_of_equity,
            "employee_options": self.employee_options,
            "common_equity": self.common_equity,
            "shares_outstanding": self.shares_outstanding,
            "raw_value_per_share": self.raw_value_per_share,
            "value_per_share": self.value_per_share,
        }


@dataclass(frozen=True)
class ValuationResult:
    """Complete calculated outcome for a single scenario."""
    intrinsic_value_per_share: float
    upside_downside: float
    negative_equity: bool
    model_used: str
    scenario: ScenarioAssumptions
    policy: ValuationPolicy
    marginal_tax_rate: float
    moat_excess_return: float
    accounting: AccountingAdjustments
    cost_of_capital: CostOfCapital
    initial_wacc: float
    probability_of_failure: float
    pv_cash_flows: float
    terminal_value: float
    pv_terminal_value: float
    terminal_value_pct: float | None
    equity_bridge: EquityBridge
    base_nopat: float
    base_roic: float | None
    year10_roic: float | None
    marginal_roic: float | None
    year10_revenue: float
    terminal_year: TerminalYear
    projection: tuple[ProjectionYear, ...]

    def to_dict(self) -> dict[str, Any]:
        g_y1 = (
            self.scenario.revenue_growth_next_year
            if self.scenario.revenue_growth_next_year is not None
            else self.scenario.revenue_cagr_2_5
        )
        return {
            "intrinsic_value": self.intrinsic_value_per_share,
            "upside_downside": self.upside_downside,
            "negative_equity": self.negative_equity,
            "model_used": self.model_used,
            "assigned_growth_y1": g_y1,
            "assigned_growth": self.scenario.revenue_cagr_2_5,
            "assigned_margin": self.scenario.target_operating_margin,
            "year_of_convergence": self.scenario.year_of_convergence,
            "assigned_sales_to_cap": self.scenario.sales_to_capital_ratio,
            "has_sustainable_advantage": self.scenario.has_sustainable_advantage,
            "wacc": self.initial_wacc,
            "cost_of_equity": self.cost_of_capital.cost_of_equity,
            "pre_tax_cost_of_debt": self.cost_of_capital.pre_tax_cost_of_debt,
            "levered_beta": self.cost_of_capital.levered_beta,
            "synthetic_rating": self.cost_of_capital.rating,
            "market_value_of_debt": self.cost_of_capital.market_value_of_debt,
            "pv_cash_flows": self.pv_cash_flows,
            "terminal_value": self.terminal_value,
            "pv_terminal_value": self.pv_terminal_value,
            "terminal_value_pct": self.terminal_value_pct,
            "value_of_operating_assets": self.equity_bridge.operating_assets,
            "value_of_equity": self.equity_bridge.value_of_equity,
            "base_nopat": self.base_nopat,
            "marginal_tax_rate": self.marginal_tax_rate,
            "moat_excess_return": self.moat_excess_return,
            "base_roic": self.base_roic,
            "year10_roic": self.year10_roic,
            "marginal_roic": self.marginal_roic,
            "probability_of_failure": self.probability_of_failure,
            "equity_bridge": self.equity_bridge.to_dict(),
            "terminal_year": self.terminal_year.to_dict(),
            "projection": [row.to_dict() for row in self.projection],
        }


def _coerce_grid_matrix(rows: object, name: str) -> tuple[tuple[float | None, ...], ...]:
    """Coerce a 2D sequence of optional floats into an immutable nested tuple."""
    return tuple(
        tuple(_opt(_require_finite, cell, f"{name}[{r}][{c}]") for c, cell in enumerate(row))
        for r, row in enumerate(rows)  # type: ignore[arg-type]
    )


@dataclass(frozen=True)
class GrowthMarginGrid:
    """5x5 sensitivity grid across 5-year revenue growth and target operating margin."""
    g_axis: tuple[float, ...]
    m_axis: tuple[float, ...]
    values: tuple[tuple[float | None, ...], ...]
    upside: tuple[tuple[float | None, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "g_axis", tuple(_require_finite(x, f"g_axis[{i}]") for i, x in enumerate(self.g_axis)))
        object.__setattr__(self, "m_axis", tuple(_require_finite(x, f"m_axis[{i}]") for i, x in enumerate(self.m_axis)))
        object.__setattr__(self, "values", _coerce_grid_matrix(self.values, "values"))
        object.__setattr__(self, "upside", _coerce_grid_matrix(self.upside, "upside"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "g_axis": list(self.g_axis),
            "m_axis": list(self.m_axis),
            "values": [list(row) for row in self.values],
            "upside": [list(row) for row in self.upside],
        }


@dataclass(frozen=True)
class WaccSalesToCapGrid:
    """5x5 sensitivity grid across initial/terminal WACC shifts and sales-to-capital ratio."""
    s2c_axis: tuple[float, ...]
    wacc_axis: tuple[float, ...]
    values: tuple[tuple[float | None, ...], ...]
    upside: tuple[tuple[float | None, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "s2c_axis", tuple(_require_positive(x, f"s2c_axis[{i}]") for i, x in enumerate(self.s2c_axis)))
        object.__setattr__(self, "wacc_axis", tuple(_require_finite(x, f"wacc_axis[{i}]") for i, x in enumerate(self.wacc_axis)))
        object.__setattr__(self, "values", _coerce_grid_matrix(self.values, "values"))
        object.__setattr__(self, "upside", _coerce_grid_matrix(self.upside, "upside"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "s2c_axis": list(self.s2c_axis),
            "wacc_axis": list(self.wacc_axis),
            "values": [list(row) for row in self.values],
            "upside": [list(row) for row in self.upside],
        }


@dataclass(frozen=True)
class SensitivityGrids:
    """Paired 5x5 sensitivity heatmaps around an active scenario."""
    growth_margin: GrowthMarginGrid
    wacc_s2c: WaccSalesToCapGrid

    def __post_init__(self) -> None:
        if not isinstance(self.growth_margin, GrowthMarginGrid):
            raise ValueError("growth_margin must be a GrowthMarginGrid instance.")
        if not isinstance(self.wacc_s2c, WaccSalesToCapGrid):
            raise ValueError("wacc_s2c must be a WaccSalesToCapGrid instance.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "growth_margin": self.growth_margin.to_dict(),
            "wacc_s2c": self.wacc_s2c.to_dict(),
        }


@dataclass(frozen=True)
class MonteCarloResult:
    """Summary distribution and histogram from a Bear/Base/Bull Monte Carlo simulation."""
    draws: int
    seed: int | None
    growth_margin_corr: float
    current_price: float
    mean: float
    std_dev: float
    p10: float
    p50: float
    p90: float
    prob_undervalued: float
    histogram_bins: tuple[float, ...]
    histogram_counts: tuple[int, ...]

    def __post_init__(self) -> None:
        draws = _require_int(self.draws, "draws")
        if draws <= 0:
            raise ValueError(f"draws must be positive, got {draws}.")
        object.__setattr__(self, "draws", draws)
        if self.seed is not None:
            object.__setattr__(self, "seed", _require_int(self.seed, "seed"))
        corr = _require_finite(self.growth_margin_corr, "growth_margin_corr")
        if not -0.95 <= corr <= 0.95:
            raise ValueError(f"growth_margin_corr must be in [-0.95, 0.95], got {corr}.")
        object.__setattr__(self, "growth_margin_corr", corr)
        object.__setattr__(self, "current_price", _require_positive(self.current_price, "current_price"))
        for field_name in ("mean", "p10", "p50", "p90"):
            object.__setattr__(self, field_name, _require_finite(getattr(self, field_name), field_name))
        object.__setattr__(self, "std_dev", _require_non_negative(self.std_dev, "std_dev"))
        object.__setattr__(self, "prob_undervalued", _require_unit_interval(self.prob_undervalued, "prob_undervalued"))

        if isinstance(self.histogram_bins, (str, bytes, Mapping)):
            raise ValueError("histogram_bins must be a sequence of finite numbers.")
        try:
            bins_list = [_require_finite(x, f"histogram_bins[{idx}]") for idx, x in enumerate(self.histogram_bins)]
        except TypeError as exc:
            raise ValueError("histogram_bins must be a sequence of finite numbers.") from exc
        if len(bins_list) < 2:
            raise ValueError("histogram_bins must contain at least 2 bin edges.")
        for idx in range(len(bins_list) - 1):
            if bins_list[idx] >= bins_list[idx + 1]:
                raise ValueError("histogram_bins must be strictly increasing.")
        object.__setattr__(self, "histogram_bins", tuple(bins_list))

        if isinstance(self.histogram_counts, (str, bytes, Mapping)):
            raise ValueError("histogram_counts must be a sequence of non-negative integers.")
        try:
            counts_list: list[int] = []
            for idx, c in enumerate(self.histogram_counts):
                cnt = _require_int(c, f"histogram_counts[{idx}]")
                if cnt < 0:
                    raise ValueError(f"histogram_counts[{idx}] must be non-negative, got {cnt}.")
                counts_list.append(cnt)
        except TypeError as exc:
            raise ValueError("histogram_counts must be a sequence of non-negative integers.") from exc
        if len(bins_list) != len(counts_list) + 1:
            raise ValueError("histogram_bins length must equal len(histogram_counts) + 1.")
        if sum(counts_list) != draws:
            raise ValueError(f"sum(histogram_counts) ({sum(counts_list)}) must equal draws ({draws}).")
        object.__setattr__(self, "histogram_counts", tuple(counts_list))

    def to_dict(self) -> dict[str, Any]:
        return {
            "draws": self.draws,
            "seed": self.seed,
            "growth_margin_corr": self.growth_margin_corr,
            "current_price": self.current_price,
            "mean": self.mean,
            "std_dev": self.std_dev,
            "p10": self.p10,
            "p50": self.p50,
            "p90": self.p90,
            "prob_undervalued": self.prob_undervalued,
            "histogram_bins": list(self.histogram_bins),
            "histogram_counts": list(self.histogram_counts),
        }


@dataclass(frozen=True)
class SimulationResult:
    """Outcome of a single interactive What-If simulation plus sensitivity heatmaps."""
    result: ValuationResult
    market_implied_growth: float | None
    sensitivity: SensitivityGrids

    def __post_init__(self) -> None:
        if not isinstance(self.result, ValuationResult):
            raise ValueError("result must be a ValuationResult instance.")
        object.__setattr__(
            self,
            "market_implied_growth",
            _opt(_require_finite, self.market_implied_growth, "market_implied_growth"),
        )
        if not isinstance(self.sensitivity, SensitivityGrids):
            raise ValueError("sensitivity must be a SensitivityGrids instance.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "result": {**self.result.to_dict(), "market_implied_growth": self.market_implied_growth},
            "sensitivity": self.sensitivity.to_dict(),
        }


_SEVERITY_ORDER: dict[str, int] = {
    "ok": 0,
    "possible": 1,
    "plausible": 2,
    "probable": 3,
}


def _require_severity(value: object, name: str) -> str:
    text = _require_str(value, name)
    if text not in _SEVERITY_ORDER:
        raise ValueError(f"{name} must be one of {tuple(_SEVERITY_ORDER.keys())}, got {value!r}.")
    return text


@dataclass(frozen=True)
class DiagnosticCheck:
    """Single deterministic 3P (Possible / Plausible / Probable) sanity check."""
    code: str
    title: str
    severity: str
    message: str
    metric_value: float | None = None
    threshold: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", _require_str(self.code, "code", allow_empty=False))
        object.__setattr__(self, "title", _require_str(self.title, "title", allow_empty=False))
        object.__setattr__(self, "severity", _require_severity(self.severity, "severity"))
        object.__setattr__(self, "message", _require_str(self.message, "message"))
        object.__setattr__(self, "metric_value", _opt(_require_finite, self.metric_value, "metric_value"))
        object.__setattr__(self, "threshold", _opt(_require_finite, self.threshold, "threshold"))

    @property
    def flagged(self) -> bool:
        return self.severity in ("possible", "plausible", "probable")

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "title": self.title,
            "severity": self.severity,
            "flagged": self.flagged,
            "message": self.message,
            "metric_value": self.metric_value,
            "threshold": self.threshold,
        }


@dataclass(frozen=True)
class DiagnosticCard:
    """Automated 3P diagnostic summary across Year-10 scale, ROIC/ROC cliff, and story-vs-number checks."""
    year10_revenue: float
    year10_revenue_multiple: float
    year10_roic: float | None
    terminal_roc: float
    roic_roc_cliff: float | None
    checks: tuple[DiagnosticCheck, ...]
    flagged: bool
    highest_severity: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "year10_revenue", _require_finite(self.year10_revenue, "year10_revenue"))
        object.__setattr__(self, "year10_revenue_multiple", _require_finite(self.year10_revenue_multiple, "year10_revenue_multiple"))
        object.__setattr__(self, "year10_roic", _opt(_require_finite, self.year10_roic, "year10_roic"))
        object.__setattr__(self, "terminal_roc", _require_finite(self.terminal_roc, "terminal_roc"))
        object.__setattr__(self, "roic_roc_cliff", _opt(_require_finite, self.roic_roc_cliff, "roic_roc_cliff"))
        if isinstance(self.checks, (str, bytes, Mapping)):
            raise ValueError("checks must be a sequence of DiagnosticCheck instances.")
        try:
            check_items = list(self.checks)
        except TypeError as exc:
            raise ValueError("checks must be a sequence of DiagnosticCheck instances.") from exc
        for idx, item in enumerate(check_items):
            if not isinstance(item, DiagnosticCheck):
                raise ValueError(f"checks[{idx}] must be a DiagnosticCheck instance.")
        object.__setattr__(self, "checks", tuple(check_items))
        _require_bool(self.flagged, "flagged")
        object.__setattr__(self, "highest_severity", _require_severity(self.highest_severity, "highest_severity"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "year10_revenue": self.year10_revenue,
            "year10_revenue_multiple": self.year10_revenue_multiple,
            "year10_roic": self.year10_roic,
            "terminal_roc": self.terminal_roc,
            "roic_roc_cliff": self.roic_roc_cliff,
            "flagged": self.flagged,
            "highest_severity": self.highest_severity,
            "checks": [check.to_dict() for check in self.checks],
        }


@dataclass(frozen=True)
class ValuationStudy:
    """Complete saved or evaluated multi-scenario valuation study for a ticker."""
    snapshot: CompanySnapshot
    policy: ValuationPolicy
    base_summary: BaseYearSummary
    context: StudyContext
    bear: ValuationResult
    base: ValuationResult
    bull: ValuationResult
    market_implied_growth: float | None
    sensitivity: SensitivityGrids | None = None
    diagnostics: DiagnosticCard | None = None
    monte_carlo: MonteCarloResult | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, CompanySnapshot):
            raise ValueError("snapshot must be a CompanySnapshot instance.")
        if not isinstance(self.policy, ValuationPolicy):
            raise ValueError("policy must be a ValuationPolicy instance.")
        if not isinstance(self.base_summary, BaseYearSummary):
            raise ValueError("base_summary must be a BaseYearSummary instance.")
        if not isinstance(self.context, StudyContext):
            raise ValueError("context must be a StudyContext instance.")
        for name, val in (("bear", self.bear), ("base", self.base), ("bull", self.bull)):
            if not isinstance(val, ValuationResult):
                raise ValueError(f"{name} must be a ValuationResult instance.")
        object.__setattr__(
            self,
            "market_implied_growth",
            _opt(_require_finite, self.market_implied_growth, "market_implied_growth"),
        )
        if self.sensitivity is not None and not isinstance(self.sensitivity, SensitivityGrids):
            raise ValueError("sensitivity must be a SensitivityGrids instance or None.")
        if self.diagnostics is not None and not isinstance(self.diagnostics, DiagnosticCard):
            raise ValueError("diagnostics must be a DiagnosticCard instance or None.")
        if self.monte_carlo is not None and not isinstance(self.monte_carlo, MonteCarloResult):
            raise ValueError("monte_carlo must be a MonteCarloResult instance or None.")

    @property
    def valuations(self) -> MappingProxyType:
        return MappingProxyType({"Bear": self.bear, "Base": self.base, "Bull": self.bull})

    def _base_payload_dict(self) -> dict[str, Any]:
        """Serialize snapshot, policy, and base scenario inputs into the legacy-compatible `base_payload`."""
        s = self.snapshot
        p = self.policy
        acct = self.base_summary.accounting
        base_sc = self.base.scenario
        payload: dict[str, Any] = {
            "base_revenue": s.base_revenue,
            "base_ebit": s.base_ebit,
            "interest_expense": s.interest_expense,
            "total_debt": s.total_debt,
            "cash": s.cash,
            "non_operating_assets": s.non_operating_assets,
            "minority_interests": s.minority_interests,
            "book_equity": s.book_equity,
            "shares_outstanding": s.shares_outstanding,
            "current_price": s.current_price,
            "market_cap": s.market_cap,
            "rnd_history": list(s.rnd_history),
            "effective_tax_rate": s.effective_tax_rate,
            "rnd_amortization_years": s.rnd_amortization_years,
            "risk_free_rate": s.risk_free_rate,
            "equity_risk_premium": p.equity_risk_premium,
            "unlevered_beta": s.unlevered_beta,
            "marginal_tax_rate": p.marginal_tax_rate,
            "terminal_growth_rate": base_sc.terminal_growth_rate,
            "terminal_cost_of_capital": base_sc.terminal_cost_of_capital,
            "terminal_roc": base_sc.terminal_roc,
            "revenue_growth_next_year": base_sc.revenue_growth_next_year,
            "expected_growth_rate": base_sc.revenue_cagr_2_5,
            "target_operating_margin": base_sc.target_operating_margin,
            "year_of_convergence": base_sc.year_of_convergence,
            "sales_to_capital_ratio": base_sc.sales_to_capital_ratio,
            "probability_of_failure": self.base.probability_of_failure,
            "distress_proceeds_pct": base_sc.distress_proceeds_pct,
        }
        if s.leases is not None:
            payload["leases"] = {
                "commitments": list(s.leases.commitments),
                "current_expense": s.leases.current_expense,
                "discount_rate": s.leases.discount_rate,
            }
        if s.options is not None:
            payload["options"] = {
                "options_outstanding": s.options.options_outstanding,
                "strike_price": s.options.strike_price,
                "expiration_years": s.options.expiration_years,
                "volatility": s.options.volatility,
                "dividend_yield": s.options.dividend_yield,
            }
        for key, value, default in (
            ("starting_nol", s.starting_nol, 0.0),
            ("trapped_cash", s.trapped_cash, 0.0),
            ("country_default_spread", s.country_default_spread, 0.0),
            ("reinvestment_lag", base_sc.reinvestment_lag, 1),
            ("distress_proceeds_tie", base_sc.distress_proceeds_tie, "V"),
        ):
            if value != default:
                payload[key] = value
        if abs(s.foreign_tax_rate - 0.15) > 1e-12:
            payload["foreign_tax_rate"] = s.foreign_tax_rate
        for key, value in (
            ("actual_rating", s.actual_rating),
            ("pre_tax_cost_of_debt_override", s.pre_tax_cost_of_debt_override),
            ("debt_maturity", s.debt_maturity),
        ):
            if value is not None:
                payload[key] = value
        if base_sc.sales_to_capital_6_10 is not None and abs(base_sc.sales_to_capital_6_10 - base_sc.sales_to_capital_ratio) > 1e-12:
            payload["sales_to_capital_6_10"] = base_sc.sales_to_capital_6_10
        if base_sc.operating_margin_next_year is not None and abs(base_sc.operating_margin_next_year - acct.current_adj_margin) > 1e-12:
            payload["operating_margin_next_year"] = base_sc.operating_margin_next_year
        if abs(self.base.initial_wacc - self.base_summary.cost_of_capital.wacc) > 1e-12:
            payload["initial_cost_of_capital"] = self.base.initial_wacc
        return payload

    def to_dict(self, include_sensitivity: bool = True) -> dict[str, Any]:
        """Serialize the study into the backward-compatible dashboard/matrix dictionary."""
        s = self.snapshot
        p = self.policy
        acct = self.base_summary.accounting
        ctx = self.context
        ind = ctx.industry_benchmarks
        result: dict[str, Any] = {
            "ticker": ctx.ticker,
            "name": ctx.name,
            "as_of": ctx.as_of,
            "anonymized": ctx.anonymized,
            "market_price": s.current_price,
            "industry": ind.industry,
            "risk_free_rate": s.risk_free_rate,
            "equity_risk_premium": p.equity_risk_premium,
            "marginal_tax_rate": p.marginal_tax_rate,
            "moat_excess_return": p.moat_excess_return,
            "market_implied_growth": self.market_implied_growth,
            "industry_anchors": {
                "unlevered_beta": ind.unlevered_beta,
                "operating_margin": ind.operating_margin,
                "sales_to_capital": ind.sales_to_capital,
                "revenue_growth_5y": ind.revenue_growth_5y,
                "growth_quartiles": list(ind.growth_quartiles),
                "margin_quartiles": list(ind.margin_quartiles),
                "s2c_quartiles": list(ind.s2c_quartiles),
            },
            "fundamentals": {
                "base_revenue": s.base_revenue,
                "base_ebit": s.base_ebit,
                "adjusted_ebit": acct.adjusted_ebit,
                "base_nopat": acct.base_nopat,
                "value_of_research_asset": acct.rnd.research_asset,
                "current_adj_margin": acct.current_adj_margin,
                "current_s2c": acct.current_sales_to_capital,
                "adj_invested_capital": acct.base_invested_capital,
                "hist_revenue_cagr": ctx.hist_revenue_cagr,
                "hist_avg_margin": ctx.hist_avg_margin,
                "fcf_margin": ctx.fcf_margin,
                "total_debt": s.total_debt,
                "lease_debt": acct.leases.debt_value,
                "cash": s.cash,
                "non_operating_assets": s.non_operating_assets,
                "minority_interests": s.minority_interests,
                "book_equity": s.book_equity,
                "shares_outstanding": s.shares_outstanding,
                "market_cap": s.market_cap,
                "effective_tax_rate": s.effective_tax_rate,
                "rnd_life": s.rnd_amortization_years,
            },
            "base_payload": self._base_payload_dict(),
            "narrative": ctx.narrative.to_dict(),
            "valuations": {
                "Bear": self.bear.to_dict(),
                "Base": self.base.to_dict(),
                "Bull": self.bull.to_dict(),
            },
        }
        if include_sensitivity and self.sensitivity is not None:
            result["sensitivity"] = self.sensitivity.to_dict()
        if self.monte_carlo is not None:
            result["monte_carlo"] = self.monte_carlo.to_dict()
        if ctx.evidence_dossier is not None:
            result["evidence_dossier"] = dict(ctx.evidence_dossier)
        if ctx.historical_dna is not None:
            result["historical_dna"] = dict(ctx.historical_dna)
        if ctx.consensus_estimates is not None:
            result["consensus_estimates"] = dict(ctx.consensus_estimates)
        if self.diagnostics is not None:
            result["diagnostics"] = self.diagnostics.to_dict()
        if ctx.critique_revision is not None:
            result["critique_revision"] = dict(ctx.critique_revision)
        if ctx.market_story_synthesis is not None:
            result["market_story_synthesis"] = dict(ctx.market_story_synthesis)
        return result

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        fallback_policy: ValuationPolicy = DEFAULT_POLICY,
        include_sensitivity: bool = True,
        include_monte_carlo: bool = True,
    ) -> "ValuationStudy":
        """Rehydrate a ValuationStudy through ValuationModel and ValuationPolicy rules."""
        if not isinstance(data, Mapping):
            raise ValueError("data must be a mapping.")
        if not isinstance(fallback_policy, ValuationPolicy):
            raise ValueError("fallback_policy must be a ValuationPolicy instance.")
        _require_bool(include_sensitivity, "include_sensitivity")
        _require_bool(include_monte_carlo, "include_monte_carlo")

        bp = _as_mapping(data.get("base_payload"), "base_payload")
        fund = _as_mapping(data.get("fundamentals"), "fundamentals")
        ia = _as_mapping(data.get("industry_anchors"), "industry_anchors")
        narr_raw = _as_mapping(data.get("narrative"), "narrative")
        vals_raw = _as_mapping(data.get("valuations"), "valuations")

        context = _context_from_mapping(data, ia, fund, bp, narr_raw)
        snapshot = _snapshot_from_payload(
            bp,
            fund,
            data,
            fallback_beta=context.industry_benchmarks.unlevered_beta,
        )
        policy = _policy_from_mapping(data, bp, fallback_policy)
        model = ValuationModel(snapshot, policy)

        base_v = _as_mapping(vals_raw.get("Base"), "valuations.Base")
        bear_v = _as_mapping(vals_raw.get("Bear"), "valuations.Bear") or base_v
        bull_v = _as_mapping(vals_raw.get("Bull"), "valuations.Bull") or base_v

        def _scen(name: str, sv: Mapping[str, Any]) -> ScenarioAssumptions:
            return _scenario_from_study_mapping(
                name,
                sv,
                base_v,
                bp,
                snapshot,
                policy,
                model.base.cost_of_capital.wacc,
            )

        diagnostics = _diagnostic_card_from_mapping(data.get("diagnostics"))
        monte_carlo = _monte_carlo_from_mapping(data.get("monte_carlo"))

        return model.study(
            bear=_scen("Bear", bear_v),
            base=_scen("Base", base_v),
            bull=_scen("Bull", bull_v),
            context=context,
            include_sensitivity=include_sensitivity,
            diagnostics=diagnostics,
            include_monte_carlo=include_monte_carlo,
            monte_carlo=monte_carlo,
        )


def _convert_operating_leases(
    base_ebit: float,
    lease_commitments: Sequence[float] | None,
    pre_tax_cost_of_debt: float,
    current_lease_expense: float | None = None,
) -> LeaseAdjustment:
    """
    Ginzu 'Operating lease converter' worksheet:
      * lease_commitments: [yr1, yr2, yr3, yr4, yr5, beyond_yr5]
      * Embedded years in yr 6 lump sum: D18 = ROUND(B12 / AVERAGE(B7:B11), 0)
      * Debt value of leases (C28): PV of yrs 1..5 + PV of yr 6 annuity
      * Depreciation on lease asset (F31): C28 / (5 + D18)
      * Adjustment to Operating Earnings (F32):
          If current_lease_expense (E4) is given: E4 - F31 (exact Ginzu formula)
          Otherwise: imputed interest = C28 * pre_tax_cost_of_debt
    """
    if not lease_commitments or sum(lease_commitments) == 0:
        return LeaseAdjustment(0.0, 0.0, 0.0, float(base_ebit))

    commitments = [float(x) for x in lease_commitments] + [0.0] * max(0, 6 - len(lease_commitments))
    kd = pre_tax_cost_of_debt
    pv = sum(commitments[i] / ((1.0 + kd) ** (i + 1)) for i in range(5))
    lump_sum = commitments[5]
    avg_1_to_5 = sum(commitments[:5]) / 5.0
    years_embedded = int(round(lump_sum / avg_1_to_5)) if (lump_sum > 0 and avg_1_to_5 > 0) else 0

    if lump_sum > 0:
        if years_embedded > 0:
            annuity = lump_sum / years_embedded
            pv_at_5 = annuity * (1.0 - (1.0 + kd) ** (-years_embedded)) / kd
            pv += pv_at_5 / ((1.0 + kd) ** 5)
        else:
            pv += lump_sum / ((1.0 + kd) ** 6)

    depreciation = pv / (5 + years_embedded)
    if current_lease_expense is not None:
        ebit_adjustment = current_lease_expense - depreciation
    else:
        ebit_adjustment = pv * kd

    return LeaseAdjustment(
        debt_value=pv,
        depreciation=depreciation,
        ebit_adjustment=ebit_adjustment,
        adjusted_ebit=base_ebit + ebit_adjustment,
    )


def _bisect_root(fn, lo: float, hi: float, iterations: int) -> float:
    """Bisect a scalar function on [lo, hi], returning the closest endpoint if unbracketed."""
    f_lo, f_hi = fn(lo), fn(hi)
    if f_lo * f_hi > 0.0:
        return lo if abs(f_lo) < abs(f_hi) else hi
    a, b = lo, hi
    for _ in range(iterations):
        mid = 0.5 * (a + b)
        f_mid = fn(mid)
        if abs(f_mid) < 1e-4:
            return mid
        if f_lo * f_mid <= 0.0:
            b, f_hi = mid, f_mid
        else:
            a, f_lo = mid, f_mid
    return 0.5 * (a + b)


def _run_dcf_core(
    *,
    base_revenue: float,
    g_next: float,
    g_cagr: float,
    g_term: float,
    m_next: float,
    m_target: float,
    conv_year: int,
    s2c_early: float,
    s2c_late: float,
    t_eff: float,
    t_marg: float,
    wacc_0: float,
    wacc_t: float,
    roc_t: float,
    lag: int,
    nol: float,
    p_fail: float,
    proceeds_pct: float,
    proceeds_tie: str,
    book_capital: float,
    base_ic: float | None,
) -> tuple[tuple[ProjectionYear, ...], TerminalYear, float, float, float, float, float, float]:
    """Execute the 10-year Ginzu FCFF forecast and terminal value calculation."""
    if wacc_t <= g_term:
        raise ValueError(f"Terminal cost of capital ({wacc_t:.2%}) must exceed terminal growth ({g_term:.2%}).")
    if s2c_early <= 0 or s2c_late <= 0:
        raise ValueError("Sales-to-capital ratios must be positive.")

    years = range(1, 11)
    growth = {}
    for t in years:
        if t == 1:
            growth[t] = g_next
        elif t <= 5:
            growth[t] = g_cagr
        else:
            growth[t] = g_cagr - (g_cagr - g_term) * (t - 5) / 5

    revenue = {0: base_revenue}
    for t in years:
        revenue[t] = revenue[t - 1] * (1 + growth[t])
    revenue[11] = revenue[10] * (1 + g_term)
    revenue[12] = revenue[11] * (1 + g_term)

    rows: list[ProjectionYear] = []
    pv_sum = 0.0
    discount_factor = 1.0
    ic = base_ic
    for t in years:
        if t == 1:
            margin = m_next
        elif t > conv_year:
            margin = m_target
        else:
            margin = m_target - (m_target - m_next) / conv_year * (conv_year - t)
        ebit = revenue[t] * margin

        tax_rate = t_eff if t <= 5 else t_eff + (t_marg - t_eff) * (t - 5) / 5
        ebit_after_tax, nol = _after_tax_operating_income(ebit, tax_rate, nol)

        s2c = s2c_early if t <= 5 else s2c_late
        if lag == 0:
            reinvestment = (revenue[t] - revenue[t - 1]) / s2c
        elif lag == 2:
            reinvestment = (revenue[t + 2] - revenue[t + 1]) / s2c if t <= 8 else (revenue[t + 1] * growth.get(t + 1, g_term)) / s2c
        else:
            reinvestment = (revenue[t + 1] - revenue[t]) / s2c
        fcff = ebit_after_tax - reinvestment

        wacc = wacc_0 if t <= 5 else wacc_0 - (wacc_0 - wacc_t) * (t - 5) / 5
        discount_factor /= (1 + wacc)
        pv = fcff * discount_factor
        pv_sum += pv

        roic_t = (ebit_after_tax / ic) if (ic is not None and ic > 0) else None
        if ic is not None:
            ic = ic + reinvestment

        rows.append(
            ProjectionYear(
                year=t,
                growth=growth[t],
                revenue=revenue[t],
                margin=margin,
                ebit=ebit,
                tax_rate=tax_rate,
                ebit_after_tax=ebit_after_tax,
                reinvestment=reinvestment,
                fcff=fcff,
                nol=nol,
                wacc=wacc,
                discount_factor=discount_factor,
                pv_fcff=pv,
                ending_invested_capital=ic if ic is not None else 0.0,
                roic=roic_t,
            )
        )

    term_ebit = revenue[11] * m_target
    term_ebit_after_tax = term_ebit * (1.0 - t_marg)
    term_reinvestment = (g_term / roc_t) * term_ebit_after_tax if g_term > 0 else 0.0
    term_fcff = term_ebit_after_tax - term_reinvestment
    terminal_value = term_fcff / (wacc_t - g_term)
    pv_terminal = terminal_value * discount_factor

    sum_of_pv = pv_sum + pv_terminal
    proceeds_base = book_capital if proceeds_tie == "B" else sum_of_pv
    proceeds = proceeds_pct * proceeds_base
    operating_assets = sum_of_pv * (1.0 - p_fail) + proceeds * p_fail

    terminal_year = TerminalYear(
        revenue=revenue[11],
        ebit=term_ebit,
        tax_rate=t_marg,
        ebit_after_tax=term_ebit_after_tax,
        reinvestment=term_reinvestment,
        fcff=term_fcff,
        roc=roc_t,
        cost_of_capital=wacc_t,
        growth=g_term,
    )
    return tuple(rows), terminal_year, terminal_value, pv_terminal, pv_sum, sum_of_pv, proceeds, operating_assets


def _sample_bear_base_bull(u: float, bear_v: float, base_v: float, bull_v: float) -> float:
    """Triangular inverse CDF on sorted (bear, base, bull) preserving monotonic tail ordering."""
    lo, mode, hi = sorted((bear_v, base_v, bull_v))
    if hi <= lo:
        return mode
    if u <= 0.0:
        return lo
    if u >= 1.0:
        return hi
    span = hi - lo
    fc = (mode - lo) / span
    if u < fc:
        return lo + math.sqrt(u * span * (mode - lo))
    return hi - math.sqrt((1.0 - u) * span * (hi - mode))


def _percentile_sorted(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile on a non-empty ascending list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = lo + 1
    if hi >= n:
        return sorted_vals[-1]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _evaluate_dcf_vps_fast(
    *,
    base_revenue: float,
    g_next: float,
    g_cagr: float,
    g_term: float,
    m_next: float,
    m_target: float,
    conv_year: int,
    s2c_early: float,
    s2c_late: float,
    t_eff: float,
    t_marg: float,
    wacc_0: float,
    wacc_t: float,
    roc_t: float,
    lag: int,
    nol: float,
    p_fail: float,
    proceeds_pct: float,
    proceeds_tie: str,
    book_capital: float,
    debt: float,
    minority_interests: float,
    effective_cash: float,
    non_operating_assets: float,
    options_value: float,
    shares_outstanding: float,
) -> float:
    """Zero-allocation scalar FCFF DCF matching ValuationModel.evaluate(...).intrinsic_value_per_share."""
    g_diff = g_cagr - g_term
    g6 = g_cagr - g_diff * 0.2
    g7 = g_cagr - g_diff * 0.4
    g8 = g_cagr - g_diff * 0.6
    g9 = g_cagr - g_diff * 0.8
    g10 = g_term

    r0 = base_revenue
    r1 = r0 * (1.0 + g_next)
    r2 = r1 * (1.0 + g_cagr)
    r3 = r2 * (1.0 + g_cagr)
    r4 = r3 * (1.0 + g_cagr)
    r5 = r4 * (1.0 + g_cagr)
    r6 = r5 * (1.0 + g6)
    r7 = r6 * (1.0 + g7)
    r8 = r7 * (1.0 + g8)
    r9 = r8 * (1.0 + g9)
    r10 = r9 * (1.0 + g10)
    r11 = r10 * (1.0 + g_term)
    r12 = r11 * (1.0 + g_term)

    revs = (r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12)
    m_diff = m_target - m_next
    t_diff = t_marg - t_eff
    w_diff = wacc_0 - wacc_t

    pv_sum = 0.0
    discount_factor = 1.0
    for t in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        if t == 1:
            margin = m_next
        elif t > conv_year:
            margin = m_target
        else:
            margin = m_target - m_diff / conv_year * (conv_year - t)
        ebit = revs[t] * margin

        tax_rate = t_eff if t <= 5 else t_eff + t_diff * (t - 5) / 5
        if ebit <= 0.0:
            ebit_after_tax = ebit
            nol = nol - ebit
        elif ebit <= nol:
            ebit_after_tax = ebit
            nol = nol - ebit
        else:
            ebit_after_tax = ebit - (ebit - nol) * tax_rate
            nol = 0.0

        s2c = s2c_early if t <= 5 else s2c_late
        if lag == 0:
            reinvestment = (revs[t] - revs[t - 1]) / s2c
        elif lag == 2:
            if t <= 8:
                reinvestment = (revs[t + 2] - revs[t + 1]) / s2c
            elif t == 9:
                reinvestment = (revs[10] * g10) / s2c
            else:
                reinvestment = (revs[11] * g_term) / s2c
        else:
            reinvestment = (revs[t + 1] - revs[t]) / s2c
        fcff = ebit_after_tax - reinvestment

        wacc = wacc_0 if t <= 5 else wacc_0 - w_diff * (t - 5) / 5
        discount_factor /= (1.0 + wacc)
        pv_sum += fcff * discount_factor

    term_ebit_after_tax = (r11 * m_target) * (1.0 - t_marg)
    term_reinvestment = (g_term / roc_t) * term_ebit_after_tax if g_term > 0.0 else 0.0
    terminal_value = (term_ebit_after_tax - term_reinvestment) / (wacc_t - g_term)
    sum_of_pv = pv_sum + terminal_value * discount_factor

    proceeds_base = book_capital if proceeds_tie == "B" else sum_of_pv
    operating_assets = sum_of_pv * (1.0 - p_fail) + (proceeds_pct * proceeds_base) * p_fail
    value_of_equity = operating_assets - debt - minority_interests + effective_cash + non_operating_assets
    raw_vps = (value_of_equity - options_value) / shares_outstanding
    return raw_vps if raw_vps > 0.0 else 0.0


class ValuationModel:
    """Precompiled Damodaran FCFF valuation engine bound to a CompanySnapshot and ValuationPolicy."""

    def __init__(self, snapshot: CompanySnapshot, policy: ValuationPolicy = DEFAULT_POLICY) -> None:
        if not isinstance(snapshot, CompanySnapshot):
            raise ValueError("snapshot must be a CompanySnapshot.")
        if not isinstance(policy, ValuationPolicy):
            raise ValueError("policy must be a ValuationPolicy.")
        self._snapshot = snapshot
        self._policy = policy
        self._base = self._compile_base()

    @property
    def snapshot(self) -> CompanySnapshot:
        return self._snapshot

    @property
    def policy(self) -> ValuationPolicy:
        return self._policy

    @property
    def base(self) -> BaseYearSummary:
        return self._base

    def _compile_base(self) -> BaseYearSummary:
        s = self._snapshot
        p = self._policy
        accounting = self._compile_accounting()
        coc = self._compile_cost_of_capital(accounting)
        options_value = 0.0
        if s.options is not None:
            opts = s.options
            options_value = _value_employee_options(
                s.current_price,
                opts.strike_price,
                opts.expiration_years,
                opts.volatility,
                s.risk_free_rate,
                opts.options_outstanding,
                shares_outstanding=s.shares_outstanding,
                dividend_yield=opts.dividend_yield,
            )

        effective_cash = s.cash - s.trapped_cash * max(0.0, p.marginal_tax_rate - s.foreign_tax_rate)

        return BaseYearSummary(
            accounting=accounting,
            cost_of_capital=coc,
            options_value=options_value,
            effective_cash=effective_cash,
            base_nopat=accounting.base_nopat,
            base_invested_capital=accounting.base_invested_capital,
            base_roic=accounting.base_roic,
            market_cap=s.market_cap,
        )

    def _compile_accounting(self) -> AccountingAdjustments:
        s = self._snapshot
        rnd = capitalize_rnd(s.base_ebit, s.rnd_history, s.rnd_amortization_years)

        if s.leases is not None:
            lease_rate = s.leases.discount_rate if s.leases.discount_rate is not None else s.risk_free_rate + 0.02
            if lease_rate <= 0:
                raise ValueError("Operating lease discount rate must be positive.")
            leases = _convert_operating_leases(
                rnd.adjusted_ebit,
                s.leases.commitments,
                lease_rate,
                current_lease_expense=s.leases.current_expense,
            )
        else:
            leases = LeaseAdjustment(0.0, 0.0, 0.0, rnd.adjusted_ebit)

        adjusted_ebit = leases.adjusted_ebit
        ebit_for_rating = s.base_ebit + leases.ebit_adjustment
        total_book_debt = s.total_debt + leases.debt_value

        current_gaap_margin = s.base_ebit / s.base_revenue
        current_adj_margin = adjusted_ebit / s.base_revenue
        rnd_margin_boost = max(0.0, rnd.adjusted_ebit / s.base_revenue - current_gaap_margin)
        base_nopat = adjusted_ebit * (1.0 - s.effective_tax_rate) if adjusted_ebit > 0 else adjusted_ebit
        base_ic = s.book_equity + total_book_debt - s.cash + rnd.research_asset
        base_roic = base_nopat / base_ic if base_ic > 0 else None
        current_s2c = s.base_revenue / base_ic if base_ic > 0 else None
        book_capital = s.book_equity + total_book_debt

        return AccountingAdjustments(
            rnd=rnd,
            leases=leases,
            adjusted_ebit=adjusted_ebit,
            ebit_for_rating=ebit_for_rating,
            total_book_debt=total_book_debt,
            current_gaap_margin=current_gaap_margin,
            current_adj_margin=current_adj_margin,
            rnd_margin_boost=rnd_margin_boost,
            base_nopat=base_nopat,
            base_invested_capital=base_ic,
            base_roic=base_roic,
            current_sales_to_capital=current_s2c,
            book_capital=book_capital,
        )

    def _compile_cost_of_capital(self, accounting: AccountingAdjustments) -> CostOfCapital:
        s = self._snapshot
        p = self._policy
        rf = s.risk_free_rate

        if s.actual_rating is not None:
            rating = s.actual_rating
            company_spread = _RATING_SPREADS[rating]
            interest_coverage = None
            computed_kd = rf + company_spread + s.country_default_spread
        else:
            rating, company_spread, interest_coverage, computed_kd = _estimate_synthetic_rating(
                accounting.ebit_for_rating,
                s.interest_expense,
                rf,
                s.market_cap,
                country_default_spread=s.country_default_spread,
            )

        pre_tax_kd = s.pre_tax_cost_of_debt_override if s.pre_tax_cost_of_debt_override is not None else computed_kd
        debt_maturity = s.debt_maturity if s.debt_maturity is not None else p.default_debt_maturity
        mv_straight = _estimate_market_value_of_debt(s.total_debt, s.interest_expense, pre_tax_kd, debt_maturity)
        mv_debt = mv_straight + accounting.leases.debt_value
        effective_unlevered_beta = (
            (s.unlevered_beta + 1.0) / 2.0
            if (p.mega_cap_beta_blend and s.market_cap > p.mega_cap_threshold)
            else s.unlevered_beta
        )

        levered_beta, cost_of_equity, after_tax_kd, equity_weight, debt_weight, wacc = _calculate_wacc(
            s.market_cap, mv_debt, rf, effective_unlevered_beta, p.equity_risk_premium,
            pre_tax_kd, p.marginal_tax_rate,
        )

        return CostOfCapital(
            rating=rating,
            company_default_spread=company_spread,
            interest_coverage=interest_coverage,
            pre_tax_cost_of_debt=pre_tax_kd,
            after_tax_cost_of_debt=after_tax_kd,
            debt_maturity=debt_maturity,
            market_value_of_straight_debt=mv_straight,
            market_value_of_debt=mv_debt,
            unlevered_beta=effective_unlevered_beta,
            levered_beta=levered_beta,
            cost_of_equity=cost_of_equity,
            equity_weight=equity_weight,
            debt_weight=debt_weight,
            wacc=wacc,
        )

    def evaluate(self, scenario: ScenarioAssumptions) -> ValuationResult:
        """Evaluate one 10-year FCFF scenario against the precompiled base year."""
        if not isinstance(scenario, ScenarioAssumptions):
            raise ValueError("scenario must be a ScenarioAssumptions instance.")
        s = self._snapshot
        p = self._policy
        base = self._base
        acct = base.accounting
        coc = base.cost_of_capital

        term_growth = s.risk_free_rate if scenario.terminal_growth_rate is None else scenario.terminal_growth_rate
        term_wacc = (
            s.risk_free_rate + p.equity_risk_premium
            if scenario.terminal_cost_of_capital is None
            else scenario.terminal_cost_of_capital
        )
        if term_growth >= term_wacc:
            raise ValueError(
                f"Terminal growth rate ({term_growth:.2%}) must be below terminal cost of capital ({term_wacc:.2%})."
            )
        init_wacc = coc.wacc if scenario.initial_cost_of_capital is None else scenario.initial_cost_of_capital
        term_roc = (
            term_wacc + (p.moat_excess_return if scenario.has_sustainable_advantage else 0.0)
            if scenario.terminal_roc is None
            else scenario.terminal_roc
        )
        if scenario.probability_of_failure is None:
            is_young_lossmaker = s.base_ebit < 0 and scenario.lifecycle in ("start_up", "young_growth")
            p_fail = p.young_lossmaker_failure_prob if is_young_lossmaker else 0.0
        else:
            p_fail = scenario.probability_of_failure
        proceeds_pct = p.distress_proceeds_pct if scenario.distress_proceeds_pct is None else scenario.distress_proceeds_pct
        g_next = scenario.revenue_cagr_2_5 if scenario.revenue_growth_next_year is None else scenario.revenue_growth_next_year
        m_next = acct.current_adj_margin if scenario.operating_margin_next_year is None else scenario.operating_margin_next_year
        s2c_late = scenario.sales_to_capital_ratio if scenario.sales_to_capital_6_10 is None else scenario.sales_to_capital_6_10

        resolved = scenario.with_overrides(
            revenue_growth_next_year=g_next,
            operating_margin_next_year=m_next,
            sales_to_capital_6_10=s2c_late,
            terminal_growth_rate=term_growth,
            initial_cost_of_capital=init_wacc,
            terminal_cost_of_capital=term_wacc,
            terminal_roc=term_roc,
            probability_of_failure=p_fail,
            distress_proceeds_pct=proceeds_pct,
        )

        projection, terminal_year, terminal_value, pv_terminal, pv_cash_flows, sum_of_pv, _, operating_assets = _run_dcf_core(
            base_revenue=s.base_revenue,
            g_next=g_next,
            g_cagr=resolved.revenue_cagr_2_5,
            g_term=term_growth,
            m_next=m_next,
            m_target=resolved.target_operating_margin,
            conv_year=resolved.year_of_convergence,
            s2c_early=resolved.sales_to_capital_ratio,
            s2c_late=s2c_late,
            t_eff=s.effective_tax_rate,
            t_marg=p.marginal_tax_rate,
            wacc_0=init_wacc,
            wacc_t=term_wacc,
            roc_t=term_roc,
            lag=resolved.reinvestment_lag,
            nol=s.starting_nol,
            p_fail=p_fail,
            proceeds_pct=proceeds_pct,
            proceeds_tie=resolved.distress_proceeds_tie,
            book_capital=acct.book_capital,
            base_ic=acct.base_invested_capital,
        )

        failure_risk_adjustment = operating_assets - sum_of_pv
        book_debt = s.total_debt
        lease_debt = acct.leases.debt_value
        debt = book_debt + lease_debt
        value_of_equity = operating_assets - debt - s.minority_interests + base.effective_cash + s.non_operating_assets
        common_equity = value_of_equity - base.options_value
        raw_vps = common_equity / s.shares_outstanding
        vps = max(raw_vps, 0.0)

        bridge = EquityBridge(
            pv_cash_flows=pv_cash_flows,
            pv_terminal_value=pv_terminal,
            sum_of_pv=sum_of_pv,
            failure_risk_adjustment=failure_risk_adjustment,
            operating_assets=operating_assets,
            book_debt=book_debt,
            lease_debt=lease_debt,
            debt=debt,
            minority_interests=s.minority_interests,
            effective_cash=base.effective_cash,
            non_operating_assets=s.non_operating_assets,
            value_of_equity=value_of_equity,
            employee_options=base.options_value,
            common_equity=common_equity,
            shares_outstanding=s.shares_outstanding,
            raw_value_per_share=raw_vps,
            value_per_share=vps,
        )

        year10 = projection[-1]
        ic_diff = year10.ending_invested_capital - acct.base_invested_capital
        marginal_roic = (year10.ebit_after_tax - acct.base_nopat) / ic_diff if ic_diff > 0 else None
        model_used = "Stable growth" if resolved.revenue_cagr_2_5 <= s.risk_free_rate else "High growth (10-yr fade)"

        return ValuationResult(
            intrinsic_value_per_share=vps,
            upside_downside=vps / s.current_price - 1.0,
            negative_equity=raw_vps < 0.0,
            model_used=model_used,
            scenario=resolved,
            policy=p,
            marginal_tax_rate=p.marginal_tax_rate,
            moat_excess_return=p.moat_excess_return,
            accounting=acct,
            cost_of_capital=coc,
            initial_wacc=init_wacc,
            probability_of_failure=p_fail,
            pv_cash_flows=pv_cash_flows,
            terminal_value=terminal_value,
            pv_terminal_value=pv_terminal,
            terminal_value_pct=pv_terminal / sum_of_pv if sum_of_pv else None,
            equity_bridge=bridge,
            base_nopat=acct.base_nopat,
            base_roic=acct.base_roic,
            year10_roic=year10.roic,
            marginal_roic=marginal_roic,
            year10_revenue=year10.revenue,
            terminal_year=terminal_year,
            projection=projection,
        )

    def implied_growth(
        self,
        scenario: ScenarioAssumptions,
        *,
        target_price: float | None = None,
        lo: float = -0.30,
        hi: float = 0.80,
        iterations: int = 45,
    ) -> float | None:
        """Solve for the 5-year revenue CAGR matching `target_price` (default `snapshot.current_price`)."""
        if not isinstance(scenario, ScenarioAssumptions):
            raise ValueError("scenario must be a ScenarioAssumptions instance.")
        target = self._snapshot.current_price if target_price is None else _require_finite(target_price, "target_price")
        if target <= 0.0:
            return None

        lo = _require_finite(lo, "lo")
        hi = _require_finite(hi, "hi")
        if lo <= -1.0 or lo >= hi:
            raise ValueError("lo must exceed -1.0 and be less than hi.")
        iterations = _require_int(iterations, "iterations")
        if iterations <= 0:
            raise ValueError("iterations must be positive.")

        wacc = (
            scenario.initial_cost_of_capital
            if scenario.initial_cost_of_capital is not None
            else self._base.cost_of_capital.wacc
        )
        after_tax_m = scenario.target_operating_margin * (1.0 - self._policy.marginal_tax_rate)
        s2c = scenario.sales_to_capital_ratio
        if after_tax_m > 0.0 and after_tax_m * s2c <= wacc + 0.005:
            s2c = (wacc + 0.015) / after_tax_m
        s2c_late = scenario.sales_to_capital_6_10
        if s2c_late is not None and after_tax_m > 0.0 and after_tax_m * s2c_late <= wacc + 0.005:
            s2c_late = (wacc + 0.015) / after_tax_m

        def _val_at(g: float) -> float:
            candidate = scenario.with_overrides(
                sales_to_capital_ratio=s2c,
                sales_to_capital_6_10=s2c_late,
                revenue_growth_next_year=g,
                revenue_cagr_2_5=g,
            )
            return self.evaluate(candidate).intrinsic_value_per_share - target

        return _bisect_root(_val_at, lo, hi, iterations)

    def _sensitivity_cell(self, scenario: ScenarioAssumptions, **overrides: object) -> tuple[float | None, float | None]:
        """Evaluate one sensitivity grid cell, returning (value, upside) or (None, None) on ValueError."""
        try:
            res = self.evaluate(scenario.with_overrides(**overrides))
        except ValueError:
            return None, None
        return round(res.intrinsic_value_per_share, 2), round(res.upside_downside, 4)

    def sensitivity(self, scenario: ScenarioAssumptions) -> SensitivityGrids:
        """Compute Growth x Margin and WACC x Sales-to-Capital 5x5 sensitivity grids around `scenario`."""
        base_res = self.evaluate(scenario)
        base_g = base_res.scenario.revenue_cagr_2_5
        base_m = base_res.scenario.target_operating_margin
        base_s2c = base_res.scenario.sales_to_capital_ratio
        base_init_wacc = base_res.initial_wacc
        base_term_wacc = base_res.terminal_year.cost_of_capital
        resolved_g_term = base_res.terminal_year.growth

        gm_deltas = (-0.04, -0.02, 0.0, 0.02, 0.04)
        g_axis = tuple(round(base_g + d, 4) for d in gm_deltas)
        m_axis = tuple(round(max(0.01, base_m + d), 4) for d in gm_deltas)
        gm_values: list[tuple[float | None, ...]] = []
        gm_upside: list[tuple[float | None, ...]] = []
        for m in m_axis:
            row_v: list[float | None] = []
            row_u: list[float | None] = []
            for g in g_axis:
                v, u = self._sensitivity_cell(
                    scenario,
                    revenue_growth_next_year=g,
                    revenue_cagr_2_5=g,
                    target_operating_margin=m,
                )
                row_v.append(v)
                row_u.append(u)
            gm_values.append(tuple(row_v))
            gm_upside.append(tuple(row_u))

        wacc_deltas = (-0.015, -0.0075, 0.0, 0.0075, 0.015)
        wacc_axis = tuple(round(base_init_wacc + d, 4) for d in wacc_deltas)
        s2c_axis = tuple(round(max(0.25, base_s2c * f), 2) for f in (0.6, 0.8, 1.0, 1.2, 1.4))
        sync_late_s2c = scenario.sales_to_capital_6_10 == scenario.sales_to_capital_ratio
        ws_values: list[tuple[float | None, ...]] = []
        ws_upside: list[tuple[float | None, ...]] = []
        for d in wacc_deltas:
            w_init = base_init_wacc + d
            w_term = base_term_wacc + d
            if w_init <= 0.0 or w_term <= resolved_g_term:
                null_row = (None,) * len(s2c_axis)
                ws_values.append(null_row)
                ws_upside.append(null_row)
                continue
            row_v = []
            row_u = []
            for s in s2c_axis:
                overrides: dict[str, Any] = {
                    "initial_cost_of_capital": w_init,
                    "terminal_cost_of_capital": w_term,
                    "sales_to_capital_ratio": s,
                }
                if sync_late_s2c:
                    overrides["sales_to_capital_6_10"] = s
                v, u = self._sensitivity_cell(scenario, **overrides)
                row_v.append(v)
                row_u.append(u)
            ws_values.append(tuple(row_v))
            ws_upside.append(tuple(row_u))

        return SensitivityGrids(
            growth_margin=GrowthMarginGrid(
                g_axis=g_axis,
                m_axis=m_axis,
                values=tuple(gm_values),
                upside=tuple(gm_upside),
            ),
            wacc_s2c=WaccSalesToCapGrid(
                s2c_axis=s2c_axis,
                wacc_axis=wacc_axis,
                values=tuple(ws_values),
                upside=tuple(ws_upside),
            ),
        )

    def simulate(self, scenario: ScenarioAssumptions, **overrides: object) -> SimulationResult:
        """Apply explicit overrides to `scenario` and return ValuationResult, implied growth, and grids."""
        if not isinstance(scenario, ScenarioAssumptions):
            raise ValueError("scenario must be a ScenarioAssumptions instance.")
        active = scenario.with_overrides(**overrides) if overrides else scenario
        result = self.evaluate(active)
        implied = self.implied_growth(active)
        grids = self.sensitivity(active)
        return SimulationResult(result=result, market_implied_growth=implied, sensitivity=grids)

    def monte_carlo(
        self,
        *,
        bear: ScenarioAssumptions,
        base: ScenarioAssumptions,
        bull: ScenarioAssumptions,
        draws: int = 5000,
        seed: int | None = 42,
        growth_margin_corr: float = 0.35,
    ) -> MonteCarloResult:
        """Run a correlated pure-stdlib Monte Carlo DCF simulation across Bear/Base/Bull ranges."""
        for name, scen in (("bear", bear), ("base", base), ("bull", bull)):
            if not isinstance(scen, ScenarioAssumptions):
                raise ValueError(f"{name} must be a ScenarioAssumptions instance.")
        draws = _require_int(draws, "draws")
        if draws <= 0:
            raise ValueError(f"draws must be positive, got {draws}.")
        if seed is not None:
            seed = _require_int(seed, "seed")
        rho = _require_finite(growth_margin_corr, "growth_margin_corr")
        if not -0.95 <= rho <= 0.95:
            raise ValueError(f"growth_margin_corr must be in [-0.95, 0.95], got {rho}.")

        s = self._snapshot
        p = self._policy
        base_sum = self._base
        acct = base_sum.accounting
        coc = base_sum.cost_of_capital

        term_growth = s.risk_free_rate if base.terminal_growth_rate is None else base.terminal_growth_rate
        base_term_wacc = (
            s.risk_free_rate + p.equity_risk_premium
            if base.terminal_cost_of_capital is None
            else base.terminal_cost_of_capital
        )
        if term_growth >= base_term_wacc:
            raise ValueError(
                f"Terminal growth rate ({term_growth:.2%}) must be below terminal cost of capital ({base_term_wacc:.2%})."
            )
        base_init_wacc = coc.wacc if base.initial_cost_of_capital is None else base.initial_cost_of_capital

        fixed_term_roc = base.terminal_roc
        moat_spread = p.moat_excess_return if base.has_sustainable_advantage else 0.0

        if base.probability_of_failure is None:
            is_young_lossmaker = s.base_ebit < 0 and base.lifecycle in ("start_up", "young_growth")
            p_fail = p.young_lossmaker_failure_prob if is_young_lossmaker else 0.0
        else:
            p_fail = base.probability_of_failure
        proceeds_pct = p.distress_proceeds_pct if base.distress_proceeds_pct is None else base.distress_proceeds_pct

        base_g_cagr = base.revenue_cagr_2_5
        base_g_next = base_g_cagr if base.revenue_growth_next_year is None else base.revenue_growth_next_year
        g_spread = base_g_next - base_g_cagr
        m_next = acct.current_adj_margin if base.operating_margin_next_year is None else base.operating_margin_next_year
        conv_year = base.year_of_convergence
        lag = base.reinvestment_lag
        proceeds_tie = base.distress_proceeds_tie

        g_bear = bear.revenue_cagr_2_5
        g_bull = bull.revenue_cagr_2_5
        m_bear = bear.target_operating_margin
        m_base = base.target_operating_margin
        m_bull = bull.target_operating_margin

        s2c_bear = bear.sales_to_capital_ratio
        s2c_base = base.sales_to_capital_ratio
        s2c_bull = bull.sales_to_capital_ratio
        if min(s2c_bear, s2c_base, s2c_bull) >= max(s2c_bear, s2c_base, s2c_bull):
            s2c_bear = max(0.15, 0.85 * s2c_base)
            s2c_bull = 1.15 * s2c_base
        sync_late_s2c = (base.sales_to_capital_6_10 is None or base.sales_to_capital_6_10 == base.sales_to_capital_ratio)
        fixed_s2c_late = base.sales_to_capital_6_10 if not sync_late_s2c else 0.0

        w_bear = coc.wacc if bear.initial_cost_of_capital is None else bear.initial_cost_of_capital
        w_bull = coc.wacc if bull.initial_cost_of_capital is None else bull.initial_cost_of_capital
        use_explicit_wacc = (
            (bear.initial_cost_of_capital is not None or bull.initial_cost_of_capital is not None)
            and min(w_bear, base_init_wacc, w_bull) < max(w_bear, base_init_wacc, w_bull)
        )
        sigma_wacc = max(0.005, 0.10 * base_init_wacc)
        min_term_wacc = term_growth + 0.0025

        base_revenue = s.base_revenue
        t_eff = s.effective_tax_rate
        t_marg = p.marginal_tax_rate
        starting_nol = s.starting_nol
        book_capital = acct.book_capital
        debt = s.total_debt + acct.leases.debt_value
        minority_interests = s.minority_interests
        effective_cash = base_sum.effective_cash
        non_operating_assets = s.non_operating_assets
        options_value = base_sum.options_value
        shares_outstanding = s.shares_outstanding
        current_price = s.current_price

        rng = random.Random(seed)
        gauss = rng.gauss
        erf = math.erf
        sqrt = math.sqrt
        inv_sqrt2 = 1.0 / sqrt(2.0)
        rho_comp = sqrt(max(0.0, 1.0 - rho * rho))

        values: list[float] = [0.0] * draws
        total_val = 0.0
        undervalued_count = 0

        for idx in range(draws):
            z_g = gauss(0.0, 1.0)
            z_m = rho * z_g + rho_comp * gauss(0.0, 1.0)
            z_s = gauss(0.0, 1.0)
            z_w = gauss(0.0, 1.0)

            u_g = 0.5 * (1.0 + erf(z_g * inv_sqrt2))
            u_m = 0.5 * (1.0 + erf(z_m * inv_sqrt2))
            u_s = 0.5 * (1.0 + erf(z_s * inv_sqrt2))

            g_cagr = _sample_bear_base_bull(u_g, g_bear, base_g_cagr, g_bull)
            if g_cagr <= -0.95:
                g_cagr = -0.95
            g_next = g_cagr + g_spread
            if g_next <= -0.95:
                g_next = -0.95

            m_target = _sample_bear_base_bull(u_m, m_bear, m_base, m_bull)
            if m_target < -0.50:
                m_target = -0.50
            elif m_target > 0.85:
                m_target = 0.85

            s2c = _sample_bear_base_bull(u_s, s2c_bear, s2c_base, s2c_bull)
            if s2c < 0.15:
                s2c = 0.15
            s2c_late = s2c if sync_late_s2c else fixed_s2c_late  # type: ignore[assignment]

            if use_explicit_wacc:
                u_w = 0.5 * (1.0 + erf(z_w * inv_sqrt2))
                wacc_0 = _sample_bear_base_bull(u_w, w_bear, base_init_wacc, w_bull)
                if wacc_0 < 0.02:
                    wacc_0 = 0.02
                delta_wacc = wacc_0 - base_init_wacc
            else:
                delta_wacc = sigma_wacc * z_w
                if delta_wacc < -0.04:
                    delta_wacc = -0.04
                elif delta_wacc > 0.05:
                    delta_wacc = 0.05
                wacc_0 = base_init_wacc + delta_wacc
                if wacc_0 < 0.02:
                    wacc_0 = 0.02

            wacc_t = base_term_wacc + delta_wacc
            if wacc_t < min_term_wacc:
                wacc_t = min_term_wacc
            roc_t = fixed_term_roc if fixed_term_roc is not None else (wacc_t + moat_spread)

            vps = _evaluate_dcf_vps_fast(
                base_revenue=base_revenue,
                g_next=g_next,
                g_cagr=g_cagr,
                g_term=term_growth,
                m_next=m_next,
                m_target=m_target,
                conv_year=conv_year,
                s2c_early=s2c,
                s2c_late=s2c_late,
                t_eff=t_eff,
                t_marg=t_marg,
                wacc_0=wacc_0,
                wacc_t=wacc_t,
                roc_t=roc_t,
                lag=lag,
                nol=starting_nol,
                p_fail=p_fail,
                proceeds_pct=proceeds_pct,
                proceeds_tie=proceeds_tie,
                book_capital=book_capital,
                debt=debt,
                minority_interests=minority_interests,
                effective_cash=effective_cash,
                non_operating_assets=non_operating_assets,
                options_value=options_value,
                shares_outstanding=shares_outstanding,
            )
            values[idx] = vps
            total_val += vps
            if vps > current_price:
                undervalued_count += 1

        mean = total_val / draws
        var = sum((v - mean) * (v - mean) for v in values) / draws
        std_dev = sqrt(var)

        sorted_vals = sorted(values)
        p10 = _percentile_sorted(sorted_vals, 0.10)
        p50 = _percentile_sorted(sorted_vals, 0.50)
        p90 = _percentile_sorted(sorted_vals, 0.90)
        prob_undervalued = undervalued_count / draws

        num_bins = 25
        min_val = sorted_vals[0]
        max_val = sorted_vals[-1]
        if max_val <= min_val:
            lo_edge = max(0.0, min_val - 0.5)
            hi_edge = max_val + 0.5
        else:
            lo_edge = min_val
            hi_edge = max_val

        bin_width = (hi_edge - lo_edge) / num_bins
        edges = tuple(lo_edge + i * bin_width for i in range(num_bins)) + (hi_edge,)
        counts = [0] * num_bins
        for v in values:
            b_idx = int((v - lo_edge) / bin_width)
            if b_idx >= num_bins:
                b_idx = num_bins - 1
            elif b_idx < 0:
                b_idx = 0
            counts[b_idx] += 1

        return MonteCarloResult(
            draws=draws,
            seed=seed,
            growth_margin_corr=rho,
            current_price=current_price,
            mean=mean,
            std_dev=std_dev,
            p10=p10,
            p50=p50,
            p90=p90,
            prob_undervalued=prob_undervalued,
            histogram_bins=edges,
            histogram_counts=tuple(counts),
        )

    def study(
        self,
        *,
        bear: ScenarioAssumptions,
        base: ScenarioAssumptions,
        bull: ScenarioAssumptions,
        context: StudyContext,
        include_sensitivity: bool = True,
        include_diagnostics: bool = False,
        diagnostics: DiagnosticCard | None = None,
        include_monte_carlo: bool = True,
        monte_carlo: MonteCarloResult | None = None,
    ) -> ValuationStudy:
        """Evaluate Bear/Base/Bull scenarios with narrative defaults and assemble a ValuationStudy."""
        if not isinstance(context, StudyContext):
            raise ValueError("context must be a StudyContext instance.")
        for name, scen in (("bear", bear), ("base", base), ("bull", bull)):
            if not isinstance(scen, ScenarioAssumptions):
                raise ValueError(f"{name} must be a ScenarioAssumptions instance.")
        _require_bool(include_sensitivity, "include_sensitivity")
        _require_bool(include_diagnostics, "include_diagnostics")
        _require_bool(include_monte_carlo, "include_monte_carlo")
        if diagnostics is not None and not isinstance(diagnostics, DiagnosticCard):
            raise ValueError("diagnostics must be a DiagnosticCard instance or None.")
        if monte_carlo is not None and not isinstance(monte_carlo, MonteCarloResult):
            raise ValueError("monte_carlo must be a MonteCarloResult instance or None.")

        def _apply_narrative(scen: ScenarioAssumptions) -> ScenarioAssumptions:
            updates: dict[str, Any] = {}
            if scen.has_sustainable_advantage is None:
                updates["has_sustainable_advantage"] = context.narrative.has_sustainable_advantage
            if scen.lifecycle is None:
                updates["lifecycle"] = context.narrative.lifecycle
            return scen.with_overrides(**updates) if updates else scen

        bear_scen = _apply_narrative(bear)
        base_scen = _apply_narrative(base)
        bull_scen = _apply_narrative(bull)

        bear_res = self.evaluate(bear_scen)
        base_res = self.evaluate(base_scen)
        bull_res = self.evaluate(bull_scen)
        implied_g = self.implied_growth(base_scen)
        sens = self.sensitivity(base_scen) if include_sensitivity else None
        mc = (
            self.monte_carlo(bear=bear_scen, base=base_scen, bull=bull_scen)
            if (monte_carlo is None and include_monte_carlo)
            else monte_carlo
        )
        study_obj = ValuationStudy(
            snapshot=self._snapshot,
            policy=self._policy,
            base_summary=self._base,
            context=context,
            bear=bear_res,
            base=base_res,
            bull=bull_res,
            market_implied_growth=implied_g,
            sensitivity=sens,
            diagnostics=diagnostics,
            monte_carlo=mc,
        )
        if diagnostics is None and include_diagnostics:
            return dataclasses.replace(study_obj, diagnostics=evaluate_3p_diagnostics(study_obj))
        return study_obj


def _backfill_history(values: Sequence[float], needed: int) -> list[float]:
    """Extend a most-recent-first history to `needed` entries by discounting the oldest
    value at the observed growth rate (bounded 0-25%)."""
    backfilled = [float(v) for v in values]
    if len(backfilled) >= needed:
        return backfilled[:needed]
    if len(backfilled) >= 2 and backfilled[-1] > 0:
        years = len(backfilled) - 1
        growth = (backfilled[0] / backfilled[-1]) ** (1 / years) - 1 if backfilled[0] > 0 else 0.0
        growth = min(max(growth, 0.0), 0.25)
    else:
        growth = 0.0
    while len(backfilled) < needed:
        backfilled.append(backfilled[-1] / (1 + growth))
    return backfilled


def capitalize_rnd(
    base_ebit: float,
    rnd_history: Sequence[float] | None,
    amort_period: int = 5,
) -> RndAdjustment:
    """Capitalize R&D expenses into a research asset and adjusted EBIT (Ginzu 'R& D converter')."""
    ebit = _require_finite(base_ebit, "base_ebit")
    period = _require_int(amort_period, "amort_period")
    if rnd_history is None:
        return RndAdjustment(0.0, 0.0, 0.0, ebit)
    history = _coerce_non_negative_tuple(rnd_history, "rnd_history")
    if not history or sum(history) <= 0.0 or period <= 0:
        return RndAdjustment(0.0, 0.0, 0.0, ebit)

    rnd = _backfill_history(history, period + 1)
    research_asset = sum(rnd[t] * (period - t) / period for t in range(period + 1))
    amortization = sum(rnd[t] / period for t in range(1, period + 1))
    adjustment = rnd[0] - amortization
    return RndAdjustment(
        research_asset=research_asset,
        amortization=amortization,
        ebit_adjustment=adjustment,
        adjusted_ebit=ebit + adjustment,
    )


def shift_legacy_gaap_margin(raw_margin: float, base: BaseYearSummary, *, cap: float = 0.65) -> float:
    """Shift a legacy GAAP-based target margin to an R&D-adjusted basis using `base.accounting`."""
    if not isinstance(base, BaseYearSummary):
        raise TypeError("base must be a BaseYearSummary instance.")
    margin = _require_finite(raw_margin, "raw_margin")
    ceiling = _require_finite(cap, "cap")
    return min(ceiling, margin + base.accounting.rnd_margin_boost)


_ASSET_LIGHT_CUES = (
    "asset-light",
    "asset light",
    "capital-light",
    "capital light",
    "low capital intensity",
    "minimal capex",
    "software platform",
    "zero marginal cost",
)
_ASSET_HEAVY_CUES = (
    "asset-heavy",
    "asset heavy",
    "capital-intensive",
    "capital intensive",
    "heavy capex",
)


def evaluate_3p_diagnostics(study: ValuationStudy) -> DiagnosticCard:
    """Run deterministic Damodaran 3P (Possible / Plausible / Probable) diagnostics on a ValuationStudy."""
    if not isinstance(study, ValuationStudy):
        raise ValueError("study must be a ValuationStudy instance.")

    base_rev = study.snapshot.base_revenue
    y10_rev = study.base.year10_revenue
    multiple = y10_rev / base_rev

    # 1. Year-10 Revenue Scale & Growth Multiple
    if (y10_rev >= 1.5e12 and multiple >= 3.0) or (base_rev >= 50e9 and multiple >= 6.0):
        scale_sev = "probable"
        scale_thresh: float | None = 6.0 if (base_rev >= 50e9 and multiple >= 6.0) else 3.0
        scale_msg = (
            f"Year-10 implied revenue reaches {multiple:.2f}x base revenue"
            if study.context.anonymized
            else f"Year-10 implied revenue reaches {y10_rev:,.0f} ({multiple:.2f}x base revenue)"
        ) + "; extreme scale requires extraordinary market-share assumptions."
    elif (base_rev >= 50e9 and multiple >= 4.0) or (multiple >= 10.0):
        scale_sev = "plausible"
        scale_thresh = 4.0 if (base_rev >= 50e9 and multiple >= 4.0) else 10.0
        scale_msg = (
            f"Year-10 implied revenue reaches {multiple:.2f}x base revenue"
            if study.context.anonymized
            else f"Year-10 implied revenue reaches {y10_rev:,.0f} ({multiple:.2f}x base revenue)"
        ) + "; verify TAM capacity and competitive fade."
    elif base_rev >= 10e9 and multiple >= 6.0:
        scale_sev = "possible"
        scale_thresh = 6.0
        scale_msg = (
            f"Large base company projects {multiple:.2f}x revenue expansion over 10 years"
            if study.context.anonymized
            else f"Large base company ({base_rev:,.0f}) projects {multiple:.2f}x revenue expansion over 10 years"
        ) + "."
    else:
        scale_sev = "ok"
        scale_thresh = None
        scale_msg = f"Year-10 implied revenue multiple ({multiple:.2f}x) is within typical scale bounds."

    check_scale = DiagnosticCheck(
        code="year10_revenue_scale",
        title="Year-10 Implied Revenue & Scale",
        severity=scale_sev,
        message=scale_msg,
        metric_value=multiple,
        threshold=scale_thresh,
    )

    # 2. Year-10 ROIC vs. Terminal ROC Cliff
    y10_roic = study.base.year10_roic
    term_roc = study.base.terminal_year.roc
    term_wacc = study.base.terminal_year.cost_of_capital
    cliff = (y10_roic - term_roc) if y10_roic is not None else None
    has_base_moat = bool(study.base.scenario.has_sustainable_advantage)

    if y10_roic is not None and has_base_moat and y10_roic < term_wacc - 0.02:
        cliff_sev = "probable"
        cliff_metric: float | None = y10_roic
        cliff_thresh: float | None = term_wacc - 0.02
        cliff_msg = (
            f"Base case claims a sustainable moat (terminal ROC {term_roc:.1%}), yet Year-10 ROIC "
            f"({y10_roic:.1%}) remains >200 bps below terminal WACC ({term_wacc:.1%})."
        )
    elif cliff is not None and abs(cliff) >= 0.25:
        cliff_sev = "plausible"
        cliff_metric = abs(cliff)
        cliff_thresh = 0.25
        cliff_msg = (
            f"Large {abs(cliff):.1%} cliff between Year-10 ROIC ({y10_roic:.1%}) and terminal ROC ({term_roc:.1%})."
        )
    elif cliff is not None and abs(cliff) >= 0.15:
        cliff_sev = "possible"
        cliff_metric = abs(cliff)
        cliff_thresh = 0.15
        cliff_msg = (
            f"Noticeable {abs(cliff):.1%} gap between Year-10 ROIC ({y10_roic:.1%}) and terminal ROC ({term_roc:.1%})."
        )
    else:
        cliff_sev = "ok"
        cliff_metric = cliff
        cliff_thresh = 0.15
        cliff_msg = (
            "Year-10 ROIC transitions smoothly into terminal ROC."
            if cliff is not None
            else "Year-10 ROIC unavailable (non-positive invested capital); no cliff detected."
        )

    check_cliff = DiagnosticCheck(
        code="year10_roic_roc_cliff",
        title="Year-10 ROIC vs. Terminal ROC",
        severity=cliff_sev,
        message=cliff_msg,
        metric_value=cliff_metric,
        threshold=cliff_thresh,
    )

    # 3. Story-vs-Number: Asset-Light / Asset-Heavy vs. Sales-to-Capital
    narr = study.context.narrative
    text_parts = [
        narr.reasoning,
        narr.numbers_rationale,
        (narr.driver_hypotheses or {}).get("reinvestment_thesis", ""),
        *((narr.scenario_narratives or {}).values()),
    ]
    combined_text = " ".join(str(part) for part in text_parts if part).lower()
    is_asset_light = (
        narr.capital_intensity in ("asset_light_software", "zero_marginal_cost", "asset_light")
        or any(cue in combined_text for cue in _ASSET_LIGHT_CUES)
    )
    is_asset_heavy = (
        narr.capital_intensity == "asset_heavy_high_capex"
        or any(cue in combined_text for cue in _ASSET_HEAVY_CUES)
    )
    s2c = study.base.scenario.sales_to_capital_ratio
    ind_s2c = study.context.industry_benchmarks.sales_to_capital

    if is_asset_light and (s2c < 1.2 or (ind_s2c is not None and ind_s2c >= 1.5 and s2c < 0.5 * ind_s2c)):
        s2c_sev = "probable"
        s2c_thresh: float | None = 1.2 if s2c < 1.2 else 0.5 * ind_s2c  # type: ignore[operator]
        s2c_msg = (
            f"Narrative describes an asset-light business, but Base sales-to-capital ({s2c:.2f}x) "
            f"implies heavy capital reinvestment."
        )
    elif is_asset_heavy and s2c > 3.0:
        s2c_sev = "plausible"
        s2c_thresh = 3.0
        s2c_msg = (
            f"Narrative describes an asset-heavy business, but Base sales-to-capital ({s2c:.2f}x) exceeds 3.00x."
        )
    elif ind_s2c is not None and ind_s2c >= 2.2 and s2c < 0.45 * ind_s2c:
        s2c_sev = "possible"
        s2c_thresh = 0.45 * ind_s2c
        s2c_msg = (
            f"Base sales-to-capital ({s2c:.2f}x) is less than 45% of industry benchmark ({ind_s2c:.2f}x)."
        )
    else:
        s2c_sev = "ok"
        s2c_thresh = ind_s2c
        s2c_msg = f"Base sales-to-capital ({s2c:.2f}x) is consistent with story and industry capital intensity."

    check_s2c = DiagnosticCheck(
        code="asset_light_s2c_mismatch",
        title="Story vs. Sales-to-Capital Intensity",
        severity=s2c_sev,
        message=s2c_msg,
        metric_value=s2c,
        threshold=s2c_thresh,
    )

    # 4. Story-vs-Number: Target Margin vs. Industry 75th Percentile
    p75 = study.context.industry_benchmarks.margin_quartiles[2]
    target_m = study.base.scenario.target_operating_margin

    if p75 is not None and target_m > p75:
        if target_m > p75 + 0.05 and not has_base_moat:
            m_sev = "probable"
            m_thresh: float | None = p75 + 0.05
            m_msg = (
                f"Base target margin ({target_m:.1%}) exceeds industry 75th percentile ({p75:.1%}) "
                f"by >500 bps without a sustainable moat."
            )
        elif target_m > p75 + 0.08:
            m_sev = "plausible"
            m_thresh = p75 + 0.08
            m_msg = (
                f"Base target margin ({target_m:.1%}) exceeds industry 75th percentile ({p75:.1%}) by >800 bps."
            )
        elif not has_base_moat:
            m_sev = "possible"
            m_thresh = p75
            m_msg = (
                f"Base target margin ({target_m:.1%}) sits above industry 75th percentile ({p75:.1%}) "
                f"without a sustainable moat."
            )
        else:
            m_sev = "ok"
            m_thresh = p75
            m_msg = (
                f"Base target margin ({target_m:.1%}) exceeds industry 75th percentile ({p75:.1%}) "
                f"within moat-supported bounds."
            )
    else:
        m_sev = "ok"
        m_thresh = p75
        m_msg = (
            f"Base target margin ({target_m:.1%}) is at or below industry 75th percentile ({p75:.1%})."
            if p75 is not None
            else f"Base target margin is {target_m:.1%} (industry 75th percentile unavailable)."
        )

    check_margin = DiagnosticCheck(
        code="margin_above_p75",
        title="Target Margin vs. Industry 75th Percentile",
        severity=m_sev,
        message=m_msg,
        metric_value=target_m,
        threshold=m_thresh,
    )

    # 5. $0.00 Equity Value Triggers
    if study.base.intrinsic_value_per_share <= 0.0 or study.base.negative_equity:
        eq_sev = "probable"
        eq_metric = study.base.intrinsic_value_per_share
        eq_msg = "Base case equity value floors at $0.00 (negative or zero common equity)."
    elif study.bear.intrinsic_value_per_share <= 0.0 or study.bull.intrinsic_value_per_share <= 0.0:
        eq_sev = "plausible"
        eq_metric = min(study.bear.intrinsic_value_per_share, study.bull.intrinsic_value_per_share)
        eq_msg = "Bear or Bull scenario equity value floors at $0.00; verify leverage, reinvestment, and distress assumptions."
    else:
        eq_sev = "ok"
        eq_metric = study.bear.intrinsic_value_per_share
        eq_msg = "All scenarios produce positive equity value per share."

    check_equity = DiagnosticCheck(
        code="zero_equity_value",
        title="$0.00 Equity Value Trigger",
        severity=eq_sev,
        message=eq_msg,
        metric_value=eq_metric,
        threshold=0.0,
    )

    checks = (check_scale, check_cliff, check_s2c, check_margin, check_equity)
    highest_severity = max((c.severity for c in checks), key=lambda sev: _SEVERITY_ORDER[sev])
    flagged = any(c.flagged for c in checks)

    return DiagnosticCard(
        year10_revenue=y10_rev,
        year10_revenue_multiple=multiple,
        year10_roic=y10_roic,
        terminal_roc=term_roc,
        roic_roc_cliff=cliff,
        checks=checks,
        flagged=flagged,
        highest_severity=highest_severity,
    )


def ginzu_demo_study() -> ValuationStudy:
    """Build Damodaran's fcffsimpleginzu.xlsx worked example through ValuationModel.study()."""
    snapshot = CompanySnapshot(
        base_revenue=21765.4,
        base_ebit=3060.9,
        shares_outstanding=4315.0,
        current_price=72.28,
        risk_free_rate=0.0458,
        unlevered_beta=0.469409,
        effective_tax_rate=0.175,
        interest_expense=493.4,
        total_debt=45063.0,
        cash=19000.0,
        book_equity=10667.8,
        non_operating_assets=21119.0,
        minority_interests=1558.0,
        rnd_amortization_years=3,
        actual_rating="A1/A+",
    )
    policy = ValuationPolicy(
        equity_risk_premium=0.055825,
        marginal_tax_rate=0.25,
        moat_excess_return=DEFAULT_POLICY.moat_excess_return,
        default_debt_maturity=3.0,
    )
    context = StudyContext(
        ticker="GINZU_DEMO",
        name="Damodaran Worked Example (fcffsimpleginzu.xlsx)",
        as_of="Course Reference",
        anonymized=False,
        hist_revenue_cagr=0.05,
        hist_avg_margin=0.1406,
        fcf_margin=0.11,
        industry_benchmarks=IndustryBenchmarks(
            industry="Food Processing",
            unlevered_beta=0.58,
            operating_margin=0.1306,
            sales_to_capital=1.65,
            revenue_growth_5y=0.0561,
            growth_quartiles=(0.008, 0.045, 0.095),
            margin_quartiles=(0.052, 0.104, 0.168),
            s2c_quartiles=(0.95, 1.58, 2.45),
        ),
        narrative=NarrativeStory(
            lifecycle="mature_stable",
            tam_growth="moderate_growth",
            moat_class="strong_moat",
            capital_intensity="moderate_capex",
            reasoning="Exact cell-for-cell reference model from Aswath Damodaran's fcffsimpleginzu.xlsx spreadsheet (Almarai worked example).",
            has_sustainable_advantage=False,
            numbers_rationale="5.0% revenue growth in Years 1-5 fading to 4.58% terminal growth, 14.06% operating margin, 1.71x sales-to-capital, 7.055% initial WACC converging to 8.81%.",
        ),
    )

    def _case(g: float, m: float, s2c: float) -> ScenarioAssumptions:
        return ScenarioAssumptions(
            revenue_growth_next_year=g,
            revenue_cagr_2_5=g,
            target_operating_margin=m,
            sales_to_capital_ratio=s2c,
            year_of_convergence=5,
            terminal_growth_rate=0.0458,
            terminal_cost_of_capital=0.0881,
        )

    return ValuationModel(snapshot, policy).study(
        bear=_case(0.03, 0.12, 1.40),
        base=_case(0.05, 3060.9 / 21765.4, 1.708537671031893),
        bull=_case(0.08, 0.165, 2.00),
        context=context,
        include_sensitivity=True,
    )


def _coerce_float_input(value: object, name: str) -> float:
    """Coerce numeric or numeric-string input (excluding bool) to finite float."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if isinstance(value, str):
        try:
            num = float(value.strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be a finite number, got {value!r}.") from exc
    elif isinstance(value, (int, float)):
        num = float(value)
    else:
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return num


def _coerce_int_input(value: object, name: str) -> int:
    """Coerce an integer, exact-integer float, or integer string (excluding bool) to int."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{name} must be an integer, got {value!r}.")
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer, got {value!r}.") from exc
    raise ValueError(f"{name} must be an integer, got {value!r}.")


def _opt_float_input(value: object, name: str) -> float | None:
    return None if value is None else _coerce_float_input(value, name)


def _leases_from_payload(payload: Mapping[str, Any]) -> OperatingLeases | None:
    """Extract OperatingLeases from either modern nested dict or legacy flat keys."""
    leases_raw = payload.get("leases")
    if isinstance(leases_raw, OperatingLeases):
        return leases_raw
    if isinstance(leases_raw, Mapping):
        return OperatingLeases(
            commitments=[_coerce_float_input(x, "leases.commitments") for x in leases_raw["commitments"]],
            current_expense=_opt_float_input(leases_raw.get("current_expense"), "leases.current_expense"),
            discount_rate=_opt_float_input(leases_raw.get("discount_rate"), "leases.discount_rate"),
        )
    if leases_raw is not None:
        raise ValueError("leases must be an OperatingLeases mapping or None.")
    commitments = payload.get("lease_commitments")
    if commitments:
        return OperatingLeases(
            commitments=[_coerce_float_input(x, "lease_commitments") for x in commitments],
            current_expense=_opt_float_input(payload.get("current_lease_expense"), "current_lease_expense"),
            discount_rate=_opt_float_input(payload.get("pre_tax_cost_of_debt_estimate"), "pre_tax_cost_of_debt_estimate"),
        )
    return None


def _options_from_payload(payload: Mapping[str, Any]) -> EmployeeOptions | None:
    """Extract EmployeeOptions from either modern nested dict or legacy flat keys."""
    opts_raw = payload.get("options")
    if isinstance(opts_raw, EmployeeOptions):
        return opts_raw
    if isinstance(opts_raw, Mapping):
        return EmployeeOptions(
            options_outstanding=_coerce_float_input(opts_raw["options_outstanding"], "options.options_outstanding"),
            strike_price=_coerce_float_input(opts_raw["strike_price"], "options.strike_price"),
            expiration_years=_coerce_float_input(opts_raw["expiration_years"], "options.expiration_years"),
            volatility=_coerce_float_input(opts_raw["volatility"], "options.volatility"),
            dividend_yield=_coerce_float_input(opts_raw.get("dividend_yield", 0.0), "options.dividend_yield"),
        )
    if opts_raw is not None:
        raise ValueError("options must be an EmployeeOptions mapping or None.")
    opts_out = payload.get("options_outstanding")
    if opts_out is not None and _coerce_float_input(opts_out, "options_outstanding") > 0.0:
        return EmployeeOptions(
            options_outstanding=_coerce_float_input(opts_out, "options_outstanding"),
            strike_price=_coerce_float_input(payload.get("options_strike"), "options_strike"),
            expiration_years=_coerce_float_input(payload.get("options_expiration"), "options_expiration"),
            volatility=_coerce_float_input(payload.get("stock_volatility"), "stock_volatility"),
            dividend_yield=_coerce_float_input(payload.get("dividend_yield", 0.0), "dividend_yield"),
        )
    return None


def _snapshot_from_payload(
    bp: Mapping[str, Any],
    fund: Mapping[str, Any] = MappingProxyType({}),
    data: Mapping[str, Any] = MappingProxyType({}),
    *,
    fallback_beta: float = 1.0,
) -> CompanySnapshot:
    """Construct a validated CompanySnapshot from a payload/fundamentals/study mapping."""
    def _pick(key: str, alt: object = None) -> Any:
        if key in bp and bp[key] is not None:
            return bp[key]
        if key in fund and fund[key] is not None:
            return fund[key]
        return alt

    rnd_raw = bp.get("rnd_history") or ()
    pre_tax_override = bp.get("pre_tax_cost_of_debt_override")
    if pre_tax_override is None and "pre_tax_cost_of_debt" in bp:
        pre_tax_override = bp.get("pre_tax_cost_of_debt")

    return CompanySnapshot(
        base_revenue=_coerce_float_input(_pick("base_revenue"), "base_revenue"),
        base_ebit=_coerce_float_input(_pick("base_ebit"), "base_ebit"),
        shares_outstanding=_coerce_float_input(_pick("shares_outstanding"), "shares_outstanding"),
        current_price=_coerce_float_input(_pick("current_price", data.get("market_price")), "current_price"),
        risk_free_rate=_coerce_float_input(_pick("risk_free_rate", data.get("risk_free_rate")), "risk_free_rate"),
        unlevered_beta=_coerce_float_input(_pick("unlevered_beta", fallback_beta), "unlevered_beta"),
        effective_tax_rate=_coerce_float_input(_pick("effective_tax_rate", 0.20), "effective_tax_rate"),
        interest_expense=_coerce_float_input(_pick("interest_expense", 0.0), "interest_expense"),
        total_debt=_coerce_float_input(_pick("total_debt", 0.0), "total_debt"),
        cash=_coerce_float_input(_pick("cash", 0.0), "cash"),
        book_equity=_coerce_float_input(_pick("book_equity", 0.0), "book_equity"),
        non_operating_assets=_coerce_float_input(_pick("non_operating_assets", 0.0), "non_operating_assets"),
        minority_interests=_coerce_float_input(_pick("minority_interests", 0.0), "minority_interests"),
        rnd_history=tuple(_coerce_float_input(x, "rnd_history") for x in rnd_raw),
        rnd_amortization_years=_coerce_int_input(
            bp.get("rnd_amortization_years", fund.get("rnd_life", 5)),
            "rnd_amortization_years",
        ),
        leases=_leases_from_payload(bp),
        options=_options_from_payload(bp),
        starting_nol=_coerce_float_input(bp.get("starting_nol", 0.0), "starting_nol"),
        trapped_cash=_coerce_float_input(bp.get("trapped_cash", 0.0), "trapped_cash"),
        foreign_tax_rate=_coerce_float_input(bp.get("foreign_tax_rate", 0.15), "foreign_tax_rate"),
        actual_rating=bp.get("actual_rating"),
        pre_tax_cost_of_debt_override=_opt_float_input(pre_tax_override, "pre_tax_cost_of_debt_override"),
        country_default_spread=_coerce_float_input(bp.get("country_default_spread", 0.0), "country_default_spread"),
        debt_maturity=_opt_float_input(bp.get("debt_maturity"), "debt_maturity"),
    )


def _policy_from_mapping(
    data: Mapping[str, Any],
    bp: Mapping[str, Any],
    fallback_policy: ValuationPolicy,
) -> ValuationPolicy:
    """Resolve ValuationPolicy from serialized fields, falling back to `fallback_policy`."""
    def _pick(key: str, default: object) -> Any:
        if bp.get(key) is not None:
            return bp[key]
        if data.get(key) is not None:
            return data[key]
        return default

    erp = _coerce_float_input(_pick("equity_risk_premium", fallback_policy.equity_risk_premium), "equity_risk_premium")
    marg_tax = _coerce_float_input(_pick("marginal_tax_rate", fallback_policy.marginal_tax_rate), "marginal_tax_rate")
    moat = _coerce_float_input(
        data.get("moat_excess_return") if data.get("moat_excess_return") is not None else fallback_policy.moat_excess_return,
        "moat_excess_return",
    )
    proceeds_pct = _coerce_float_input(
        bp.get("distress_proceeds_pct") if bp.get("distress_proceeds_pct") is not None else fallback_policy.distress_proceeds_pct,
        "distress_proceeds_pct",
    )
    return ValuationPolicy(
        equity_risk_premium=erp,
        marginal_tax_rate=marg_tax,
        moat_excess_return=moat,
        young_lossmaker_failure_prob=fallback_policy.young_lossmaker_failure_prob,
        distress_proceeds_pct=proceeds_pct,
        mega_cap_beta_blend=fallback_policy.mega_cap_beta_blend,
        mega_cap_threshold=fallback_policy.mega_cap_threshold,
        default_debt_maturity=fallback_policy.default_debt_maturity,
    )


def _resolve_policy_terminal_roc(
    raw_roc: object,
    term_wacc: float,
    policy: ValuationPolicy,
    has_advantage: bool | None,
) -> tuple[bool | None, float | None]:
    """Convert policy-matched numeric `terminal_roc` back to `(has_sustainable_advantage, None)`."""
    if raw_roc is None:
        return has_advantage, None
    term_roc = _coerce_float_input(raw_roc, "terminal_roc")
    if policy.moat_excess_return > 0.0:
        if abs(term_roc - (term_wacc + policy.moat_excess_return)) < 1e-9:
            return True, None
        if abs(term_roc - term_wacc) < 1e-9:
            return False, None
    elif abs(term_roc - term_wacc) < 1e-9:
        return (False if has_advantage is None else has_advantage), None
    return has_advantage, term_roc


def _as_mapping(value: object, name: str) -> Mapping[str, Any]:
    """Validate that a serialized section is a mapping or None (normalizing None to empty dict)."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping or None.")
    return value


def _first_present(*values: object) -> Any:
    """Return the first argument that is not None, or None."""
    for value in values:
        if value is not None:
            return value
    return None


def _benchmarks_from_mapping(
    data: Mapping[str, Any],
    ia: Mapping[str, Any],
    bp: Mapping[str, Any],
) -> IndustryBenchmarks:
    """Reconstruct IndustryBenchmarks from serialized study and anchor mappings."""
    def _quartiles(key: str) -> tuple[float | None, float | None, float | None]:
        raw = ia.get(key)
        return (None, None, None) if raw is None else _coerce_quartiles(raw, key)

    return IndustryBenchmarks(
        industry=_first_present(data.get("industry"), ia.get("industry"), "Unknown"),
        unlevered_beta=_coerce_float_input(
            _first_present(ia.get("unlevered_beta"), bp.get("unlevered_beta"), 1.0),
            "industry_anchors.unlevered_beta",
        ),
        operating_margin=_opt_float_input(ia.get("operating_margin"), "industry_anchors.operating_margin"),
        sales_to_capital=_opt_float_input(ia.get("sales_to_capital"), "industry_anchors.sales_to_capital"),
        revenue_growth_5y=_opt_float_input(ia.get("revenue_growth_5y"), "industry_anchors.revenue_growth_5y"),
        growth_quartiles=_quartiles("growth_quartiles"),
        margin_quartiles=_quartiles("margin_quartiles"),
        s2c_quartiles=_quartiles("s2c_quartiles"),
    )


def _narrative_from_mapping(narr_raw: Mapping[str, Any]) -> NarrativeStory:
    """Reconstruct NarrativeStory from a serialized narrative dictionary."""
    moat_class = _first_present(narr_raw.get("moat_class"), "strong_moat")
    raw_adv = narr_raw.get("has_sustainable_advantage")
    if raw_adv is None:
        has_adv = moat_class in ("strong_moat", "monopoly_pricing") if "moat_class" in narr_raw else False
    else:
        has_adv = _require_bool(raw_adv, "narrative.has_sustainable_advantage")
    raw_driver_hyp = narr_raw.get("driver_hypotheses")
    raw_signposts = narr_raw.get("signposts")
    raw_scen_narr = narr_raw.get("scenario_narratives")
    return NarrativeStory(
        lifecycle=_first_present(narr_raw.get("lifecycle"), "mature_stable"),
        tam_growth=_first_present(narr_raw.get("tam_growth"), "moderate_growth"),
        moat_class=moat_class,
        capital_intensity=_first_present(narr_raw.get("capital_intensity"), "moderate_capex"),
        reasoning=_first_present(narr_raw.get("reasoning"), ""),
        has_sustainable_advantage=has_adv,
        numbers_rationale=_first_present(narr_raw.get("numbers_rationale"), ""),
        driver_hypotheses=raw_driver_hyp,
        signposts=() if raw_signposts is None else raw_signposts,
        scenario_narratives=raw_scen_narr,
    )


def _opt_mapping_section(data: Mapping[str, Any], key: str) -> dict[str, Any] | None:
    """Extract an optional top-level mapping section from a serialized study."""
    raw = data.get(key)
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"{key} must be a mapping or None.")
    return dict(raw)


def _diagnostic_card_from_mapping(raw: object) -> DiagnosticCard | None:
    """Reconstruct a DiagnosticCard from a serialized diagnostics mapping."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("diagnostics must be a mapping or None.")
    checks_raw = raw.get("checks")
    if checks_raw is None or isinstance(checks_raw, (str, bytes, Mapping)):
        raise ValueError("diagnostics.checks must be a sequence of mappings.")
    try:
        check_items = list(checks_raw)
    except TypeError as exc:
        raise ValueError("diagnostics.checks must be a sequence of mappings.") from exc
    checks: list[DiagnosticCheck] = []
    for idx, item in enumerate(check_items):
        if isinstance(item, DiagnosticCheck):
            checks.append(item)
            continue
        if not isinstance(item, Mapping):
            raise ValueError(f"diagnostics.checks[{idx}] must be a mapping.")
        checks.append(
            DiagnosticCheck(
                code=_require_str(item.get("code"), f"diagnostics.checks[{idx}].code", allow_empty=False),
                title=_require_str(item.get("title"), f"diagnostics.checks[{idx}].title", allow_empty=False),
                severity=_require_severity(item.get("severity"), f"diagnostics.checks[{idx}].severity"),
                message=_require_str(item.get("message", ""), f"diagnostics.checks[{idx}].message"),
                metric_value=_opt_float_input(item.get("metric_value"), f"diagnostics.checks[{idx}].metric_value"),
                threshold=_opt_float_input(item.get("threshold"), f"diagnostics.checks[{idx}].threshold"),
            )
        )
    highest_raw = raw.get("highest_severity")
    highest_severity = (
        _require_severity(highest_raw, "diagnostics.highest_severity")
        if highest_raw is not None
        else (max((c.severity for c in checks), key=lambda sev: _SEVERITY_ORDER[sev]) if checks else "ok")
    )
    flagged_raw = raw.get("flagged")
    flagged = (
        _require_bool(flagged_raw, "diagnostics.flagged")
        if flagged_raw is not None
        else any(c.flagged for c in checks)
    )
    return DiagnosticCard(
        year10_revenue=_coerce_float_input(raw.get("year10_revenue"), "diagnostics.year10_revenue"),
        year10_revenue_multiple=_coerce_float_input(raw.get("year10_revenue_multiple"), "diagnostics.year10_revenue_multiple"),
        year10_roic=_opt_float_input(raw.get("year10_roic"), "diagnostics.year10_roic"),
        terminal_roc=_coerce_float_input(raw.get("terminal_roc"), "diagnostics.terminal_roc"),
        roic_roc_cliff=_opt_float_input(raw.get("roic_roc_cliff"), "diagnostics.roic_roc_cliff"),
        checks=tuple(checks),
        flagged=flagged,
        highest_severity=highest_severity,
    )


def _monte_carlo_from_mapping(raw: object) -> MonteCarloResult | None:
    """Reconstruct a MonteCarloResult from a serialized monte_carlo mapping."""
    if raw is None:
        return None
    if isinstance(raw, MonteCarloResult):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("monte_carlo must be a mapping or None.")
    bins_raw = raw.get("histogram_bins")
    counts_raw = raw.get("histogram_counts")
    if bins_raw is None or isinstance(bins_raw, (str, bytes, Mapping)):
        raise ValueError("monte_carlo.histogram_bins must be a sequence of numbers.")
    if counts_raw is None or isinstance(counts_raw, (str, bytes, Mapping)):
        raise ValueError("monte_carlo.histogram_counts must be a sequence of integers.")
    try:
        bins = tuple(_coerce_float_input(x, f"monte_carlo.histogram_bins[{i}]") for i, x in enumerate(bins_raw))
    except TypeError as exc:
        raise ValueError("monte_carlo.histogram_bins must be a sequence of numbers.") from exc
    try:
        counts = tuple(_coerce_int_input(x, f"monte_carlo.histogram_counts[{i}]") for i, x in enumerate(counts_raw))
    except TypeError as exc:
        raise ValueError("monte_carlo.histogram_counts must be a sequence of integers.") from exc
    raw_seed = raw.get("seed")
    seed = None if raw_seed is None else _coerce_int_input(raw_seed, "monte_carlo.seed")
    return MonteCarloResult(
        draws=_coerce_int_input(raw.get("draws"), "monte_carlo.draws"),
        seed=seed,
        growth_margin_corr=_coerce_float_input(raw.get("growth_margin_corr"), "monte_carlo.growth_margin_corr"),
        current_price=_coerce_float_input(raw.get("current_price"), "monte_carlo.current_price"),
        mean=_coerce_float_input(raw.get("mean"), "monte_carlo.mean"),
        std_dev=_coerce_float_input(raw.get("std_dev"), "monte_carlo.std_dev"),
        p10=_coerce_float_input(raw.get("p10"), "monte_carlo.p10"),
        p50=_coerce_float_input(raw.get("p50"), "monte_carlo.p50"),
        p90=_coerce_float_input(raw.get("p90"), "monte_carlo.p90"),
        prob_undervalued=_coerce_float_input(raw.get("prob_undervalued"), "monte_carlo.prob_undervalued"),
        histogram_bins=bins,
        histogram_counts=counts,
    )


def _context_from_mapping(
    data: Mapping[str, Any],
    ia: Mapping[str, Any],
    fund: Mapping[str, Any],
    bp: Mapping[str, Any],
    narr_raw: Mapping[str, Any],
) -> StudyContext:
    """Reconstruct StudyContext from serialized study metadata, anchors, fundamentals, and narrative."""
    anonymized_raw = data.get("anonymized")
    anonymized = False if anonymized_raw is None else _require_bool(anonymized_raw, "anonymized")
    return StudyContext(
        ticker=data.get("ticker"),  # type: ignore[arg-type]
        name=_first_present(data.get("name"), data.get("ticker"), ""),
        as_of=data.get("as_of"),
        anonymized=anonymized,
        industry_benchmarks=_benchmarks_from_mapping(data, ia, bp),
        narrative=_narrative_from_mapping(narr_raw),
        hist_revenue_cagr=_coerce_float_input(_first_present(fund.get("hist_revenue_cagr"), 0.0), "hist_revenue_cagr"),
        hist_avg_margin=_coerce_float_input(_first_present(fund.get("hist_avg_margin"), 0.0), "hist_avg_margin"),
        fcf_margin=_coerce_float_input(_first_present(fund.get("fcf_margin"), 0.0), "fcf_margin"),
        evidence_dossier=_opt_mapping_section(data, "evidence_dossier"),
        historical_dna=_opt_mapping_section(data, "historical_dna"),
        consensus_estimates=_opt_mapping_section(data, "consensus_estimates"),
        critique_revision=_opt_mapping_section(data, "critique_revision"),
        market_story_synthesis=_opt_mapping_section(data, "market_story_synthesis"),
    )


def _scenario_from_study_mapping(
    name: str,
    sv: Mapping[str, Any],
    base_v: Mapping[str, Any],
    bp: Mapping[str, Any],
    snapshot: CompanySnapshot,
    policy: ValuationPolicy,
    model_wacc: float,
) -> ScenarioAssumptions:
    """Reconstruct one ScenarioAssumptions (Bear/Base/Bull) from a serialized ValuationStudy mapping."""
    ty = _as_mapping(sv.get("terminal_year"), f"valuations.{name}.terminal_year")
    term_growth = _opt_float_input(
        _first_present(ty.get("growth"), bp.get("terminal_growth_rate")),
        f"{name}.terminal_growth_rate",
    )
    term_wacc = _opt_float_input(
        _first_present(ty.get("cost_of_capital"), bp.get("terminal_cost_of_capital")),
        f"{name}.terminal_cost_of_capital",
    )
    raw_roc = _first_present(ty.get("roc"), bp.get("terminal_roc"))
    eff_term_wacc = term_wacc if term_wacc is not None else (snapshot.risk_free_rate + policy.equity_risk_premium)
    raw_sv_adv = sv.get("has_sustainable_advantage")
    sv_adv = raw_sv_adv if isinstance(raw_sv_adv, bool) else None
    has_adv, term_roc = _resolve_policy_terminal_roc(raw_roc, eff_term_wacc, policy, sv_adv)

    bp_init_wacc = _opt_float_input(bp.get("initial_cost_of_capital"), "initial_cost_of_capital")
    if name == "Base":
        init_wacc = bp_init_wacc
    else:
        sv_wacc = _opt_float_input(sv.get("wacc"), f"{name}.wacc")
        base_wacc = _opt_float_input(base_v.get("wacc"), "Base.wacc")
        if sv_wacc is not None and base_wacc is not None and abs(sv_wacc - base_wacc) > 1e-12:
            init_wacc = None if abs(sv_wacc - model_wacc) <= 1e-12 else sv_wacc
        else:
            init_wacc = bp_init_wacc

    raw_p_fail = _first_present(sv.get("probability_of_failure"), bp.get("probability_of_failure"))
    if "equity_bridge" not in sv and raw_p_fail in (None, 0.0):
        p_fail = None
    else:
        p_fail = _opt_float_input(raw_p_fail, f"{name}.probability_of_failure")

    return ScenarioAssumptions(
        revenue_cagr_2_5=_coerce_float_input(
            _first_present(sv.get("assigned_growth"), base_v.get("assigned_growth"), bp.get("revenue_cagr_2_5"), bp.get("expected_growth_rate")),
            f"{name}.revenue_cagr_2_5",
        ),
        target_operating_margin=_coerce_float_input(
            _first_present(sv.get("assigned_margin"), base_v.get("assigned_margin"), bp.get("target_operating_margin")),
            f"{name}.target_operating_margin",
        ),
        sales_to_capital_ratio=_coerce_float_input(
            _first_present(sv.get("assigned_sales_to_cap"), base_v.get("assigned_sales_to_cap"), bp.get("sales_to_capital_ratio")),
            f"{name}.sales_to_capital_ratio",
        ),
        revenue_growth_next_year=_opt_float_input(
            _first_present(sv.get("assigned_growth_y1"), bp.get("revenue_growth_next_year")),
            f"{name}.revenue_growth_next_year",
        ),
        operating_margin_next_year=_opt_float_input(bp.get("operating_margin_next_year"), "operating_margin_next_year"),
        year_of_convergence=_coerce_int_input(
            _first_present(sv.get("year_of_convergence"), base_v.get("year_of_convergence"), bp.get("year_of_convergence"), 5),
            f"{name}.year_of_convergence",
        ),
        sales_to_capital_6_10=_opt_float_input(bp.get("sales_to_capital_6_10"), "sales_to_capital_6_10"),
        reinvestment_lag=_coerce_int_input(_first_present(bp.get("reinvestment_lag"), 1), "reinvestment_lag"),
        has_sustainable_advantage=has_adv,
        lifecycle=None,
        terminal_growth_rate=term_growth,
        initial_cost_of_capital=init_wacc,
        terminal_cost_of_capital=term_wacc,
        terminal_roc=term_roc,
        probability_of_failure=p_fail,
        distress_proceeds_pct=_opt_float_input(bp.get("distress_proceeds_pct"), "distress_proceeds_pct"),
        distress_proceeds_tie=_first_present(bp.get("distress_proceeds_tie"), "V"),
    )


_SNAPSHOT_PAYLOAD_KEYS = frozenset({f.name for f in dataclasses.fields(CompanySnapshot)} | {
    "market_cap", "lease_commitments", "current_lease_expense", "pre_tax_cost_of_debt_estimate",
    "options_outstanding", "options_strike", "options_expiration", "stock_volatility", "dividend_yield",
    "pre_tax_cost_of_debt",
})
_POLICY_PAYLOAD_KEYS = frozenset({f.name for f in dataclasses.fields(ValuationPolicy)})
_SCENARIO_FLOAT_KEYS = frozenset({
    "revenue_cagr_2_5", "target_operating_margin", "sales_to_capital_ratio",
    "revenue_growth_next_year", "operating_margin_next_year", "sales_to_capital_6_10",
    "terminal_growth_rate", "initial_cost_of_capital", "terminal_cost_of_capital",
    "terminal_roc", "probability_of_failure", "distress_proceeds_pct",
})
_SCENARIO_INT_KEYS = frozenset({"year_of_convergence", "reinvestment_lag"})


def simulate_what_if(
    base_payload: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
    *,
    fallback_policy: ValuationPolicy = DEFAULT_POLICY,
) -> SimulationResult:
    """Unpack a legacy `base_payload` + optional `overrides` and run `ValuationModel.simulate()`."""
    if not isinstance(base_payload, Mapping):
        raise ValueError("base_payload must be a mapping.")
    if overrides is not None and not isinstance(overrides, Mapping):
        raise ValueError("overrides must be a mapping or None.")
    if not isinstance(fallback_policy, ValuationPolicy):
        raise ValueError("fallback_policy must be a ValuationPolicy instance.")

    clean_overrides: dict[str, Any] = {}
    for k, v in (overrides or {}).items():
        if v is None:
            continue
        target_key = "revenue_cagr_2_5" if k == "expected_growth_rate" else k
        if target_key == "revenue_cagr_2_5" and "revenue_cagr_2_5" in (overrides or {}) and k == "expected_growth_rate":
            continue
        clean_overrides[target_key] = v

    merged = dict(base_payload)
    merged.update(clean_overrides)

    snapshot = _snapshot_from_payload(merged)
    policy = _policy_from_mapping(merged, merged, fallback_policy)

    base_cagr = base_payload.get("revenue_cagr_2_5")
    if base_cagr is None:
        base_cagr = base_payload.get("expected_growth_rate")
    base_term_wacc = (
        _coerce_float_input(base_payload["terminal_cost_of_capital"], "terminal_cost_of_capital")
        if base_payload.get("terminal_cost_of_capital") is not None
        else (snapshot.risk_free_rate + policy.equity_risk_premium)
    )
    has_adv, base_term_roc = _resolve_policy_terminal_roc(
        base_payload.get("terminal_roc"),
        base_term_wacc,
        policy,
        base_payload.get("has_sustainable_advantage"),
    )

    base_scenario = ScenarioAssumptions(
        revenue_cagr_2_5=_coerce_float_input(base_cagr, "expected_growth_rate"),
        target_operating_margin=_coerce_float_input(base_payload.get("target_operating_margin"), "target_operating_margin"),
        sales_to_capital_ratio=_coerce_float_input(base_payload.get("sales_to_capital_ratio"), "sales_to_capital_ratio"),
        revenue_growth_next_year=_opt_float_input(base_payload.get("revenue_growth_next_year"), "revenue_growth_next_year"),
        operating_margin_next_year=_opt_float_input(base_payload.get("operating_margin_next_year"), "operating_margin_next_year"),
        year_of_convergence=_coerce_int_input(base_payload.get("year_of_convergence", 5), "year_of_convergence"),
        sales_to_capital_6_10=_opt_float_input(base_payload.get("sales_to_capital_6_10"), "sales_to_capital_6_10"),
        reinvestment_lag=_coerce_int_input(base_payload.get("reinvestment_lag", 1), "reinvestment_lag"),
        has_sustainable_advantage=has_adv,
        lifecycle=base_payload.get("lifecycle"),
        terminal_growth_rate=_opt_float_input(base_payload.get("terminal_growth_rate"), "terminal_growth_rate"),
        initial_cost_of_capital=_opt_float_input(base_payload.get("initial_cost_of_capital"), "initial_cost_of_capital"),
        terminal_cost_of_capital=_opt_float_input(base_payload.get("terminal_cost_of_capital"), "terminal_cost_of_capital"),
        terminal_roc=base_term_roc,
        probability_of_failure=_opt_float_input(base_payload.get("probability_of_failure"), "probability_of_failure"),
        distress_proceeds_pct=_opt_float_input(base_payload.get("distress_proceeds_pct"), "distress_proceeds_pct"),
        distress_proceeds_tie=base_payload.get("distress_proceeds_tie", "V"),
    )

    scenario_overrides: dict[str, Any] = {}
    for k, v in clean_overrides.items():
        if k in _SCENARIO_INT_KEYS:
            scenario_overrides[k] = _coerce_int_input(v, k)
        elif k in _SCENARIO_FLOAT_KEYS:
            scenario_overrides[k] = _coerce_float_input(v, k)
        elif k == "has_sustainable_advantage":
            scenario_overrides[k] = _require_bool(v, k)
        elif k in ("lifecycle", "distress_proceeds_tie"):
            scenario_overrides[k] = _require_str(v, k)
        elif k in _SNAPSHOT_PAYLOAD_KEYS or k in _POLICY_PAYLOAD_KEYS:
            continue
        else:
            scenario_overrides[k] = v

    if "terminal_roc" in scenario_overrides:
        active_term_wacc = scenario_overrides.get("terminal_cost_of_capital", base_term_wacc)
        ov_adv, ov_roc = _resolve_policy_terminal_roc(
            scenario_overrides["terminal_roc"],
            active_term_wacc,
            policy,
            scenario_overrides.get("has_sustainable_advantage", has_adv),
        )
        scenario_overrides["terminal_roc"] = ov_roc
        if ov_adv is not None and "has_sustainable_advantage" not in scenario_overrides:
            scenario_overrides["has_sustainable_advantage"] = ov_adv

    return ValuationModel(snapshot, policy).simulate(base_scenario, **scenario_overrides)



