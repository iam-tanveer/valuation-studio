"""
Central configuration: secrets (from .env), macro inputs and the LLM client.
"""
import os
from functools import lru_cache

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

from valuation_logic import ValuationPolicy

load_dotenv()

# ---------------------------------------------------------
# MACRO INPUTS
# ---------------------------------------------------------
# Damodaran's implied ERP for the S&P 500 (pages.stern.nyu.edu/~adamodar) — Oct 1, 2026 = 4.20%.
# Update monthly, or override with EQUITY_RISK_PREMIUM in .env.
EQUITY_RISK_PREMIUM = float(os.getenv("EQUITY_RISK_PREMIUM", "0.042"))
MARGINAL_TAX_RATE = float(os.getenv("MARGINAL_TAX_RATE", "0.25"))   # US federal 21% + state
FALLBACK_RISK_FREE_RATE = 0.045

# Terminal return on capital = terminal cost of capital (+ this excess if the story has a durable moat)
MOAT_EXCESS_RETURN = 0.04
# Failure probability applied only to loss-making start-ups / young growth firms (Ginzu default is 0)
YOUNG_LOSSMAKER_FAILURE_PROB = 0.10
DISTRESS_PROCEEDS_PCT = 0.50
# Blend the industry beta toward 1.0 for >$500B companies (disabled by default to match Ginzu's bottom-up beta;
# WACC already fades to the mature market average in years 6-10)
MEGA_CAP_BETA_BLEND = False
MEGA_CAP_THRESHOLD = 500e9
DEFAULT_DEBT_MATURITY = 3.0   # Ginzu Cost of Capital worksheet cell B32 default

VALUATION_POLICY = ValuationPolicy(
    equity_risk_premium=EQUITY_RISK_PREMIUM,
    marginal_tax_rate=MARGINAL_TAX_RATE,
    moat_excess_return=MOAT_EXCESS_RETURN,
    young_lossmaker_failure_prob=YOUNG_LOSSMAKER_FAILURE_PROB,
    distress_proceeds_pct=DISTRESS_PROCEEDS_PCT,
    mega_cap_beta_blend=MEGA_CAP_BETA_BLEND,
    mega_cap_threshold=MEGA_CAP_THRESHOLD,
    default_debt_maturity=DEFAULT_DEBT_MATURITY,
)

SEC_IDENTITY = os.getenv("SEC_IDENTITY", "Valuation Research research@example.com")
INDUSTRY_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "US Industry averages.csv")
INDUSTRY_DIST_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "industry_distributions.csv")


@lru_cache(maxsize=64)
def get_risk_free_rate(as_of=None):
    """10-year Treasury yield from ^TNX (on `as_of` if given, else latest close)."""
    try:
        tnx = yf.Ticker("^TNX")
        if as_of:
            start = pd.to_datetime(as_of) - pd.Timedelta(days=10)
            hist = tnx.history(start=start.strftime("%Y-%m-%d"),
                               end=(pd.to_datetime(as_of) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
        else:
            hist = tnx.history(period="5d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1]) / 100
    except Exception as e:
        print(f"  -> Could not fetch ^TNX ({e}); using fallback risk-free rate.")
    return FALLBACK_RISK_FREE_RATE


# ---------------------------------------------------------
# LLM (Gemini)
# ---------------------------------------------------------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_FLASH_MODEL = os.getenv("GEMINI_FLASH_MODEL", GEMINI_MODEL)
LLM_SEED = int(os.getenv("LLM_SEED", "42"))


@lru_cache(maxsize=1)
def _gemini_client():
    from google import genai
    if os.getenv("GEMINI_API_KEY"):
        return genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return genai.Client(vertexai=True, project=os.environ["GCP_PROJECT_ID"],
                        location=os.getenv("GCP_LOCATION", "global"))


def generate_structured(prompt, schema, temperature=0.0, retries=2, model=None, seed=None):
    """Calls Gemini with a Pydantic response schema and returns the parsed object."""
    from google.genai import types
    last_error = None
    active_model = model or GEMINI_MODEL
    active_seed = LLM_SEED if seed is None else seed
    for _ in range(retries + 1):
        try:
            response = _gemini_client().models.generate_content(
                model=active_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=temperature,
                    seed=active_seed,
                ),
            )
            if response.parsed is not None:
                return response.parsed
            return schema.model_validate_json(response.text)
        except Exception as e:  # transient API errors / malformed JSON
            last_error = e
    raise RuntimeError(f"LLM call failed after {retries + 1} attempts: {last_error}")
