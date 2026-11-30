# Copyright 2026 Tauric Research
# SPDX-License-Identifier: Apache-2.0

"""FRED, US Treasury, and CFTC fallback for macro, rates, and positioning routes.

Covers:
- ``GET /series``, ``GET /series/{key}``, ``GET /series/{key}/observations``,
  ``GET /series/{key}/projections`` (used by ``data.macro.series`` and ``data.market.rates``)
- ``GET /markets/macro/snapshot`` (used by ``data.macro.snapshot``)
- ``GET /markets/rates/yield-curve`` (used by ``data.market.rates``)
- ``GET /futures/{root}/positioning`` (used by ``data.market.positioning`` via CFTC Socrata API)
"""

from __future__ import annotations

import asyncio
import csv
import io
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import httpx

from trading_r1.contract.spec import ToolError
from trading_r1.tools.data.macro.common import RATE_UNITS, year_ago
from trading_r1.tools.data.symbols import INDEX_SERIES

_FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
_CFTC_TFF_URL = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
_CFTC_DISAGG_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"
_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_HEADERS = {"User-Agent": _UA}

_SERIES_OBS_RE = re.compile(r"^/series/([^/]+)/(observations|projections)$")
_SERIES_META_RE = re.compile(r"^/series/([^/]+)$")
_POSITIONING_RE = re.compile(r"^/futures/([^/]+)/positioning$")

_INDEX_SERIES_KEYS = frozenset(INDEX_SERIES.values())


@dataclass(frozen=True)
class SeriesSpec:
    key: str
    fred_id: str
    name: str
    category: str
    frequency: str
    seasonal_adjustment: str
    unit: dict[str, Any]


_PCT = {"kind": "percent"}
_IDX = {"kind": "index"}
_USD_BN = {"kind": "currency", "currency": "USD", "multiplier": 1e9}
_USD_MN = {"kind": "currency", "currency": "USD", "multiplier": 1e6}
_USD = {"kind": "currency", "currency": "USD", "multiplier": 1.0}
_THOUSAND = {"kind": "count", "multiplier": 1e3}
_COUNT = {"kind": "count", "multiplier": 1.0}

_CATALOG: tuple[SeriesSpec, ...] = (
    # Growth & Output
    SeriesSpec(
        "us.gdp.real.sa",
        "GDPC1",
        "Real Gross Domestic Product",
        "Growth & Output",
        "quarterly",
        "SAAR",
        _USD_BN,
    ),
    SeriesSpec(
        "us.gdp.nominal.sa",
        "GDP",
        "Gross Domestic Product",
        "Growth & Output",
        "quarterly",
        "SAAR",
        _USD_BN,
    ),
    SeriesSpec(
        "us.gdp.real_growth.saar",
        "A191RL1Q225SBEA",
        "Real GDP Growth Rate (SAAR)",
        "Growth & Output",
        "quarterly",
        "SAAR",
        _PCT,
    ),
    SeriesSpec(
        "us.industrial_production.total.sa",
        "INDPRO",
        "Industrial Production Index",
        "Growth & Output",
        "monthly",
        "SA",
        _IDX,
    ),
    SeriesSpec(
        "us.capacity_utilization.total.sa",
        "TCU",
        "Capacity Utilization: Total Industry",
        "Growth & Output",
        "monthly",
        "SA",
        _PCT,
    ),
    # Employment & Labor
    SeriesSpec(
        "us.unemployment_rate.u3.sa",
        "UNRATE",
        "Unemployment Rate (U-3)",
        "Employment & Labor",
        "monthly",
        "SA",
        _PCT,
    ),
    SeriesSpec(
        "us.unemployment_rate.u6.sa",
        "U6RATE",
        "Unemployment Rate (U-6)",
        "Employment & Labor",
        "monthly",
        "SA",
        _PCT,
    ),
    SeriesSpec(
        "us.payrolls.nonfarm.sa",
        "PAYEMS",
        "All Employees: Total Nonfarm Payrolls",
        "Employment & Labor",
        "monthly",
        "SA",
        _THOUSAND,
    ),
    SeriesSpec(
        "us.jobless_claims.initial.sa",
        "ICSA",
        "Initial Jobless Claims",
        "Employment & Labor",
        "weekly",
        "SA",
        _COUNT,
    ),
    SeriesSpec(
        "us.jobless_claims.continuing.sa",
        "CCSA",
        "Continued Jobless Claims",
        "Employment & Labor",
        "weekly",
        "SA",
        _COUNT,
    ),
    SeriesSpec(
        "us.labor_force_participation.sa",
        "CIVPART",
        "Labor Force Participation Rate",
        "Employment & Labor",
        "monthly",
        "SA",
        _PCT,
    ),
    SeriesSpec(
        "us.average_hourly_earnings.sa",
        "CES0500000003",
        "Average Hourly Earnings of Total Private Employees",
        "Employment & Labor",
        "monthly",
        "SA",
        _USD,
    ),
    SeriesSpec(
        "us.jolts.job_openings.sa",
        "JTSJOL",
        "JOLTS Job Openings: Total Nonfarm",
        "Employment & Labor",
        "monthly",
        "SA",
        _THOUSAND,
    ),
    # Inflation
    SeriesSpec(
        "us.cpi.all_items.sa",
        "CPIAUCSL",
        "Consumer Price Index for All Urban Consumers: All Items",
        "Inflation",
        "monthly",
        "SA",
        _IDX,
    ),
    SeriesSpec(
        "us.cpi.core.sa",
        "CPILFESL",
        "Core CPI: All Items Less Food and Energy",
        "Inflation",
        "monthly",
        "SA",
        _IDX,
    ),
    SeriesSpec(
        "us.pce.price_index.sa",
        "PCEPI",
        "Personal Consumption Expenditures Price Index",
        "Inflation",
        "monthly",
        "SA",
        _IDX,
    ),
    SeriesSpec(
        "us.pce.core.sa",
        "PCEPILFE",
        "Core PCE Price Index Excluding Food and Energy",
        "Inflation",
        "monthly",
        "SA",
        _IDX,
    ),
    SeriesSpec(
        "us.ppi.final_demand.sa",
        "PPIFIS",
        "Producer Price Index: Final Demand",
        "Inflation",
        "monthly",
        "SA",
        _IDX,
    ),
    SeriesSpec(
        "us.breakeven_inflation.5y",
        "T5YIE",
        "5-Year Breakeven Inflation Rate",
        "Inflation",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.breakeven_inflation.10y",
        "T10YIE",
        "10-Year Breakeven Inflation Rate",
        "Inflation",
        "daily",
        "NSA",
        _PCT,
    ),
    # Treasury Yields
    SeriesSpec(
        "us.treasury.par_yield.1m",
        "DGS1MO",
        "1-Month Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.par_yield.3m",
        "DGS3MO",
        "3-Month Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.par_yield.6m",
        "DGS6MO",
        "6-Month Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.par_yield.1y",
        "DGS1",
        "1-Year Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.par_yield.2y",
        "DGS2",
        "2-Year Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.par_yield.3y",
        "DGS3",
        "3-Year Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.par_yield.5y",
        "DGS5",
        "5-Year Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.par_yield.7y",
        "DGS7",
        "7-Year Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.par_yield.10y",
        "DGS10",
        "10-Year Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.par_yield.20y",
        "DGS20",
        "20-Year Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.par_yield.30y",
        "DGS30",
        "30-Year Treasury Constant Maturity Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.spread.10y_2y",
        "T10Y2Y",
        "10-Year Minus 2-Year Treasury Yield Spread",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.treasury.spread.10y_3m",
        "T10Y3M",
        "10-Year Minus 3-Month Treasury Yield Spread",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.tips.real_yield.10y",
        "DFII10",
        "10-Year Treasury Inflation-Indexed Security Yield",
        "Treasury Yields",
        "daily",
        "NSA",
        _PCT,
    ),
    # Fed Policy & Rates
    SeriesSpec(
        "us.fed_funds.effective",
        "DFF",
        "Effective Federal Funds Rate",
        "Fed Policy & Rates",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.fed_funds.target_upper",
        "DFEDTARU",
        "Federal Funds Target Range: Upper Limit",
        "Fed Policy & Rates",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.fed_funds.target_lower",
        "DFEDTARL",
        "Federal Funds Target Range: Lower Limit",
        "Fed Policy & Rates",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.sofr",
        "SOFR",
        "Secured Overnight Financing Rate",
        "Fed Policy & Rates",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.mortgage_rate.30y",
        "MORTGAGE30US",
        "30-Year Fixed Rate Mortgage Average in the US",
        "Fed Policy & Rates",
        "weekly",
        "NSA",
        _PCT,
    ),
    # Credit & Stress
    SeriesSpec(
        "us.credit_spread.hy_oas",
        "BAMLH0A0HYM2",
        "ICE BofA US High Yield Index Option-Adjusted Spread",
        "Credit & Stress",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.credit_spread.ig_oas",
        "BAMLC0A0CM",
        "ICE BofA US Corporate Index Option-Adjusted Spread",
        "Credit & Stress",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.credit_spread.bbb_oas",
        "BAMLC0A4CBBB",
        "ICE BofA BBB US Corporate Index Option-Adjusted Spread",
        "Credit & Stress",
        "daily",
        "NSA",
        _PCT,
    ),
    SeriesSpec(
        "us.financial_conditions.nfci",
        "NFCI",
        "Chicago Fed National Financial Conditions Index",
        "Credit & Stress",
        "weekly",
        "NSA",
        _IDX,
    ),
    SeriesSpec(
        "us.financial_stress.stlfsi",
        "STLFSI4",
        "St. Louis Fed Financial Stress Index",
        "Credit & Stress",
        "weekly",
        "NSA",
        _IDX,
    ),
    # Consumer & Income
    SeriesSpec(
        "us.retail_sales.total.sa",
        "RSAFS",
        "Advance Retail Sales: Retail and Food Services",
        "Consumer & Income",
        "monthly",
        "SA",
        _USD_MN,
    ),
    SeriesSpec(
        "us.personal_saving_rate.sa",
        "PSAVERT",
        "Personal Saving Rate",
        "Consumer & Income",
        "monthly",
        "SA",
        _PCT,
    ),
    SeriesSpec(
        "us.consumer_sentiment.umich",
        "UMCSENT",
        "University of Michigan Consumer Sentiment",
        "Consumer & Income",
        "monthly",
        "NSA",
        _IDX,
    ),
    SeriesSpec(
        "us.real_disposable_income.sa",
        "DSPIC96",
        "Real Disposable Personal Income",
        "Consumer & Income",
        "monthly",
        "SAAR",
        _USD_BN,
    ),
    # Housing & Business
    SeriesSpec(
        "us.housing_starts.saar",
        "HOUST",
        "Housing Starts: Total New Privately Owned",
        "Housing & Business",
        "monthly",
        "SAAR",
        _THOUSAND,
    ),
    SeriesSpec(
        "us.building_permits.saar",
        "PERMIT",
        "New Private Housing Units Authorized by Building Permits",
        "Housing & Business",
        "monthly",
        "SAAR",
        _THOUSAND,
    ),
    SeriesSpec(
        "us.case_shiller.national.sa",
        "CSUSHPISA",
        "S&P CoreLogic Case-Shiller US National Home Price Index",
        "Housing & Business",
        "monthly",
        "SA",
        _IDX,
    ),
    SeriesSpec(
        "us.durable_goods.orders.sa",
        "DGORDER",
        "Manufacturers New Orders: Durable Goods",
        "Housing & Business",
        "monthly",
        "SA",
        _USD_MN,
    ),
    # Trade & Global
    SeriesSpec(
        "us.trade_balance.sa",
        "BOPGSTB",
        "Trade Balance: Goods and Services, Balance of Payments Basis",
        "Trade & Global",
        "monthly",
        "SA",
        _USD_MN,
    ),
    SeriesSpec(
        "us.dollar_index.broad",
        "DTWEXBGS",
        "Nominal Broad US Dollar Index",
        "Trade & Global",
        "daily",
        "NSA",
        _IDX,
    ),
    # Money Supply
    SeriesSpec(
        "us.m2.sa",
        "M2SL",
        "M2 Money Stock",
        "Money Supply",
        "monthly",
        "SA",
        _USD_BN,
    ),
    SeriesSpec(
        "us.fed_balance_sheet.total_assets",
        "WALCL",
        "Federal Reserve Total Assets",
        "Money Supply",
        "weekly",
        "NSA",
        _USD_MN,
    ),
    SeriesSpec(
        "us.rrp.overnight",
        "RRPONTSYD",
        "Overnight Reverse Repurchase Agreements",
        "Money Supply",
        "daily",
        "NSA",
        _USD_BN,
    ),
)

_BY_KEY: dict[str, SeriesSpec] = {s.key: s for s in _CATALOG}
_BY_FRED: dict[str, SeriesSpec] = {s.fred_id.lower(): s for s in _CATALOG}

_TENOR_SPECS: tuple[tuple[str, SeriesSpec], ...] = tuple(
    (tenor, _BY_KEY[f"us.treasury.par_yield.{tenor}"])
    for tenor in ("1m", "3m", "6m", "1y", "2y", "3y", "5y", "7y", "10y", "20y", "30y")
)

_FRED_CACHE: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
_FRED_LOCKS: dict[str, asyncio.Lock] = {}
_FRED_CACHE_MAX = 64

# CFTC futures root mapping: (report_type, contract_market_code)
_CFTC_ROOTS: dict[str, tuple[str, str, str]] = {
    # Traders in Financial Futures (TFF)
    "ES": ("tff", "13874A", "E-MINI S&P 500"),
    "NQ": ("tff", "209742", "NASDAQ MINI"),
    "RTY": ("tff", "239742", "E-MINI RUSSELL 2000"),
    "YM": ("tff", "124603", "DJIA Consolidated"),
    "ZN": ("tff", "043602", "UST 10Y NOTE"),
    "ZB": ("tff", "020601", "UST BOND"),
    "ZF": ("tff", "044601", "UST 5Y NOTE"),
    "ZT": ("tff", "042601", "UST 2Y NOTE"),
    "6E": ("tff", "099741", "EURO FX"),
    "6J": ("tff", "097741", "JAPANESE YEN"),
    "6B": ("tff", "096742", "BRITISH POUND"),
    "6A": ("tff", "232741", "AUSTRALIAN DOLLAR"),
    "6C": ("tff", "090741", "CANADIAN DOLLAR"),
    "VX": ("tff", "1170E1", "VIX FUTURES"),
    # Disaggregated Commodity Futures
    "CL": ("disagg", "067651", "CRUDE OIL, LIGHT SWEET"),
    "GC": ("disagg", "088691", "GOLD"),
    "SI": ("disagg", "084691", "SILVER"),
    "HG": ("disagg", "085692", "COPPER"),
    "NG": ("disagg", "023651", "NATURAL GAS"),
    "RB": ("disagg", "111659", "GASOLINE RBOB"),
    "HO": ("disagg", "022651", "NY HARBOR ULSD"),
    "ZC": ("disagg", "002602", "CORN"),
    "ZS": ("disagg", "005602", "SOYBEANS"),
    "ZW": ("disagg", "001602", "WHEAT-SRW"),
    "KC": ("disagg", "083731", "COFFEE C"),
    "SB": ("disagg", "080732", "SUGAR NO. 11"),
    "CT": ("disagg", "033661", "COTTON NO. 2"),
}


def _resolve_spec(key: str) -> SeriesSpec:
    k = key.strip().removeprefix("series:").lower()
    if k in _BY_KEY:
        return _BY_KEY[k]
    if k in _BY_FRED:
        return _BY_FRED[k]
    if re.fullmatch(r"[a-z0-9_]{2,24}", k):
        fred_id = k.upper()
        return SeriesSpec(
            key=k,
            fred_id=fred_id,
            name=f"FRED {fred_id}",
            category="Growth & Output",
            frequency="monthly",
            seasonal_adjustment="NSA",
            unit=_IDX,
        )
    raise ToolError(f"unknown macro series '{key}'", code="not_found")


async def _fetch_fred_observations(fred_id: str) -> list[dict[str, Any]]:
    if fred_id in _FRED_CACHE:
        _FRED_CACHE.move_to_end(fred_id)
        return _FRED_CACHE[fred_id]
    lock = _FRED_LOCKS.setdefault(fred_id, asyncio.Lock())
    async with lock:
        if fred_id in _FRED_CACHE:
            _FRED_CACHE.move_to_end(fred_id)
            return _FRED_CACHE[fred_id]
        try:
            async with httpx.AsyncClient(headers=_HEADERS, timeout=20.0) as client:
                resp = await client.get(_FRED_CSV_URL, params={"id": fred_id})
                if resp.status_code == 404:
                    raise ToolError(f"FRED series '{fred_id}' not found", code="not_found")
                resp.raise_for_status()
                text = resp.text
        except ToolError:
            raise
        except httpx.HTTPError as err:
            raise ToolError(f"FRED data unavailable ({type(err).__name__})", retry="later") from err

        obs: list[dict[str, Any]] = []
        reader = csv.reader(io.StringIO(text))
        next(reader, None)  # skip header
        for row in reader:
            if len(row) < 2:
                continue
            d_str, v_str = row[0].strip(), row[1].strip()
            if not d_str or v_str in ("", "."):
                continue
            try:
                val = float(v_str)
            except ValueError:
                continue
            obs.append(
                {
                    "period": {"start": d_str, "end": d_str, "label": d_str},
                    "value": val,
                }
            )
        _FRED_CACHE[fred_id] = obs
        while len(_FRED_CACHE) > _FRED_CACHE_MAX:
            _FRED_CACHE.popitem(last=False)
        return obs


def _handle_series_list(params: dict[str, Any]) -> dict[str, Any]:
    q = (params.get("q") or "").strip().lower()
    cat = params.get("category")
    limit = int(params.get("limit") or 56)
    tokens = [t for t in re.split(r"\s+", q) if t]

    out: list[dict[str, Any]] = []
    for s in _CATALOG:
        if cat and s.category != cat:
            continue
        haystack = f"{s.key} {s.name} {s.fred_id} {s.category}".lower()
        if tokens and not all(t in haystack for t in tokens):
            continue
        out.append(
            {
                "key": f"series:{s.key}",
                "name": s.name,
                "category": s.category,
                "frequency": s.frequency,
                "unit": s.unit,
                "instrument_type": "economic",
            }
        )
        if len(out) >= limit:
            break
    return {"data": out}


def _handle_series_meta(key: str) -> dict[str, Any]:
    k = key.strip().removeprefix("series:").lower()
    if k in _INDEX_SERIES_KEYS:
        return {"series": {"key": f"series:{k}", "shape": "bars"}}
    spec = _resolve_spec(k)
    return {
        "series": {
            "key": f"series:{spec.key}",
            "name": spec.name,
            "category": spec.category,
            "frequency": spec.frequency,
            "seasonal_adjustment": spec.seasonal_adjustment,
            "unit": spec.unit,
            "shape": "observations",
        }
    }


async def _handle_series_observations(key: str, params: dict[str, Any]) -> dict[str, Any]:
    spec = _resolve_spec(key)
    all_obs = await _fetch_fred_observations(spec.fred_id)
    start = params.get("start")
    end = params.get("end")
    limit = int(params.get("limit") or 110)

    filtered = [
        o
        for o in all_obs
        if (not start or o["period"]["end"] >= start) and (not end or o["period"]["end"] <= end)
    ]
    if not start and len(filtered) > limit:
        filtered = filtered[-limit:]
    return {
        "observations": filtered,
        "coverage": {"continue_end": None, "missing": []},
    }


async def _handle_macro_snapshot(params: dict[str, Any]) -> dict[str, Any]:
    cat = params.get("category")
    specs = [s for s in _CATALOG if not cat or s.category == cat]
    sem = asyncio.Semaphore(8)

    async def one(spec: SeriesSpec) -> dict[str, Any] | None:
        async with sem:
            try:
                obs = await _fetch_fred_observations(spec.fred_id)
            except ToolError:
                return None
        if not obs:
            return None
        last = obs[-1]
        prev = obs[-2] if len(obs) >= 2 else None
        ya = year_ago(last, obs)
        changes: list[dict[str, Any]] = []
        for basis, ref in (("previous_period", prev), ("year_ago", ya)):
            if ref is None:
                continue
            abs_chg = last["value"] - ref["value"]
            pct_chg = (
                (abs_chg / ref["value"] * 100.0)
                if spec.unit.get("kind") not in RATE_UNITS and ref["value"] > 0
                else None
            )
            changes.append(
                {
                    "basis": basis,
                    "from_period": ref["period"],
                    "absolute": abs_chg,
                    "absolute_unit": spec.unit,
                    "change_percent": pct_chg,
                }
            )
        return {
            "key": f"series:{spec.key}",
            "series": {
                "name": spec.name,
                "unit": spec.unit,
            },
            "latest": last,
            "changes": changes,
        }

    rows = await asyncio.gather(*(one(s) for s in specs))
    return {"data": [r for r in rows if r is not None]}


async def _handle_yield_curve(params: dict[str, Any]) -> dict[str, Any]:
    target_date = params.get("date")
    sem = asyncio.Semaphore(6)

    async def load_tenor(
        tenor: str, spec: SeriesSpec
    ) -> tuple[str, SeriesSpec, list[dict[str, Any]]]:
        async with sem:
            try:
                obs = await _fetch_fred_observations(spec.fred_id)
            except ToolError:
                obs = []
        if target_date:
            obs = [o for o in obs if o["period"]["end"] <= target_date]
        return tenor, spec, obs

    loaded = await asyncio.gather(*(load_tenor(t, s) for t, s in _TENOR_SPECS))
    latest_dates = [obs[-1]["period"]["end"] for _, _, obs in loaded if obs]
    if not latest_dates:
        raise ToolError("no Treasury yield data available for that date")
    curve_date = max(latest_dates)

    data: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    for tenor, spec, obs in loaded:
        on_date = next((o for o in reversed(obs) if o["period"]["end"] == curve_date), None)
        if on_date is not None:
            data.append(
                {
                    "maturity": tenor,
                    "series": f"series:{spec.key}",
                    "latest": {"value": on_date["value"]},
                }
            )
        else:
            missing.append({"label": tenor, "key": f"series:{spec.key}"})
    return {"curve_date": curve_date, "data": data, "missing": missing}


def _int_or_zero(row: dict[str, Any], key: str) -> int:
    val = row.get(key)
    if val is None:
        return 0
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return 0


async def _handle_positioning(root: str, params: dict[str, Any]) -> dict[str, Any]:
    r = root.upper().strip()
    if r not in _CFTC_ROOTS:
        raise ToolError(f"no CFTC positioning for {r}", code="not_found")
    kind, code, market_label = _CFTC_ROOTS[r]
    limit = int(params.get("reports") or 52)
    end = params.get("end")

    url = _CFTC_TFF_URL if kind == "tff" else _CFTC_DISAGG_URL
    where = f"cftc_contract_market_code='{code}'"
    if end:
        where += f" AND report_date_as_yyyy_mm_dd <= '{end}T23:59:59'"
    query_params = {
        "$where": where,
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": str(max(limit, 52)),
    }
    try:
        async with httpx.AsyncClient(headers=_HEADERS, timeout=20.0) as client:
            resp = await client.get(url, params=query_params)
            resp.raise_for_status()
            rows = resp.json()
    except httpx.HTTPError as err:
        raise ToolError(
            f"CFTC positioning API unavailable ({type(err).__name__})", retry="later"
        ) from err

    reports: list[dict[str, Any]] = []
    for row in rows:
        d_raw = (row.get("report_date_as_yyyy_mm_dd") or "")[:10]
        if not d_raw:
            continue
        oi = _int_or_zero(row, "open_interest_all")
        if kind == "tff":
            groups_spec = (
                (
                    "dealers",
                    "dealer_positions_long_all",
                    "dealer_positions_short_all",
                    "dealer_positions_spread_all",
                ),
                (
                    "asset_managers",
                    "asset_mgr_positions_long",
                    "asset_mgr_positions_short",
                    "asset_mgr_positions_spread",
                ),
                (
                    "leveraged_funds",
                    "lev_money_positions_long",
                    "lev_money_positions_short",
                    "lev_money_positions_spread",
                ),
                (
                    "other_reportables",
                    "other_rept_positions_long",
                    "other_rept_positions_short",
                    "other_rept_positions_spread",
                ),
                (
                    "non_reportable",
                    "nonrept_positions_long_all",
                    "nonrept_positions_short_all",
                    None,
                ),
            )
        else:
            groups_spec = (
                (
                    "producers_merchants",
                    "prod_merc_positions_long",
                    "prod_merc_positions_short",
                    None,
                ),
                (
                    "swap_dealers",
                    "swap_positions_long_all",
                    "swap__positions_short_all",
                    "swap__positions_spread_all",
                ),
                (
                    "managed_money",
                    "m_money_positions_long_all",
                    "m_money_positions_short_all",
                    "m_money_positions_spread",
                ),
                (
                    "other_reportables",
                    "other_rept_positions_long",
                    "other_rept_positions_short",
                    "other_rept_positions_spread",
                ),
                (
                    "non_reportable",
                    "nonrept_positions_long_all",
                    "nonrept_positions_short_all",
                    None,
                ),
            )
        positions: dict[str, dict[str, int | None]] = {}
        for g_name, l_key, s_key, sp_key in groups_spec:
            long_v = _int_or_zero(row, l_key)
            short_v = _int_or_zero(row, s_key)
            spread_v = _int_or_zero(row, sp_key) if sp_key else None
            positions[g_name] = {
                "long": long_v,
                "short": short_v,
                "spread": spread_v,
                "net": long_v - short_v,
            }
        reports.append(
            {
                "period": {"end": d_raw},
                "market_name": row.get("market_and_exchange_names") or market_label,
                "open_interest": oi,
                "positions": positions,
            }
        )
    return {
        "market": {
            "report": "Traders in Financial Futures" if kind == "tff" else "Disaggregated Futures"
        },
        "reports": reports[:limit],
        "coverage": {"continue_end": None},
    }


async def handle(method: str, path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """Handle macro, Treasury yield curve, and CFTC positioning routes."""
    if method != "GET":
        return None
    if path == "/series":
        return _handle_series_list(payload)
    if m := _SERIES_OBS_RE.match(path):
        key, action = m.group(1), m.group(2)
        if action == "projections":
            return {"projections": []}
        return await _handle_series_observations(key, payload)
    if m := _SERIES_META_RE.match(path):
        key = m.group(1)
        if key == "vix-term-structure":
            return None
        return _handle_series_meta(key)
    if path == "/markets/macro/snapshot":
        return await _handle_macro_snapshot(payload)
    if path == "/markets/rates/yield-curve":
        return await _handle_yield_curve(payload)
    if m := _POSITIONING_RE.match(path):
        return await _handle_positioning(m.group(1), payload)
    return None
