from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests


@dataclass
class ProtocolConfig:
    name: str
    meta_slug: str
    series_key: str
    group: str


class DefiLlamaClient:
    def __init__(self, base_url: str, timeout: int = 30, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries

    def _get_json(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_err = None
        for _ in range(self.retries):
            try:
                r = requests.get(url, params=params, timeout=self.timeout)
                r.raise_for_status()
                return r.json()
            except Exception as e:
                last_err = e
        raise RuntimeError(f"GET failed after {self.retries} retries: {url}. Last error: {last_err}")

    def get_protocol_meta(self, meta_slug: str) -> Dict[str, Any]:
        # contains mcap for many protocols
        return self._get_json(f"/protocol/{meta_slug}")

    def get_summary_series(self, metric: str, series_key: str) -> pd.DataFrame:
        """
        metric: "fees" | "revenue" | "holdersRevenue"
        endpoint: /summary/{metric}/{series_key}
        Returns df columns: date, value
        If not available, return empty df.
        """
        try:
            payload = self._get_json(f"/summary/{metric}/{series_key}")
        except Exception:
            return pd.DataFrame(columns=["date", "value"])

        chart = payload.get("totalDataChart", [])
        if not chart:
            return pd.DataFrame(columns=["date", "value"])

        df = pd.DataFrame(chart, columns=["timestamp", "value"])
        df["date"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.date
        return df[["date", "value"]].sort_values("date")


def _cut_window(df: pd.DataFrame, window_days: int) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    end = df["date"].max()
    start = end - pd.Timedelta(days=window_days)
    return df[df["date"] >= start].copy()


def fetch_all(base_url: str, protocols: List[ProtocolConfig], window_days: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      panel_daily: long panel with daily fees/revenue/holdersRevenue
      meta_df: protocol meta with mcap + group
    """
    client = DefiLlamaClient(base_url)
    panel_frames = []
    meta_rows = []

    for p in protocols:
        # meta
        meta = {}
        try:
            meta = client.get_protocol_meta(p.meta_slug)
        except Exception:
            meta = {}

        meta_rows.append(
            {
                "protocol": p.name,
                "group": p.group,
                "meta_slug": p.meta_slug,
                "series_key": p.series_key,
                "mcap": meta.get("mcap", None),
                "category": meta.get("category", None),
                "chain": meta.get("chain", None),
            }
        )

        # series
        fees = client.get_summary_series("fees", p.series_key).rename(columns={"value": "daily_fees"})
        rev = client.get_summary_series("revenue", p.series_key).rename(columns={"value": "daily_revenue"})
        hrev = client.get_summary_series("holdersRevenue", p.series_key).rename(columns={"value": "daily_holders_revenue"})

        # window cut
        fees = _cut_window(fees, window_days)
        rev = _cut_window(rev, window_days)
        hrev = _cut_window(hrev, window_days)

        # merge by date
        df = fees
        if df.empty:
            # even if fees empty, create date index from others
            df = rev if not rev.empty else hrev

        if df.empty:
            # nothing available
            continue

        df = df.rename(columns={"value": "daily_fees"}) if "daily_fees" not in df.columns else df
        df = df.merge(rev, on="date", how="left") if not rev.empty else df
        df = df.merge(hrev, on="date", how="left") if not hrev.empty else df

        df["protocol"] = p.name
        df["group"] = p.group

        panel_frames.append(df)

    panel_daily = pd.concat(panel_frames, ignore_index=True) if panel_frames else pd.DataFrame()
    meta_df = pd.DataFrame(meta_rows)
    return panel_daily, meta_df
