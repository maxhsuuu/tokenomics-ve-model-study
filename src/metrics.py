from __future__ import annotations

import pandas as pd


def _safe_cv(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 2:
        return float("nan")
    mu = x.mean()
    if mu == 0:
        return float("nan")
    return x.std(ddof=1) / mu


def compute_protocol_level_metrics(panel_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    """
    Protocol-level metrics (MVP, robust version)
    """

    # --- 基本保護 ---
    if panel_df.empty:
        return pd.DataFrame()

    # ========== 1. 一定存在的：fees ==========
    fees_stats = (
        panel_df
        .groupby(["protocol", "group"], as_index=False)
        .agg(
            daily_fees_mean=("daily_fees", "mean"),
            daily_fees_cv=("daily_fees", _safe_cv),
        )
    )

    fees_stats["fees_annualized"] = fees_stats["daily_fees_mean"] * 365

    # ========== 2. meta ==========
    out = fees_stats.merge(
        meta_df[["protocol", "mcap", "category"]],
        on="protocol",
        how="left",
    )

    out["mcap_to_fees"] = out["mcap"] / out["fees_annualized"]

    # ========== 3. participation efficiency（安全版） ==========
    # holders revenue（如果有）
    if "daily_holders_revenue" in panel_df.columns:
        h = (
            panel_df
            .groupby("protocol", as_index=False)
            .agg(daily_holders_rev_mean=("daily_holders_revenue", "mean"))
        )
        out = out.merge(h, on="protocol", how="left")
    else:
        out["daily_holders_rev_mean"] = None

    # revenue proxy（如果有）
    if "daily_revenue" in panel_df.columns:
        r = (
            panel_df
            .groupby("protocol", as_index=False)
            .agg(daily_revenue_mean=("daily_revenue", "mean"))
        )
        out = out.merge(r, on="protocol", how="left")
    else:
        out["daily_revenue_mean"] = None

    # ========== 4. implied yield（自動 fallback） ==========
    out["implied_yield_source"] = "holdersRevenue"
    out["implied_holder_yield"] = out["daily_holders_rev_mean"] * 365 / out["mcap"]

    mask = out["implied_holder_yield"].isna()
    out.loc[mask, "implied_yield_source"] = "revenue_proxy"
    out.loc[mask, "implied_holder_yield"] = (
        out.loc[mask, "daily_revenue_mean"] * 365 / out.loc[mask, "mcap"]
    )

    return out


def shock_absorption_metrics(panel_daily: pd.DataFrame) -> pd.DataFrame:
    """
    For each protocol, find the largest negative daily shock in fees (by pct change),
    then measure recovery time (days) to reach >= pre-shock 7-day moving average.
    """
    if panel_daily.empty or "daily_fees" not in panel_daily.columns:
        return pd.DataFrame()

    df = panel_daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["protocol", "date"])

    rows = []
    for proto, sub in df.groupby("protocol"):
        s = sub[["date", "daily_fees"]].dropna().copy()
        if len(s) < 20:
            continue

        s["fees"] = s["daily_fees"].astype(float)
        s["pct"] = s["fees"].pct_change()
        s["ma7"] = s["fees"].rolling(7).mean()

        # biggest negative shock
        shock_idx = s["pct"].idxmin()
        shock_row = s.loc[shock_idx]
        shock_date = shock_row["date"]

        # pre-shock baseline = ma7 at t-1
        s_shift = s.set_index("date")
        prev_day = shock_date - pd.Timedelta(days=1)
        baseline = s_shift["ma7"].get(prev_day, None)
        if baseline is None or pd.isna(baseline):
            # fallback: mean of 7 days before shock
            pre = s_shift.loc[(s_shift.index < shock_date) & (s_shift.index >= shock_date - pd.Timedelta(days=7)), "fees"]
            baseline = pre.mean() if len(pre) else None

        if baseline is None or pd.isna(baseline):
            continue

        # recovery: first day after shock where ma7 >= baseline
        after = s_shift.loc[s_shift.index >= shock_date].copy()
        rec = after[after["ma7"] >= baseline]
        recovery_days = (rec.index[0] - shock_date).days if len(rec) else None

        rows.append(
            {
                "protocol": proto,
                "shock_date": shock_date.date(),
                "shock_pct_change": float(shock_row["pct"]) if pd.notna(shock_row["pct"]) else None,
                "baseline_ma7": float(baseline),
                "recovery_days": recovery_days,
            }
        )

    return pd.DataFrame(rows)
