from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_stability_cv(protocol_metrics: pd.DataFrame, out_dir: str):
    """
    Bar plot: per-protocol CV of daily fees, grouped by ve vs non-ve.
    """
    df = protocol_metrics.dropna(subset=["daily_fees_cv"]).copy()
    if df.empty:
        return

    df = df.sort_values(["group", "daily_fees_cv"])

    plt.figure(figsize=(9, 4))
    plt.bar(df["protocol"], df["daily_fees_cv"])
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("CV of Daily Fees (std / mean)")
    plt.title("Stability Comparison: Fee Volatility (Lower is More Stable)")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/stability_cv_fees.png")
    plt.close()


def plot_mcap_to_fees_strip(protocol_metrics: pd.DataFrame, out_dir: str):
    df = protocol_metrics.dropna(subset=["mcap_to_fees"]).copy()
    if df.empty:
        return

    ve = df.loc[df["group"] == "ve", "mcap_to_fees"]
    non = df.loc[df["group"] == "non-ve", "mcap_to_fees"]

    plt.figure(figsize=(6, 4))
    plt.scatter(["non-ve"] * len(non), non, alpha=0.85)
    plt.scatter(["ve"] * len(ve), ve, alpha=0.85)
    plt.scatter("non-ve", non.mean(), marker="D", s=60)
    plt.scatter("ve", ve.mean(), marker="D", s=60)
    plt.ylabel("Market Cap / Annualized Fees (MC/F)")
    plt.title("Valuation Multiple (MC/F): ve vs non-ve")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/valuation_strip_mcap_to_fees.png")
    plt.close()


def plot_participation_efficiency(protocol_metrics: pd.DataFrame, out_dir: str):
    """
    Strip plot for implied holder yield (annualized holders revenue / mcap).
    Uses revenue proxy when holdersRevenue not available.
    """
    df = protocol_metrics.dropna(subset=["implied_holder_yield"]).copy()
    if df.empty:
        return

    ve = df.loc[df["group"] == "ve", "implied_holder_yield"]
    non = df.loc[df["group"] == "non-ve", "implied_holder_yield"]

    plt.figure(figsize=(6, 4))
    plt.scatter(["non-ve"] * len(non), non, alpha=0.85)
    plt.scatter(["ve"] * len(ve), ve, alpha=0.85)
    plt.scatter("non-ve", non.mean(), marker="D", s=60)
    plt.scatter("ve", ve.mean(), marker="D", s=60)
    plt.ylabel("Implied Holder Yield (annualized / mcap)")
    plt.title("Participation Efficiency: Implied Yield (holdersRev or revenue proxy)")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/participation_implied_yield.png")
    plt.close()


def plot_shock_recovery(shock_df: pd.DataFrame, out_dir: str):
    """
    Bar plot of recovery_days per protocol.
    """
    if shock_df is None or shock_df.empty:
        return

    d = shock_df.dropna(subset=["recovery_days"]).copy()
    if d.empty:
        return

    d = d.sort_values("recovery_days")

    plt.figure(figsize=(9, 4))
    plt.bar(d["protocol"], d["recovery_days"])
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Recovery Days (to reach pre-shock baseline)")
    plt.title("Shock Absorption: Recovery Time after Largest Fee Shock")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/shock_recovery_days.png")
    plt.close()
