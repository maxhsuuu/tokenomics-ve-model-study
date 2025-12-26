from __future__ import annotations

import os
import yaml
import pandas as pd

from src.fetch_defillama import ProtocolConfig, fetch_all
from src.metrics import compute_protocol_level_metrics, shock_absorption_metrics
from src.plots import (
    plot_mcap_to_fees_strip,
    plot_participation_efficiency,
    plot_shock_recovery,
    plot_stability_cv,
)

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_config("config.yaml")
    base_url = cfg["base_url"]
    window_days = int(cfg.get("window_days", 180))

    protocols = [
        ProtocolConfig(
            name=p["name"],
            meta_slug=p["meta_slug"],
            series_key=p["series_key"],
            group=p["group"],
        )
        for p in cfg["protocols"]
    ]

    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)

    # 1) Fetch
    panel_daily, meta_df = fetch_all(base_url=base_url, protocols=protocols, window_days=window_days)

    # Save raw data
    panel_daily.to_csv(f"{out_dir}/panel_daily.csv", index=False)
    meta_df.to_csv(f"{out_dir}/protocol_meta.csv", index=False)

    # 2) Protocol-level metrics (方案1 + 方案3 + MC/F)
    protocol_metrics = compute_protocol_level_metrics(panel_daily, meta_df)
    protocol_metrics.to_csv(f"{out_dir}/protocol_metrics.csv", index=False)

    # 3) Shock absorption (方案2)
    shock_df = shock_absorption_metrics(panel_daily)
    shock_df.to_csv(f"{out_dir}/shock_metrics.csv", index=False)

    # 4) Plots
    plot_mcap_to_fees_strip(protocol_metrics, out_dir)
    plot_stability_cv(protocol_metrics, out_dir)
    plot_participation_efficiency(protocol_metrics, out_dir)
    plot_shock_recovery(shock_df, out_dir)

    # 5) Group summary table (helpful for report)
    if not protocol_metrics.empty:
        group_summary = (
            protocol_metrics.groupby("group", as_index=False)
            .agg(
                n=("protocol", "count"),
                mcap_to_fees_mean=("mcap_to_fees", "mean"),
                fees_cv_mean=("daily_fees_cv", "mean"),
                implied_yield_mean=("implied_holder_yield", "mean"),
            )
        )
        group_summary.to_csv(f"{out_dir}/group_summary.csv", index=False)

    print("Done.")
    print("Saved to output/:")
    print("- panel_daily.csv")
    print("- protocol_meta.csv")
    print("- protocol_metrics.csv")
    print("- shock_metrics.csv")
    print("- group_summary.csv (if available)")
    print("- valuation_strip_mcap_to_fees.png")
    print("- stability_cv_fees.png")
    print("- participation_implied_yield.png")
    print("- shock_recovery_days.png")

if __name__ == "__main__":
    main()
