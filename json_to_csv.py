"""
Flattens SQLite valuation studies (or legacy valuation_results_matrix.json) into valuation_master_screener.csv.
"""
import json
import os
import pandas as pd

from storage import DEFAULT_DB_FILE, ValuationStore

INPUT_FILE = "valuation_results_matrix.json"
OUTPUT_FILE = "valuation_master_screener.csv"


def _load_studies(input_path=INPUT_FILE, *, db_path=None):
    if db_path is not None:
        with ValuationStore(db_path) as store:
            return store.get_all_studies()

    is_custom_input = input_path != INPUT_FILE
    if is_custom_input:
        with open(input_path, "r", encoding="utf-8") as f:
            return json.load(f)

    if os.path.exists(DEFAULT_DB_FILE):
        with ValuationStore(DEFAULT_DB_FILE) as store:
            studies = store.get_all_studies()
        if studies:
            return studies

    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)


def export_screener(input_path=INPUT_FILE, output_path=OUTPUT_FILE, *, db_path=None):
    data = _load_studies(input_path, db_path=db_path)

    rows = []
    for ticker, metrics in data.items():
        try:
            vals = metrics["valuations"]
            base = vals["Base"]
            nar = metrics.get("narrative", {})
            rows.append({
                "Ticker": ticker,
                "Name": metrics.get("name", ticker),
                "Industry": metrics.get("industry", "Unknown"),
                "Market_Price": metrics["market_price"],
                "Lifecycle": nar.get("lifecycle"),
                "TAM_Growth": nar.get("tam_growth"),
                "Moat": nar.get("moat_class"),
                "Cap_Intensity": nar.get("capital_intensity"),
                "Durable_Moat": nar.get("has_sustainable_advantage"),
                "Bear_Value": vals["Bear"]["intrinsic_value"],
                "Base_Value": base["intrinsic_value"],
                "Bull_Value": vals["Bull"]["intrinsic_value"],
                "Bear_Upside": vals["Bear"]["upside_downside"],
                "Base_Upside": base["upside_downside"],
                "Bull_Upside": vals["Bull"]["upside_downside"],
                "Base_Growth_CAGR": base.get("assigned_growth"),
                "Base_Target_Margin": base.get("assigned_margin"),
                "Base_Sales_To_Cap": base.get("assigned_sales_to_cap"),
                "Base_WACC": base.get("wacc"),
                "Synthetic_Rating": base.get("synthetic_rating"),
                "Negative_Equity": base.get("negative_equity", False),
            })
        except KeyError as e:
            print(f"Skipping {ticker} due to missing key: {e}")

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by="Base_Upside", ascending=False)
    df.to_csv(output_path, index=False)
    print(f"Exported {len(df)} companies to {output_path}")
    return df


if __name__ == "__main__":
    export_screener()
