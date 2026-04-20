from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen, Request

import pandas as pd

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/sudalairajkumar/covid19-in-india"
CSV_NAME = "covid_vaccine_statewise.csv"
OUT_DIR = Path(__file__).resolve().parent


def download_csv() -> pd.DataFrame:
    request = Request(DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request) as response:
        payload = response.read()

    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            with archive.open(CSV_NAME) as csv_file:
                return pd.read_csv(csv_file)

    return pd.read_csv(io.BytesIO(payload))


def resolve_column(columns: list[str], candidates: list[str]) -> str:
    normalized = {col.lower().replace(" ", "").replace("_", ""): col for col in columns}
    for candidate in candidates:
        key = candidate.lower().replace(" ", "").replace("_", "")
        if key in normalized:
            return normalized[key]
    raise KeyError(f"Could not find any of {candidates} in {columns}")


def main() -> None:
    df = download_csv()

    state_col = resolve_column(list(df.columns), ["State"])
    date_col = resolve_column(list(df.columns), ["Updated On", "Date"])
    first_col = resolve_column(list(df.columns), ["First Dose Administered", "First Dose", "First Dose Administered"])
    second_col = resolve_column(list(df.columns), ["Second Dose Administered", "Second Dose"])
    male_col = resolve_column(list(df.columns), ["Male (Doses Administered)", "Male(Individuals Vaccinated)", "Male"])
    female_col = resolve_column(list(df.columns), ["Female (Doses Administered)", "Female(Individuals Vaccinated)", "Female"])

    df[date_col] = pd.to_datetime(df[date_col])

    def last_non_null(series: pd.Series):
        valid = series.dropna()
        if valid.empty:
            return pd.NA
        return valid.iloc[-1]

    ordered = df.sort_values(date_col)
    latest = (
        ordered.groupby(state_col, as_index=False)
        .agg(
            {
                first_col: last_non_null,
                second_col: last_non_null,
                male_col: last_non_null,
                female_col: last_non_null,
            }
        )
        .rename(
            columns={
                state_col: "State",
                first_col: "First Dose Administered",
                second_col: "Second Dose Administered",
                male_col: "Male Vaccinated",
                female_col: "Female Vaccinated",
            }
        )
    )

    latest = latest[latest["State"].str.lower() != "india"].reset_index(drop=True)

    for column in ["First Dose Administered", "Second Dose Administered", "Male Vaccinated", "Female Vaccinated"]:
        latest[column] = pd.to_numeric(latest[column], errors="coerce")

    india_totals = latest[["First Dose Administered", "Second Dose Administered", "Male Vaccinated", "Female Vaccinated"]].sum()

    report_lines = []
    report_lines.append("COVID-19 Vaccination Analysis")
    report_lines.append("")
    report_lines.append(f"Rows: {len(df):,}")
    report_lines.append(f"States/UTs: {latest['State'].nunique():,}")
    report_lines.append(f"Date range: {df[date_col].min().date()} to {df[date_col].max().date()}")
    report_lines.append("")
    report_lines.append("All-India totals from latest state records:")
    report_lines.append(f"- First dose: {india_totals['First Dose Administered']:,.0f}")
    report_lines.append(f"- Second dose: {india_totals['Second Dose Administered']:,.0f}")
    report_lines.append(f"- Male vaccinated: {india_totals['Male Vaccinated']:,.0f}")
    report_lines.append(f"- Female vaccinated: {india_totals['Female Vaccinated']:,.0f}")
    report_lines.append("")
    report_lines.append("State-wise latest values:")
    report_lines.append(latest.sort_values("First Dose Administered", ascending=False).to_csv(index=False))

    (OUT_DIR / "covid_vaccine_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

    print("Dataset description")
    print(f"- Rows: {len(df):,}")
    print(f"- Columns: {', '.join(df.columns)}")
    print(f"- States/UTs: {latest['State'].nunique():,}")
    print(f"- Date range: {df[date_col].min().date()} to {df[date_col].max().date()}")
    print()
    print("All-India totals from latest state records")
    print(india_totals.to_string())
    print()
    print("Top 10 states by first dose")
    print(latest.sort_values("First Dose Administered", ascending=False).head(10).to_string(index=False))
    print()
    print("Top 10 states by second dose")
    print(latest.sort_values("Second Dose Administered", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
