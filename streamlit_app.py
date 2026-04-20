from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/sudalairajkumar/covid19-in-india"
CSV_NAME = "covid_vaccine_statewise.csv"
BASE_DIR = Path(__file__).resolve().parent
LOCAL_CSV = BASE_DIR / CSV_NAME


st.set_page_config(
    page_title="COVID-19 Vaccine Statewise Analysis",
    page_icon="💉",
    layout="wide",
)

sns.set_theme(style="whitegrid", context="talk")


def resolve_column(columns: list[str], candidates: list[str]) -> str:
    normalized = {col.lower().replace(" ", "").replace("_", ""): col for col in columns}
    for candidate in candidates:
        key = candidate.lower().replace(" ", "").replace("_", "")
        if key in normalized:
            return normalized[key]
    raise KeyError(f"Could not find any of {candidates} in {columns}")


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    if LOCAL_CSV.exists():
        return pd.read_csv(LOCAL_CSV)

    request = Request(DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request) as response:
        payload = response.read()

    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            with archive.open(CSV_NAME) as csv_file:
                return pd.read_csv(csv_file)

    return pd.read_csv(io.BytesIO(payload))


@st.cache_data(show_spinner=False)
def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str, str, str, str, str]:
    state_col = resolve_column(list(df.columns), ["State"])
    date_col = resolve_column(list(df.columns), ["Updated On", "Date"])
    first_col = resolve_column(list(df.columns), ["First Dose Administered", "First Dose"])
    second_col = resolve_column(list(df.columns), ["Second Dose Administered", "Second Dose"])
    male_col = resolve_column(list(df.columns), ["Male (Doses Administered)", "Male(Individuals Vaccinated)", "Male"])
    female_col = resolve_column(list(df.columns), ["Female (Doses Administered)", "Female(Individuals Vaccinated)", "Female"])

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)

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
                first_col: "First Dose",
                second_col: "Second Dose",
                male_col: "Male",
                female_col: "Female",
            }
        )
    )

    latest = latest[latest["State"].str.lower() != "india"].reset_index(drop=True)

    for column in ["First Dose", "Second Dose", "Male", "Female"]:
        latest[column] = pd.to_numeric(latest[column], errors="coerce")

    india_totals = latest[["First Dose", "Second Dose", "Male", "Female"]].sum()
    return df, latest, date_col, first_col, second_col, male_col, female_col


def make_trend_chart(df: pd.DataFrame, date_col: str, first_col: str, second_col: str) -> plt.Figure:
    india_series = df[df["State"].str.lower() == "india"].copy()
    india_series[date_col] = pd.to_datetime(india_series[date_col], errors="coerce", dayfirst=True)
    india_series[first_col] = pd.to_numeric(india_series[first_col], errors="coerce")
    india_series[second_col] = pd.to_numeric(india_series[second_col], errors="coerce")
    trend = india_series[[date_col, first_col, second_col]].dropna(subset=[date_col]).sort_values(date_col)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(trend[date_col], trend[first_col], label="First Dose", linewidth=2.5, color="#1f77b4")
    ax.plot(trend[date_col], trend[second_col], label="Second Dose", linewidth=2.5, color="#ff7f0e")
    ax.set_title("India Vaccination Trend Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Doses Administered")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def make_top_state_chart(latest: pd.DataFrame, column: str, title: str, color_palette: str) -> plt.Figure:
    top = latest.sort_values(column, ascending=False).head(10)
    colors = sns.color_palette(color_palette, n_colors=len(top))

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["State"], top[column], color=colors)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("State / UT")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def make_relationship_chart(latest: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.scatterplot(
        data=latest,
        x="First Dose",
        y="Second Dose",
        size="Male",
        hue="Female",
        palette="viridis",
        sizes=(30, 300),
        legend="brief",
        ax=axes[0],
    )
    axes[0].set_title("First Dose vs Second Dose by State")
    axes[0].set_xlabel("First Dose Administered")
    axes[0].set_ylabel("Second Dose Administered")

    sns.histplot(latest["First Dose"].dropna(), bins=15, kde=True, color="#4c78a8", ax=axes[1])
    axes[1].set_title("Distribution of First Dose Counts")
    axes[1].set_xlabel("First Dose Administered")
    axes[1].set_ylabel("Frequency")

    fig.tight_layout()
    return fig


def make_gender_chart(india_totals: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 5))
    gender_totals = pd.Series({"Male": india_totals["Male"], "Female": india_totals["Female"]})
    ax.bar(gender_totals.index, gender_totals.values, color=["#2a9d8f", "#e76f51"])
    ax.set_title("Total Male vs Female Vaccinated")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Vaccinated Count")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


st.title("COVID-19 Vaccine Statewise Analysis")
st.caption("Streamlit dashboard for vaccine progress across Indian states and union territories.")

try:
    raw_df = load_dataset()
    raw_df.columns = [col.strip() for col in raw_df.columns]
    df, latest_states, date_col, first_col, second_col, male_col, female_col = prepare_data(raw_df)
except Exception as error:
    st.error(f"Failed to load dataset: {error}")
    st.stop()

india_totals = latest_states[["First Dose", "Second Dose", "Male", "Female"]].sum()

st.markdown("### Dataset Overview")
overview_cols = st.columns(4)
overview_cols[0].metric("Rows", f"{len(df):,}")
overview_cols[1].metric("States / UTs", f"{len(latest_states):,}")
overview_cols[2].metric("First Dose", f"{india_totals['First Dose']:,.0f}")
overview_cols[3].metric("Second Dose", f"{india_totals['Second Dose']:,.0f}")

st.write(
    f"Date range: {df[date_col].min().date()} to {df[date_col].max().date()}"
)

with st.expander("Show dataset columns and sample rows", expanded=False):
    st.write(list(df.columns))
    st.dataframe(df.head(10), use_container_width=True)

st.markdown("### Trend Over Time")
st.pyplot(make_trend_chart(df, date_col, first_col, second_col), clear_figure=True)

st.markdown("### State-wise Comparison")
left, right = st.columns(2)
with left:
    st.pyplot(make_top_state_chart(latest_states, "First Dose", "Top 10 States by First Dose", "Blues_r"), clear_figure=True)
with right:
    st.pyplot(make_top_state_chart(latest_states, "Second Dose", "Top 10 States by Second Dose", "Oranges_r"), clear_figure=True)

st.markdown("### Relationship and Distribution")
st.pyplot(make_relationship_chart(latest_states), clear_figure=True)

st.markdown("### Gender Comparison")
st.pyplot(make_gender_chart(india_totals), clear_figure=True)

st.markdown("### State-wise Table")
table = latest_states.sort_values("First Dose", ascending=False).reset_index(drop=True)
st.dataframe(table, use_container_width=True, height=420)

csv_bytes = table.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download state-wise vaccination table",
    data=csv_bytes,
    file_name="covid_vaccine_statewise_summary.csv",
    mime="text/csv",
)

st.markdown("### Key Takeaways")
st.write(
    f"Uttar Pradesh leads first-dose administration, while Maharashtra leads second-dose administration. "
    f"The dataset is cumulative and state-wise totals are derived from the latest non-null record per state/UT."
)