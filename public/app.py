from pathlib import Path
import io
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="F1 Clash Analytics",
    page_icon="🏎️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed" / "extracted"

REVIEW_FILE = DATA_DIR / "final_numeric_review.csv"
DRIVER_FILE = DATA_DIR / "driver_name_candidates.csv"

WEIGHTS = {
    "Qualifying": 5,
    "Overtaking": 4,
    "Race Start": 3,
    "Defending": 2,
    "Tyre Management": 1,
}


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data():

    review = pd.read_csv(REVIEW_FILE)
    drivers = pd.read_csv(DRIVER_FILE)

    # Create a common six-digit screenshot identifier.
    drivers["screenshot_id"] = (
        drivers["screenshot"]
        .astype(str)
        .str.findall(r"(\d{6})")
        .str[-1]
    )

    review["screenshot_id"] = (
        review["screenshot"]
        .astype(str)
        .str.extract(r"(\d{6})")
    )

    # Join driver identification to performance data.
    data = review.merge(
        drivers[
            [
                "screenshot_id",
                "selected_driver",
                "selected_status",
            ]
        ],
        on="screenshot_id",
        how="left",
        validate="many_to_one",
    )

    # Convert calculated ratings to numeric values.
    rating_columns = [
        "left_calculated_selected_rating",
        "right_calculated_selected_rating",
    ]

    for column in rating_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    # Only use records where both independent calculations agree.
    data["reconciled_rating"] = data[
        "left_calculated_selected_rating"
    ]

    data["rating_difference"] = (
        data["left_calculated_selected_rating"]
        - data["right_calculated_selected_rating"]
    )

    data["is_reconciled"] = (
        data["rating_difference"].abs() < 0.000001
    )

    # Extract a clean screenshot number.
    data["screenshot_number"] = data["screenshot_id"]

    # Apply attribute weights.
    data["weight"] = data["attribute"].map(WEIGHTS)

    data["weighted_rating"] = (
        data["reconciled_rating"] * data["weight"]
    )

    return data


try:
    data = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

if data["selected_driver"].isna().any():
    st.error("Some performance records have no matching driver.")
    st.stop()

if data["reconciled_rating"].isna().any():
    st.error("Some calculated ratings are missing.")
    st.stop()

if not data["is_reconciled"].all():
    st.error("Some performance ratings failed reconciliation.")
    st.stop()

if data["weight"].isna().any():
    st.error("An attribute is missing its assigned weight.")
    st.stop()


# --------------------------------------------------
# SCREENSHOT-LEVEL PERFORMANCE
# --------------------------------------------------

screenshot_scores = data.pivot_table(
    index=[
        "screenshot_id",
        "selected_driver",
        "selected_status",
    ],
    columns="attribute",
    values="reconciled_rating",
    aggfunc="first",
).reset_index()

# Ensure all five attributes exist.
for attribute in WEIGHTS:
    if attribute not in screenshot_scores.columns:
        screenshot_scores[attribute] = pd.NA

screenshot_scores["weighted_score"] = sum(
    screenshot_scores[attribute] * weight
    for attribute, weight in WEIGHTS.items()
) / sum(WEIGHTS.values())

# Calculate average observed performance per driver.
rankings = (
    screenshot_scores
    .groupby("selected_driver")
    .agg(
        observations=("screenshot_id", "nunique"),
        average_weighted_rating=("weighted_score", "mean"),
        **{
            f"avg_{attribute.lower().replace(' ', '_')}": (
                attribute,
                "mean",
            )
            for attribute in WEIGHTS
        },
    )
    .reset_index()
    .sort_values(
        "average_weighted_rating",
        ascending=False,
    )
)

rankings.insert(
    0,
    "rank",
    range(1, len(rankings) + 1),
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🏎️ F1 Clash Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Driver Rankings",
        "Driver Comparison",
        "Performance Analysis",
        "Data Quality",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Independent F1 Clash analytics project."
)

st.sidebar.caption(
    "Ratings represent observed screenshot data, "
    "not permanent driver attributes."
)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🏎️ F1 Clash Analytics")

st.markdown(
    "An interactive exploration of driver performance, "
    "weighted ratings and data quality."
)

st.divider()


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Project Overview")

    total_screenshots = screenshot_scores["screenshot_id"].nunique()
    total_drivers = screenshot_scores["selected_driver"].nunique()
    total_observations = len(data)
    reconciled_count = int(data["is_reconciled"].sum())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Screenshots", total_screenshots)
    col2.metric("Drivers", total_drivers)
    col3.metric("Attribute Records", total_observations)
    col4.metric("Reconciled Records", reconciled_count)

    st.subheader("Performance Rankings")

    top_drivers = rankings.head(10)

    fig = px.bar(
        top_drivers.sort_values(
            "average_weighted_rating",
            ascending=True,
        ),
        x="average_weighted_rating",
        y="selected_driver",
        orientation="h",
        text_auto=".2f",
        labels={
            "average_weighted_rating": "Average weighted rating",
            "selected_driver": "Driver",
        },
        title="Top 10 Drivers by Average Observed Rating",
    )

    fig.update_layout(
        yaxis_title="",
        xaxis_title="Average weighted rating",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Rankings use the average weighted rating across "
        "available screenshot observations. Drivers with "
        "different numbers of observations should be "
        "interpreted accordingly."
    )

    st.subheader("Scoring Method")

    weights_df = pd.DataFrame(
        {
            "Attribute": list(WEIGHTS.keys()),
            "Weight": list(WEIGHTS.values()),
        }
    )

    st.dataframe(
        weights_df,
        hide_index=True,
        use_container_width=True,
    )

    st.latex(
        r"\text{Weighted Rating} = "
        r"\frac{5Q+4O+3R+2D+T}{15}"
    )


# --------------------------------------------------
# DRIVER RANKINGS
# --------------------------------------------------

elif page == "Driver Rankings":

    st.header("Driver Rankings")

    st.write(
        "Explore average observed weighted ratings "
        "for each selected driver."
    )

    minimum_observations = st.slider(
        "Minimum screenshot observations",
        min_value=1,
        max_value=max(
            1,
            int(rankings["observations"].max()),
        ),
        value=1,
    )

    filtered_rankings = rankings[
        rankings["observations"] >= minimum_observations
    ].copy()

    filtered_rankings["rank"] = range(
        1,
        len(filtered_rankings) + 1,
    )

    st.dataframe(
        filtered_rankings[
            [
                "rank",
                "selected_driver",
                "observations",
                "average_weighted_rating",
            ]
        ].rename(
            columns={
                "rank": "Rank",
                "selected_driver": "Driver",
                "observations": "Observations",
                "average_weighted_rating": "Average Weighted Rating",
            }
        ).round(2),
        hide_index=True,
        use_container_width=True,
    )

    fig = px.bar(
        filtered_rankings.sort_values(
            "average_weighted_rating"
        ),
        x="average_weighted_rating",
        y="selected_driver",
        orientation="h",
        labels={
            "average_weighted_rating": "Average weighted rating",
            "selected_driver": "Driver",
        },
        title="Driver Performance Ranking",
    )

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# DRIVER COMPARISON
# --------------------------------------------------

elif page == "Driver Comparison":

    st.header("Driver Comparison")

    available_drivers = sorted(
        rankings["selected_driver"].unique()
    )

    if len(available_drivers) < 2:
        st.warning("At least two drivers are required.")
        st.stop()

    col1, col2 = st.columns(2)

    driver_a = col1.selectbox(
        "First driver",
        available_drivers,
        index=0,
    )

    driver_b = col2.selectbox(
        "Second driver",
        available_drivers,
        index=1,
    )

    if driver_a == driver_b:
        st.warning("Please select two different drivers.")

    else:

        comparison = screenshot_scores[
            screenshot_scores["selected_driver"].isin(
                [driver_a, driver_b]
            )
        ]

        comparison = (
            comparison
            .groupby("selected_driver")[list(WEIGHTS)]
            .mean()
        )

        radar = go.Figure()

        for driver in [driver_a, driver_b]:

            values = comparison.loc[driver].tolist()

            radar.add_trace(
                go.Scatterpolar(
                    r=values + [values[0]],
                    theta=list(WEIGHTS) + [list(WEIGHTS)[0]],
                    fill="toself",
                    name=driver,
                )
            )

        radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                )
            ),
            title="Average Attribute Performance",
        )

        st.plotly_chart(
            radar,
            use_container_width=True,
        )

        st.subheader("Attribute Comparison")

        comparison_table = comparison.T.reset_index()

        comparison_table.columns = [
            "Attribute",
            driver_a,
            driver_b,
        ]

        st.dataframe(
            comparison_table.round(2),
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "Comparison uses average observed attribute ratings "
            "for each selected driver."
        )


# --------------------------------------------------
# PERFORMANCE ANALYSIS
# --------------------------------------------------

elif page == "Performance Analysis":

    st.header("Performance Analysis")

    driver = st.selectbox(
        "Select a driver",
        sorted(screenshot_scores["selected_driver"].unique()),
    )

    driver_data = screenshot_scores[
        screenshot_scores["selected_driver"] == driver
    ]

    attribute_averages = (
        driver_data[list(WEIGHTS)]
        .mean()
        .reset_index()
    )

    attribute_averages.columns = [
        "Attribute",
        "Average Rating",
    ]

    fig = px.bar(
        attribute_averages,
        x="Attribute",
        y="Average Rating",
        text_auto=".2f",
        title=f"{driver} — Average Attribute Ratings",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.subheader("Observed Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Screenshots",
        len(driver_data),
    )

    col2.metric(
        "Average Weighted Rating",
        f"{driver_data['weighted_score'].mean():.2f}",
    )

    col3.metric(
        "Highest Attribute",
        attribute_averages.loc[
            attribute_averages["Average Rating"].idxmax(),
            "Attribute",
        ],
    )

    st.dataframe(
        attribute_averages.round(2),
        hide_index=True,
        use_container_width=True,
    )


# --------------------------------------------------
# DATA QUALITY
# --------------------------------------------------

elif page == "Data Quality":

    st.header("Data Quality & Verification")

    st.write(
        "The project uses independent comparison calculations "
        "to validate reconstructed driver ratings."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Performance Records",
        len(data),
    )

    col2.metric(
        "Reconciled Records",
        int(data["is_reconciled"].sum()),
    )

    col3.metric(
        "Unmatched Driver Records",
        int(data["selected_driver"].isna().sum()),
    )

    st.subheader("Driver Identification Status")

    status_counts = (
        data[
            [
                "screenshot_id",
                "selected_driver",
                "selected_status",
            ]
        ]
        .drop_duplicates()
        ["selected_status"]
        .value_counts()
        .reset_index()
    )

    status_counts.columns = [
        "Identification Status",
        "Screenshot Count",
    ]

    fig = px.pie(
        status_counts,
        names="Identification Status",
        values="Screenshot Count",
        title="Driver Identification Confidence",
        hole=0.4,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.subheader("Identification Status Definitions")

    st.markdown(
        """
        - **USER_CONFIRMED:** Manually verified driver identification.
        - **OCR_MATCH:** Driver identified through OCR matching.
        - **ROSTER_INFERENCE_REVIEW:** Driver inferred from roster
          information and requiring further review.
        """
    )

    st.subheader("Reconciliation Results")

    reconciliation = (
        data.groupby("attribute")
        .agg(
            Records=("screenshot_id", "count"),
            Reconciled=("is_reconciled", "sum"),
        )
        .reset_index()
    )

    reconciliation["Reconciliation Rate"] = (
        reconciliation["Reconciled"]
        / reconciliation["Records"]
        * 100
    )

    st.dataframe(
        reconciliation.round(2),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Screenshot-Level Driver Records")

    st.dataframe(
        data[
            [
                "screenshot_id",
                "selected_driver",
                "selected_status",
            ]
        ].drop_duplicates().sort_values("screenshot_id"),
        hide_index=True,
        use_container_width=True,
    )


# --------------------------------------------------
# DOWNLOADS
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.subheader("Export Data")

csv_data = data.to_csv(index=False).encode("utf-8")

st.sidebar.download_button(
    "Download Performance Data (CSV)",
    data=csv_data,
    file_name="f1_clash_performance_data.csv",
    mime="text/csv",
)

excel_buffer = io.BytesIO()

with pd.ExcelWriter(
    excel_buffer,
    engine="openpyxl",
) as writer:

    rankings.to_excel(
        writer,
        sheet_name="Driver Rankings",
        index=False,
    )

    screenshot_scores.to_excel(
        writer,
        sheet_name="Screenshot Ratings",
        index=False,
    )

    data.to_excel(
        writer,
        sheet_name="Performance Data",
        index=False,
    )

st.sidebar.download_button(
    "Download Analytics (Excel)",
    data=excel_buffer.getvalue(),
    file_name="f1_clash_analytics.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "F1 Clash Analytics | Independent fan-made analytics project | "
    "Performance rankings reflect the available observations."
)