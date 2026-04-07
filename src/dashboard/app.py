"""
src/dashboard/app.py
--------------------
Streamlit dashboard for real-time sentiment monitoring.
Responsibilities: read SQLite → display metrics, chart, table → auto-refresh.
Read-only. No Kafka or ML logic.
"""

import logging
import os
import sqlite3
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# ── Environment ───────────────────────────────────────────────────────────────
load_dotenv()

DB_PATH   = os.getenv("DB_PATH", "sentiment.db")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
REFRESH_INTERVAL_SECONDS = 5

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("dashboard")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Real-Time Sentiment Dashboard",
    page_icon="📊",
    layout="wide",
)

# ── Data loader ───────────────────────────────────────────────────────────────
def load_data() -> pd.DataFrame | None:
    """
    Read all predictions from SQLite.
    Returns a DataFrame or None if the DB is missing / table is empty.
    """
    if not os.path.exists(DB_PATH):
        logger.warning("Database file not found at %s", DB_PATH)
        return None
    try:
        conn = sqlite3.connect(DB_PATH)
        df   = pd.read_sql_query(
            "SELECT id, text, sentiment, timestamp FROM predictions ORDER BY timestamp DESC;",
            conn,
        )
        conn.close()
        logger.info("Loaded %d rows from database.", len(df))
        return df if not df.empty else None
    except sqlite3.Error as exc:
        logger.error("Database read error: %s", exc)
        return None


# ── Sentiment counts ──────────────────────────────────────────────────────────
def get_sentiment_counts(df: pd.DataFrame) -> dict:
    counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    for label in counts:
        counts[label] = int((df["sentiment"] == label).sum())
    return counts


# ── UI ────────────────────────────────────────────────────────────────────────
def render(df: pd.DataFrame) -> None:
    """Render all dashboard components from a valid DataFrame."""

    counts = get_sentiment_counts(df)
    total  = len(df)

    # ── Metrics row ───────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Messages",  total)
    col2.metric("Positive 😊",     counts["Positive"])
    col3.metric("Neutral 😐",      counts["Neutral"])
    col4.metric("Negative 😞",     counts["Negative"])

    st.divider()

    # ── Chart + Table side by side ────────────────────────────────────────────
    left, right = st.columns([1, 2])

    with left:
        st.subheader("Sentiment Distribution")
        chart_df = pd.DataFrame({
            "Sentiment": list(counts.keys()),
            "Count":     list(counts.values()),
        }).set_index("Sentiment")
        st.bar_chart(chart_df, color=["#4CAF50"])

    with right:
        st.subheader("Last 10 Messages")
        display_df = df[["timestamp", "sentiment", "text"]].head(10).copy()
        display_df.columns = ["Timestamp", "Sentiment", "Feedback"]
        display_df["Timestamp"] = display_df["Timestamp"].str[:19].str.replace("T", " ")
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    st.title("📊 Real-Time Sentiment Dashboard")
    st.caption(f"Auto-refreshes every {REFRESH_INTERVAL_SECONDS} seconds · Source: {DB_PATH}")

    df = load_data()

    if df is None:
        st.info(
            "No predictions found yet. "
            "Start the producer and consumer to begin streaming feedback.",
            icon="ℹ️",
        )
        logger.info("Dashboard rendered with empty state.")
    else:
        render(df)

    # ── Auto-refresh ──────────────────────────────────────────────────────────
    time.sleep(REFRESH_INTERVAL_SECONDS)
    st.rerun()


if __name__ == "__main__":
    main()