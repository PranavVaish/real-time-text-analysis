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
import sys

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# ── Environment ───────────────────────────────────────────────────────────────
# Add project root to sys.path so 'from src import ...' works when running via streamlit
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src import config
config.validate()

DB_PATH   = config.SQLITE_DB_PATH
REFRESH_INTERVAL_SECONDS = 5

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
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
            "SELECT id, raw_text as text, sentiment_label as sentiment, created_at FROM sentiment_results ORDER BY created_at DESC;",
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
    counts = {"positive": 0, "neutral": 0, "negative": 0}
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
    col2.metric("Positive 😊",     counts["positive"])
    col3.metric("Neutral 😐",      counts["neutral"])
    col4.metric("Negative 😞",     counts["negative"])

    st.divider()

    # ── Chart + Table side by side ────────────────────────────────────────────
    left, right = st.columns([1, 2])

    with left:
        st.subheader("Sentiment Distribution")
        chart_df = pd.DataFrame({
            "Sentiment": [k.title() for k in counts.keys()],
            "Count":     list(counts.values()),
        }).set_index("Sentiment")
        st.bar_chart(chart_df, color=["#4CAF50"])

    with right:
        st.subheader("Live Feedback Stream")
        
        # Continuous message stream container
        stream_container = st.container(height=400)
        
        # Get the latest 20 messages for the stream
        display_df = df[["created_at", "sentiment", "text"]].head(20).copy()
        
        with stream_container:
            for _, row in display_df.iterrows():
                # Format timestamp
                ts = str(row["created_at"])[:19].replace("T", " ")
                
                # Determine emoji and color based on sentiment
                sentiment = row["sentiment"].lower()
                if sentiment == "positive":
                    icon, color = "🟢", "green"
                elif sentiment == "negative":
                    icon, color = "🔴", "red"
                else:
                    icon, color = "🟡", "orange"
                    
                # Display each message as a chat/log entry
                st.markdown(f"""
                <div style='padding: 10px; border-radius: 5px; margin-bottom: 10px; border-left: 5px solid {color}; background-color: rgba(255,255,255,0.05);'>
                    <div style='font-size: 0.8em; color: gray;'>
                        {icon} <b>{sentiment.upper()}</b> &nbsp;•&nbsp; {ts}
                    </div>
                    <div style='margin-top: 5px;'>{row["text"]}</div>
                </div>
                """, unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    st.title("📊 Real-Time Sentiment Dashboard")
    st.caption(f"Source: {DB_PATH}")

    df = load_data()

    # Sidebar controls
    with st.sidebar:
        st.header("Dashboard Controls")
        auto_refresh = st.toggle("Auto-Refresh", value=True)
        refresh_rate = st.slider("Refresh Interval (seconds)", min_value=1, max_value=60, value=REFRESH_INTERVAL_SECONDS)
        
        if st.button("🔄 Refresh Now", use_container_width=True):
            st.rerun()

        if df is not None:
            st.divider()
            st.subheader("Data Export")
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Data (CSV)",
                data=csv,
                file_name="sentiment_feedback_logs.csv",
                mime="text/csv",
                use_container_width=True,
            )

    if df is None:
        st.info(
            "No predictions found yet. "
            "Start the producer and consumer to begin streaming feedback.",
            icon="ℹ️",
        )
        logger.info("Dashboard rendered with empty state.")
    else:
        render(df)

    # ── Info Section ──────────────────────────────────────────────────────────
    st.divider()
    with st.expander("ℹ️ About this Dashboard & Metrics"):
        st.markdown("""
        ### 🧠 How it Works
        This dashboard is powered by a **Real-Time Kappa Architecture Pipeline**. 
        1. **Producer:** Raw customer feedback is streamed live into an Apache Kafka topic.
        2. **Consumer:** A fine-tuned **`roberta-base`** deep learning transformer (running on GPU) intercepts the stream, calculates the sentiment in milliseconds, and logs the result.
        3. **Dashboard:** Streamlit visualizes the results live from the database.

        ### 📊 Understanding the Metrics
        * **Total Messages:** The absolute volume of feedback processed during the current streaming session. 
          * *Example:* If a new product feature launched 10 minutes ago and total messages spike from 100 to 5,000, it indicates high immediate customer engagement.
        * **Sentiment Distribution:** A macro-level view of overall customer satisfaction. 
          * *Example:* A sudden jump in the red (Negative) bar might indicate a website crash, payment gateway failure, or a bug in a recent deployment, alerting the engineering team to investigate immediately.
        * **Live Feedback Stream:** A real-time log of individual user reviews, instantly categorized by our AI. Unlike simple keyword matching, the Deep Learning model understands complex context and nuances.
          * *Example of Sarcasm (Negative):* "Great, another update that breaks my workflow." (A basic model sees "Great" and marks Positive. Our model understands the negative context).
          * *Example of Double Negative (Positive):* "I can't complain, it's not bad at all." (Properly classified as Positive/Neutral rather than Negative).
        
        *Built using Python, Apache Kafka, HuggingFace Transformers, and Streamlit.*
        """)

    # ── Auto-refresh ──────────────────────────────────────────────────────────
    if auto_refresh:
        time.sleep(refresh_rate)
        st.rerun()

if __name__ == "__main__":
    main()