from pathlib import Path

import pandas as pd
import streamlit as st


LOG_DIR = Path("logs")


def load_latest_log() -> pd.DataFrame:
    log_files = sorted(LOG_DIR.glob("run_*.jsonl"))

    if not log_files:
        return pd.DataFrame()

    latest_log = log_files[-1]
    df = pd.read_json(latest_log, lines=True)
    df["log_file"] = latest_log.name
    return df


st.set_page_config(page_title="Autonomy Agent Dashboard", layout="wide")

st.title("Autonomy Agent Dashboard")

df = load_latest_log()

if df.empty:
    st.warning("No log files found. Run the agent first.")
    st.stop()

st.caption(f"Loaded log: {df['log_file'].iloc[0]}")

st.subheader("Mission Events")
st.dataframe(
    df[["timestamp", "event_type", "mission_status"]],
    use_container_width=True,
)

agent_steps = df[df["event_type"] == "agent_step"].copy()

if agent_steps.empty:
    st.warning("No agent_step events found.")
    st.stop()

rows = []

for _, row in agent_steps.iterrows():
    telemetry = row.get("telemetry", {}) or {}
    perception = row.get("perception", {}) or {}
    state = row.get("state", {}) or {}
    command = row.get("command", {}) or {}
    frame_info = row.get("frame_info", {}) or {}

    rows.append(
        {
            "timestamp": row.get("timestamp"),
            "frame_id": frame_info.get("frame_id"),
            "frame_path": frame_info.get("frame_path"),
            "frame_source": frame_info.get("frame_source"),
            "step": telemetry.get("step"),
            "scenario": telemetry.get("scenario"),
            "cue": perception.get("cue"),
            "confidence": perception.get("confidence"),
            "state": state.get("state"),
            "throttle": command.get("throttle"),
            "steering": command.get("steering"),
            "brake": command.get("brake"),
           
        }
    )

step_df = pd.DataFrame(rows)

st.subheader("Agent Steps")
st.dataframe(step_df, use_container_width=True)

st.subheader("Command Summary")
st.line_chart(step_df[["throttle", "steering", "brake"]])

st.subheader("State Counts")
st.bar_chart(step_df["state"].value_counts())