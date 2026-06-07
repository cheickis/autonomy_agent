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

mission_columns = ["timestamp", "event_type", "mission_status"]
available_mission_columns = [col for col in mission_columns if col in df.columns]

if available_mission_columns:
    st.dataframe(
        df[available_mission_columns],
        use_container_width=True,
    )
else:
    st.info("No mission event data available.")

agent_steps = df[df["event_type"] == "agent_step"].copy()

if agent_steps.empty:
    st.warning("No agent_step events found.")
    st.stop()

rows = []

for _, row in agent_steps.iterrows():
    frame_info = row.get("frame_info", {}) or {}
    telemetry = row.get("telemetry", {}) or {}
    perception = row.get("perception", {}) or {}
    reasoning = row.get("reasoning", {}) or {}
    state = row.get("state", {}) or {}
    command = row.get("command", {}) or {}

    reasoning_result = reasoning.get("result") or {}

    rows.append(
        {
            "timestamp": row.get("timestamp"),
            "frame_id": frame_info.get("frame_id"),
            "frame_path": frame_info.get("frame_path"),
            "step": telemetry.get("step"),
            "scenario": telemetry.get("scenario"),
            "cue": perception.get("cue"),
            "perception_confidence": perception.get("confidence"),
            "reasoning_called": reasoning.get("called", False),
            "reasoning_action": reasoning_result.get("action"),
            "reasoning_confidence": reasoning_result.get("confidence"),
            "reasoning_reason": reasoning_result.get("reason"),
            "state": state.get("state"),
            "throttle": command.get("throttle"),
            "steering": command.get("steering"),
            "brake": command.get("brake"),
        }
    )

step_df = pd.DataFrame(rows)

st.subheader("Agent Steps")
st.dataframe(step_df, use_container_width=True)

st.subheader("Reasoning Summary")

if "reasoning_called" in step_df.columns:
    reasoning_mask = step_df["reasoning_called"].fillna(False)
    reasoning_count = int(reasoning_mask.sum())
else:
    reasoning_mask = pd.Series([False] * len(step_df))
    reasoning_count = 0

total_steps = len(step_df)

st.write(f"Reasoner called {reasoning_count} times out of {total_steps} agent steps.")

if reasoning_count > 0:
    reasoning_columns = [
        "timestamp",
        "step",
        "scenario",
        "cue",
        "perception_confidence",
        "reasoning_action",
        "reasoning_confidence",
        "reasoning_reason",
        "frame_path",
    ]

    available_reasoning_columns = [
        col for col in reasoning_columns if col in step_df.columns
    ]

    st.dataframe(
        step_df[reasoning_mask][available_reasoning_columns],
        use_container_width=True,
    )
else:
    st.info("Reasoner was not called in this run.")

st.subheader("Command Summary")

command_cols = ["throttle", "steering", "brake"]
available_command_cols = [col for col in command_cols if col in step_df.columns]

if available_command_cols:
    st.line_chart(step_df[available_command_cols])
else:
    st.info("No command data available in this run.")

st.subheader("State Counts")

if "state" in step_df.columns:
    st.bar_chart(step_df["state"].value_counts())
else:
    st.info("No state data available in this run.")

st.subheader("Frame Viewer")

if "frame_path" in step_df.columns:
    frame_paths = step_df["frame_path"].dropna().tolist()
else:
    frame_paths = []

if frame_paths:
    selected_frame = st.selectbox("Select a frame", frame_paths)
    st.image(selected_frame, caption=selected_frame, use_container_width=True)
else:
    st.info("No saved frames found in this run.")