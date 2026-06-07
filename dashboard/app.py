from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


LOG_DIR = Path("logs")


def find_latest_log_file(log_dir: Path = LOG_DIR) -> Path | None:
    log_files = sorted(
        log_dir.glob("run_*.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not log_files:
        return None

    return log_files[0]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return events


def flatten_agent_step(event: dict[str, Any]) -> dict[str, Any]:
    telemetry = event.get("telemetry", {})
    perception = event.get("perception", {})
    reasoning = event.get("reasoning", {})
    latest_reasoning = event.get("latest_reasoning", {})
    raw_state = event.get("raw_state", {})
    state = event.get("state", {})
    arbitration = state.get("arbitration", {})
    command = event.get("command", {})
    frame_info = event.get("frame_info", {})

    return {
        "step": telemetry.get("step"),
        "scenario": telemetry.get("scenario"),
        "speed": telemetry.get("speed"),
        "cue": perception.get("cue"),
        "perception_confidence": perception.get("confidence"),
        "reasoning_submitted": reasoning.get("submitted", reasoning.get("called")),
        "reasoning_available": latest_reasoning.get("available"),
        "reasoning_action": latest_reasoning.get("action"),
        "reasoning_confidence": latest_reasoning.get("confidence"),
        "reasoning_source": latest_reasoning.get("source"),
        "reasoning_frame_id": latest_reasoning.get("frame_id"),
        "reasoning_text": latest_reasoning.get("reason"),
        "raw_state": raw_state.get("state"),
        "final_state": state.get("state"),
        "reasoning_used": arbitration.get("used_reasoning"),
        "arbitration_reason": arbitration.get("reason"),
        "reasoning_age_steps": arbitration.get("reasoning_age_steps"),
        "throttle": command.get("throttle"),
        "steering": command.get("steering"),
        "brake": command.get("brake"),
        "frame_path": frame_info.get("frame_path"),
    }


def build_agent_steps_dataframe(events: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [
        flatten_agent_step(event)
        for event in events
        if event.get("event_type") == "agent_step"
    ]

    return pd.DataFrame(rows)


def build_mission_events_dataframe(events: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []

    for event in events:
        if event.get("event_type") != "mission_stopped":
            continue

        mission_status = event.get("mission_status", {})

        rows.append(
            {
                "active": mission_status.get("active"),
                "completed": mission_status.get("completed"),
                "failed": mission_status.get("failed"),
                "reason": mission_status.get("reason"),
            }
        )

    return pd.DataFrame(rows)


def show_metric_cards(df: pd.DataFrame) -> None:
    total_steps = len(df)

    reasoning_submitted = int(df["reasoning_submitted"].fillna(False).sum()) if total_steps else 0
    reasoning_used = int(df["reasoning_used"].fillna(False).sum()) if total_steps else 0

    unique_final_states = (
        int(df["final_state"].nunique())
        if total_steps and "final_state" in df
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Agent steps", total_steps)
    col2.metric("Reasoning submitted", reasoning_submitted)
    col3.metric("Reasoning used", reasoning_used)
    col4.metric("Final states", unique_final_states)


def show_state_summary(df: pd.DataFrame) -> None:
    st.subheader("State Summary")

    if df.empty:
        st.info("No agent steps found.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Raw State Counts**")
        raw_counts = (
            df["raw_state"]
            .fillna("unknown")
            .value_counts()
            .reset_index()
        )
        raw_counts.columns = ["raw_state", "count"]
        st.dataframe(raw_counts, use_container_width=True)

    with col2:
        st.markdown("**Final State Counts**")
        final_counts = (
            df["final_state"]
            .fillna("unknown")
            .value_counts()
            .reset_index()
        )
        final_counts.columns = ["final_state", "count"]
        st.dataframe(final_counts, use_container_width=True)


def show_reasoning_summary(df: pd.DataFrame) -> None:
    st.subheader("Reasoning and Arbitration Summary")

    if df.empty:
        st.info("No reasoning data found.")
        return

    summary_cols = [
        "step",
        "scenario",
        "cue",
        "raw_state",
        "final_state",
        "reasoning_submitted",
        "reasoning_used",
        "arbitration_reason",
        "reasoning_action",
        "reasoning_confidence",
        "reasoning_frame_id",
        "reasoning_age_steps",
        "reasoning_text",
    ]

    available_cols = [col for col in summary_cols if col in df.columns]

    st.dataframe(
        df[available_cols],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Arbitration Reason Counts**")
    reason_counts = (
        df["arbitration_reason"]
        .fillna("unknown")
        .value_counts()
        .reset_index()
    )
    reason_counts.columns = ["arbitration_reason", "count"]

    st.dataframe(
        reason_counts,
        use_container_width=True,
        hide_index=True,
    )


def show_command_summary(df: pd.DataFrame) -> None:
    st.subheader("Command Summary")

    if df.empty:
        st.info("No command data found.")
        return

    command_cols = [
        "step",
        "final_state",
        "throttle",
        "steering",
        "brake",
    ]

    available_cols = [col for col in command_cols if col in df.columns]

    st.dataframe(
        df[available_cols],
        use_container_width=True,
        hide_index=True,
    )

    chart_cols = ["throttle", "steering", "brake"]

    if all(col in df.columns for col in chart_cols):
        st.line_chart(
            df.set_index("step")[chart_cols],
        )


def show_frame_viewer(df: pd.DataFrame) -> None:
    st.subheader("Frame Viewer")

    if df.empty or "frame_path" not in df.columns:
        st.info("No frame paths found.")
        return

    valid_df = df.dropna(subset=["frame_path"])

    if valid_df.empty:
        st.info("No saved frames available.")
        return

    min_step = int(valid_df["step"].min())
    max_step = int(valid_df["step"].max())

    selected_step = st.slider(
        "Select step",
        min_value=min_step,
        max_value=max_step,
        value=min_step,
    )

    selected_rows = valid_df[valid_df["step"] == selected_step]

    if selected_rows.empty:
        st.info("No frame found for selected step.")
        return

    row = selected_rows.iloc[0]
    frame_path = Path(str(row["frame_path"]))

    col1, col2 = st.columns([2, 1])

    with col1:
        if frame_path.exists():
            st.image(str(frame_path), caption=f"Frame at step {selected_step}")
        else:
            st.warning(f"Frame file not found: {frame_path}")

    with col2:
        st.markdown("**Decision at selected frame**")
        st.write(
            {
                "step": row.get("step"),
                "scenario": row.get("scenario"),
                "cue": row.get("cue"),
                "raw_state": row.get("raw_state"),
                "final_state": row.get("final_state"),
                "reasoning_used": row.get("reasoning_used"),
                "arbitration_reason": row.get("arbitration_reason"),
                "reasoning_action": row.get("reasoning_action"),
                "reasoning_confidence": row.get("reasoning_confidence"),
                "reasoning_frame_id": row.get("reasoning_frame_id"),
                "reasoning_age_steps": row.get("reasoning_age_steps"),
                "command": {
                    "throttle": row.get("throttle"),
                    "steering": row.get("steering"),
                    "brake": row.get("brake"),
                },
            }
        )


def main() -> None:
    st.set_page_config(
        page_title="Autonomy Agent Dashboard",
        layout="wide",
    )

    st.title("Autonomy Agent Dashboard")

    latest_log_file = find_latest_log_file()

    if latest_log_file is None:
        st.warning("No log files found. Run the agent first.")
        return

    st.caption(f"Loaded log file: `{latest_log_file}`")

    events = load_jsonl(latest_log_file)

    agent_df = build_agent_steps_dataframe(events)
    mission_df = build_mission_events_dataframe(events)

    show_metric_cards(agent_df)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Mission",
            "States",
            "Reasoning",
            "Commands",
            "Frames",
        ]
    )

    with tab1:
        st.subheader("Mission Events")

        if mission_df.empty:
            st.info("No mission stop event found yet.")
        else:
            st.dataframe(
                mission_df,
                use_container_width=True,
                hide_index=True,
            )

        st.subheader("All Agent Steps")
        st.dataframe(
            agent_df,
            use_container_width=True,
            hide_index=True,
        )

    with tab2:
        show_state_summary(agent_df)

    with tab3:
        show_reasoning_summary(agent_df)

    with tab4:
        show_command_summary(agent_df)

    with tab5:
        show_frame_viewer(agent_df)


if __name__ == "__main__":
    main()