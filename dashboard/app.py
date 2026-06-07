# dashboard/app.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


LOG_DIR = Path("logs")
FRAME_DIR = Path("logs/frames")


def find_latest_log_file(log_dir: Path = LOG_DIR) -> Path | None:
    if not log_dir.exists():
        return None

    log_files = sorted(
        log_dir.glob("run_*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not log_files:
        return None

    return log_files[0]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return rows


def get_nested(data: dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = data

    for part in path.split("."):
        if not isinstance(current, dict):
            return default

        current = current.get(part)

        if current is None:
            return default

    return current


def flatten_step(row: dict[str, Any]) -> dict[str, Any]:
    command = row.get("command", {}) or {}
    perception = row.get("perception", {}) or {}
    reasoning = row.get("reasoning", {}) or {}
    latest_reasoning = row.get("latest_reasoning", {}) or {}
    mission_status = row.get("mission_status", {}) or {}
    frame_info = row.get("frame_info", {}) or {}
    telemetry = row.get("telemetry", {}) or {}

    return {
        "timestamp": row.get("timestamp"),
        "event_type": row.get("event_type"),
        "step": telemetry.get("step"),
        "scenario": telemetry.get("scenario"),
        "cue": perception.get("cue"),
        "perception_confidence": perception.get("confidence"),
        "raw_state": row.get("raw_state"),
        "final_state": row.get("state"),
        "reasoning_submitted": reasoning.get("submitted"),
        "reasoning_used": row.get("reasoning_used"),
        "arbitration_reason": row.get("arbitration_reason"),
        "reasoning_action": latest_reasoning.get("action"),
        "reasoning_confidence": latest_reasoning.get("confidence"),
        "reasoning_available": latest_reasoning.get("available"),
        "reasoning_reason": latest_reasoning.get("reason"),
        "reasoning_source": latest_reasoning.get("source"),
        "reasoning_frame_id": latest_reasoning.get("frame_id"),
        "reasoning_age_steps": latest_reasoning.get("age_steps"),
        "throttle": command.get("throttle"),
        "steering": command.get("steering"),
        "brake": command.get("brake"),
        "frame_path": frame_info.get("path"),
        "mission_active": mission_status.get("active"),
        "mission_completed": mission_status.get("completed"),
        "mission_failed": mission_status.get("failed"),
        "mission_reason": mission_status.get("reason"),
    }


def build_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    step_rows = [
        flatten_step(row)
        for row in rows
        if row.get("event_type") in {"agent_step", "step", None}
    ]

    if not step_rows:
        return pd.DataFrame()

    df = pd.DataFrame(step_rows)

    if "step" in df.columns:
        df = df.sort_values("step", na_position="last")

    return df


def describe_decision(row: pd.Series) -> str:
    step = row.get("step", "unknown")
    raw_state = row.get("raw_state", "unknown")
    final_state = row.get("final_state", "unknown")
    cue = row.get("cue", "unknown")
    scenario = row.get("scenario", "unknown")
    reasoning_used = bool(row.get("reasoning_used", False))
    arbitration_reason = row.get("arbitration_reason", "unknown")

    reasoning_action = row.get("reasoning_action")
    reasoning_confidence = row.get("reasoning_confidence")
    reasoning_reason = row.get("reasoning_reason")
    reasoning_age = row.get("reasoning_age_steps")

    throttle = row.get("throttle")
    steering = row.get("steering")
    brake = row.get("brake")

    lines = [
        f"At step **{step}**, the mock scenario was **{scenario}** and the fast perception cue was **{cue}**.",
        f"The fast state machine proposed **{raw_state}**.",
    ]

    if reasoning_used:
        lines.append(
            f"The background reasoner proposed **{reasoning_action}** "
            f"with confidence **{reasoning_confidence}**."
        )

        if reasoning_age is not None:
            lines.append(f"The reasoning result age was **{reasoning_age} step(s)**.")

        if reasoning_reason:
            lines.append(f"Reasoning explanation: **{reasoning_reason}**.")

        lines.append(
            f"Arbitration accepted the reasoning result because: **{arbitration_reason}**."
        )
    else:
        lines.append(
            f"Reasoning was not used. Arbitration reason: **{arbitration_reason}**."
        )

    lines.append(f"The final selected state was **{final_state}**.")
    lines.append(
        f"The command sent was: throttle=`{throttle}`, steering=`{steering}`, brake=`{brake}`."
    )

    return "\n\n".join(lines)


def show_latest_metrics(df: pd.DataFrame) -> None:
    latest = df.iloc[-1]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Latest Step", latest.get("step", "N/A"))
    col2.metric("Scenario", str(latest.get("scenario", "N/A")))
    col3.metric("Final State", str(latest.get("final_state", "N/A")))
    col4.metric("Reasoning Used", str(latest.get("reasoning_used", False)))


def show_mission_tab(df: pd.DataFrame) -> None:
    st.subheader("Mission Overview")

    show_latest_metrics(df)

    st.divider()

    latest = df.iloc[-1]

    st.write("Mission status")

    mission_data = {
        "active": latest.get("mission_active"),
        "completed": latest.get("mission_completed"),
        "failed": latest.get("mission_failed"),
        "reason": latest.get("mission_reason"),
    }

    st.json(mission_data)

    st.write("Scenario timeline")

    timeline_cols = [
        "step",
        "scenario",
        "cue",
        "raw_state",
        "final_state",
        "reasoning_used",
        "arbitration_reason",
    ]

    st.dataframe(
        df[timeline_cols],
        use_container_width=True,
        hide_index=True,
    )


def show_states_tab(df: pd.DataFrame) -> None:
    st.subheader("State Transitions")

    cols = [
        "step",
        "scenario",
        "cue",
        "perception_confidence",
        "raw_state",
        "final_state",
        "reasoning_used",
        "arbitration_reason",
    ]

    st.dataframe(
        df[cols],
        use_container_width=True,
        hide_index=True,
    )

    st.write("Final state counts")
    st.bar_chart(df["final_state"].value_counts())


def show_reasoning_tab(df: pd.DataFrame) -> None:
    st.subheader("Reasoning and Arbitration")

    cols = [
        "step",
        "scenario",
        "cue",
        "reasoning_submitted",
        "reasoning_available",
        "reasoning_used",
        "reasoning_action",
        "reasoning_confidence",
        "reasoning_age_steps",
        "arbitration_reason",
        "reasoning_reason",
    ]

    available_cols = [col for col in cols if col in df.columns]

    st.dataframe(
        df[available_cols],
        use_container_width=True,
        hide_index=True,
    )

    st.write("Reasoning used over time")

    chart_df = df[["step", "reasoning_used"]].copy()
    chart_df["reasoning_used"] = chart_df["reasoning_used"].fillna(False).astype(int)
    chart_df = chart_df.set_index("step")

    st.line_chart(chart_df)


def show_commands_tab(df: pd.DataFrame) -> None:
    st.subheader("Commands")

    cols = [
        "step",
        "scenario",
        "final_state",
        "throttle",
        "steering",
        "brake",
    ]

    st.dataframe(
        df[cols],
        use_container_width=True,
        hide_index=True,
    )

    command_chart = df[["step", "throttle", "steering", "brake"]].copy()
    command_chart = command_chart.set_index("step")

    st.line_chart(command_chart)


def show_frames_tab(df: pd.DataFrame) -> None:
    st.subheader("Frame Viewer")

    rows_with_frames = df[df["frame_path"].notna()].copy()

    if rows_with_frames.empty:
        st.info("No frame paths found in the log.")
        return

    step_values = rows_with_frames["step"].dropna().tolist()

    selected_step = st.select_slider(
        "Select step",
        options=step_values,
        value=step_values[-1],
    )

    selected_row = rows_with_frames[rows_with_frames["step"] == selected_step].iloc[0]
    frame_path = selected_row.get("frame_path")

    st.write(describe_decision(selected_row))

    if frame_path:
        path = Path(str(frame_path))

        if path.exists():
            st.image(str(path), caption=f"Frame at step {selected_step}")
        else:
            st.warning(f"Frame path does not exist: {frame_path}")


def show_explanation_tab(df: pd.DataFrame) -> None:
    st.subheader("Decision Explanation")

    step_values = df["step"].dropna().tolist()

    if not step_values:
        st.info("No step data available.")
        return

    selected_step = st.select_slider(
        "Select decision step",
        options=step_values,
        value=step_values[-1],
        key="explanation_step_slider",
    )

    selected_row = df[df["step"] == selected_step].iloc[0]

    st.markdown(describe_decision(selected_row))

    st.divider()

    st.write("Raw selected row")

    st.json(selected_row.dropna().to_dict())


def main() -> None:
    st.set_page_config(
        page_title="Autonomy Agent Dashboard",
        layout="wide",
    )

    st.title("Autonomy Agent Dashboard")

    latest_log = find_latest_log_file()

    with st.sidebar:
        st.header("Log Selection")

        if latest_log is None:
            st.warning("No log files found.")
            st.stop()

        log_files = sorted(
            LOG_DIR.glob("run_*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        selected_log = st.selectbox(
            "Select log file",
            options=log_files,
            format_func=lambda p: p.name,
            index=0,
        )

        auto_refresh = st.checkbox("Auto-refresh", value=False)

        if auto_refresh:
            st.write("Refresh the browser or rerun Streamlit to update.")

    rows = load_jsonl(selected_log)
    df = build_dataframe(rows)

    if df.empty:
        st.warning("The selected log file has no agent step rows.")
        return

    tab_mission, tab_states, tab_reasoning, tab_commands, tab_frames, tab_explain = st.tabs(
        [
            "Mission",
            "States",
            "Reasoning",
            "Commands",
            "Frames",
            "Decision Explanation",
        ]
    )

    with tab_mission:
        show_mission_tab(df)

    with tab_states:
        show_states_tab(df)

    with tab_reasoning:
        show_reasoning_tab(df)

    with tab_commands:
        show_commands_tab(df)

    with tab_frames:
        show_frames_tab(df)

    with tab_explain:
        show_explanation_tab(df)


if __name__ == "__main__":
    main()