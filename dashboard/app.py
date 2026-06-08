# dashboard/app.py

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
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


def is_missing(value: Any) -> bool:
    """
    True for None, NaN, pandas NA, and numpy NaN.
    Safe for lists/dicts without raising pandas ambiguity errors.
    """
    if value is None:
        return True

    if isinstance(value, float):
        return math.isnan(value)

    if isinstance(value, (list, tuple, dict, set)):
        return False

    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def coalesce(*values: Any, default: Any = None) -> Any:
    """
    Return the first value that is not missing.

    Important: this keeps valid False and 0 values.
    Do not replace this with `or`, because `False or x` and `0 or x`
    would incorrectly skip valid dashboard values.
    """
    for value in values:
        if not is_missing(value):
            return value

    return default


def clean_for_json(value: Any) -> Any:
    """
    Convert pandas/numpy values into normal JSON-friendly Python values.

    This fixes dashboard artifacts such as:
    - np.int64(38)
    - np.True_
    - np.False_
    - NaN
    - NULL
    """
    if value is None:
        return None

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float) and math.isnan(value):
        return None

    if isinstance(value, dict):
        return {str(k): clean_for_json(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [clean_for_json(item) for item in value]

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    return value


def clean_dataframe_for_display(df: pd.DataFrame) -> pd.DataFrame:
    display_df = df.copy()

    for col in display_df.columns:
        display_df[col] = display_df[col].map(clean_for_json)

    return display_df


def get_nested(data: dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = data

    for part in path.split("."):
        if not isinstance(current, dict):
            return default

        current = current.get(part)

        if current is None:
            return default

    return current


def infer_puzzle_type(
    *,
    scenario: Any,
    cue: Any,
    raw_state: Any,
    final_state: Any,
    reasoning_action: Any,
    existing: Any,
) -> Any:
    if not is_missing(existing):
        return existing

    scenario_text = str(scenario or "").lower()
    cue_text = str(cue or "").lower()
    raw_text = str(raw_state or "").lower()
    final_text = str(final_state or "").lower()
    action_text = str(reasoning_action or "").lower()

    combined = " ".join([scenario_text, cue_text, raw_text, final_text, action_text])

    if "left" in combined or "right" in combined or action_text in {"turn_left", "turn_right"}:
        return "direction_sign"

    if "obstacle" in combined or action_text == "avoid_obstacle":
        return "obstacle"

    if "stop" in combined or action_text == "stop":
        return "stop_sign"

    if cue_text in {"puzzle", "sign", "unknown"}:
        return "unknown_visual_puzzle"

    return None


def phase_label(value: Any) -> Any:
    mapping = {
        "following_visual_instruction": "visual_follow",
        "interpreting_visual_instruction": "visual_interpret",
        "safety_response": "safety",
        "navigation": "navigation",
        "stopping": "stopping",
        "start": "start",
        "unknown": "unknown",
    }

    if is_missing(value):
        return None

    return mapping.get(str(value), str(value))


def flatten_step(row: dict[str, Any]) -> dict[str, Any]:
    command = row.get("command", {}) or {}
    perception = row.get("perception", {}) or {}
    reasoning = row.get("reasoning", {}) or {}
    latest_reasoning = row.get("latest_reasoning", {}) or {}
    mission_status = row.get("mission_status", {}) or {}
    frame_info = row.get("frame_info", {}) or {}
    telemetry = row.get("telemetry", {}) or {}
    arbitration = row.get("arbitration", {}) or {}
    mission_context = row.get("mission_context", {}) or {}
    mission_memory = row.get("mission_memory", {}) or {}

    reasoning_action = coalesce(
        row.get("reasoning_action"),
        arbitration.get("reasoning_action"),
        latest_reasoning.get("action"),
    )

    reasoning_confidence = coalesce(
        row.get("reasoning_confidence"),
        arbitration.get("reasoning_confidence"),
        latest_reasoning.get("confidence"),
    )

    reasoning_age_steps = coalesce(
        row.get("reasoning_age_steps"),
        arbitration.get("reasoning_age_steps"),
        latest_reasoning.get("age_steps"),
    )

    reasoning_observations = coalesce(
        row.get("reasoning_observations"),
        arbitration.get("reasoning_observations"),
        latest_reasoning.get("observations"),
        default=[],
    )

    raw_state = row.get("raw_state")
    final_state = coalesce(row.get("state"), row.get("final_state"))

    reasoning_puzzle_type = coalesce(
        row.get("reasoning_puzzle_type"),
        arbitration.get("reasoning_puzzle_type"),
        latest_reasoning.get("puzzle_type"),
    )

    reasoning_puzzle_type = infer_puzzle_type(
        scenario=telemetry.get("scenario"),
        cue=perception.get("cue"),
        raw_state=raw_state,
        final_state=final_state,
        reasoning_action=reasoning_action,
        existing=reasoning_puzzle_type,
    )

    mission_phase = coalesce(
        row.get("mission_phase"),
        mission_context.get("mission_phase"),
        mission_memory.get("mission_phase"),
    )

    flattened = {
        "timestamp": row.get("timestamp"),
        "event_type": row.get("event_type"),
        "step": telemetry.get("step"),
        "scenario": telemetry.get("scenario"),
        "cue": perception.get("cue"),
        "perception_confidence": perception.get("confidence"),
        "raw_state": raw_state,
        "final_state": final_state,
        "reasoning_submitted": reasoning.get("submitted"),
        "reasoning_used": row.get("reasoning_used"),
        "arbitration_reason": row.get("arbitration_reason"),
        "reasoning_action": reasoning_action,
        "reasoning_confidence": reasoning_confidence,
        "reasoning_available": latest_reasoning.get("available"),
        "reasoning_reason": coalesce(
            row.get("reasoning_reason"),
            arbitration.get("reasoning_reason"),
            latest_reasoning.get("reason"),
        ),
        "reasoning_source": coalesce(
            row.get("reasoning_source"),
            arbitration.get("reasoning_source"),
            latest_reasoning.get("source"),
        ),
        "reasoning_frame_id": coalesce(
            row.get("reasoning_frame_id"),
            arbitration.get("reasoning_frame_id"),
            latest_reasoning.get("frame_id"),
        ),
        "reasoning_age_steps": reasoning_age_steps,
        "reasoning_puzzle_type": reasoning_puzzle_type,
        "reasoning_risk": coalesce(
            row.get("reasoning_risk"),
            arbitration.get("reasoning_risk"),
            latest_reasoning.get("risk"),
        ),
        "reasoning_observations": reasoning_observations,
        "mission_phase": mission_phase,
        "mission_phase_short": phase_label(mission_phase),
        "last_instruction": coalesce(
            mission_context.get("last_instruction"),
            mission_memory.get("last_instruction"),
        ),
        "last_puzzle_type": coalesce(
            mission_context.get("last_puzzle_type"),
            mission_memory.get("last_puzzle_type"),
        ),
        "last_safety_event": coalesce(
            mission_context.get("last_safety_event"),
            mission_memory.get("last_safety_event"),
        ),
        "turn_count": coalesce(
            mission_context.get("turn_count"),
            len(mission_memory.get("turns_taken", []))
            if isinstance(mission_memory.get("turns_taken"), list)
            else None,
        ),
        "stops_seen": coalesce(
            mission_context.get("stops_seen"),
            mission_memory.get("stops_seen"),
        ),
        "obstacles_seen": coalesce(
            mission_context.get("obstacles_seen"),
            mission_memory.get("obstacles_seen"),
        ),
        "decision_explanation": row.get("decision_explanation"),
        "throttle": command.get("throttle"),
        "steering": command.get("steering"),
        "brake": command.get("brake"),
        "frame_path": coalesce(frame_info.get("path"), row.get("frame_path")),
        "mission_active": mission_status.get("active"),
        "mission_completed": mission_status.get("completed"),
        "mission_failed": mission_status.get("failed"),
        "mission_reason": mission_status.get("reason"),
    }

    return {key: clean_for_json(value) for key, value in flattened.items()}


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

    return df.reset_index(drop=True)


def safe_columns(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [col for col in cols if col in df.columns]


def format_observations(value: Any) -> str:
    if is_missing(value):
        return ""

    if isinstance(value, list):
        return ", ".join(str(item) for item in value)

    return str(value)


def describe_decision(row: pd.Series) -> str:
    if not is_missing(row.get("decision_explanation")):
        return str(row.get("decision_explanation"))

    step = clean_for_json(row.get("step", "unknown"))
    raw_state = clean_for_json(row.get("raw_state", "unknown"))
    final_state = clean_for_json(row.get("final_state", "unknown"))
    cue = clean_for_json(row.get("cue", "unknown"))
    scenario = clean_for_json(row.get("scenario", "unknown"))
    mission_phase = clean_for_json(row.get("mission_phase", "unknown"))
    reasoning_used = bool(row.get("reasoning_used", False))
    arbitration_reason = clean_for_json(row.get("arbitration_reason", "unknown"))

    reasoning_action = clean_for_json(row.get("reasoning_action"))
    reasoning_confidence = clean_for_json(row.get("reasoning_confidence"))
    reasoning_reason = clean_for_json(row.get("reasoning_reason"))
    reasoning_age = clean_for_json(row.get("reasoning_age_steps"))
    puzzle_type = clean_for_json(row.get("reasoning_puzzle_type"))
    risk = clean_for_json(row.get("reasoning_risk"))
    observations = format_observations(row.get("reasoning_observations"))

    throttle = clean_for_json(row.get("throttle"))
    steering = clean_for_json(row.get("steering"))
    brake = clean_for_json(row.get("brake"))

    lines = [
        f"At step **{step}**, the scenario was **{scenario}** and the fast perception cue was **{cue}**.",
        f"The mission phase was **{mission_phase}**.",
        f"The fast state machine proposed **{raw_state}**.",
    ]

    if reasoning_used:
        lines.append(
            f"The background reasoner proposed **{reasoning_action}** "
            f"with confidence **{reasoning_confidence}**."
        )

        if puzzle_type:
            lines.append(f"Puzzle type: **{puzzle_type}**.")

        if risk:
            lines.append(f"Risk level: **{risk}**.")

        if observations:
            lines.append(f"Reasoning observations: **{observations}**.")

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

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Latest Step", clean_for_json(latest.get("step", "N/A")))
    col2.metric("Scenario", str(clean_for_json(latest.get("scenario", "N/A"))))
    col3.metric("Mission Phase", str(clean_for_json(latest.get("mission_phase", "N/A"))))
    col4.metric("Final State", str(clean_for_json(latest.get("final_state", "N/A"))))
    col5.metric("Reasoning Used", str(clean_for_json(latest.get("reasoning_used", False))))



def apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add presentation-friendly filters without changing the source log.
    """
    filtered = df.copy()

    st.sidebar.divider()
    st.sidebar.header("Filters")

    if "scenario" in filtered.columns:
        scenarios = sorted(
            str(value)
            for value in filtered["scenario"].dropna().unique().tolist()
        )
        selected_scenarios = st.sidebar.multiselect(
            "Scenario",
            options=scenarios,
            default=scenarios,
        )

        if selected_scenarios:
            filtered = filtered[
                filtered["scenario"].astype(str).isin(selected_scenarios)
            ]

    if "mission_phase" in filtered.columns:
        phases = sorted(
            str(value)
            for value in filtered["mission_phase"].dropna().unique().tolist()
        )
        selected_phases = st.sidebar.multiselect(
            "Mission phase",
            options=phases,
            default=phases,
        )

        if selected_phases:
            filtered = filtered[
                filtered["mission_phase"].astype(str).isin(selected_phases)
            ]

    event_focus = st.sidebar.selectbox(
        "Event focus",
        options=[
            "All steps",
            "Reasoning used only",
            "Safety overrides only",
            "Turns only",
            "Stops only",
            "Obstacle avoidance only",
        ],
        index=0,
    )

    if event_focus == "Reasoning used only" and "reasoning_used" in filtered.columns:
        filtered = filtered[filtered["reasoning_used"].fillna(False).astype(bool)]

    elif event_focus == "Safety overrides only" and "arbitration_reason" in filtered.columns:
        filtered = filtered[
            filtered["arbitration_reason"].astype(str) == "safety_state_has_priority"
        ]

    elif event_focus == "Turns only" and "final_state" in filtered.columns:
        filtered = filtered[
            filtered["final_state"].astype(str).isin(["turn_left", "turn_right"])
        ]

    elif event_focus == "Stops only" and "final_state" in filtered.columns:
        filtered = filtered[
            filtered["final_state"].astype(str).isin(["stop", "emergency_stop"])
        ]

    elif event_focus == "Obstacle avoidance only" and "final_state" in filtered.columns:
        filtered = filtered[filtered["final_state"].astype(str) == "avoid_obstacle"]

    return filtered.reset_index(drop=True)


def count_true(series: pd.Series) -> int:
    if series.empty:
        return 0

    return int(series.fillna(False).astype(bool).sum())


def count_state(df: pd.DataFrame, states: set[str]) -> int:
    if "final_state" not in df.columns or df.empty:
        return 0

    return int(df["final_state"].astype(str).isin(states).sum())


def count_arbitration_reason(df: pd.DataFrame, reason: str) -> int:
    if "arbitration_reason" not in df.columns or df.empty:
        return 0

    return int((df["arbitration_reason"].astype(str) == reason).sum())


def show_run_summary(df: pd.DataFrame) -> None:
    st.subheader("Run Summary")

    total_steps = len(df)
    reasoning_submissions = (
        count_true(df["reasoning_submitted"])
        if "reasoning_submitted" in df.columns
        else 0
    )
    reasoning_used = (
        count_true(df["reasoning_used"])
        if "reasoning_used" in df.columns
        else 0
    )
    safety_priority = count_arbitration_reason(df, "safety_state_has_priority")
    stop_steps = count_state(df, {"stop", "emergency_stop"})
    obstacle_steps = count_state(df, {"avoid_obstacle"})

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Steps", total_steps)
    col2.metric("Reasoning Submitted", reasoning_submissions)
    col3.metric("Reasoning Used", reasoning_used)
    col4.metric("Safety Priority", safety_priority)
    col5.metric("Stop Steps", stop_steps)
    col6.metric("Obstacle Steps", obstacle_steps)

    if total_steps > 0:
        reasoning_rate = reasoning_used / total_steps
        safety_rate = safety_priority / total_steps

        col_a, col_b = st.columns(2)

        with col_a:
            st.write("Reasoning override rate")
            st.progress(min(max(reasoning_rate, 0.0), 1.0))
            st.caption(f"{reasoning_rate:.1%} of filtered steps used reasoning.")

        with col_b:
            st.write("Safety priority rate")
            st.progress(min(max(safety_rate, 0.0), 1.0))
            st.caption(f"{safety_rate:.1%} of filtered steps used safety priority.")


def build_event_timeline(df: pd.DataFrame) -> pd.DataFrame:
    event_rows: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        step = row.get("step")
        scenario = row.get("scenario")
        phase = row.get("mission_phase")
        final_state = row.get("final_state")
        arbitration_reason = row.get("arbitration_reason")
        explanation = row.get("decision_explanation")

        events: list[str] = []

        if bool(row.get("reasoning_used", False)):
            action = row.get("reasoning_action")
            puzzle_type = row.get("reasoning_puzzle_type")
            events.append(f"reasoning_override:{puzzle_type}:{action}")

        if arbitration_reason == "safety_state_has_priority":
            events.append("safety_priority")

        if final_state in {"stop", "emergency_stop"}:
            events.append("stop")

        if final_state == "avoid_obstacle":
            events.append("obstacle_avoidance")

        if final_state in {"turn_left", "turn_right"}:
            events.append(f"turn:{final_state}")

        if not events:
            events.append("normal_navigation")

        for event in events:
            event_rows.append(
                {
                    "step": step,
                    "scenario": scenario,
                    "mission_phase": phase,
                    "event": event,
                    "final_state": final_state,
                    "arbitration_reason": arbitration_reason,
                    "decision_explanation": explanation,
                }
            )

    return pd.DataFrame(event_rows)


def show_timeline_tab(df: pd.DataFrame) -> None:
    st.subheader("Mission Timeline")

    show_run_summary(df)

    st.divider()

    timeline_df = build_event_timeline(df)

    if timeline_df.empty:
        st.info("No timeline events available.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.write("Event counts")
        st.bar_chart(timeline_df["event"].value_counts())

    with col2:
        st.write("Scenario counts")
        if "scenario" in df.columns:
            st.bar_chart(df["scenario"].dropna().value_counts())

    st.divider()

    st.write("Event timeline table")

    table_cols = [
        "step",
        "scenario",
        "mission_phase",
        "event",
        "final_state",
        "arbitration_reason",
        "decision_explanation",
    ]

    st.dataframe(
        clean_dataframe_for_display(timeline_df[table_cols]),
        use_container_width=True,
        hide_index=True,
    )

    csv_data = timeline_df[table_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export filtered timeline as CSV",
        data=csv_data,
        file_name="autonomy_agent_timeline.csv",
        mime="text/csv",
    )

    st.divider()

    step_values = df["step"].dropna().tolist()

    if step_values:
        selected_step = st.select_slider(
            "Inspect timeline step",
            options=step_values,
            value=step_values[-1],
            key="timeline_step_slider",
        )

        selected_row = df[df["step"] == selected_step].iloc[0]
        st.markdown(describe_decision(selected_row))


def show_mission_tab(df: pd.DataFrame) -> None:
    st.subheader("Mission Overview")

    show_latest_metrics(df)

    st.divider()

    latest = df.iloc[-1]

    col1, col2 = st.columns(2)

    with col1:
        st.write("Mission status")
        mission_data = {
            "active": latest.get("mission_active"),
            "completed": latest.get("mission_completed"),
            "failed": latest.get("mission_failed"),
            "reason": latest.get("mission_reason"),
        }
        st.json(clean_for_json(mission_data))

    with col2:
        st.write("Mission memory summary")
        memory_data = {
            "mission_phase": latest.get("mission_phase"),
            "last_instruction": latest.get("last_instruction"),
            "last_puzzle_type": latest.get("last_puzzle_type"),
            "last_safety_event": latest.get("last_safety_event"),
            "turn_count": latest.get("turn_count"),
            "stops_seen": latest.get("stops_seen"),
            "obstacles_seen": latest.get("obstacles_seen"),
        }
        st.json(clean_for_json(memory_data))

    st.divider()

    st.write("Scenario and mission-phase timeline")

    timeline_cols = safe_columns(
        df,
        [
            "step",
            "scenario",
            "cue",
            "mission_phase",
            "raw_state",
            "final_state",
            "reasoning_used",
            "arbitration_reason",
            "last_instruction",
            "last_safety_event",
        ],
    )

    st.dataframe(
        clean_dataframe_for_display(df[timeline_cols]),
        use_container_width=True,
        hide_index=True,
    )


def show_states_tab(df: pd.DataFrame) -> None:
    st.subheader("State Transitions")

    cols = safe_columns(
        df,
        [
            "step",
            "scenario",
            "cue",
            "mission_phase",
            "perception_confidence",
            "raw_state",
            "final_state",
            "reasoning_used",
            "arbitration_reason",
        ],
    )

    st.dataframe(
        clean_dataframe_for_display(df[cols]),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.write("Final state counts")
        st.bar_chart(df["final_state"].dropna().value_counts())

    with col2:
        if "mission_phase_short" in df.columns:
            st.write("Mission phase counts")
            st.bar_chart(df["mission_phase_short"].dropna().value_counts())


def show_reasoning_tab(df: pd.DataFrame) -> None:
    st.subheader("Reasoning and Arbitration")

    cols = safe_columns(
        df,
        [
            "step",
            "scenario",
            "cue",
            "mission_phase",
            "reasoning_submitted",
            "reasoning_available",
            "reasoning_used",
            "reasoning_action",
            "reasoning_confidence",
            "reasoning_puzzle_type",
            "reasoning_risk",
            "reasoning_age_steps",
            "arbitration_reason",
            "reasoning_reason",
            "reasoning_observations",
        ],
    )

    display_df = df[cols].copy()

    if "reasoning_observations" in display_df.columns:
        display_df["reasoning_observations"] = display_df[
            "reasoning_observations"
        ].apply(format_observations)

    st.dataframe(
        clean_dataframe_for_display(display_df),
        use_container_width=True,
        hide_index=True,
    )

    st.write("Reasoning used over time")

    chart_df = df[["step", "reasoning_used"]].copy()
    chart_df["reasoning_used"] = chart_df["reasoning_used"].fillna(False).astype(int)
    chart_df = chart_df.set_index("step")

    st.line_chart(chart_df)

    if "reasoning_puzzle_type" in df.columns:
        puzzle_counts = df["reasoning_puzzle_type"].dropna().value_counts()

        if puzzle_counts.empty:
            st.info("No puzzle types found in this log yet.")
        else:
            st.write("Puzzle type counts")
            st.bar_chart(puzzle_counts)


def show_commands_tab(df: pd.DataFrame) -> None:
    st.subheader("Commands")

    cols = safe_columns(
        df,
        [
            "step",
            "scenario",
            "mission_phase",
            "final_state",
            "throttle",
            "steering",
            "brake",
        ],
    )

    st.dataframe(
        clean_dataframe_for_display(df[cols]),
        use_container_width=True,
        hide_index=True,
    )

    command_chart = df[["step", "throttle", "steering", "brake"]].copy()
    command_chart = command_chart.set_index("step")

    st.line_chart(command_chart)


def resolve_frame_path(frame_path: Any) -> Path | None:
    if is_missing(frame_path):
        return None

    path = Path(str(frame_path))

    if path.exists():
        return path

    # Logs normally store relative paths such as logs/frames/frame_000099.jpg.
    # This fallback is useful if the dashboard is launched from a different cwd.
    alt_path = Path.cwd() / path
    if alt_path.exists():
        return alt_path

    frame_name_path = FRAME_DIR / path.name
    if frame_name_path.exists():
        return frame_name_path

    return path


def show_frames_tab(df: pd.DataFrame) -> None:
    st.subheader("Frame Viewer")

    if "frame_path" not in df.columns:
        st.info("No frame_path column found in the log.")
        return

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
    frame_path = resolve_frame_path(selected_row.get("frame_path"))

    st.markdown(describe_decision(selected_row))

    st.divider()

    col1, col2 = st.columns([2, 1])

    with col1:
        if frame_path and frame_path.exists():
            st.image(str(frame_path), caption=f"Frame at step {selected_step}")
        else:
            st.warning(f"Frame path does not exist: {selected_row.get('frame_path')}")

    with col2:
        st.write("Step summary")
        st.json(
            clean_for_json(
                {
                    "step": selected_row.get("step"),
                    "scenario": selected_row.get("scenario"),
                    "cue": selected_row.get("cue"),
                    "mission_phase": selected_row.get("mission_phase"),
                    "raw_state": selected_row.get("raw_state"),
                    "final_state": selected_row.get("final_state"),
                    "arbitration_reason": selected_row.get("arbitration_reason"),
                    "reasoning_puzzle_type": selected_row.get("reasoning_puzzle_type"),
                    "reasoning_risk": selected_row.get("reasoning_risk"),
                }
            )
        )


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

    col1, col2 = st.columns(2)

    with col1:
        st.write("Mission context")
        st.json(
            clean_for_json(
                {
                    "mission_phase": selected_row.get("mission_phase"),
                    "last_instruction": selected_row.get("last_instruction"),
                    "last_puzzle_type": selected_row.get("last_puzzle_type"),
                    "last_safety_event": selected_row.get("last_safety_event"),
                    "turn_count": selected_row.get("turn_count"),
                    "stops_seen": selected_row.get("stops_seen"),
                    "obstacles_seen": selected_row.get("obstacles_seen"),
                }
            )
        )

    with col2:
        st.write("Reasoning context")
        st.json(
            clean_for_json(
                {
                    "reasoning_used": selected_row.get("reasoning_used"),
                    "reasoning_action": selected_row.get("reasoning_action"),
                    "reasoning_confidence": selected_row.get("reasoning_confidence"),
                    "reasoning_puzzle_type": selected_row.get("reasoning_puzzle_type"),
                    "reasoning_risk": selected_row.get("reasoning_risk"),
                    "reasoning_age_steps": selected_row.get("reasoning_age_steps"),
                    "arbitration_reason": selected_row.get("arbitration_reason"),
                    "reasoning_reason": selected_row.get("reasoning_reason"),
                    "reasoning_observations": selected_row.get("reasoning_observations"),
                }
            )
        )

    st.divider()

    st.write("Raw selected row")
    st.json(clean_for_json(selected_row.to_dict()))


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

        st.caption(f"Selected: {selected_log}")

        auto_refresh = st.checkbox("Auto-refresh", value=False)

        if auto_refresh:
            st.write("Refresh the browser or rerun Streamlit to update.")

    rows = load_jsonl(selected_log)
    df = build_dataframe(rows)

    if df.empty:
        st.warning("The selected log file has no agent step rows.")
        return

    filtered_df = apply_sidebar_filters(df)

    if filtered_df.empty:
        st.warning("No rows match the selected filters.")
        return

    (
        tab_mission,
        tab_timeline,
        tab_states,
        tab_reasoning,
        tab_commands,
        tab_frames,
        tab_explain,
    ) = st.tabs(
        [
            "Mission",
            "Timeline",
            "States",
            "Reasoning",
            "Commands",
            "Frames",
            "Decision Explanation",
        ]
    )

    with tab_mission:
        show_mission_tab(filtered_df)

    with tab_timeline:
        show_timeline_tab(filtered_df)

    with tab_states:
        show_states_tab(filtered_df)

    with tab_reasoning:
        show_reasoning_tab(filtered_df)

    with tab_commands:
        show_commands_tab(filtered_df)

    with tab_frames:
        show_frames_tab(filtered_df)

    with tab_explain:
        show_explanation_tab(filtered_df)


if __name__ == "__main__":
    main()