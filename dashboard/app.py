# dashboard/app.py

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st


LOG_DIR = Path("logs")
FRAME_DIR = Path("logs/frames")


# ---- Mission Control: launch an agent run from the dashboard -------------
# The dashboard can launch the AGENT process only. The full sim path (SITL,
# Gazebo, frame bridge, vLLM) is brought up separately; this is honest about
# that for any adapter not in SELF_CONTAINED_ADAPTERS.
RUN_BASE = ["uv", "run", "python", "main.py"]
CONFIG_DIR = Path("config")
MC_OUT_PATH = Path("logs/_mission_control.out")
SELF_CONTAINED_ADAPTERS = {"mock", "http"}
# Edit this list to match the adapter names main.py accepts in your tree.
KNOWN_ADAPTERS = [
    "mock",
    "http",
    "training_sim",
    "mavlink_rover",
    "mavlink_copter",
    "ros_rover",
]


# ---- brand palette (mission-control / sensor HUD) -----------------------
# Reserved so the vehicle-signal semantics never clash with brand chrome.
BRAND = "#38BDF8"        # cyan: brand accent + VLM reasoning
GO_GREEN = "#34D399"     # throttle / drive / fast-state
BRAKE_RED = "#F87171"    # brake / stop / obstacle / safety
HOLD_AMBER = "#FBBF24"   # holding for reasoning / caution / step marker
STEER_BLUE = "#60A5FA"   # steering

SIGNAL_COLORS = {
    "throttle": GO_GREEN,
    "steering": STEER_BLUE,
    "brake": BRAKE_RED,
}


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


def discover_configs(config_dir: Path = CONFIG_DIR) -> list[Path]:
    """Sorted config/*.yaml paths, or empty if the dir is absent."""
    if not config_dir.exists():
        return []
    return sorted(config_dir.glob("*.yaml"), key=lambda p: p.name)


def build_run_command(
    adapter: str,
    config: Any,
    steps: Any,
    base: list[str] | None = None,
) -> list[str]:
    """Build the agent launch command. Raises ValueError on bad input so a
    misconfigured form never launches a broken process."""
    cmd = list(RUN_BASE if base is None else base)
    if not adapter:
        raise ValueError("adapter is required")
    try:
        steps_int = int(steps)
    except (TypeError, ValueError):
        raise ValueError("steps must be an integer")
    if steps_int <= 0:
        raise ValueError("steps must be positive")
    cmd += ["--adapter", str(adapter), "--steps", str(steps_int)]
    if config:
        cmd += ["--config", str(config)]
    return cmd


def process_status(proc: Any) -> tuple[str, int | None]:
    """Map a Popen-like object to (state, exit_code).

    states: idle (no process), running, finished (exit 0), failed (nonzero).
    """
    if proc is None:
        return ("idle", None)
    code = proc.poll()
    if code is None:
        return ("running", None)
    if code == 0:
        return ("finished", 0)
    return ("failed", int(code))


def tail_text(path: Path, max_lines: int = 20) -> str:
    """Last max_lines of a text file, or empty string if unreadable."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except (FileNotFoundError, OSError):
        return ""
    return "".join(lines[-max_lines:])


def _rerun() -> None:
    fn = getattr(st, "rerun", None) or getattr(st, "experimental_rerun", None)
    if fn is not None:
        fn()


def show_mission_control() -> None:
    """Sidebar panel to launch and watch an agent run without leaving the app.

    Launches the agent process only; for stack-dependent adapters it says so.
    Keeps the terminal as the reliable path, this is the convenience layer.
    """
    st.header("Mission Control")

    adapter = st.selectbox("Adapter", KNOWN_ADAPTERS, index=0, key="mc_adapter")

    configs = discover_configs()
    if configs:
        config = st.selectbox(
            "Config",
            configs,
            format_func=lambda p: p.name,
            key="mc_config",
        )
    else:
        config = None
        st.caption("No config/*.yaml found; the adapter default will be used.")

    steps = st.number_input(
        "Steps", min_value=1, max_value=100000, value=120, step=10, key="mc_steps"
    )

    if adapter not in SELF_CONTAINED_ADAPTERS:
        st.info(
            "This adapter needs the sim stack. Bring up SITL, Gazebo, the frame "
            "bridge, and vLLM first; this launches the agent only."
        )

    proc = st.session_state.get("mc_proc")
    state, code = process_status(proc)

    run_col, stop_col = st.columns(2)
    run_clicked = run_col.button(
        "Run", disabled=(state == "running"), use_container_width=True
    )
    stop_clicked = stop_col.button(
        "Stop", disabled=(state != "running"), use_container_width=True
    )

    if run_clicked and state != "running":
        try:
            cmd = build_run_command(adapter, config, steps)
        except ValueError as exc:
            st.error(f"Cannot start: {exc}")
        else:
            MC_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            out = open(MC_OUT_PATH, "w", encoding="utf-8")
            try:
                new_proc = subprocess.Popen(
                    cmd, stdout=out, stderr=subprocess.STDOUT
                )
            except FileNotFoundError:
                out.close()
                st.error(
                    "Could not launch: 'uv' not found on PATH. Start the run "
                    "from a terminal instead."
                )
            else:
                out.close()  # the child holds its own fd; the parent's is done
                st.session_state["mc_proc"] = new_proc
                st.session_state["mc_cmd"] = cmd
                st.session_state["mc_out_path"] = str(MC_OUT_PATH)
                st.session_state["mc_started"] = time.time()
                _rerun()

    if stop_clicked and proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        st.session_state["mc_proc"] = None
        _rerun()

    if state == "running":
        st.success("Running: " + " ".join(st.session_state.get("mc_cmd", [])))
    elif state == "finished":
        st.success("Last run finished (exit 0).")
    elif state == "failed":
        st.error(f"Last run failed (exit {code}). See output below.")

    out_path = st.session_state.get("mc_out_path")
    if out_path:
        if st.button("Refresh", key="mc_refresh", use_container_width=True):
            _rerun()
        tail = tail_text(Path(out_path))
        if tail:
            st.caption("Run output (tail)")
            st.code(tail)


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
    for value in values:
        if not is_missing(value):
            return value

    return default


def clean_for_json(value: Any) -> Any:
    """Convert pandas/numpy values into normal JSON-friendly Python values."""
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

    # puzzle_type now flows through from the reasoner (ReasoningState preserves
    # it), so we read it straight from the log. No dashboard-side inference.
    reasoning_puzzle_type = coalesce(
        row.get("reasoning_puzzle_type"),
        arbitration.get("reasoning_puzzle_type"),
        latest_reasoning.get("puzzle_type"),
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
        "reasoning_requested": reasoning.get("requested"),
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
        "reasoning_cue_context": coalesce(
            row.get("reasoning_cue_context"),
            arbitration.get("reasoning_cue_context"),
            latest_reasoning.get("cue_context"),
        ),
        "reasoning_latency_seconds": coalesce(
            row.get("reasoning_latency_seconds"),
            arbitration.get("reasoning_latency_seconds"),
            latest_reasoning.get("latency_seconds"),
        ),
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
        "depth_min_m": row.get("depth_min_m"),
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
        if row.get("event_type") in {"agent_step", "step"}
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
        reasoning_source = clean_for_json(row.get("reasoning_source"))
        lines.append(
            f"The background reasoner proposed **{reasoning_action}** "
            f"with confidence **{reasoning_confidence}** "
            f"(source: **{reasoning_source or 'unknown'}**)."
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


# ---- visual helpers ------------------------------------------------------

def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def decision_accent(row: pd.Series) -> tuple[str, str]:
    """Map a step to (accent_hex, label) describing who made the decision."""
    reason = str(coalesce(row.get("arbitration_reason"), default="")).lower()
    final_state = str(coalesce(row.get("final_state"), default="")).lower()
    reasoning_used = bool(row.get("reasoning_used"))

    if final_state in {"stop", "emergency_stop", "avoid_obstacle"} or reason == "safety_state_has_priority":
        return BRAKE_RED, "SAFETY PRIORITY"
    if reason.startswith("holding_for_reasoning"):
        return HOLD_AMBER, "HOLDING FOR REASONING"
    if reasoning_used or reason == "reasoning_override":
        # PROVENANCE HONESTY: never label an override "VLM" unless the result
        # actually came from the real model. Mock and oracle results must be
        # visibly labeled as such; judges seeing "VLM REASONING" over a mock
        # decision would be misled. Never infer or default the source here.
        source = str(coalesce(row.get("reasoning_source"), default="")).lower()
        source_labels = {
            "vllm_vlm": "VLM REASONING",
            "mock_vlm": "MOCK REASONER",
            "oracle": "ORACLE (DEBUG)",
            "disabled": "REASONING (DISABLED?)",
        }
        if source in source_labels:
            return BRAND, source_labels[source]
        if source:
            return BRAND, f"REASONING ({source.upper()})"
        return BRAND, "REASONING (UNKNOWN SOURCE)"
    return GO_GREEN, "FAST STATE"


def annotate_frame(
    frame_path: Path | None,
    row: pd.Series,
    width: int = 640,
    height: int = 480,
) -> np.ndarray:
    """
    Draw the decision (perception cue, reasoning, final state, command) onto the
    frame. Falls back to a dark canvas if no frame image exists, so the replay
    always shows the decision card. Returns a BGR image for st.image(channels="BGR").
    """
    img: np.ndarray | None = None
    if frame_path is not None:
        loaded = cv2.imread(str(frame_path))
        if loaded is not None:
            img = loaded

    if img is None:
        img = np.full((height, width, 3), 18, dtype=np.uint8)

    h, w = img.shape[:2]
    accent_hex, accent_label = decision_accent(row)
    accent = _hex_to_bgr(accent_hex)

    band_h = max(132, int(h * 0.34))
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, band_h), (16, 20, 28), -1)
    img = cv2.addWeighted(overlay, 0.62, img, 0.38, 0)
    cv2.rectangle(img, (0, 0), (w, 6), accent, -1)

    step = clean_for_json(row.get("step"))
    cue = clean_for_json(row.get("cue"))
    conf = clean_for_json(row.get("perception_confidence"))
    action = clean_for_json(row.get("reasoning_action"))
    puzzle = clean_for_json(row.get("reasoning_puzzle_type"))
    final_state = clean_for_json(row.get("final_state"))
    throttle = clean_for_json(row.get("throttle"))
    steering = clean_for_json(row.get("steering"))
    brake = clean_for_json(row.get("brake"))

    conf_txt = f"{conf:.2f}" if isinstance(conf, (int, float)) else str(conf)
    white = (224, 230, 236)

    lines = [
        (f"STEP {step}    {accent_label}", accent),
        (f"perception:  {cue}  ({conf_txt})", white),
        (f"reasoning:  {action or '-'}    puzzle:  {puzzle or '-'}", white),
        (f"decision:  {final_state}", accent),
        (f"cmd   t={throttle}   s={steering}   b={brake}", (196, 202, 210)),
    ]

    y = 32
    for text, color in lines:
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        y += 26

    return img


def command_chart(df: pd.DataFrame, selected_step: Any = None) -> alt.LayerChart:
    cols = [c for c in ["throttle", "steering", "brake"] if c in df.columns]
    long = df[["step"] + cols].melt("step", var_name="signal", value_name="value")

    scale = alt.Scale(domain=cols, range=[SIGNAL_COLORS[c] for c in cols])
    line = (
        alt.Chart(long)
        .mark_line()
        .encode(
            x=alt.X("step:Q", title="step"),
            y=alt.Y("value:Q", title="command"),
            color=alt.Color("signal:N", scale=scale, legend=alt.Legend(title=None, orient="top")),
            tooltip=["step", "signal", "value"],
        )
    )

    layers: list[Any] = [line]
    if selected_step is not None:
        rule = (
            alt.Chart(pd.DataFrame({"step": [selected_step]}))
            .mark_rule(color=HOLD_AMBER, strokeDash=[4, 3])
            .encode(x="step:Q")
        )
        layers.append(rule)

    return alt.layer(*layers).properties(height=240)


# ---- tabs ---------------------------------------------------------------

def override_source_counts(df: pd.DataFrame) -> list[tuple[str, int]]:
    """Count the accepted overrides by their logged provenance source.

    Only decisions where reasoning was actually used are counted, grouped by
    reasoning_source. The source is recorded per row and never inferred, so this
    is the honest split of how much of a run was real model work versus mock
    versus oracle. Returns (source, count) pairs, most common first; an empty
    list means there were no overrides in this run.
    """
    if "reasoning_used" not in df.columns or "reasoning_source" not in df.columns:
        return []

    used_mask = df["reasoning_used"].fillna(False).astype(bool)
    if not used_mask.any():
        return []

    sources = (
        df.loc[used_mask, "reasoning_source"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace("", "unknown")
    )
    counts = sources.value_counts()
    return [(str(src), int(n)) for src, n in counts.items()]


def show_scorecard(df: pd.DataFrame) -> None:
    total = len(df)

    if "reasoning_used" in df.columns:
        used = int(df["reasoning_used"].fillna(False).astype(bool).sum())
    else:
        used = 0

    reasons = (
        df["arbitration_reason"].astype(str)
        if "arbitration_reason" in df.columns
        else pd.Series([], dtype=str)
    )
    safety = int((reasons == "safety_state_has_priority").sum())
    override = int((reasons == "reasoning_override").sum())
    held = int(reasons.str.startswith("holding_for_reasoning").sum())
    fast = max(0, total - override - held - safety)

    latest = df.iloc[-1]
    stops = clean_for_json(latest.get("stops_seen")) or 0
    turns = clean_for_json(latest.get("turn_count")) or 0
    obstacles = clean_for_json(latest.get("obstacles_seen")) or 0
    pct = (100.0 * used / total) if total else 0.0

    c = st.columns(6)
    c[0].metric("Steps", total)
    c[1].metric("Reasoning used", used, f"{pct:.0f}% of steps", delta_color="off")
    c[2].metric("Safety priority", safety)
    c[3].metric("Stops", stops)
    c[4].metric("Turns", turns)
    c[5].metric("Obstacles", obstacles)

    st.caption(
        f"Arbitration   ·   VLM override: {override}"
        f"   ·   held for reasoning: {held}"
        f"   ·   safety priority: {safety}"
        f"   ·   fast state: {fast}"
    )

    # Provenance of the accepted overrides: real model vs mock vs oracle. Source
    # is logged per row and never inferred, so this is the honest "how much of
    # this run was real VLM work" at a glance, not buried in the row detail.
    source_labels = {
        "vllm_vlm": "real VLM",
        "mock_vlm": "mock",
        "oracle": "oracle",
    }
    source_pairs = override_source_counts(df)
    if source_pairs:
        parts = [
            f"{source_labels.get(src, src)} ({src}): {count}"
            for src, count in source_pairs
        ]
        st.caption("Override provenance   ·   " + "   ·   ".join(parts))
    else:
        st.caption("Override provenance   ·   no reasoning overrides in this run")


def show_latest_metrics(df: pd.DataFrame) -> None:
    latest = df.iloc[-1]

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Latest Step", clean_for_json(latest.get("step", "N/A")))
    col2.metric("Scenario", str(clean_for_json(latest.get("scenario", "N/A"))))
    col3.metric("Mission Phase", str(clean_for_json(latest.get("mission_phase", "N/A"))))
    col4.metric("Final State", str(clean_for_json(latest.get("final_state", "N/A"))))
    col5.metric("Reasoning Used", str(clean_for_json(latest.get("reasoning_used", False))))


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
            "reasoning_requested",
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
    used_chart = (
        alt.Chart(chart_df)
        .mark_area(opacity=0.6, color=BRAND)
        .encode(x="step:Q", y=alt.Y("reasoning_used:Q", title="reasoning used"))
        .properties(height=180)
    )
    st.altair_chart(used_chart, use_container_width=True)

    if "reasoning_puzzle_type" in df.columns:
        puzzle_counts = df["reasoning_puzzle_type"].dropna().value_counts()

        if puzzle_counts.empty:
            st.info("No puzzle types recorded in this log yet.")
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

    st.altair_chart(command_chart(df), use_container_width=True)


def resolve_frame_path(frame_path: Any) -> Path | None:
    if is_missing(frame_path):
        return None

    path = Path(str(frame_path))

    if path.exists():
        return path

    alt_path = Path.cwd() / path
    if alt_path.exists():
        return alt_path

    frame_name_path = FRAME_DIR / path.name
    if frame_name_path.exists():
        return frame_name_path

    return path


def show_replay_tab(df: pd.DataFrame) -> None:
    st.subheader("Decision Replay")

    if "step" not in df.columns:
        st.info("No step data available.")
        return

    step_values = df["step"].dropna().tolist()
    if not step_values:
        st.info("No step data available.")
        return

    selected_step = st.select_slider(
        "Step",
        options=step_values,
        value=step_values[-1],
        key="replay_step_slider",
    )

    row = df[df["step"] == selected_step].iloc[0]

    col1, col2 = st.columns([3, 2])

    with col1:
        frame_path = resolve_frame_path(row.get("frame_path"))
        usable = frame_path if (frame_path and frame_path.exists()) else None
        annotated = annotate_frame(usable, row)
        st.image(annotated, channels="BGR", use_container_width=True)
        if usable is None:
            st.caption("No saved frame for this step; showing the decision card only.")

    with col2:
        st.markdown(describe_decision(row))

    st.altair_chart(command_chart(df, selected_step), use_container_width=True)


def show_explanation_tab(df: pd.DataFrame) -> None:
    st.subheader("Decision Detail")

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
                    "reasoning_cue_context": selected_row.get(
                        "reasoning_cue_context"
                    ),
                    "reasoning_latency_seconds": selected_row.get(
                        "reasoning_latency_seconds"
                    ),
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
        show_mission_control()
        st.divider()
        st.header("Log Selection")

        if latest_log is None:
            st.warning("No log files found yet. Start a run above.")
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

    rows = load_jsonl(selected_log)
    df = build_dataframe(rows)

    if df.empty:
        st.warning("The selected log file has no agent step rows.")
        return

    show_scorecard(df)
    st.divider()

    (
        tab_mission,
        tab_states,
        tab_reasoning,
        tab_commands,
        tab_replay,
        tab_detail,
    ) = st.tabs(
        [
            "Mission",
            "States",
            "Reasoning",
            "Commands",
            "Replay",
            "Decision Detail",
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

    with tab_replay:
        show_replay_tab(df)

    with tab_detail:
        show_explanation_tab(df)


if __name__ == "__main__":
    main()