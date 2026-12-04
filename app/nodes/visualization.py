"""
Phase 5 (revised): decides whether a chart helps and which type best
fits the data — bar, line, area, scatter, pie, or histogram — then
builds a Vega-Lite spec from state["execution_result"].

Same two-step discipline as before: the LLM only ever decides
STRUCTURE (chart type + which columns), sees column names/types but
never actual data values, and never touches the numbers that end up
in the spec. _build_vega_lite_spec constructs data.values entirely
from the real rows, per chart type's own encoding shape — a pie chart
needs theta/color, a histogram needs a binned x with no real y column
at all, etc. A hallucinated or unsupported column/type is caught
before it reaches the frontend.
"""

import datetime

from app.audit import record_audit_event
from app.llm import call_llm_json
from app.observability import traced_node
from app.prompts import VISUALIZATION_SYSTEM_PROMPT
from app.state import AnalystState

MIN_ROWS_FOR_CHART = 2
MAX_CHART_POINTS = 500  # a result capped at max_row_limit (10k by default)
# is still far too many points to hand a browser-rendered chart

VEGA_LITE_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"
VALID_CHART_TYPES = {"bar", "line", "area", "scatter", "pie", "histogram"}
_MARK_BY_TYPE = {"bar": "bar", "line": "line", "area": "area", "scatter": "point"}


def _infer_vega_type(value) -> str:
    if isinstance(value, (datetime.date, datetime.datetime)):
        return "temporal"
    if isinstance(value, bool):
        return "nominal"
    if isinstance(value, (int, float)):
        return "quantitative"
    return "nominal"


def _describe_columns(columns: list[str], rows: list[list]) -> dict[str, str]:
    """Column name -> inferred type label, sent to the LLM instead of
    real data — enough to decide chart type, not enough to leak values."""
    if not rows:
        return {c: "unknown" for c in columns}
    first_row = rows[0]
    return {c: _infer_vega_type(first_row[i]) for i, c in enumerate(columns)}


def _build_vega_lite_spec(chart_type: str, x: str, y: str | None, columns: list[str], rows: list[list]) -> dict:
    truncated = len(rows) > MAX_CHART_POINTS
    chart_rows = rows[:MAX_CHART_POINTS]
    values = [dict(zip(columns, row)) for row in chart_rows]

    if chart_type == "histogram":
        x_idx = columns.index(x)
        x_type = _infer_vega_type(rows[0][x_idx]) if rows else "quantitative"
        spec = {
            "$schema": VEGA_LITE_SCHEMA,
            "data": {"values": values},
            "mark": "bar",
            "encoding": {
                "x": {"field": x, "type": x_type, "bin": True},
                "y": {"aggregate": "count", "type": "quantitative"},
            },
        }

    elif chart_type == "pie":
        spec = {
            "$schema": VEGA_LITE_SCHEMA,
            "data": {"values": values},
            "mark": "arc",
            "encoding": {
                "theta": {"field": y, "type": "quantitative"},
                "color": {"field": x, "type": "nominal"},
            },
        }

    else:
        mark = _MARK_BY_TYPE[chart_type]
        x_idx, y_idx = columns.index(x), columns.index(y)
        x_type = _infer_vega_type(rows[0][x_idx]) if rows else "nominal"
        y_type = _infer_vega_type(rows[0][y_idx]) if rows else "quantitative"
        if chart_type == "scatter":
            # a scatter plots a numeric-to-numeric relationship by
            # definition, even if one axis is a small-integer column
            # that _infer_vega_type might otherwise read as ambiguous
            x_type, y_type = "quantitative", "quantitative"
        spec = {
            "$schema": VEGA_LITE_SCHEMA,
            "data": {"values": values},
            "mark": mark,
            "encoding": {
                "x": {"field": x, "type": x_type},
                "y": {"field": y, "type": y_type},
            },
        }

    spec["_truncated"] = truncated
    return spec


@traced_node("visualization")
def visualization_node(state: AnalystState) -> AnalystState:
    result = state.get("execution_result")
    if not result or not result.get("rows"):
        state["chart_spec"] = None
        return state

    columns = result["columns"]
    rows = result["rows"]

    # Cheap rule-based skip before spending an LLM call: fewer than 2
    # rows is never worth charting (a single scalar has nothing to
    # compare/plot), regardless of chart type — this doesn't require
    # 2+ columns anymore since histogram is a valid single-column chart.
    if len(rows) < MIN_ROWS_FOR_CHART:
        state["chart_spec"] = None
        record_audit_event(
            state, "visualization", status="ok", detail={"chart_type": "none", "reason": "result too small to chart"}
        )
        return state

    column_types = _describe_columns(columns, rows)
    user_prompt = f"Question: {state['question']}\nColumns and types: {column_types}\nRow count: {len(rows)}"

    try:
        decision = call_llm_json(VISUALIZATION_SYSTEM_PROMPT, user_prompt)
    except ValueError as e:
        state["chart_spec"] = None
        record_audit_event(state, "visualization", status="failed", detail={"error": str(e)})
        return state

    chart_type = decision.get("chart_type", "none")
    x, y = decision.get("x"), decision.get("y")

    # Never trust the LLM's structural choice blindly — same principle
    # applied everywhere else in this pipeline that consumes LLM output.
    valid = chart_type in VALID_CHART_TYPES and x in columns and (
        (chart_type == "histogram" and y is None) or (chart_type != "histogram" and y in columns)
    )

    if not valid:
        state["chart_spec"] = None
        record_audit_event(
            state,
            "visualization",
            status="ok",
            detail={"chart_type": chart_type, "x": x, "y": y, "reason": decision.get("reasoning", "no chart or invalid columns")},
        )
        return state

    spec = _build_vega_lite_spec(chart_type, x, y, columns, rows)
    state["chart_spec"] = spec
    record_audit_event(
        state,
        "visualization",
        status="ok",
        detail={"chart_type": chart_type, "x": x, "y": y, "truncated": spec["_truncated"]},
    )
    return state