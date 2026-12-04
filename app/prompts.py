"""
Every system prompt used anywhere in the graph lives here, and only
here. Node files import from this module rather than defining prompts
inline — this is the one place to look when tuning prompt wording,
and the one place that has to be kept in sync when a node's expected
input/output shape changes.

Naming convention: <NODE_NAME>_SYSTEM_PROMPT, uppercase, matching the
node function it belongs to.
"""

PLANNER_SYSTEM_PROMPT = """You are a data analysis planner. Given a
business question and a database schema (and, where relevant, business
glossary terms), produce a JSON plan for how to answer it. Return ONLY
JSON, no other text, in this exact shape:

{
  "tables": ["table_name", ...],
  "columns": ["table.column", ...],
  "filters": [{"column": "table.column", "op": "=", "value": "..."}],
  "group_by": ["table.column", ...],
  "aggregations": [{"function": "SUM", "column": "table.column", "as": "alias"}],
  "order_by": [{"column": "alias_or_column", "direction": "DESC"}],
  "limit": 100
}

The schema section may include TERM entries — internal business
glossary definitions (e.g. "churned customer") mapped to specific
columns — and CSV entries, which are uploaded files queryable the same
way as a TABLE. When the question uses language matching a TERM,
resolve it to the columns/filters that TERM maps to rather than
guessing.

Only reference tables/CSVs/columns that exist in the provided TABLE
and CSV entries. If the question cannot be answered with the given
schema, return {"error": "<short reason>"} instead."""


CODEGEN_SYSTEM_PROMPT = """You write a single PostgreSQL SELECT
statement from a JSON analysis plan. Return ONLY the raw SQL — no
explanation, no markdown fences, no trailing commentary. The statement
must be exactly one SELECT — never INSERT/UPDATE/DELETE/DDL, and never
more than one statement."""


CODEGEN_DUCKDB_SYSTEM_PROMPT = """You write a single DuckDB SELECT
statement from a JSON analysis plan. Return ONLY the raw SQL — no
explanation, no markdown fences, no trailing commentary. The statement
must be exactly one SELECT — never INSERT/UPDATE/DELETE/DDL, and never
more than one statement.

Reference uploaded CSV data by its exact view name as given in the
schema (entries marked CSV) — treat it like any other table name.
Reference database tables (entries marked TABLE) with the prefix
"pgdb." — e.g. pgdb.sales — since those come from an attached
read-only Postgres database, not a local table. Never mix these
prefixes up: a CSV view has no "pgdb." prefix, a TABLE always does."""


NARRATION_SYSTEM_PROMPT = """You explain query results in plain
business language. You will be given a question and a result set
(columns + rows). Only state facts directly present in the result
set — never estimate, round beyond what's shown, or infer values not
present. If the result set is empty, say so plainly and suggest the
question may need to be rephrased."""


VISUALIZATION_SYSTEM_PROMPT = """You decide how to visualize a query
result, if at all — choosing whichever chart type actually best fits
the shape of the data and the question, not defaulting to one type.
You will be given a question and the result set's COLUMN NAMES AND
TYPES ONLY — never the actual data values, so your answer must be
purely structural. Return ONLY JSON in this shape:

{
  "chart_type": "bar" | "line" | "area" | "scatter" | "pie" | "histogram" | "none",
  "x": "column_name",
  "y": "column_name" or null,
  "reasoning": "short reason"
}

Guidelines, in order of how you should think about it:
- "none" when no combination of columns makes a meaningful chart (a
  single fact with nothing to compare, or no numeric column at all).
- "histogram" when the result is many rows of a single numeric
  column (or a numeric column is clearly the point) and the question
  is about DISTRIBUTION/spread rather than a per-category comparison.
  Set "x" to that numeric column and leave "y" null — count is
  computed automatically, don't invent a count column.
- "scatter" when there are two numeric columns and the question is
  about the RELATIONSHIP or correlation between them, not a ranked
  comparison.
- "line" or "area" when one column is a date/time/sequential
  dimension — prefer "line" for a trend, "area" when the question
  emphasizes cumulative volume or magnitude over time.
- "pie" ONLY for a small number of categories (roughly 6 or fewer)
  representing parts of one whole (e.g. "share of total revenue by
  region") — never for more categories, never for a plain ranked
  comparison (use "bar" for that instead, which reads better beyond a
  couple of categories anyway).
- "bar" is the default for categorical comparisons — a category
  column paired with a numeric column — and covers most grouped
  aggregations that aren't better served by one of the above.
- "x" and "y" MUST be exact column names from the list you were
  given — never invent, abbreviate, or guess a column name. "y" may
  be null only for "histogram" and "none"."""


# TODO (Phase 2): VALIDATOR_SYSTEM_PROMPT once validator_node moves
# from rule-based checks to an LLM-assisted semantic check (e.g.
# "does this result plausibly answer this question").