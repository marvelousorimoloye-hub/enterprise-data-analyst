"""
Tier 1 smoke test: exercises the full pipeline against a real CSV,
real LLM provider, and a REAL RUNNING SERVER (not an in-process
TestClient) — this is meant to catch anything that only shows up when
the app is actually deployed and reached over HTTP, including the
async job flow, rate limiting, and budget headers.

Prerequisites:
  1. A .env with a real LLM_PROVIDER + matching API key set (Groq or
     Gemini for dev, per your setup). DB_READONLY_URL can point at a
     throwaway sqlite file — a CSV-only role never touches it.
  2. The server running separately:
         uvicorn app.main:app --reload --port 8000
  3. A CSV file in the project root. Point CSV_PATH at it if the name
     doesn't match the Kaggle "Supermarket Sales" default guessed below.

Usage (PowerShell):
    python scripts/smoke_test_csv.py
    $env:CSV_PATH = "my_data.csv"; python scripts/smoke_test_csv.py
    $env:BASE_URL = "http://localhost:8000"; python scripts/smoke_test_csv.py

Usage (bash):
    CSV_PATH="my_data.csv" BASE_URL="http://localhost:8000" python scripts/smoke_test_csv.py

This is a smoke test, not an automated assertion suite — there's no
ground truth for what a real LLM should generate against data we
don't control the exact contents of. Its job is to complete every step
without error and print enough for you to eyeball correctness (do the
numbers look plausible? did the right chart type get picked?).
Exits non-zero if any question fails, so it's still usable from a script.
"""

import os
import sys
import time

import requests

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000")
USER_ID = os.environ.get("SMOKE_TEST_USER_ID", "smoke-test-user")
JOB_POLL_TIMEOUT_SECONDS = 60
JOB_POLL_INTERVAL_SECONDS = 0.5

# Common filenames for the Kaggle "Supermarket Sales" dataset — first
# match wins. Override with CSV_PATH if yours is named differently.
_CANDIDATE_FILENAMES = [
    "supermarket_sales - Sheet1.csv",
    "supermarket_sales.csv",
    "SuperMarket Analysis.csv",
    "Supermarket Sales.csv",
]

# Questions matched to the known Supermarket Sales columns:
# Invoice ID, Branch, City, Customer type, Gender, Product line,
# Unit price, Quantity, Tax 5%, Total, Date, Time, Payment, cogs,
# gross margin percentage, gross income, Rating.
QUESTIONS = [
    "What is the total sales revenue by branch?",
    "Which product line has the highest total sales?",
    "What is the breakdown of sales by payment method?",
    "What is the average customer rating by city?",
    "Show total gross income by product line.",
]


def _find_csv_path() -> str:
    explicit = os.environ.get("CSV_PATH")
    if explicit:
        if not os.path.exists(explicit):
            print(f"CSV_PATH was set to '{explicit}' but that file doesn't exist.")
            sys.exit(1)
        return explicit

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in _CANDIDATE_FILENAMES:
        candidate = os.path.join(project_root, name)
        if os.path.exists(candidate):
            return candidate

    csvs_found = [f for f in os.listdir(project_root) if f.lower().endswith(".csv")]
    print("Couldn't find a Supermarket Sales CSV under the expected names.")
    if csvs_found:
        print(f"Found these .csv files in the project root instead: {csvs_found}")
        print("Set CSV_PATH to point at the right one, e.g. in PowerShell:")
        print(f'  $env:CSV_PATH = "{csvs_found[0]}"; python scripts/smoke_test_csv.py')
        print("or in bash:")
        print(f'  CSV_PATH="{csvs_found[0]}" python scripts/smoke_test_csv.py')
    else:
        print(f"No .csv files found at all in {project_root}.")
    sys.exit(1)


def check_health() -> bool:
    print(f"--- Health check: {BASE_URL}/health ---")
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
    except requests.ConnectionError:
        print(f"Could not connect to {BASE_URL} — is the server running? (uvicorn app.main:app --port 8000)")
        return False
    print(f"  {r.status_code}: {r.json()}")
    return r.status_code == 200


def upload_csv(path: str) -> dict:
    print(f"\n--- Uploading {path} ---")
    with open(path, "rb") as f:
        r = requests.post(
            f"{BASE_URL}/upload_csv",
            data={"user_id": USER_ID},
            files={"file": (os.path.basename(path), f, "text/csv")},
        )
    if r.status_code != 200:
        print(f"  UPLOAD FAILED: {r.status_code} {r.text}")
        sys.exit(1)
    meta = r.json()
    print(f"  view_name: {meta['view_name']}")
    print(f"  columns: {[c['name'] for c in meta['columns']]}")
    return meta


def ask_and_wait(question: str, session_id: str) -> dict:
    print(f"\n--- Q: {question} ---")
    r = requests.post(
        f"{BASE_URL}/ask",
        json={"question": question, "session_id": session_id, "user_id": USER_ID, "role": "default"},
    )
    if r.status_code == 429:
        print(f"  RATE LIMITED: {r.json()} (Retry-After: {r.headers.get('retry-after')}s)")
        return {"status": "rate_limited"}
    if r.status_code == 403:
        print(f"  BUDGET EXCEEDED: {r.json()}")
        return {"status": "budget_exceeded"}
    if r.status_code != 200:
        print(f"  REQUEST FAILED: {r.status_code} {r.text}")
        return {"status": "request_failed"}

    job_id = r.json()["job_id"]
    print(f"  job_id: {job_id} (budget remaining: {r.json().get('budget', {}).get('remaining', '?')})")

    deadline = time.time() + JOB_POLL_TIMEOUT_SECONDS
    while time.time() < deadline:
        job = requests.get(f"{BASE_URL}/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(JOB_POLL_INTERVAL_SECONDS)
    else:
        print("  TIMED OUT waiting for job to complete.")
        return {"status": "timeout"}

    if job["status"] == "failed":
        print(f"  JOB FAILED: {job['error']}")
        print(f"  (the real error is only in the SERVER terminal — look for: [job {job_id}] failed: ...)")
        print("  Most common first-run causes: wrong/missing API key for LLM_PROVIDER in .env, or no network access to the provider.")
        return {"status": "failed"}

    result = job["result"]
    print(f"  ANSWER: {result['answer']}")
    if result.get("chart_spec"):
        spec = result["chart_spec"]
        enc = spec["encoding"]
        if spec["mark"] == "arc":  # pie: category is the color channel, value is theta
            detail = f"category={enc['color']['field']}, value={enc['theta']['field']}"
        else:  # histogram's y is an aggregate (count), not a field
            y = enc["y"].get("field") or enc["y"].get("aggregate")
            detail = f"x={enc['x']['field']}, y={y}"
        print(f"  CHART: {spec['mark']} ({detail}, {len(spec['data']['values'])} data points)")
    else:
        print("  CHART: none")
    if result.get("error"):
        print(f"  (internal error surfaced: {result['error']})")

    return {"status": "ok", "result": result}


def check_audit(session_id: str) -> None:
    print(f"\n--- Audit trail for session {session_id} ---")
    r = requests.get(f"{BASE_URL}/audit/{session_id}")
    data = r.json()
    print(f"  {data['event_count']} events: {[e['node'] + ':' + e['status'] for e in data['events']]}")


def main():
    csv_path = _find_csv_path()

    if not check_health():
        sys.exit(1)

    upload_csv(csv_path)

    session_id = f"smoke-test-{int(time.time())}"
    outcomes = []
    for question in QUESTIONS:
        outcome = ask_and_wait(question, session_id)
        outcomes.append((question, outcome["status"]))

    check_audit(session_id)

    print("\n=== SUMMARY ===")
    for question, status in outcomes:
        marker = "OK" if status == "ok" else f"** {status.upper()} **"
        print(f"  [{marker}] {question}")

    n_ok = sum(1 for _, status in outcomes if status == "ok")
    print(f"\n{n_ok}/{len(outcomes)} questions completed successfully.")
    if n_ok < len(outcomes):
        print("Review the output above for the ones that didn't — this is a smoke test, so judge the answers yourself.")
        sys.exit(1)  # non-zero so this is still usable from a script/CI


if __name__ == "__main__":
    main()