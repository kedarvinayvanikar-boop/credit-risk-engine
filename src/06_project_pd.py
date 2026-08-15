"""
project_pd.py
=============
Step 8: Project 12-month default probability using P^12.

For each borrower, finds their most recent credit state,
looks up P^12[state_index, Default_index], and stores the
result as their 12-month probability of default (PD).

Math
----
  P^12 = one-step transition matrix raised to the 12th power.
  PD_i = P^12[current_state_index, 4]   (column 4 = Default)

Markov assumption
-----------------
  Next state depends only on current state, not history.
  This is what makes P^12 valid as a 12-month projection.
"""

import os
import json
import sqlite3
import numpy as np
import pandas as pd

ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DB_PATH     = os.path.join(DATA_DIR, "credit_risk.db")
STATE_ORDER = ["A", "B", "C", "D", "Default"]
STATE_INDEX = {s: i for i, s in enumerate(STATE_ORDER)}
DEFAULT_COL = 4   # column index of Default in the matrix
HORIZON     = 12  # months


# ══════════════════════════════════════════════════════════════════════════════
# LOAD MATRIX
# ══════════════════════════════════════════════════════════════════════════════

def load_matrix(db_path: str) -> np.ndarray:
    """Reload the estimated 1-step matrix from the JSON blob in the DB."""
    conn = sqlite3.connect(db_path)
    row  = conn.execute(
        "SELECT value FROM transition_matrix_meta WHERE key='matrix_json'"
    ).fetchone()
    conn.close()
    M = np.array(json.loads(row[0]))
    print(f"  Loaded {M.shape} transition matrix.")
    return M


# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE P^12
# ══════════════════════════════════════════════════════════════════════════════

def compute_matrix_power(M: np.ndarray, horizon: int) -> np.ndarray:
    """
    Raise the transition matrix to the given power.

    numpy.linalg.matrix_power(M, n) computes M multiplied by
    itself n times using efficient repeated squaring — it does
    NOT just call matmul twelve times in a loop.

    The result M^n[i, j] = probability of being in state j
    after exactly n steps, starting from state i.
    """
    Mn = np.linalg.matrix_power(M, horizon)

    # Sanity check: rows of a matrix power must still sum to 1
    row_sums = Mn.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6), \
        f"P^{horizon} rows do not sum to 1: {row_sums}"

    return Mn


# ══════════════════════════════════════════════════════════════════════════════
# EXTRACT LATEST BORROWER STATE
# SQL: for each borrower, get the row with the most recent as_of_month.
# Uses a common pattern: MAX(as_of_month) per borrower, then join back.
# ══════════════════════════════════════════════════════════════════════════════

def load_latest_states(db_path: str) -> pd.DataFrame:
    """
    Return each borrower's most recent credit state and balance.

    SQL pattern explained:
      Step 1 — find the latest month per borrower:
        SELECT borrower_id, MAX(as_of_month) AS latest_month
        FROM borrower_states
        GROUP BY borrower_id

      Step 2 — join back to get that month's full row:
        JOIN borrower_states ON (borrower_id, as_of_month = latest_month)

      Step 3 — also join borrower_monthly_metrics for the balance (EAD)
    """
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("""
        WITH latest AS (
            -- Step 1: latest observation month per borrower
            SELECT borrower_id,
                   MAX(as_of_month) AS latest_month
            FROM borrower_states
            GROUP BY borrower_id
        )
        SELECT
            bs.borrower_id,
            bs.as_of_month          AS snapshot_month,
            bs.credit_state         AS current_state,
            bs.state_index          AS current_state_index,
            bs.segment,
            m.balance_outstanding   AS ead,
            b.credit_limit
        FROM latest
        JOIN borrower_states bs
          ON bs.borrower_id  = latest.borrower_id
         AND bs.as_of_month  = latest.latest_month
        JOIN borrower_monthly_metrics m
          ON m.borrower_id   = latest.borrower_id
         AND m.as_of_month   = latest.latest_month
        JOIN borrowers b
          ON b.borrower_id   = latest.borrower_id
        ORDER BY bs.borrower_id
    """, conn)
    conn.close()
    print(f"  Loaded latest state for {len(df):,} borrowers.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ASSIGN PD
# ══════════════════════════════════════════════════════════════════════════════

def assign_pd(df: pd.DataFrame, M12: np.ndarray) -> pd.DataFrame:
    """
    Look up each borrower's 12-month PD from P^12.

    For a borrower in state with index i:
        PD_12 = M12[i, DEFAULT_COL]

    This is a pure index lookup — no computation per borrower.
    The heavy math was done once when computing M12.
    """
    df = df.copy()

    # Vector lookup: use state_index as row, DEFAULT_COL as column
    # df["current_state_index"] is an array of integers [0..4]
    # M12[array, scalar] returns one value per row — fully vectorized
    df["pd_12m"] = M12[df["current_state_index"].values, DEFAULT_COL]

    # Round for display — keep 6 decimal places for precision
    df["pd_12m"] = df["pd_12m"].round(6)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_pd(df: pd.DataFrame, M12: np.ndarray) -> None:
    print("\n" + "=" * 60)
    print("12-MONTH PD VALIDATION REPORT")
    print("=" * 60)

    # ── Matrix power properties ────────────────────────────────────
    print(f"\n  P^{HORIZON} row sums (must all be 1.0):")
    for i, s in enumerate(STATE_ORDER):
        rs = M12[i].sum()
        print(f"    {s}: {rs:.8f}  {'OK' if abs(rs-1) < 1e-6 else 'FAIL'}")

    # ── PD lookup table ───────────────────────────────────────────
    print(f"\n  12-month PD by starting state:")
    print(f"  {'State':<10} {'PD (12m)':>10}  Interpretation")
    print("  " + "-" * 52)
    interp = {
        "A":       "very low risk — strong borrower",
        "B":       "moderate risk — watch utilization",
        "C":       "elevated risk — intervention warranted",
        "D":       "high risk — consider early collections",
        "Default": "already defaulted — absorbing",
    }
    for i, s in enumerate(STATE_ORDER):
        pd_val = M12[i, DEFAULT_COL]
        print(f"  {s:<10} {pd_val:>9.2%}  {interp[s]}")

    # ── Portfolio-level stats ──────────────────────────────────────
    print(f"\n  Portfolio PD distribution (across {len(df):,} borrowers):")
    print(f"  {'State':<12} {'Borrowers':>10} {'Avg PD':>10} {'Portfolio PD':>14}")
    print("  " + "-" * 50)
    for s in STATE_ORDER:
        sub = df[df["current_state"] == s]
        if len(sub) == 0:
            continue
        avg_pd = sub["pd_12m"].mean()
        print(f"  {s:<12} {len(sub):>10,} {avg_pd:>9.2%}"
              f"  ({'same for all — state-level PD' if s != 'B' else 'same for all — state-level PD'})")

    # PD range check — must be in [0, 1]
    bad = ((df["pd_12m"] < 0) | (df["pd_12m"] > 1)).sum()
    print(f"\n  PD out of [0,1] range:  {bad}  "
          f"{'OK' if bad == 0 else 'FAIL'}")

    # Default borrowers must have PD = 1.0
    default_pd = df[df["current_state"] == "Default"]["pd_12m"]
    bad_default = (default_pd != 1.0).sum()
    print(f"  Default PD ≠ 1.0:       {bad_default}  "
          f"{'OK' if bad_default == 0 else 'FAIL'}")


# ══════════════════════════════════════════════════════════════════════════════
# PERSIST
# ══════════════════════════════════════════════════════════════════════════════

def save_pd(df: pd.DataFrame, M12: np.ndarray, db_path: str) -> None:
    conn = sqlite3.connect(db_path)

    # ── Borrower-level PD table ───────────────────────────────────
    out_cols = [
        "borrower_id", "snapshot_month", "current_state",
        "current_state_index", "pd_12m", "ead", "segment",
    ]
    df[out_cols].to_sql("borrower_pd", conn, if_exists="replace", index=False)

    # ── P^12 matrix as JSON blob ──────────────────────────────────
    conn.execute(
        "INSERT OR REPLACE INTO transition_matrix_meta VALUES (?, ?)",
        ("matrix_power_12_json", json.dumps(M12.tolist()))
    )

    conn.commit()
    conn.close()
    print(f"  Saved borrower_pd ({len(df):,} rows) and P^12 to {db_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("12-Month PD Projection — Step 8")
    print("=" * 60)

    print("\n[1/4] Loading transition matrix...")
    M = load_matrix(DB_PATH)

    print(f"[2/4] Computing P^{HORIZON}...")
    M12 = compute_matrix_power(M, HORIZON)

    print(f"\n  P^12 (12-month transition probabilities):")
    print(f"  {'':10}", end="")
    for s in STATE_ORDER:
        print(f"  {s:>9}", end="")
    print()
    print("  " + "-" * 60)
    for i, s in enumerate(STATE_ORDER):
        print(f"  {s:<10}", end="")
        for j in range(len(STATE_ORDER)):
            marker = " ←PD" if j == DEFAULT_COL and i < 4 else "    "
            print(f"  {M12[i,j]:>7.4f}{marker[:1]}", end="")
        print()
    print(f"  (rightmost column = 12-month PD for each starting state)")

    print(f"\n[3/4] Loading latest borrower states...")
    df = load_latest_states(DB_PATH)

    print(f"[4/4] Assigning PD via matrix lookup...")
    df = assign_pd(df, M12)

    validate_pd(df, M12)

    print("\n[5/5] Saving...")
    save_pd(df, M12, DB_PATH)
    df.to_csv(os.path.join(OUTPUT_DIR, "borrower_pd.csv"), index=False)
    print("  Exported borrower_pd.csv")

    print("\n✓ PD projection complete.")
    print("  New table: borrower_pd\n")

    print("  Sample — 8 borrowers across different states:")
    sample_rows = []
    for state in STATE_ORDER:
        sub = df[df["current_state"] == state].head(2)
        sample_rows.append(sub)
    sample = pd.concat(sample_rows)[
        ["borrower_id", "current_state", "pd_12m", "ead", "segment"]
    ]
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
