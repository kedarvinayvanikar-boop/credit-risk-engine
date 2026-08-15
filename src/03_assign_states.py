"""
assign_states.py
================
Step 5: Rule-based credit state assignment.

Reads borrower_features from credit_risk.db, applies the
piecewise classification function phi(X), and writes a
borrower_states table back to the database.

State hierarchy (most to least severe — order is load-bearing):
  Default  dpd >= 90
  D        utilization >= 0.85  OR  missed_payments >= 3
  C        utilization >= 0.65  OR  missed_payments == 2
  B        utilization >= 0.35  OR  dti >= 0.30  OR  missed_payments == 1
  A        otherwise
"""

import os
import sqlite3
import pandas as pd

ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "credit_risk.db")

# ── State ordering — used for matrix math in the next step ────────────────────
STATE_ORDER = ["A", "B", "C", "D", "Default"]
STATE_INDEX = {s: i for i, s in enumerate(STATE_ORDER)}
# → {"A": 0, "B": 1, "C": 2, "D": 3, "Default": 4}


# ══════════════════════════════════════════════════════════════════════════════
# CORE CLASSIFICATION FUNCTION
# This is phi(X) — the piecewise function from the math definition.
#
# Written as a plain Python function so it can be:
#   - tested independently on a single row
#   - applied across a DataFrame with .apply()
#   - reused in a stress scenario with modified thresholds
# ══════════════════════════════════════════════════════════════════════════════

def assign_state(
    days_past_due: int,
    utilization_ratio: float,
    debt_to_income_ratio: float,
    missed_payment_count: int,
) -> str:
    """
    Classify one borrower-month into a credit state.

    Parameters
    ----------
    days_past_due         : int   — how many days since last payment was due
    utilization_ratio     : float — balance / credit_limit  (0.0 to ~1.0+)
    debt_to_income_ratio  : float — scheduled_payment / income  (0.0 to ~1.0+)
    missed_payment_count  : int   — cumulative missed payments this cycle

    Returns
    -------
    str — one of: 'A', 'B', 'C', 'D', 'Default'

    Design notes
    ------------
    - if/elif/else evaluates TOP TO BOTTOM and stops at first match.
      This is the Python equivalent of ordered CASE WHEN in SQL.
    - Default is first because it overrides all other conditions.
    - A is last because it is the catch-all (collectively exhaustive).
    - NaN inputs fall through to A — handle NaN upstream if needed.
    """

    # ── Default: absorbing state, overrides everything ────────────
    if days_past_due >= 90:
        return "Default"

    # ── D: very high stress on utilization OR payment history ─────
    if utilization_ratio >= 0.85 or missed_payment_count >= 3:
        return "D"

    # ── C: elevated utilization OR two missed payments ─────────────
    if utilization_ratio >= 0.65 or missed_payment_count == 2:
        return "C"

    # ── B: any moderate stress signal ─────────────────────────────
    if (
        utilization_ratio >= 0.35
        or debt_to_income_ratio >= 0.30
        or missed_payment_count == 1
    ):
        return "B"

    # ── A: none of the above — borrower is healthy ────────────────
    return "A"


def apply_states(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply assign_state() to every row of df.
    Returns df with two new columns: credit_state and state_index.
    """
    df = df.copy()

    df["credit_state"] = df.apply(
        lambda row: assign_state(
            days_past_due        = row["days_past_due"],
            utilization_ratio    = row["utilization_ratio"],
            debt_to_income_ratio = row["debt_to_income_ratio"],
            missed_payment_count = row["missed_payment_count"],
        ),
        axis=1,
    )

    # Map state label → integer index for transition matrix math
    df["state_index"] = df["credit_state"].map(STATE_INDEX)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_states(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("STATE ASSIGNMENT VALIDATION REPORT")
    print("=" * 60)

    total = len(df)

    # Every row must have a state — no NULLs
    null_states = df["credit_state"].isna().sum()
    print(f"\n  Null credit_states:    {null_states:>6,}  "
          f"{'OK' if null_states == 0 else 'FAIL — every row needs a state'}")

    # Every state must be in the valid set
    valid_states = set(STATE_ORDER)
    invalid = (~df["credit_state"].isin(valid_states)).sum()
    print(f"  Invalid state labels:  {invalid:>6,}  "
          f"{'OK' if invalid == 0 else 'FAIL — unexpected state value'}")

    # State index must match state label
    expected_index = df["credit_state"].map(STATE_INDEX)
    mismatch = (df["state_index"] != expected_index).sum()
    print(f"  Index/label mismatches:{mismatch:>6,}  "
          f"{'OK' if mismatch == 0 else 'FAIL — index does not match label'}")

    # ── State distribution ────────────────────────────────────────
    print("\n  Rule-based state distribution:")
    print(f"  {'State':<10} {'Index':>6} {'Rows':>8} {'%':>7}")
    print("  " + "-" * 36)
    for state in STATE_ORDER:
        n   = (df["credit_state"] == state).sum()
        pct = 100 * n / total
        bar = "█" * int(pct / 2)
        print(f"  {state:<10} {STATE_INDEX[state]:>6} {n:>8,} {pct:>6.1f}%  {bar}")

    # ── Compare rule-based state vs original DPD-based state ─────
    # Disagreements show borrowers whose features place them
    # in a different state than DPD alone would suggest.
    print("\n  Agreement between rule-based state and source DPD state:")
    if "risk_state" in df.columns:
        agree = (df["credit_state"] == df["risk_state"]).sum()
        disagree = total - agree
        print(f"  Agree:    {agree:>8,}  ({100*agree/total:.1f}%)")
        print(f"  Disagree: {disagree:>8,}  ({100*disagree/total:.1f}%)")
        print("\n  Disagreement breakdown (source → rule-based):")
        cross = (
            df[df["credit_state"] != df["risk_state"]]
            .groupby(["risk_state", "credit_state"])
            .size()
            .reset_index(name="n")
            .sort_values("n", ascending=False)
        )
        for _, row in cross.head(8).iterrows():
            print(f"    {row['risk_state']} → {row['credit_state']}: {row['n']:,} rows")

    # ── Feature ranges by state ───────────────────────────────────
    print("\n  Mean feature values by rule-based state:")
    print(f"  {'State':<10} {'Util':>8} {'DTI':>8} {'Missed':>8} {'DPD':>8}")
    print("  " + "-" * 46)
    for state in STATE_ORDER:
        s = df[df["credit_state"] == state]
        if len(s) == 0:
            continue
        print(
            f"  {state:<10}"
            f" {s['utilization_ratio'].mean():>8.3f}"
            f" {s['debt_to_income_ratio'].mean():>8.3f}"
            f" {s['missed_payment_count'].mean():>8.2f}"
            f" {s['days_past_due'].mean():>8.1f}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# PERSIST
# ══════════════════════════════════════════════════════════════════════════════

def save_states(df: pd.DataFrame, db_path: str) -> None:
    cols = [
        "borrower_id", "as_of_month", "credit_state", "state_index",
        "utilization_ratio", "debt_to_income_ratio",
        "days_past_due", "missed_payment_count",
        "risk_state", "segment",
    ]
    # Only keep columns that exist in df
    cols = [c for c in cols if c in df.columns]

    conn = sqlite3.connect(db_path)
    df[cols].to_sql("borrower_states", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_bs_borrower ON borrower_states (borrower_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_bs_month    ON borrower_states (as_of_month)")
    conn.commit()
    conn.close()
    print(f"\n  Saved {len(df):,} rows to 'borrower_states' in {db_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("State Assignment — Step 5")
    print("=" * 60)

    print("\n[1/4] Loading borrower_features...")
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM borrower_features", conn)
    conn.close()
    print(f"  {len(df):,} rows loaded.")

    print("[2/4] Applying piecewise classification...")
    df = apply_states(df)

    print("[3/4] Validating...")
    validate_states(df)

    print("\n[4/4] Saving...")
    save_states(df, DB_PATH)
    df.to_csv(os.path.join(OUTPUT_DIR, "borrower_states.csv"), index=False)
    print("  Exported borrower_states.csv")

    print("\n✓ State assignment complete.")
    print("  New table: borrower_states\n")

    # Show a single borrower's journey as a concrete example
    print("  Sample: borrower 2 across all months")
    sample_cols = ["as_of_month", "utilization_ratio", "debt_to_income_ratio",
                   "missed_payment_count", "days_past_due", "credit_state"]
    sample = df[df["borrower_id"] == 2][sample_cols]
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
