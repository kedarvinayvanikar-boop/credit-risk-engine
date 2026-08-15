"""
build_transitions.py
====================
Step 6: Build borrower state transitions from panel data.

Reads borrower_states, pairs each month with the next month
for the same borrower, and writes a borrower_transitions table.

Key pandas concept: groupby + shift(-1)
  After sorting by (borrower_id, as_of_month), shift(-1)
  within each borrower group aligns next month's state
  with this month's row — producing the (from, to) pair.
"""

import os
import sqlite3
import pandas as pd
from dateutil.relativedelta import relativedelta
from datetime import datetime

ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "credit_risk.db")
STATE_ORDER = ["A", "B", "C", "D", "Default"]
STATE_INDEX = {s: i for i, s in enumerate(STATE_ORDER)}


# ══════════════════════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════════════════════

def load_states(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("""
        SELECT borrower_id, as_of_month, credit_state, state_index, segment
        FROM borrower_states
        ORDER BY borrower_id, as_of_month
    """, conn)
    conn.close()

    # Parse as_of_month to datetime so we can do date arithmetic
    df["as_of_month"] = pd.to_datetime(df["as_of_month"])
    print(f"  Loaded {len(df):,} borrower-month rows.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# BUILD TRANSITIONS
# ══════════════════════════════════════════════════════════════════════════════

def build_transitions(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each borrower, pair each month's state with the next month's state.

    Step-by-step:
      1. Sort by borrower_id then as_of_month (ensures chronological order
         within each borrower — this is load-bearing for shift() to work)
      2. Within each borrower group, shift(-1) moves the NEXT row's values
         up to align with the CURRENT row
      3. Drop rows where to_state is NaN (the last row of each borrower)
      4. Drop rows where the gap between from_month and to_month is not
         exactly one calendar month (guards against missing observations)
    """

    # ── Step 1: Sort (critical — shift relies on correct order) ───
    df = df.sort_values(["borrower_id", "as_of_month"]).reset_index(drop=True)

    # ── Step 2: Build the (from, to) pair using shift(-1) ─────────
    # groupby ensures shift() stays within each borrower's own rows.
    # shift(-1) moves values one step UP within the group,
    # so row N gets the values from row N+1 of the same borrower.
    grp = df.groupby("borrower_id")

    df["to_month"]  = grp["as_of_month"].shift(-1)
    df["to_state"]  = grp["credit_state"].shift(-1)
    df["to_index"]  = grp["state_index"].shift(-1)

    # Rename current-month columns for clarity
    df = df.rename(columns={
        "as_of_month":  "from_month",
        "credit_state": "from_state",
        "state_index":  "from_index",
    })

    # ── Step 3: Drop terminal rows (last row of each borrower) ─────
    # These have NaN to_state because shift(-1) found no next row.
    transitions = df.dropna(subset=["to_state"]).copy()

    # ── Step 4: Drop gap transitions ──────────────────────────────
    # to_month must be exactly one calendar month after from_month.
    # Compute the expected next month and compare.
    transitions["expected_to_month"] = transitions["from_month"].apply(
        lambda d: d + relativedelta(months=1)
    )
    valid_gap = transitions["to_month"] == transitions["expected_to_month"]
    n_gaps = (~valid_gap).sum()

    if n_gaps > 0:
        print(f"  WARNING: {n_gaps:,} gap transitions dropped "
              f"(to_month was not exactly 1 month after from_month).")

    transitions = transitions[valid_gap].copy()

    # ── Clean up and format ────────────────────────────────────────
    transitions["to_index"] = transitions["to_index"].astype(int)
    transitions["from_month"] = transitions["from_month"].dt.strftime("%Y-%m-%d")
    transitions["to_month"]   = transitions["to_month"].dt.strftime("%Y-%m-%d")

    transitions = transitions[[
        "borrower_id", "from_month", "to_month",
        "from_state", "to_state",
        "from_index", "to_index",
        "segment",
    ]].reset_index(drop=True)

    return transitions


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_transitions(df: pd.DataFrame, n_borrowers: int, n_months: int) -> None:
    print("\n" + "=" * 60)
    print("TRANSITION VALIDATION REPORT")
    print("=" * 60)

    total = len(df)
    expected = n_borrowers * (n_months - 1)

    print(f"\n  Total transitions:     {total:>8,}")
    print(f"  Expected (n × m-1):    {expected:>8,}  "
          f"{'OK' if total == expected else 'CHECK — some gaps or missing borrowers'}")

    # Absorbing state check — must be 0
    default_escapes = (
        (df["from_state"] == "Default") & (df["to_state"] != "Default")
    ).sum()
    print(f"  Default escapes:       {default_escapes:>8,}  "
          f"{'OK' if default_escapes == 0 else 'FAIL — Default must be absorbing'}")

    # Null check
    null_to = df["to_state"].isna().sum()
    print(f"  Null to_state:         {null_to:>8,}  "
          f"{'OK' if null_to == 0 else 'FAIL'}")

    # ── All 25 transition pairs ────────────────────────────────────
    print("\n  Observed transition counts (from → to):")
    print(f"  {'':12}", end="")
    for s in STATE_ORDER:
        print(f"  {s:>7}", end="")
    print()
    print("  " + "-" * 52)

    for from_s in STATE_ORDER:
        print(f"  {from_s:<12}", end="")
        row_total = (df["from_state"] == from_s).sum()
        for to_s in STATE_ORDER:
            count = ((df["from_state"] == from_s) & (df["to_state"] == to_s)).sum()
            if row_total > 0:
                pct = count / row_total
                print(f"  {pct:>7.3f}", end="")
            else:
                print(f"  {'---':>7}", end="")
        print(f"  (n={row_total:,})")

    print("  (values shown as empirical probability; rows sum to 1.0)")

    # ── Most common transitions ────────────────────────────────────
    print("\n  Top 10 most common transitions:")
    top = (
        df.groupby(["from_state", "to_state"])
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .head(10)
    )
    for _, row in top.iterrows():
        arrow = f"{row['from_state']} → {row['to_state']}"
        pct_of_total = 100 * row["n"] / total
        print(f"    {arrow:<15}  {row['n']:>6,}  ({pct_of_total:.1f}% of all transitions)")


# ══════════════════════════════════════════════════════════════════════════════
# PERSIST
# ══════════════════════════════════════════════════════════════════════════════

def save_transitions(df: pd.DataFrame, db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    df.to_sql("borrower_transitions", conn, if_exists="replace", index=False)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_bt_borrower
        ON borrower_transitions (borrower_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_bt_from_state
        ON borrower_transitions (from_state)
    """)
    conn.commit()
    conn.close()
    print(f"\n  Saved {len(df):,} rows to 'borrower_transitions' in {db_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Transition Builder — Step 6")
    print("=" * 60)

    print("\n[1/4] Loading borrower states...")
    df_states = load_states(DB_PATH)

    n_borrowers = df_states["borrower_id"].nunique()
    n_months    = df_states.groupby("borrower_id").size().iloc[0]
    print(f"  {n_borrowers:,} borrowers × {n_months} months each.")

    print("[2/4] Building transitions...")
    df_trans = build_transitions(df_states)
    print(f"  {len(df_trans):,} transitions built.")

    print("[3/4] Validating...")
    validate_transitions(df_trans, n_borrowers, n_months)

    print("\n[4/4] Saving...")
    save_transitions(df_trans, DB_PATH)
    df_trans.to_csv(os.path.join(OUTPUT_DIR, "borrower_transitions.csv"), index=False)
    print("  Exported borrower_transitions.csv")

    print("\n✓ Transition building complete.")
    print("  New table: borrower_transitions\n")

    # Show one borrower's full journey as a concrete example
    print("  Borrower 2 — full transition sequence:")
    sample = df_trans[df_trans["borrower_id"] == 2][
        ["from_month", "to_month", "from_state", "to_state"]
    ]
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
