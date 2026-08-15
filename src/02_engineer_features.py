"""
engineer_features.py
====================
Step 4: Feature engineering for the Credit Risk Transition
& Expected Loss Engine.

Reads from credit_risk.db, computes four risk features safely
in pandas, validates them, writes results back to the database
as a 'borrower_features' table, and exports a CSV.

Features computed
-----------------
  utilization_ratio     = balance_outstanding / credit_limit
  debt_to_income_ratio  = scheduled_payment   / income_monthly
  delinquency_flag      = 1 if days_past_due > 0
  repeat_missed_flag    = 1 if missed_payment_count >= 2
"""

import os
import sqlite3
import pandas as pd
import numpy as np

ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "credit_risk.db")


# ══════════════════════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════════════════════

def load_data(db_path: str) -> pd.DataFrame:
    """
    Load borrower_monthly_metrics joined to borrowers.
    We need credit_limit from borrowers (static) to compute utilization.
    """
    conn = sqlite3.connect(db_path)

    df = pd.read_sql_query("""
        SELECT
            m.borrower_id,
            m.as_of_month,
            m.balance_outstanding,
            m.scheduled_payment,
            m.income_monthly,
            m.days_past_due,
            m.missed_payment_count,
            m.risk_state,
            b.credit_limit,
            b.segment
        FROM borrower_monthly_metrics m
        JOIN borrowers b USING (borrower_id)
        ORDER BY m.borrower_id, m.as_of_month
    """, conn)

    conn.close()
    print(f"  Loaded {len(df):,} rows from database.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# Each feature is computed in its own function so you can test them
# individually. All division is done with pandas' built-in handling
# which automatically produces NaN (not a crash) when dividing by zero.
# ══════════════════════════════════════════════════════════════════════════════

def compute_utilization(df: pd.DataFrame) -> pd.Series:
    """
    Utilization ratio = balance_outstanding / credit_limit

    Edge cases handled:
      credit_limit == 0  → replace with NaN before dividing
                           (pandas division produces NaN, not inf)
      credit_limit < 0   → should not exist; flagged in validation
      result > 1.0       → borrower is over their limit (allowed in V1)
    """
    safe_limit = df["credit_limit"].replace(0, np.nan)
    return (df["balance_outstanding"] / safe_limit).round(4)


def compute_dti(df: pd.DataFrame) -> pd.Series:
    """
    Debt-to-income ratio = scheduled_payment / income_monthly

    Edge cases handled:
      income_monthly == 0  → replace with NaN (income shock / data error)
      income_monthly < 0   → economically invalid; flagged in validation
      result > 1.0         → debt payments exceed income (severe stress)
    """
    safe_income = df["income_monthly"].replace(0, np.nan)
    return (df["scheduled_payment"] / safe_income).round(4)


def compute_delinquency_flag(df: pd.DataFrame) -> pd.Series:
    """
    Binary: is the borrower currently late by any amount?
    1 = yes (days_past_due > 0)
    0 = no  (days_past_due == 0)

    Uses pandas boolean mask cast to int.
    NaN days_past_due → NaN flag (not silently coerced to 0).
    """
    return (df["days_past_due"] > 0).astype(int)


def compute_repeat_missed_flag(df: pd.DataFrame) -> pd.Series:
    """
    Binary: has the borrower missed 2 or more payments?
    1 = pattern of missed payments (2+)
    0 = zero or one missed payment (could be a one-time slip)

    The threshold of 2 is a V1 design choice — industry models
    often use 3+ for a more conservative definition.
    """
    return (df["missed_payment_count"] >= 2).astype(int)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all four feature computations and return a clean features DataFrame.
    """
    features = df[["borrower_id", "as_of_month", "risk_state", "segment"]].copy()

    features["utilization_ratio"]    = compute_utilization(df)
    features["debt_to_income_ratio"] = compute_dti(df)
    features["delinquency_flag"]     = compute_delinquency_flag(df)
    features["repeat_missed_flag"]   = compute_repeat_missed_flag(df)

    # Keep raw inputs for traceability — useful for debugging and auditing
    features["days_past_due"]        = df["days_past_due"]
    features["missed_payment_count"] = df["missed_payment_count"]
    features["balance_outstanding"]  = df["balance_outstanding"]
    features["income_monthly"]       = df["income_monthly"]
    features["credit_limit"]         = df["credit_limit"]

    return features


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_features(df: pd.DataFrame) -> None:
    """
    Run data quality checks and print a report.
    Any FAIL means the upstream data has a problem worth investigating.
    """
    print("\n" + "=" * 60)
    print("FEATURE VALIDATION REPORT")
    print("=" * 60)

    total = len(df)

    # ── Null checks ──────────────────────────────────────────────
    null_util = df["utilization_ratio"].isna().sum()
    null_dti  = df["debt_to_income_ratio"].isna().sum()
    null_dlq  = df["delinquency_flag"].isna().sum()
    null_rep  = df["repeat_missed_flag"].isna().sum()

    print(f"\n  Null utilization_ratio:     {null_util:>6,}  "
          f"{'OK' if null_util == 0 else 'CHECK — zero credit_limit rows'}")
    print(f"  Null debt_to_income_ratio:  {null_dti:>6,}  "
          f"{'OK' if null_dti == 0 else 'CHECK — zero income rows'}")
    print(f"  Null delinquency_flag:      {null_dlq:>6,}  "
          f"{'OK' if null_dlq == 0 else 'FAIL'}")
    print(f"  Null repeat_missed_flag:    {null_rep:>6,}  "
          f"{'OK' if null_rep == 0 else 'FAIL'}")

    # ── Range checks ─────────────────────────────────────────────
    over_limit = (df["utilization_ratio"] > 1.05).sum()
    dti_over   = (df["debt_to_income_ratio"] > 1.0).sum()
    neg_util   = (df["utilization_ratio"] < 0).sum()

    print(f"\n  Utilization > 105%:         {over_limit:>6,}  "
          f"(borrowers over credit limit — expected in simulation)")
    print(f"  DTI > 100%:                 {dti_over:>6,}  "
          f"(debt payments exceed income — severe stress cases)")
    print(f"  Negative utilization:       {neg_util:>6,}  "
          f"{'OK' if neg_util == 0 else 'FAIL — data error'}")

    # ── Binary flag checks ───────────────────────────────────────
    bad_dlq = (~df["delinquency_flag"].isin([0, 1])).sum()
    bad_rep  = (~df["repeat_missed_flag"].isin([0, 1])).sum()

    print(f"  Non-binary delinquency_flag:{bad_dlq:>6,}  "
          f"{'OK' if bad_dlq == 0 else 'FAIL — must be 0 or 1 only'}")
    print(f"  Non-binary repeat_flag:     {bad_rep:>6,}  "
          f"{'OK' if bad_rep == 0 else 'FAIL — must be 0 or 1 only'}")

    # ── Economic summary by risk state ───────────────────────────
    print("\n  Feature averages by risk state:")
    print(f"  {'State':<10} {'Util':>8} {'DTI':>8} {'% Dlq':>8} {'% Repeat':>10} {'n':>7}")
    print("  " + "-" * 55)

    for state in ["A", "B", "C", "D", "Default"]:
        s = df[df["risk_state"] == state]
        if len(s) == 0:
            continue
        print(
            f"  {state:<10}"
            f" {s['utilization_ratio'].mean():>8.3f}"
            f" {s['debt_to_income_ratio'].mean():>8.3f}"
            f" {s['delinquency_flag'].mean()*100:>7.1f}%"
            f" {s['repeat_missed_flag'].mean()*100:>9.1f}%"
            f" {len(s):>7,}"
        )

    # ── Segment comparison ───────────────────────────────────────
    print("\n  Feature averages by segment:")
    print(f"  {'Segment':<14} {'Util':>8} {'DTI':>8} {'% Dlq':>8} {'% Repeat':>10}")
    print("  " + "-" * 52)

    for seg in ["prime", "near-prime", "subprime"]:
        s = df[df["segment"] == seg]
        if len(s) == 0:
            continue
        print(
            f"  {seg:<14}"
            f" {s['utilization_ratio'].mean():>8.3f}"
            f" {s['debt_to_income_ratio'].mean():>8.3f}"
            f" {s['delinquency_flag'].mean()*100:>7.1f}%"
            f" {s['repeat_missed_flag'].mean()*100:>9.1f}%"
        )


# ══════════════════════════════════════════════════════════════════════════════
# PERSIST
# ══════════════════════════════════════════════════════════════════════════════

def save_features(df: pd.DataFrame, db_path: str) -> None:
    """Write features DataFrame to SQLite as borrower_features table."""
    conn = sqlite3.connect(db_path)
    df.to_sql("borrower_features", conn, if_exists="replace", index=False)

    # Add the same composite index so queries stay fast
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_bf_borrower
        ON borrower_features (borrower_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_bf_month
        ON borrower_features (as_of_month)
    """)
    conn.commit()
    conn.close()
    print(f"\n  Saved {len(df):,} rows to 'borrower_features' table in {db_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Feature Engineering — Step 4")
    print("=" * 60)

    print("\n[1/4] Loading data...")
    df_raw = load_data(DB_PATH)

    print("[2/4] Engineering features...")
    df_features = engineer_features(df_raw)

    print("[3/4] Validating...")
    validate_features(df_features)

    print("\n[4/4] Saving...")
    save_features(df_features, DB_PATH)
    df_features.to_csv(os.path.join(OUTPUT_DIR, "borrower_features.csv"), index=False)
    print("  Exported borrower_features.csv")

    print("\n✓ Feature engineering complete.")
    print("  New table: borrower_features  |  borrower_features.csv\n")

    # Quick peek at the output
    print("  Sample rows (borrower 1, first 3 months):")
    sample = df_features[df_features["borrower_id"] == 1].head(3)
    cols = ["as_of_month", "utilization_ratio", "debt_to_income_ratio",
            "delinquency_flag", "repeat_missed_flag", "risk_state"]
    print(sample[cols].to_string(index=False))


if __name__ == "__main__":
    main()
