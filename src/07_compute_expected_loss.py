"""
compute_expected_loss.py
========================
Step 9: Compute borrower-level and portfolio-level expected loss.

EL_i = PD_i × LGD_i × EAD_i

  PD  = 12-month default probability from P^12 (borrower_pd table)
  EAD = balance_outstanding — what the borrower still owes
  LGD = assigned by segment + secured_flag (see LGD_RULES below)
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

# ── LGD rules — loss severity by segment and collateral ──────────────────────
# Key: (segment, secured_flag)   Value: LGD fraction
LGD_RULES = {
    ("prime",      True):  0.25,   # prime + collateral: best recovery
    ("prime",      False): 0.35,   # prime + unsecured
    ("near-prime", True):  0.35,   # near-prime + collateral
    ("near-prime", False): 0.45,   # near-prime + unsecured
    ("subprime",   True):  0.50,   # subprime + collateral: harder to recover
    ("subprime",   False): 0.65,   # subprime + unsecured: worst recovery
}
LGD_DEFAULT = 0.45   # fallback


# ══════════════════════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════════════════════

def load_data(db_path: str) -> pd.DataFrame:
    """
    Join borrower_pd (has PD + EAD) with borrowers (has segment + secured_flag).
    Everything needed to compute EL lives in these two tables.
    """
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("""
        SELECT
            p.borrower_id,
            p.current_state,
            p.current_state_index,
            p.pd_12m,
            p.ead,
            p.segment,
            b.secured_flag
        FROM borrower_pd p
        JOIN borrowers b USING (borrower_id)
        ORDER BY p.borrower_id
    """, conn)
    conn.close()

    # SQLite stores booleans as 0/1 integers — convert to Python bool
    df["secured_flag"] = df["secured_flag"].astype(bool)
    print(f"  Loaded {len(df):,} borrowers.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ASSIGN LGD
# ══════════════════════════════════════════════════════════════════════════════

def assign_lgd(df: pd.DataFrame) -> pd.Series:
    """
    Map (segment, secured_flag) → LGD using the LGD_RULES dictionary.

    Using .map() on a tuple key is clean and easy to audit.
    If the key isn't found, falls back to LGD_DEFAULT.
    """
    key_series = list(zip(df["segment"], df["secured_flag"]))
    return pd.Series(
        [LGD_RULES.get(k, LGD_DEFAULT) for k in key_series],
        index=df.index
    )


# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE EL
# ══════════════════════════════════════════════════════════════════════════════

def compute_expected_loss(df: pd.DataFrame) -> pd.DataFrame:
    """
    EL = PD × LGD × EAD — fully vectorized, no loops.

    All three columns are pandas Series, so multiplication
    operates element-wise across all 1,000 rows simultaneously.
    """
    df = df.copy()
    df["lgd"]           = assign_lgd(df)
    df["expected_loss"] = (df["pd_12m"] * df["lgd"] * df["ead"]).round(2)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION + REPORTING
# ══════════════════════════════════════════════════════════════════════════════

def report(df: pd.DataFrame) -> None:
    print("\n" + "=" * 65)
    print("EXPECTED LOSS REPORT")
    print("=" * 65)

    total_ead = df["ead"].sum()
    total_el  = df["expected_loss"].sum()
    el_rate   = total_el / total_ead

    # ── Portfolio headline ────────────────────────────────────────
    print(f"\n  PORTFOLIO SUMMARY")
    print(f"  {'Borrowers:':<28} {len(df):>10,}")
    print(f"  {'Total EAD:':<28} ${total_ead:>12,.2f}")
    print(f"  {'Total Expected Loss:':<28} ${total_el:>12,.2f}")
    print(f"  {'EL Rate (EL / EAD):':<28} {el_rate:>11.3%}")
    print(f"  {'Avg EL per borrower:':<28} ${total_el/len(df):>12,.2f}")

    # ── By risk state ─────────────────────────────────────────────
    print(f"\n  BY RISK STATE")
    print(f"  {'State':<10} {'N':>6} {'Avg PD':>8} {'Avg LGD':>8}"
          f" {'Avg EAD':>10} {'Total EL':>12} {'EL Rate':>8}")
    print("  " + "-" * 68)

    state_order = ["A", "B", "C", "D", "Default"]
    for state in state_order:
        s = df[df["current_state"] == state]
        if len(s) == 0:
            continue
        s_ead = s["ead"].sum()
        s_el  = s["expected_loss"].sum()
        print(
            f"  {state:<10} {len(s):>6,}"
            f" {s['pd_12m'].mean():>8.2%}"
            f" {s['lgd'].mean():>8.2%}"
            f" {s['ead'].mean():>10,.0f}"
            f" ${s_el:>10,.0f}"
            f" {s_el/s_ead:>8.3%}" if s_ead > 0 else ""
        )

    # ── By segment ────────────────────────────────────────────────
    print(f"\n  BY SEGMENT")
    print(f"  {'Segment':<14} {'N':>6} {'Total EAD':>12}"
          f" {'Total EL':>12} {'EL Rate':>8} {'Avg LGD':>8}")
    print("  " + "-" * 64)

    for seg in ["prime", "near-prime", "subprime"]:
        s = df[df["segment"] == seg]
        if len(s) == 0:
            continue
        s_ead = s["ead"].sum()
        s_el  = s["expected_loss"].sum()
        print(
            f"  {seg:<14} {len(s):>6,}"
            f" ${s_ead:>11,.0f}"
            f" ${s_el:>11,.0f}"
            f" {s_el/s_ead:>8.3%}"
            f" {s['lgd'].mean():>8.2%}"
        )

    # ── EL concentration ──────────────────────────────────────────
    # What % of borrowers account for 80% of EL?
    df_sorted = df.sort_values("expected_loss", ascending=False).copy()
    df_sorted["cumulative_el"] = df_sorted["expected_loss"].cumsum()
    threshold = 0.80 * total_el
    n_top = (df_sorted["cumulative_el"] <= threshold).sum() + 1
    print(f"\n  EL CONCENTRATION")
    print(f"  Top {n_top} borrowers ({100*n_top/len(df):.1f}%) "
          f"account for 80% of total expected loss.")
    print(f"  Top 10 borrowers by expected loss:")
    print(f"  {'ID':>6} {'State':>8} {'Segment':>12}"
          f" {'PD':>8} {'LGD':>6} {'EAD':>10} {'EL':>10}")
    print("  " + "-" * 66)
    for _, row in df_sorted.head(10).iterrows():
        print(
            f"  {int(row['borrower_id']):>6}"
            f" {row['current_state']:>8}"
            f" {row['segment']:>12}"
            f" {row['pd_12m']:>8.2%}"
            f" {row['lgd']:>6.2f}"
            f" ${row['ead']:>9,.0f}"
            f" ${row['expected_loss']:>9,.0f}"
        )

    # ── Validation checks ─────────────────────────────────────────
    print(f"\n  VALIDATION CHECKS")
    checks = {
        "No negative EL":          (df["expected_loss"] >= 0).all(),
        "No EL > EAD":             (df["expected_loss"] <= df["ead"]).all(),
        "No null EL":              df["expected_loss"].notna().all(),
        "All LGD in [0.25, 0.65]": df["lgd"].between(0.24, 0.66).all(),
        "Default PD = 1.0":        (
            df[df["current_state"]=="Default"]["pd_12m"] == 1.0
        ).all(),
    }
    for check, result in checks.items():
        print(f"  {'OK' if result else 'FAIL':<6} {check}")


# ══════════════════════════════════════════════════════════════════════════════
# PERSIST
# ══════════════════════════════════════════════════════════════════════════════

def save(df: pd.DataFrame, db_path: str) -> None:
    out_cols = [
        "borrower_id", "current_state", "pd_12m",
        "ead", "lgd", "expected_loss", "segment", "secured_flag",
    ]
    conn = sqlite3.connect(db_path)
    df[out_cols].to_sql("expected_loss", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    print(f"\n  Saved {len(df):,} rows to 'expected_loss' table.")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("Expected Loss Computation — Step 9")
    print("=" * 65)

    print("\n[1/4] Loading data...")
    df = load_data(DB_PATH)

    print("[2/4] Computing EL = PD × LGD × EAD...")
    df = compute_expected_loss(df)

    print("[3/4] Reporting...")
    report(df)

    print("\n[4/4] Saving...")
    save(df, DB_PATH)
    df.to_csv(os.path.join(OUTPUT_DIR, "expected_loss.csv"), index=False)
    print("  Exported expected_loss.csv")
    print("\n✓ Expected loss computation complete.")
    print("  New table: expected_loss\n")


if __name__ == "__main__":
    main()
