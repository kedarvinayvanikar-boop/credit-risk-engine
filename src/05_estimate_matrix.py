"""
estimate_matrix.py
==================
Step 7: Estimate the one-step transition probability matrix.

Reads borrower_transitions, computes empirical conditional
probabilities p_hat(a→b) = N(a→b) / N(a→*), assembles a
validated NumPy matrix, and saves everything to the database.

Math: row-stochastic matrix where
  - every entry ∈ [0, 1]
  - every row sums to 1.0
  - Default row = [0, 0, 0, 0, 1]  (absorbing)
"""

import os
import sqlite3
import json
import numpy as np
import pandas as pd

ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DB_PATH    = os.path.join(DATA_DIR, "credit_risk.db")
STATE_ORDER = ["A", "B", "C", "D", "Default"]
N_STATES    = len(STATE_ORDER)
STATE_INDEX = {s: i for i, s in enumerate(STATE_ORDER)}


# ══════════════════════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════════════════════

def load_transitions(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT from_state, to_state, from_index, to_index FROM borrower_transitions",
        conn
    )
    conn.close()
    print(f"  Loaded {len(df):,} transitions.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ESTIMATE
# ══════════════════════════════════════════════════════════════════════════════

def estimate_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Build a 5×5 row-stochastic transition matrix from raw transitions.

    Method
    ------
    1. Count all (from_state, to_state) pairs  → N_ab
    2. Compute row totals for each from_state  → N_a*
    3. Divide N_ab / N_a* for each pair        → p_hat_ab
    4. Assemble into a NumPy array using state indices

    The resulting matrix M is indexed M[from_index, to_index].
    M[0, 1] = probability of moving from A to B in one month.
    """

    # ── Step 1: Count pairs ────────────────────────────────────────
    counts = (
        df.groupby(["from_index", "to_index"])
        .size()
        .reset_index(name="n")
    )

    # ── Step 2: Row totals ─────────────────────────────────────────
    row_totals = counts.groupby("from_index")["n"].sum().rename("n_total")
    counts = counts.join(row_totals, on="from_index")

    # ── Step 3: Probabilities ──────────────────────────────────────
    counts["prob"] = counts["n"] / counts["n_total"]

    # ── Step 4: Assemble into NumPy matrix ─────────────────────────
    # Start with all zeros — states never observed stay at 0
    M = np.zeros((N_STATES, N_STATES))

    for _, row in counts.iterrows():
        i = int(row["from_index"])
        j = int(row["to_index"])
        M[i, j] = row["prob"]

    # Guarantee Default row is exactly absorbing [0,0,0,0,1]
    # (floating point arithmetic can introduce tiny rounding errors)
    M[4, :] = 0.0
    M[4, 4] = 1.0

    return M


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_matrix(M: np.ndarray) -> bool:
    print("\n" + "=" * 60)
    print("TRANSITION MATRIX VALIDATION")
    print("=" * 60)

    all_pass = True

    # ── Shape ─────────────────────────────────────────────────────
    ok = M.shape == (N_STATES, N_STATES)
    print(f"\n  Shape {M.shape}:         {'OK' if ok else 'FAIL — expected (5,5)'}")
    all_pass &= ok

    # ── All entries non-negative ───────────────────────────────────
    ok = np.all(M >= 0)
    print(f"  All entries ≥ 0:       {'OK' if ok else 'FAIL — negative probabilities'}")
    all_pass &= ok

    # ── All entries ≤ 1 ───────────────────────────────────────────
    ok = np.all(M <= 1)
    print(f"  All entries ≤ 1:       {'OK' if ok else 'FAIL — entries exceed 1.0'}")
    all_pass &= ok

    # ── Each row sums to 1 (row-stochastic) ───────────────────────
    row_sums = M.sum(axis=1)
    ok = np.allclose(row_sums, 1.0, atol=1e-6)
    print(f"  All rows sum to 1.0:   {'OK' if ok else 'FAIL — matrix is not row-stochastic'}")
    if not ok:
        for i, s in enumerate(row_sums):
            if not np.isclose(s, 1.0, atol=1e-6):
                print(f"    Row {STATE_ORDER[i]}: sum = {s:.8f}")
    all_pass &= ok

    # ── Default row is absorbing ───────────────────────────────────
    ok = np.isclose(M[4, 4], 1.0) and np.allclose(M[4, :4], 0.0)
    print(f"  Default absorbing:     {'OK' if ok else 'FAIL — Default row is not [0,0,0,0,1]'}")
    all_pass &= ok

    # ── Print the matrix ──────────────────────────────────────────
    print(f"\n  One-step transition matrix P:")
    print(f"  {'':10}", end="")
    for s in STATE_ORDER:
        print(f"  {s:>9}", end="")
    print()
    print("  " + "-" * 60)
    for i, from_s in enumerate(STATE_ORDER):
        print(f"  {from_s:<10}", end="")
        for j in range(N_STATES):
            val = M[i, j]
            marker = " *" if val == M[i].max() else "  "
            print(f"  {val:>7.4f}{marker[0]}", end="")
        print(f"  (Σ={M[i].sum():.4f})")

    print("\n  (* = highest probability in row — the most likely next state)")
    print(f"\n  Overall: {'ALL CHECKS PASSED ✓' if all_pass else 'SOME CHECKS FAILED ✗'}")
    return all_pass


# ══════════════════════════════════════════════════════════════════════════════
# PERSIST
# ══════════════════════════════════════════════════════════════════════════════

def save_matrix(M: np.ndarray, df_trans: pd.DataFrame, db_path: str) -> None:
    """
    Save the matrix in two forms:
      1. Long-format table (one row per from/to pair) — easy to query
      2. JSON blob in a metadata table — easy to reload as NumPy array
    """
    conn = sqlite3.connect(db_path)

    # ── Long-format table ──────────────────────────────────────────
    # Count raw transitions for reference
    counts = (
        df_trans.groupby(["from_state", "to_state", "from_index", "to_index"])
        .size()
        .reset_index(name="n_transitions")
    )
    row_totals = (
        df_trans.groupby("from_state")
        .size()
        .reset_index(name="n_from_total")
    )
    long_df = counts.merge(row_totals, on="from_state")
    long_df["transition_prob"] = (
        long_df["n_transitions"] / long_df["n_from_total"]
    ).round(6)
    long_df = long_df.sort_values(["from_index", "to_index"])

    long_df.to_sql("transition_matrix_long", conn, if_exists="replace", index=False)

    # ── JSON blob for easy NumPy reload ───────────────────────────
    conn.execute("DROP TABLE IF EXISTS transition_matrix_meta")
    conn.execute("""
        CREATE TABLE transition_matrix_meta (
            key   TEXT PRIMARY KEY,
            value TEXT
        )
    """)
    conn.execute(
        "INSERT INTO transition_matrix_meta VALUES (?, ?)",
        ("matrix_json", json.dumps(M.tolist()))
    )
    conn.execute(
        "INSERT INTO transition_matrix_meta VALUES (?, ?)",
        ("state_order", json.dumps(STATE_ORDER))
    )

    conn.commit()
    conn.close()
    print(f"  Saved transition_matrix_long and transition_matrix_meta to {db_path}")


def load_matrix_from_db(db_path: str) -> np.ndarray:
    """Reload the matrix from the JSON blob — use this in later steps."""
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT value FROM transition_matrix_meta WHERE key = 'matrix_json'"
    ).fetchone()
    conn.close()
    return np.array(json.loads(row[0]))


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Transition Matrix Estimation — Step 7")
    print("=" * 60)

    print("\n[1/4] Loading transitions...")
    df = load_transitions(DB_PATH)

    print("[2/4] Estimating matrix...")
    M = estimate_matrix(df)

    print("[3/4] Validating...")
    validate_matrix(M)

    print("\n[4/4] Saving...")
    save_matrix(M, df, DB_PATH)

    # ── Export readable CSV of the matrix ─────────────────────────
    matrix_df = pd.DataFrame(
        M,
        index=[f"from_{s}" for s in STATE_ORDER],
        columns=[f"to_{s}" for s in STATE_ORDER]
    )
    matrix_df.to_csv(os.path.join(OUTPUT_DIR, "transition_matrix.csv"))
    print("  Exported transition_matrix.csv")

    print("\n✓ Matrix estimation complete.")
    print("  Tables: transition_matrix_long | transition_matrix_meta\n")

    # ── Show what matrix exponentiation looks like ─────────────────
    print("  Preview: 12-month matrix M¹² (matrix raised to 12th power)")
    print("  This is next step's input — the 12-month PD lives in column 4.")
    M12 = np.linalg.matrix_power(M, 12)
    print(f"\n  {'':10}", end="")
    for s in STATE_ORDER:
        print(f"  {s:>9}", end="")
    print()
    print("  " + "-" * 60)
    for i, from_s in enumerate(STATE_ORDER):
        print(f"  {from_s:<10}", end="")
        for j in range(N_STATES):
            print(f"  {M12[i,j]:>9.4f}", end="")
        print()
    print("\n  Column 'Default' = 12-month PD for each starting state.")


if __name__ == "__main__":
    main()
