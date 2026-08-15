"""
generate_portfolio.py
=====================
Synthetic borrower-month panel data generator for the
Credit Risk Transition & Expected Loss Engine (Version 1).

Outputs
-------
  credit_risk.db          SQLite database with borrowers + borrower_monthly_metrics
  borrowers.csv           Flat export of borrowers table
  borrower_monthly_metrics.csv  Flat export of monthly metrics table

Design decisions
----------------
  - 1 000 borrowers, 24 monthly observations each  →  24 000 rows
  - Three segments: prime / near-prime / subprime
  - Four trajectory archetypes: stable / gradual-deterioration / shock / improving
  - DPD evolves as a stateful variable (persistent, not re-sampled each month)
  - Default is absorbing: once in Default the borrower stays there
  - Random seed fixed at 42 for full reproducibility
"""

import os
import sqlite3
import random
import math
from datetime import date, timedelta
from dateutil.relativedelta import relativedelta
import pandas as pd
import numpy as np

# ── Paths ───────────────────────────────────────────────────────────────────────
ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "credit_risk.db")

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Portfolio parameters ────────────────────────────────────────────────────────
N_BORROWERS   = 1_000
N_MONTHS      = 24
START_MONTH   = date(2022, 1, 1)   # first observation month
LGD_FIXED     = 0.45               # used only in notes; computed later in EL step


# ══════════════════════════════════════════════════════════════════════════════
# SEGMENT PROFILES
# Each segment controls origination characteristics and monthly risk behaviour.
# ══════════════════════════════════════════════════════════════════════════════

SEGMENTS = {
    "prime": {
        "weight":            0.45,          # share of portfolio
        "income_mu":         7_500,         # mean gross monthly income ($)
        "income_sigma":      1_500,
        "credit_limit_mu":   25_000,
        "credit_limit_sigma":7_000,
        "util_init_mu":      0.18,          # starting utilisation rate (balance / limit)
        "util_init_sigma":   0.08,
        "p_miss_base":       0.012,         # monthly P(miss a payment) in healthy state
        "p_recover":         0.55,          # monthly P(DPD resets if missed before)
        "income_drift_mu":   15,            # monthly income change ($, positive = growth)
        "income_drift_sigma":200,
        "balance_drift_mu":  -80,           # monthly balance change (negative = paying down)
        "balance_drift_sigma":300,
    },
    "near-prime": {
        "weight":            0.35,
        "income_mu":         4_500,
        "income_sigma":      1_000,
        "credit_limit_mu":   12_000,
        "credit_limit_sigma":3_500,
        "util_init_mu":      0.42,
        "util_init_sigma":   0.12,
        "p_miss_base":       0.055,
        "p_recover":         0.30,
        "income_drift_mu":   5,
        "income_drift_sigma":250,
        "balance_drift_mu":  30,
        "balance_drift_sigma":400,
    },
    "subprime": {
        "weight":            0.20,
        "income_mu":         2_800,
        "income_sigma":      700,
        "credit_limit_mu":   6_000,
        "credit_limit_sigma":1_500,
        "util_init_mu":      0.68,
        "util_init_sigma":   0.15,
        "p_miss_base":       0.110,
        "p_recover":         0.12,
        "income_drift_mu":   -10,
        "income_drift_sigma":300,
        "balance_drift_mu":  120,
        "balance_drift_sigma":500,
    },
}

# ══════════════════════════════════════════════════════════════════════════════
# TRAJECTORY ARCHETYPES
# Applied on top of segment probabilities to create realistic path diversity.
# ══════════════════════════════════════════════════════════════════════════════

ARCHETYPES = {
    "stable": {
        "weight":          0.55,
        "p_miss_multiplier":0.6,    # reduces segment base miss probability
        "shock_month":     None,    # no sudden shock
    },
    "gradual_deterioration": {
        "weight":          0.20,
        "p_miss_multiplier":1.8,    # elevated miss probability throughout
        "shock_month":     None,
    },
    "shock": {
        "weight":          0.15,
        "p_miss_multiplier":1.0,
        "shock_month":     "random",  # one month of severe stress (job loss analogue)
    },
    "improving": {
        "weight":          0.10,
        "p_miss_multiplier":0.4,
        "shock_month":     None,
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def add_months(d: date, n: int) -> date:
    """Return d + n calendar months, always on the 1st."""
    return (d + relativedelta(months=n)).replace(day=1)


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def weighted_choice(options: dict):
    """Pick a key from {key: weight} dict."""
    keys   = list(options.keys())
    weights= [options[k]["weight"] for k in keys]
    return random.choices(keys, weights=weights, k=1)[0]


def dpd_to_state(dpd: int) -> str:
    """Map days past due to risk state label."""
    if dpd == 0:       return "A"
    if dpd < 30:       return "B"
    if dpd < 60:       return "C"
    if dpd < 90:       return "D"
    return "Default"


# ══════════════════════════════════════════════════════════════════════════════
# ORIGINATION  —  generate the borrowers table
# ══════════════════════════════════════════════════════════════════════════════

def generate_borrowers(n: int) -> list[dict]:
    """Return a list of borrower static attribute dicts."""
    segment_labels = list(SEGMENTS.keys())
    segment_weights = [SEGMENTS[s]["weight"] for s in segment_labels]

    archetype_labels  = list(ARCHETYPES.keys())
    archetype_weights = [ARCHETYPES[a]["weight"] for a in archetype_labels]

    borrowers = []
    for bid in range(1, n + 1):
        seg = random.choices(segment_labels, weights=segment_weights, k=1)[0]
        sp  = SEGMENTS[seg]
        arc = random.choices(archetype_labels, weights=archetype_weights, k=1)[0]

        credit_limit = max(1_000, np.random.normal(sp["credit_limit_mu"], sp["credit_limit_sigma"]))
        income       = max(500,   np.random.normal(sp["income_mu"],       sp["income_sigma"]))

        # Stagger origination dates: some borrowers are seasoned, some new
        months_before_start = random.randint(0, 36)
        orig_date = add_months(START_MONTH, -months_before_start)

        borrowers.append({
            "borrower_id":      bid,
            "segment":          seg,
            "loan_type":        random.choice(["personal", "auto", "credit_card"]),
            "origination_date": orig_date,
            "credit_limit":     round(credit_limit, 2),
            "secured_flag":     random.random() < 0.30,
            # --- internal fields used during simulation, not written to DB ---
            "_archetype":       arc,
            "_income_init":     round(income, 2),
            "_util_init":       clamp(np.random.normal(sp["util_init_mu"], sp["util_init_sigma"]), 0.01, 0.98),
        })

    return borrowers


# ══════════════════════════════════════════════════════════════════════════════
# TRAJECTORY SIMULATION  —  generate borrower_monthly_metrics rows
# ══════════════════════════════════════════════════════════════════════════════

def simulate_trajectory(borrower: dict, n_months: int, start: date) -> list[dict]:
    """
    Simulate n_months of monthly observations for one borrower.
    Returns a list of row dicts matching the borrower_monthly_metrics schema.
    """
    seg = borrower["segment"]
    arc = borrower["_archetype"]
    sp  = SEGMENTS[seg]
    ap  = ARCHETYPES[arc]

    credit_limit = borrower["credit_limit"]
    income       = borrower["_income_init"]
    balance      = round(credit_limit * borrower["_util_init"], 2)
    dpd          = 0                          # current days past due
    missed_count = 0                          # cumulative missed payments
    in_default   = False

    # If this is a shock archetype, pick the shock month randomly in month 4–18
    shock_month_idx = random.randint(4, min(18, n_months - 1)) if ap["shock_month"] == "random" else None

    rows = []
    for m in range(n_months):
        as_of = add_months(start, m)

        # ── Default is absorbing ─────────────────────────────────────────────
        if in_default:
            scheduled_payment = round(balance * 0.025, 2)   # contractual; irrelevant post-default
            rows.append({
                "borrower_id":          borrower["borrower_id"],
                "as_of_month":          as_of,
                "income_monthly":       round(income, 2),
                "balance_outstanding":  round(balance, 2),
                "scheduled_payment":    scheduled_payment,
                "unused_commitment":    0.00,
                "missed_payment_count": missed_count,
                "days_past_due":        dpd,
                "risk_state":           "Default",
            })
            continue

        # ── Income evolution ─────────────────────────────────────────────────
        income += np.random.normal(sp["income_drift_mu"], sp["income_drift_sigma"])
        income  = max(300, income)

        # ── Balance evolution ────────────────────────────────────────────────
        balance_delta = np.random.normal(sp["balance_drift_mu"], sp["balance_drift_sigma"])

        # Improving archetype actively pays down
        if arc == "improving":
            balance_delta -= 150

        balance += balance_delta
        balance  = clamp(balance, 0, credit_limit * 1.05)   # slight over-limit allowed

        # ── Miss-payment decision ────────────────────────────────────────────
        p_miss = sp["p_miss_base"] * ap["p_miss_multiplier"]

        # Shock month: temporary spike in miss probability
        if shock_month_idx is not None and m == shock_month_idx:
            p_miss = min(0.95, p_miss * 8)

        # Borrowers already delinquent are stickier
        if dpd > 0:
            p_miss = min(0.90, p_miss * 2.5)

        # Improving archetype has accelerating recovery
        if arc == "improving" and m > 6:
            p_miss = max(0.002, p_miss * 0.5)

        missed_this_month = random.random() < p_miss

        # ── DPD state machine ────────────────────────────────────────────────
        if missed_this_month:
            missed_count += 1
            dpd = dpd + 30 if dpd > 0 else 15   # first miss ≈ 15 DPD; each subsequent +30
            dpd = min(dpd, 120)
        else:
            # Partial recovery: DPD declines if borrower catches up
            if dpd > 0 and random.random() < sp["p_recover"]:
                dpd = max(0, dpd - 30)

        # ── Check for default ────────────────────────────────────────────────
        if dpd >= 90:
            in_default = True
            dpd = 90   # pin at 90 for the month of default

        # ── Scheduled payment (contractual obligation) ────────────────────────
        # Approximation: 2.5% of outstanding balance per month
        scheduled_payment = round(max(25, balance * 0.025), 2)

        # ── Unused commitment ────────────────────────────────────────────────
        unused = max(0, credit_limit - balance)

        rows.append({
            "borrower_id":          borrower["borrower_id"],
            "as_of_month":          as_of,
            "income_monthly":       round(income, 2),
            "balance_outstanding":  round(balance, 2),
            "scheduled_payment":    scheduled_payment,
            "unused_commitment":    round(unused, 2),
            "missed_payment_count": missed_count,
            "days_past_due":        dpd,
            "risk_state":           dpd_to_state(dpd),
        })

    return rows


# ══════════════════════════════════════════════════════════════════════════════
# DATABASE LOAD
# ══════════════════════════════════════════════════════════════════════════════

def load_to_sqlite(df_borrowers: pd.DataFrame,
                   df_metrics:   pd.DataFrame,
                   db_path:      str = DB_PATH) -> None:
    """Create schema and load both DataFrames into SQLite."""
    conn = sqlite3.connect(db_path)
    cur  = conn.cursor()

    cur.executescript("""
        DROP TABLE IF EXISTS borrower_monthly_metrics;
        DROP TABLE IF EXISTS borrowers;

        CREATE TABLE borrowers (
            borrower_id       INTEGER  PRIMARY KEY,
            segment           TEXT     NOT NULL,
            loan_type         TEXT     NOT NULL,
            origination_date  TEXT     NOT NULL,
            credit_limit      REAL     NOT NULL,
            secured_flag      INTEGER  NOT NULL
        );

        CREATE TABLE borrower_monthly_metrics (
            borrower_id           INTEGER  NOT NULL REFERENCES borrowers(borrower_id),
            as_of_month           TEXT     NOT NULL,
            income_monthly        REAL     NOT NULL,
            balance_outstanding   REAL     NOT NULL,
            scheduled_payment     REAL     NOT NULL,
            unused_commitment     REAL     NOT NULL,
            missed_payment_count  INTEGER  NOT NULL,
            days_past_due         INTEGER  NOT NULL,
            risk_state            TEXT     NOT NULL,
            PRIMARY KEY (borrower_id, as_of_month)
        );

        CREATE INDEX idx_bmm_borrower ON borrower_monthly_metrics (borrower_id);
        CREATE INDEX idx_bmm_month    ON borrower_monthly_metrics (as_of_month);
    """)

    df_borrowers.to_sql("borrowers",                conn, if_exists="append", index=False)
    df_metrics.to_sql(  "borrower_monthly_metrics", conn, if_exists="append", index=False)

    conn.commit()
    conn.close()


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION QUERIES
# ══════════════════════════════════════════════════════════════════════════════

def run_validation(db_path: str = DB_PATH) -> dict:
    """Run data quality checks and return a dict of results."""
    conn = sqlite3.connect(db_path)

    checks = {}

    # Row counts
    checks["n_borrowers"] = conn.execute(
        "SELECT COUNT(*) FROM borrowers").fetchone()[0]
    checks["n_metric_rows"] = conn.execute(
        "SELECT COUNT(*) FROM borrower_monthly_metrics").fetchone()[0]

    # Duplicate composite key check (should be 0)
    checks["duplicate_borrower_months"] = conn.execute("""
        SELECT COUNT(*) FROM (
            SELECT borrower_id, as_of_month, COUNT(*) AS c
            FROM borrower_monthly_metrics
            GROUP BY borrower_id, as_of_month
            HAVING c > 1
        )""").fetchone()[0]

    # Null risk_state check (should be 0)
    checks["null_risk_states"] = conn.execute(
        "SELECT COUNT(*) FROM borrower_monthly_metrics WHERE risk_state IS NULL"
    ).fetchone()[0]

    # State distribution
    state_rows = conn.execute("""
        SELECT risk_state, COUNT(*) as n,
               ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM borrower_monthly_metrics), 2) as pct
        FROM borrower_monthly_metrics
        GROUP BY risk_state
        ORDER BY CASE risk_state
            WHEN 'A'       THEN 1
            WHEN 'B'       THEN 2
            WHEN 'C'       THEN 3
            WHEN 'D'       THEN 4
            WHEN 'Default' THEN 5 END
    """).fetchall()
    checks["state_distribution"] = state_rows

    # Default rate by segment
    seg_default = conn.execute("""
        SELECT b.segment,
               COUNT(DISTINCT b.borrower_id)                       AS borrowers,
               COUNT(DISTINCT CASE WHEN m.risk_state = 'Default'
                                   THEN b.borrower_id END)         AS defaulted,
               ROUND(100.0 * COUNT(DISTINCT CASE WHEN m.risk_state = 'Default'
                                   THEN b.borrower_id END)
                     / COUNT(DISTINCT b.borrower_id), 1)           AS default_rate_pct
        FROM borrowers b
        JOIN borrower_monthly_metrics m USING (borrower_id)
        GROUP BY b.segment
    """).fetchall()
    checks["segment_default_rates"] = seg_default

    # Absorbing-state check: no borrower should exit Default (should be 0)
    checks["default_escapes"] = conn.execute("""
        WITH ranked AS (
            SELECT borrower_id, as_of_month, risk_state,
                   LAG(risk_state) OVER (PARTITION BY borrower_id ORDER BY as_of_month) AS prev_state
            FROM borrower_monthly_metrics
        )
        SELECT COUNT(*) FROM ranked
        WHERE prev_state = 'Default' AND risk_state != 'Default'
    """).fetchone()[0]

    # Archetype distribution
    arc_dist = conn.execute("""
        SELECT segment, COUNT(*) as n FROM borrowers GROUP BY segment
    """).fetchall()
    checks["segment_counts"] = arc_dist

    conn.close()
    return checks


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Credit Risk Synthetic Data Generator — V1")
    print("=" * 60)

    # 1. Origination
    print(f"\n[1/4] Generating {N_BORROWERS} borrowers...")
    borrowers_raw = generate_borrowers(N_BORROWERS)

    # Build clean borrowers DataFrame (strip internal _ fields)
    df_borrowers = pd.DataFrame([
        {k: v for k, v in b.items() if not k.startswith("_")}
        for b in borrowers_raw
    ])
    df_borrowers["origination_date"] = df_borrowers["origination_date"].astype(str)
    df_borrowers["secured_flag"]     = df_borrowers["secured_flag"].astype(int)

    # 2. Trajectory simulation
    print(f"[2/4] Simulating {N_MONTHS}-month trajectories...")
    all_metrics = []
    for b in borrowers_raw:
        rows = simulate_trajectory(b, N_MONTHS, START_MONTH)
        all_metrics.extend(rows)

    df_metrics = pd.DataFrame(all_metrics)
    df_metrics["as_of_month"] = df_metrics["as_of_month"].astype(str)

    print(f"      → {len(df_metrics):,} borrower-month rows generated")

    # 3. Load to SQLite
    print("[3/4] Loading into SQLite (credit_risk.db)...")
    load_to_sqlite(df_borrowers, df_metrics, DB_PATH)

    # 4. Export CSVs
    print("[4/4] Exporting CSVs...")
    df_borrowers.to_csv(os.path.join(OUTPUT_DIR, "borrowers.csv"), index=False)
    df_metrics.to_csv(os.path.join(OUTPUT_DIR, "borrower_monthly_metrics.csv"), index=False)

    # 5. Validation report
    print("\n" + "=" * 60)
    print("VALIDATION REPORT")
    print("=" * 60)

    v = run_validation(DB_PATH)

    print(f"\n  Borrowers:              {v['n_borrowers']:>8,}")
    print(f"  Borrower-month rows:    {v['n_metric_rows']:>8,}")
    print(f"  Duplicate PK pairs:     {v['duplicate_borrower_months']:>8,}  ← must be 0")
    print(f"  Null risk_states:       {v['null_risk_states']:>8,}  ← must be 0")
    print(f"  Default escapes:        {v['default_escapes']:>8,}  ← must be 0")

    print("\n  State distribution:")
    print(f"  {'State':<12} {'Rows':>8}  {'%':>6}")
    print("  " + "-" * 28)
    for state, n, pct in v["state_distribution"]:
        bar = "█" * int(pct / 2)
        print(f"  {state:<12} {n:>8,}  {pct:>5.1f}%  {bar}")

    print("\n  Default rate by segment:")
    print(f"  {'Segment':<14} {'Borrowers':>10} {'Defaulted':>10} {'Rate %':>8}")
    print("  " + "-" * 46)
    for seg, n_b, n_d, rate in v["segment_default_rates"]:
        print(f"  {seg:<14} {n_b:>10,} {n_d:>10,} {rate:>7.1f}%")

    print("\n  Segment counts in borrowers table:")
    for seg, n in v["segment_counts"]:
        print(f"    {seg:<14} {n:,}")

    print("\n✓ Data generation complete.")
    print("  Files: credit_risk.db  |  borrowers.csv  |  borrower_monthly_metrics.csv\n")


if __name__ == "__main__":
    main()
