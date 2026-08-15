"""
stress_and_report.py
====================
Step 10: Stress testing + final project reporting.

Stress scenario: mild recession
  - Downgrade transitions multiplied by SHOCK_DOWN = 1.40
  - Upgrade transitions multiplied by SHOCK_UP   = 0.70
  - Each row renormalized to sum to 1.0
  - Default row left unchanged (absorbing)

Outputs
-------
  stress_results.db table  — borrower-level baseline vs stress
  final_report.png         — 6-panel summary figure
  stress_summary.csv       — portfolio comparison table
"""

import os
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DB_PATH     = os.path.join(DATA_DIR, "credit_risk.db")
STATE_ORDER = ["A", "B", "C", "D", "Default"]
N_STATES    = len(STATE_ORDER)
DEFAULT_COL = 4
HORIZON     = 12

# ── Stress parameters ─────────────────────────────────────────────────────────
SHOCK_DOWN = 1.40   # downgrade transitions get 40% heavier
SHOCK_UP   = 0.70   # upgrade transitions get 30% lighter

LGD_RULES = {
    ("prime",      True):  0.25,
    ("prime",      False): 0.35,
    ("near-prime", True):  0.35,
    ("near-prime", False): 0.45,
    ("subprime",   True):  0.50,
    ("subprime",   False): 0.65,
}


# ══════════════════════════════════════════════════════════════════════════════
# STRESS THE MATRIX
# ══════════════════════════════════════════════════════════════════════════════

def stress_matrix(M: np.ndarray,
                  shock_down: float = SHOCK_DOWN,
                  shock_up:   float = SHOCK_UP) -> np.ndarray:
    """
    Apply recession stress to the transition matrix.

    For each non-Default row i:
      - M[i,j] where j > i (downgrade): multiply by shock_down
      - M[i,j] where j < i (upgrade):   multiply by shock_up
      - M[i,i] (stay):                  set to 1 - sum(off-diagonal)
      - Renormalize row to sum exactly 1.0

    The diagonal is derived last (not shocked directly) so the
    row sum constraint is satisfied by construction.
    """
    Ms = M.copy()

    for i in range(N_STATES - 1):   # skip Default row (absorbing)
        # Apply shocks to off-diagonal elements
        for j in range(N_STATES):
            if j == i:
                continue   # handle diagonal after
            elif j > i:    # downgrade
                Ms[i, j] = M[i, j] * shock_down
            else:          # upgrade
                Ms[i, j] = M[i, j] * shock_up

        # Set diagonal = whatever is left so row sums to 1
        off_diag_sum = Ms[i, :i].sum() + Ms[i, i+1:].sum()
        Ms[i, i] = max(0.0, 1.0 - off_diag_sum)

    # Renormalize every row to handle floating point drift
    for i in range(N_STATES - 1):
        row_sum = Ms[i].sum()
        if row_sum > 0:
            Ms[i] = Ms[i] / row_sum

    # Default row stays absorbing
    Ms[4] = np.array([0, 0, 0, 0, 1.0])

    return Ms


def validate_stressed_matrix(Ms: np.ndarray) -> None:
    assert Ms.shape == (N_STATES, N_STATES)
    assert np.all(Ms >= 0), "Negative entry in stressed matrix"
    assert np.allclose(Ms.sum(axis=1), 1.0, atol=1e-9), \
        f"Rows don't sum to 1: {Ms.sum(axis=1)}"
    assert Ms[4, 4] == 1.0, "Default not absorbing"


# ══════════════════════════════════════════════════════════════════════════════
# LOAD + COMPUTE
# ══════════════════════════════════════════════════════════════════════════════

def load_matrix(db_path: str) -> np.ndarray:
    conn = sqlite3.connect(db_path)
    row  = conn.execute(
        "SELECT value FROM transition_matrix_meta WHERE key='matrix_json'"
    ).fetchone()
    conn.close()
    return np.array(json.loads(row[0]))


def load_borrowers(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("""
        SELECT
            p.borrower_id, p.current_state, p.current_state_index,
            p.pd_12m AS pd_baseline, p.ead, p.segment, b.secured_flag
        FROM borrower_pd p
        JOIN borrowers b USING (borrower_id)
    """, conn)
    conn.close()
    df["secured_flag"] = df["secured_flag"].astype(bool)
    return df


def assign_lgd(df: pd.DataFrame) -> pd.Series:
    keys = list(zip(df["segment"], df["secured_flag"]))
    return pd.Series([LGD_RULES.get(k, 0.45) for k in keys], index=df.index)


def compute_scenario(df: pd.DataFrame,
                     M_power: np.ndarray,
                     suffix: str) -> pd.DataFrame:
    """Add PD and EL columns for one scenario (baseline or stress)."""
    df = df.copy()
    df[f"pd_{suffix}"]  = M_power[df["current_state_index"].values, DEFAULT_COL]
    df[f"el_{suffix}"]  = (df[f"pd_{suffix}"] * df["lgd"] * df["ead"]).round(2)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FINAL REPORT — 6-panel figure
# ══════════════════════════════════════════════════════════════════════════════

COLORS = {
    "A":       "#1D9E75",
    "B":       "#EF9F27",
    "C":       "#D85A30",
    "D":       "#A32D2D",
    "Default": "#501313",
}
SEG_COLORS = {
    "prime":      "#534AB7",
    "near-prime": "#185FA5",
    "subprime":   "#D85A30",
}

def make_report(df: pd.DataFrame,
                M: np.ndarray,
                Ms: np.ndarray,
                M12: np.ndarray,
                Ms12: np.ndarray) -> None:

    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("#0f0f0f")
    gs  = GridSpec(3, 3, figure=fig,
                   hspace=0.52, wspace=0.38,
                   left=0.07, right=0.97,
                   top=0.93, bottom=0.06)

    ax1 = fig.add_subplot(gs[0, 0])   # baseline transition matrix heatmap
    ax2 = fig.add_subplot(gs[0, 1])   # stressed transition matrix heatmap
    ax3 = fig.add_subplot(gs[0, 2])   # 12-month PD by state: base vs stress
    ax4 = fig.add_subplot(gs[1, 0])   # EL by risk state (stacked)
    ax5 = fig.add_subplot(gs[1, 1])   # EL by segment: base vs stress
    ax6 = fig.add_subplot(gs[1, 2])   # top-15 borrowers by EL
    ax7 = fig.add_subplot(gs[2, :])   # borrower PD distribution

    panel_style = dict(facecolor="#1a1a1a")
    for ax in [ax1,ax2,ax3,ax4,ax5,ax6,ax7]:
        ax.set_facecolor("#1a1a1a")
        ax.tick_params(colors="#aaaaaa", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#333333")

    tick_kw  = dict(color="#aaaaaa", fontsize=8)
    label_kw = dict(color="#cccccc", fontsize=9)
    title_kw = dict(color="#ffffff", fontsize=10, fontweight="bold", pad=8)

    # ── Panel 1: Baseline matrix heatmap ─────────────────────────
    def draw_heatmap(ax, mat, title):
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=1,
                       aspect="auto", interpolation="nearest")
        ax.set_xticks(range(N_STATES))
        ax.set_yticks(range(N_STATES))
        ax.set_xticklabels(STATE_ORDER, **tick_kw, rotation=30)
        ax.set_yticklabels(STATE_ORDER, **tick_kw)
        ax.set_xlabel("To state", **label_kw)
        ax.set_ylabel("From state", **label_kw)
        ax.set_title(title, **title_kw)
        for i in range(N_STATES):
            for j in range(N_STATES):
                v = mat[i, j]
                txt_col = "black" if v > 0.5 else "white"
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        fontsize=7, color=txt_col)

    draw_heatmap(ax1, M,  "Baseline transition matrix")
    draw_heatmap(ax2, Ms, "Stressed transition matrix")

    # ── Panel 3: 12-month PD by state ────────────────────────────
    pd_base   = [M12[i, DEFAULT_COL] for i in range(N_STATES - 1)]
    pd_stress = [Ms12[i, DEFAULT_COL] for i in range(N_STATES - 1)]
    states_4  = STATE_ORDER[:4]
    x = np.arange(len(states_4))
    w = 0.35
    bars_b = ax3.bar(x - w/2, [v*100 for v in pd_base],
                     w, color="#3B8BD4", label="Baseline", alpha=0.9)
    bars_s = ax3.bar(x + w/2, [v*100 for v in pd_stress],
                     w, color="#D85A30", label="Stress", alpha=0.9)
    ax3.set_xticks(x)
    ax3.set_xticklabels(states_4, **tick_kw)
    ax3.set_ylabel("12-month PD (%)", **label_kw)
    ax3.set_title("12-month PD: baseline vs stress", **title_kw)
    ax3.legend(fontsize=8, facecolor="#1a1a1a",
               labelcolor="#cccccc", framealpha=0.6)
    ax3.yaxis.label.set_color("#cccccc")
    for bar in list(bars_b) + list(bars_s):
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2, h + 0.3,
                 f"{h:.1f}%", ha="center", va="bottom",
                 color="#cccccc", fontsize=7)

    # ── Panel 4: EL by risk state ─────────────────────────────────
    state_el_b = df.groupby("current_state")["el_baseline"].sum()
    state_el_s = df.groupby("current_state")["el_stress"].sum()
    bar_states = STATE_ORDER
    vals_b = [state_el_b.get(s, 0)/1000 for s in bar_states]
    vals_s = [state_el_s.get(s, 0)/1000 for s in bar_states]
    xs = np.arange(len(bar_states))
    ax4.bar(xs - 0.2, vals_b, 0.35,
            color=[COLORS[s] for s in bar_states], alpha=0.85, label="Baseline")
    ax4.bar(xs + 0.2, vals_s, 0.35,
            color=[COLORS[s] for s in bar_states], alpha=0.50,
            edgecolor=[COLORS[s] for s in bar_states],
            linewidth=1.2, label="Stress")
    ax4.set_xticks(xs)
    ax4.set_xticklabels(bar_states, **tick_kw)
    ax4.set_ylabel("Expected loss ($K)", **label_kw)
    ax4.set_title("EL by risk state", **title_kw)
    ax4.legend(fontsize=8, facecolor="#1a1a1a",
               labelcolor="#cccccc", framealpha=0.6)

    # ── Panel 5: EL by segment ────────────────────────────────────
    seg_el_b = df.groupby("segment")["el_baseline"].sum() / 1000
    seg_el_s = df.groupby("segment")["el_stress"].sum() / 1000
    segs = ["prime", "near-prime", "subprime"]
    xs5  = np.arange(len(segs))
    ax5.bar(xs5 - 0.2, [seg_el_b.get(s,0) for s in segs], 0.35,
            color=[SEG_COLORS[s] for s in segs], alpha=0.9, label="Baseline")
    ax5.bar(xs5 + 0.2, [seg_el_s.get(s,0) for s in segs], 0.35,
            color=[SEG_COLORS[s] for s in segs], alpha=0.45,
            edgecolor=[SEG_COLORS[s] for s in segs],
            linewidth=1.2, label="Stress")
    ax5.set_xticks(xs5)
    ax5.set_xticklabels(segs, **tick_kw)
    ax5.set_ylabel("Expected loss ($K)", **label_kw)
    ax5.set_title("EL by segment", **title_kw)
    ax5.legend(fontsize=8, facecolor="#1a1a1a",
               labelcolor="#cccccc", framealpha=0.6)
    for ax in [ax3, ax4, ax5]:
        ax.yaxis.label.set_color("#cccccc")

    # ── Panel 6: Top 15 borrowers by stress EL ───────────────────
    top15 = df.nlargest(15, "el_stress").reset_index(drop=True)
    y_pos = np.arange(len(top15))
    ax6.barh(y_pos, top15["el_stress"],
             color=[COLORS.get(s, "#888") for s in top15["current_state"]],
             alpha=0.85)
    ax6.barh(y_pos, top15["el_baseline"],
             color="#3B8BD4", alpha=0.45, label="Baseline")
    ax6.set_yticks(y_pos)
    ax6.set_yticklabels(
        [f"#{int(r.borrower_id)} ({r.current_state})"
         for _, r in top15.iterrows()],
        fontsize=7, color="#aaaaaa"
    )
    ax6.invert_yaxis()
    ax6.set_xlabel("Expected loss ($)", **label_kw)
    ax6.set_title("Top 15 borrowers — stress EL", **title_kw)
    ax6.xaxis.label.set_color("#cccccc")
    patches = [mpatches.Patch(color=c, label=s, alpha=0.85)
               for s, c in COLORS.items() if s != "A"]
    ax6.legend(handles=patches, fontsize=7, facecolor="#1a1a1a",
               labelcolor="#cccccc", framealpha=0.6)

    # ── Panel 7: Borrower PD distribution ────────────────────────
    bins = np.linspace(0, 1, 51)
    ax7.hist(df["pd_baseline"], bins=bins, color="#3B8BD4",
             alpha=0.75, label="Baseline PD")
    ax7.hist(df["pd_stress"],   bins=bins, color="#D85A30",
             alpha=0.60, label="Stressed PD")
    ax7.axvline(df["pd_baseline"].mean(), color="#3B8BD4",
                linestyle="--", linewidth=1.2,
                label=f"Baseline mean {df['pd_baseline'].mean():.1%}")
    ax7.axvline(df["pd_stress"].mean(),   color="#D85A30",
                linestyle="--", linewidth=1.2,
                label=f"Stress mean {df['pd_stress'].mean():.1%}")
    ax7.set_xlabel("12-month PD", **label_kw)
    ax7.set_ylabel("Number of borrowers", **label_kw)
    ax7.set_title("Borrower PD distribution — baseline vs stress", **title_kw)
    ax7.legend(fontsize=8, facecolor="#1a1a1a",
               labelcolor="#cccccc", framealpha=0.6)
    ax7.xaxis.label.set_color("#cccccc")
    ax7.yaxis.label.set_color("#cccccc")

    fig.suptitle(
        "Credit Risk Transition & Expected Loss Engine — Final Report",
        color="white", fontsize=14, fontweight="bold", y=0.975
    )

    plt.savefig(os.path.join(OUTPUT_DIR, "final_report.png"), dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("  Saved final_report.png")


# ══════════════════════════════════════════════════════════════════════════════
# PRINT COMPARISON TABLE
# ══════════════════════════════════════════════════════════════════════════════

def print_comparison(df: pd.DataFrame,
                     M: np.ndarray, Ms: np.ndarray,
                     M12: np.ndarray, Ms12: np.ndarray) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("STRESS TEST RESULTS")
    print("=" * 70)

    # Matrix change summary
    print("\n  TRANSITION MATRIX CHANGES (selected rows)")
    print(f"  {'':14} {'A→Default':>12} {'B→Default':>12}"
          f" {'C→Default':>12} {'D→Default':>12}")
    print("  " + "-" * 56)
    for label, mat in [("Baseline", M), ("Stressed", Ms)]:
        vals = [mat[i, DEFAULT_COL] for i in range(4)]
        print(f"  {label:<14}", end="")
        for v in vals:
            print(f" {v:>12.4f}", end="")
        print()

    # 12-month PD comparison
    print(f"\n  12-MONTH PD BY STARTING STATE")
    print(f"  {'State':<10} {'Baseline PD':>12} {'Stressed PD':>12}"
          f" {'Absolute Δ':>12} {'Relative Δ':>12}")
    print("  " + "-" * 50)
    for i, s in enumerate(STATE_ORDER[:4]):
        b = M12[i, DEFAULT_COL]
        st = Ms12[i, DEFAULT_COL]
        print(f"  {s:<10} {b:>12.2%} {st:>12.2%}"
              f" {st-b:>+11.2%} {(st-b)/b:>+11.1%}")

    # Portfolio EL comparison
    total_ead = df["ead"].sum()
    el_b  = df["el_baseline"].sum()
    el_s  = df["el_stress"].sum()
    el_inc = (el_s - el_b) / el_b

    print(f"\n  PORTFOLIO EXPECTED LOSS COMPARISON")
    print(f"  {'':30} {'Baseline':>14} {'Stressed':>14} {'Change':>10}")
    print("  " + "-" * 70)
    print(f"  {'Total EAD':<30} ${total_ead:>13,.0f}")
    print(f"  {'Total Expected Loss':<30} ${el_b:>13,.0f}"
          f" ${el_s:>13,.0f} {el_inc:>+9.1%}")
    print(f"  {'EL Rate (EL/EAD)':<30}"
          f" {el_b/total_ead:>14.3%} {el_s/total_ead:>14.3%}")
    print(f"  {'Additional stressed loss':<30}"
          f" ${el_s - el_b:>13,.0f}")

    # By segment
    print(f"\n  BY SEGMENT")
    print(f"  {'Segment':<14} {'Base EL':>10} {'Stress EL':>10}"
          f" {'Δ EL':>10} {'Δ%':>8}")
    print("  " + "-" * 56)
    rows = []
    for seg in ["prime", "near-prime", "subprime"]:
        s = df[df["segment"] == seg]
        b_el = s["el_baseline"].sum()
        s_el = s["el_stress"].sum()
        print(f"  {seg:<14} ${b_el:>9,.0f} ${s_el:>9,.0f}"
              f" ${s_el-b_el:>9,.0f} {(s_el-b_el)/b_el:>+7.1%}")
        rows.append({"segment": seg,
                     "el_baseline": b_el, "el_stress": s_el,
                     "change": s_el - b_el,
                     "change_pct": (s_el - b_el) / b_el})

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("Stress Testing & Final Report — Step 10")
    print("=" * 70)

    print("\n[1/6] Loading matrix and borrower data...")
    M  = load_matrix(DB_PATH)
    df = load_borrowers(DB_PATH)
    df["lgd"] = assign_lgd(df)

    print("[2/6] Applying recession stress...")
    Ms = stress_matrix(M, SHOCK_DOWN, SHOCK_UP)
    validate_stressed_matrix(Ms)

    print(f"  Stress parameters: downgrade ×{SHOCK_DOWN}, upgrade ×{SHOCK_UP}")
    print(f"  D→Default: {M[3,4]:.4f} (baseline) → {Ms[3,4]:.4f} (stressed)")
    print(f"  C→Default: {M[2,4]:.4f} (baseline) → {Ms[2,4]:.4f} (stressed)")

    print("[3/6] Computing P^12 for both scenarios...")
    M12  = np.linalg.matrix_power(M,  HORIZON)
    Ms12 = np.linalg.matrix_power(Ms, HORIZON)

    print("[4/6] Computing EL for both scenarios...")
    df = compute_scenario(df, M12,  "baseline")
    df = compute_scenario(df, Ms12, "stress")

    summary = print_comparison(df, M, Ms, M12, Ms12)

    print("\n[5/6] Building final report figure...")
    make_report(df, M, Ms, M12, Ms12)

    print("[6/6] Saving outputs...")
    conn = sqlite3.connect(DB_PATH)
    out_cols = ["borrower_id", "current_state", "segment",
                "ead", "lgd", "pd_baseline", "el_baseline",
                "pd_stress", "el_stress"]
    df[out_cols].to_sql("stress_results", conn, if_exists="replace", index=False)

    # Save stressed matrix as JSON
    conn.execute(
        "INSERT OR REPLACE INTO transition_matrix_meta VALUES (?, ?)",
        ("stressed_matrix_json", json.dumps(Ms.tolist()))
    )
    conn.commit()
    conn.close()

    summary.to_csv(os.path.join(OUTPUT_DIR, "stress_summary.csv"), index=False)
    df[out_cols].to_csv(os.path.join(OUTPUT_DIR, "stress_results.csv"), index=False)

    print("  Saved: stress_results table, stress_summary.csv, stress_results.csv")
    print("\n✓ Project complete. All steps finished.")
    print("\n  Tables in credit_risk.db:")
    conn = sqlite3.connect(DB_PATH)
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    conn.close()
    for (t,) in tables:
        print(f"    {t}")


if __name__ == "__main__":
    main()
