"""
dashboard.py
============
Reads credit_risk.db, generates a self-contained interactive
HTML dashboard, and opens it automatically in your browser.

Add this to your pipeline — run after 08_stress_and_report.py
"""

import sqlite3
import json
import webbrowser
import os
import tempfile

ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "credit_risk.db")


def load_data(db_path):
    conn = sqlite3.connect(db_path)

    data = {}

    # Portfolio summary
    data["n_borrowers"]  = conn.execute("SELECT COUNT(*) FROM borrowers").fetchone()[0]
    data["total_ead"]    = conn.execute("SELECT SUM(ead) FROM expected_loss").fetchone()[0]
    data["total_el_b"]   = conn.execute("SELECT SUM(el_baseline) FROM stress_results").fetchone()[0]
    data["total_el_s"]   = conn.execute("SELECT SUM(el_stress)   FROM stress_results").fetchone()[0]

    # State distribution (borrower count at snapshot)
    data["state_counts"] = dict(conn.execute(
        "SELECT current_state, COUNT(*) FROM borrower_pd GROUP BY current_state"
    ).fetchall())

    # 12-month PD by state — baseline and stress
    pd_rows = conn.execute("""
        SELECT p.current_state, p.pd_12m,
               s.pd_stress
        FROM borrower_pd p
        JOIN stress_results s USING (borrower_id)
    """).fetchall()
    state_pd = {}
    for state, pd_b, pd_s in pd_rows:
        if state not in state_pd:
            state_pd[state] = {"base": [], "stress": []}
        state_pd[state]["base"].append(pd_b)
        state_pd[state]["stress"].append(pd_s)
    data["pd_by_state"] = {
        s: {
            "base":   round(sum(v["base"])   / len(v["base"]),   4),
            "stress": round(sum(v["stress"]) / len(v["stress"]), 4),
        }
        for s, v in state_pd.items()
    }

    # EL by segment
    seg_rows = conn.execute("""
        SELECT segment,
               SUM(el_baseline) AS el_b,
               SUM(el_stress)   AS el_s,
               SUM(ead)         AS ead
        FROM stress_results
        GROUP BY segment
    """).fetchall()
    data["seg_el"] = [
        {"segment": r[0], "el_base": round(r[1], 2),
         "el_stress": round(r[2], 2), "ead": round(r[3], 2)}
        for r in seg_rows
    ]

    # EL by risk state
    state_el = conn.execute("""
        SELECT current_state,
               SUM(el_baseline) AS el_b,
               SUM(el_stress)   AS el_s,
               COUNT(*)         AS n
        FROM stress_results
        GROUP BY current_state
        ORDER BY CASE current_state
            WHEN 'A' THEN 1 WHEN 'B' THEN 2 WHEN 'C' THEN 3
            WHEN 'D' THEN 4 WHEN 'Default' THEN 5 END
    """).fetchall()
    data["state_el"] = [
        {"state": r[0], "el_base": round(r[1], 2),
         "el_stress": round(r[2], 2), "n": r[3]}
        for r in state_el
    ]

    # Transition matrix
    tm_rows = conn.execute("""
        SELECT from_state, to_state, transition_prob
        FROM transition_matrix_long
        ORDER BY from_index, to_index
    """).fetchall()
    states = ["A", "B", "C", "D", "Default"]
    matrix = {s: {t: 0.0 for t in states} for s in states}
    for from_s, to_s, prob in tm_rows:
        matrix[from_s][to_s] = round(prob, 4)
    data["transition_matrix"] = matrix

    # Top 15 borrowers by stress EL
    top = conn.execute("""
        SELECT borrower_id, current_state, segment,
               ROUND(pd_stress, 4),
               ROUND(el_baseline, 2),
               ROUND(el_stress, 2),
               ROUND(ead, 2)
        FROM stress_results
        ORDER BY el_stress DESC
        LIMIT 15
    """).fetchall()
    data["top_borrowers"] = [
        {"id": r[0], "state": r[1], "segment": r[2],
         "pd_stress": r[3], "el_base": r[4],
         "el_stress": r[5], "ead": r[6]}
        for r in top
    ]

    # Monthly state distribution over time (for timeline chart)
    timeline = conn.execute("""
        SELECT as_of_month, credit_state, COUNT(*) AS n
        FROM borrower_states
        GROUP BY as_of_month, credit_state
        ORDER BY as_of_month
    """).fetchall()
    months = sorted(set(r[0] for r in timeline))
    tl_data = {s: [] for s in states}
    for month in months:
        month_rows = {r[1]: r[2] for r in timeline if r[0] == month}
        for s in states:
            tl_data[s].append(month_rows.get(s, 0))
    data["timeline"] = {"months": months, "series": tl_data}

    conn.close()
    return data


def build_html(data):
    d = json.dumps(data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Credit Risk Engine — Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

  :root {{
    --bg:       #0a0e1a;
    --surface:  #111827;
    --surface2: #1c2433;
    --border:   #1f2d42;
    --accent:   #3b82f6;
    --accent2:  #10b981;
    --gold:     #f59e0b;
    --danger:   #ef4444;
    --text:     #e2e8f0;
    --muted:    #64748b;
    --A:  #10b981; --B: #f59e0b; --C: #f97316;
    --D:  #ef4444; --Def: #7c3aed;
    --prime: #3b82f6; --near: #06b6d4; --sub: #f97316;
  }}

  * {{ margin:0; padding:0; box-sizing:border-box; }}

  body {{
    font-family: 'DM Sans', sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    padding: 0 0 60px 0;
  }}

  /* ── Header ── */
  .header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
    border-bottom: 1px solid var(--border);
    padding: 32px 40px 28px;
    position: relative;
    overflow: hidden;
  }}
  .header::before {{
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(59,130,246,0.15) 0%, transparent 70%);
    pointer-events: none;
  }}
  .header-tag {{
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    color: var(--accent);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 8px;
  }}
  .header h1 {{
    font-size: 28px;
    font-weight: 600;
    letter-spacing: -0.5px;
    margin-bottom: 6px;
  }}
  .header p {{
    color: var(--muted);
    font-size: 14px;
    font-weight: 300;
  }}
  .stress-badge {{
    position: absolute;
    top: 32px; right: 40px;
    background: rgba(239,68,68,0.12);
    border: 1px solid rgba(239,68,68,0.3);
    color: #fca5a5;
    font-size: 12px;
    font-weight: 500;
    padding: 6px 14px;
    border-radius: 20px;
    font-family: 'DM Mono', monospace;
  }}

  /* ── Layout ── */
  .page {{ padding: 32px 40px; }}

  .section-label {{
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .section-label::after {{
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }}

  /* ── KPI row ── */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 32px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
  }}
  .kpi:hover {{ border-color: var(--accent); }}
  .kpi-label {{
    font-size: 11px;
    font-weight: 500;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 10px;
  }}
  .kpi-value {{
    font-size: 26px;
    font-weight: 600;
    letter-spacing: -0.5px;
    line-height: 1;
  }}
  .kpi-sub {{
    font-size: 12px;
    color: var(--muted);
    margin-top: 6px;
  }}
  .kpi-accent {{ color: var(--accent); }}
  .kpi-green  {{ color: var(--accent2); }}
  .kpi-gold   {{ color: var(--gold); }}
  .kpi-red    {{ color: var(--danger); }}
  .kpi-dot {{
    position: absolute;
    top: 16px; right: 16px;
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--accent2);
    box-shadow: 0 0 8px var(--accent2);
  }}

  /* ── Grid layouts ── */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }}
  .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; margin-bottom: 20px; }}
  .grid-32 {{ display: grid; grid-template-columns: 3fr 2fr; gap: 20px; margin-bottom: 20px; }}
  .full {{ margin-bottom: 20px; }}

  /* ── Cards ── */
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
  }}
  .card-title {{
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 4px;
  }}
  .card-sub {{
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 20px;
  }}
  .chart-wrap {{ position: relative; }}

  /* ── Transition matrix ── */
  .matrix-wrap {{ overflow-x: auto; }}
  .matrix-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: 'DM Mono', monospace;
    font-size: 12px;
  }}
  .matrix-table th {{
    color: var(--muted);
    font-size: 10px;
    font-weight: 500;
    padding: 6px 10px;
    text-align: center;
    letter-spacing: 0.05em;
  }}
  .matrix-table td {{
    padding: 10px;
    text-align: center;
    font-size: 12px;
    border-radius: 4px;
    transition: transform 0.1s;
  }}
  .matrix-table td:hover {{ transform: scale(1.1); z-index: 2; position: relative; }}
  .row-label {{
    text-align: right !important;
    color: var(--muted);
    font-size: 11px;
    padding-right: 14px !important;
    font-weight: 500;
  }}

  /* ── Top borrowers table ── */
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }}
  .data-table th {{
    color: var(--muted);
    font-size: 10px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 8px 12px;
    text-align: right;
    border-bottom: 1px solid var(--border);
  }}
  .data-table th:first-child {{ text-align: left; }}
  .data-table td {{
    padding: 9px 12px;
    text-align: right;
    border-bottom: 1px solid rgba(31,45,66,0.5);
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    color: var(--text);
  }}
  .data-table td:first-child {{
    text-align: left;
    font-family: 'DM Sans', sans-serif;
    font-size: 12px;
  }}
  .data-table tr:last-child td {{ border-bottom: none; }}
  .data-table tr:hover td {{ background: var(--surface2); }}

  /* ── Pills ── */
  .pill {{
    display: inline-block;
    padding: 2px 9px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 600;
    font-family: 'DM Mono', monospace;
  }}
  .pill-A   {{ background: rgba(16,185,129,0.15); color: #6ee7b7; }}
  .pill-B   {{ background: rgba(245,158,11,0.15); color: #fcd34d; }}
  .pill-C   {{ background: rgba(249,115,22,0.15); color: #fdba74; }}
  .pill-D   {{ background: rgba(239,68,68,0.15);  color: #fca5a5; }}
  .pill-Default {{ background: rgba(124,58,237,0.2); color: #c4b5fd; }}
  .pill-prime    {{ background: rgba(59,130,246,0.15);  color: #93c5fd; }}
  .pill-near-prime {{ background: rgba(6,182,212,0.15); color: #67e8f9; }}
  .pill-subprime {{ background: rgba(249,115,22,0.15); color: #fdba74; }}

  /* ── Stress comparison bar ── */
  .stress-row {{
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
  }}
  .stress-label {{
    width: 80px;
    font-size: 12px;
    color: var(--muted);
    flex-shrink: 0;
  }}
  .stress-bars {{ flex: 1; display: flex; flex-direction: column; gap: 3px; }}
  .bar-track {{
    height: 10px;
    background: var(--surface2);
    border-radius: 5px;
    overflow: hidden;
    position: relative;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 5px;
    transition: width 1s cubic-bezier(0.4,0,0.2,1);
  }}
  .stress-vals {{
    width: 110px;
    text-align: right;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    flex-shrink: 0;
  }}

  /* ── Footer ── */
  .footer {{
    text-align: center;
    color: var(--muted);
    font-size: 11px;
    margin-top: 40px;
    padding-top: 20px;
    border-top: 1px solid var(--border);
    font-family: 'DM Mono', monospace;
  }}
</style>
</head>
<body>

<div class="header">
  <div class="header-tag">Credit Risk Transition & Expected Loss Engine — v1</div>
  <h1>Portfolio Risk Dashboard</h1>
  <p>1,000 synthetic consumer borrowers · 24-month observation window · Markov chain transition model</p>
  <div class="stress-badge">⚠ Recession stress included</div>
</div>

<div class="page">

  <!-- KPIs -->
  <div class="section-label">Portfolio summary</div>
  <div class="kpi-row" id="kpi-row"></div>

  <!-- Timeline + State distribution -->
  <div class="section-label">Borrower state evolution</div>
  <div class="grid-32">
    <div class="card">
      <div class="card-title">State distribution over 24 months</div>
      <div class="card-sub">Stacked borrower count by credit state per month</div>
      <div class="chart-wrap"><canvas id="timelineChart" height="200"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title">Current state snapshot</div>
      <div class="card-sub">Borrower count at latest observation month</div>
      <div class="chart-wrap"><canvas id="stateDonut" height="200"></canvas></div>
    </div>
  </div>

  <!-- Transition matrix -->
  <div class="section-label">Transition matrix</div>
  <div class="full card">
    <div class="card-title">One-month empirical transition probabilities</div>
    <div class="card-sub">Each row = distribution over next month's state. Hover cells for detail. Diagonal = stickiness.</div>
    <div class="matrix-wrap"><table class="matrix-table" id="matrixTable"></table></div>
  </div>

  <!-- PD comparison + EL by state -->
  <div class="section-label">Default probability & expected loss</div>
  <div class="grid-2">
    <div class="card">
      <div class="card-title">12-month PD — baseline vs recession stress</div>
      <div class="card-sub">Probability of reaching Default within 12 months by starting state</div>
      <div class="chart-wrap"><canvas id="pdChart" height="220"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title">Expected loss by risk state</div>
      <div class="card-sub">Total portfolio EL contribution from each state</div>
      <div class="chart-wrap"><canvas id="elStateChart" height="220"></canvas></div>
    </div>
  </div>

  <!-- Segment stress comparison -->
  <div class="section-label">Stress test — segment breakdown</div>
  <div class="grid-2">
    <div class="card">
      <div class="card-title">Expected loss — baseline vs stressed</div>
      <div class="card-sub">Recession shock: downgrades ×1.4 · upgrades ×0.7</div>
      <div id="stressBars"></div>
    </div>
    <div class="card">
      <div class="card-title">EL by segment comparison</div>
      <div class="card-sub">Dollar EL under both scenarios</div>
      <div class="chart-wrap"><canvas id="segChart" height="220"></canvas></div>
    </div>
  </div>

  <!-- Top borrowers -->
  <div class="section-label">Highest-risk borrowers</div>
  <div class="full card">
    <div class="card-title">Top 15 borrowers by stressed expected loss</div>
    <div class="card-sub">Sorted by EL under recession scenario — these drive concentration risk</div>
    <table class="data-table" id="topTable"></table>
  </div>

  <div class="footer">
    Credit Risk Engine · Markov Transition Model · EL = PD × LGD × EAD · Stress: downgrade ×1.4 upgrade ×0.7
  </div>

</div>

<script>
const DATA = {d};

const STATE_COLORS = {{
  A: '#10b981', B: '#f59e0b', C: '#f97316',
  D: '#ef4444', Default: '#7c3aed'
}};
const SEG_COLORS = {{
  prime: '#3b82f6', 'near-prime': '#06b6d4', subprime: '#f97316'
}};
const STATES = ['A','B','C','D','Default'];

// ── KPIs ──────────────────────────────────────────────────────
const kpis = [
  {{ label:'Total Borrowers',    value: DATA.n_borrowers.toLocaleString(),
     sub:'1,000 simulated accounts', cls:'kpi-accent' }},
  {{ label:'Portfolio EAD',      value:'$'+fmt(DATA.total_ead),
     sub:'Total exposure at default', cls:'kpi-green' }},
  {{ label:'Baseline EL',        value:'$'+fmt(DATA.total_el_b),
     sub: pct(DATA.total_el_b, DATA.total_ead)+' EL rate', cls:'kpi-gold' }},
  {{ label:'Stressed EL',        value:'$'+fmt(DATA.total_el_s),
     sub:'+'+pct(DATA.total_el_s - DATA.total_el_b, DATA.total_el_b)+' vs baseline', cls:'kpi-red' }},
];
const kpiRow = document.getElementById('kpi-row');
kpis.forEach((k,i) => {{
  kpiRow.innerHTML += `
    <div class="kpi">
      <div class="kpi-dot" style="background:${{['#3b82f6','#10b981','#f59e0b','#ef4444'][i]}};box-shadow:0 0 8px ${{['#3b82f6','#10b981','#f59e0b','#ef4444'][i]}}"></div>
      <div class="kpi-label">${{k.label}}</div>
      <div class="kpi-value ${{k.cls}}">${{k.value}}</div>
      <div class="kpi-sub">${{k.sub}}</div>
    </div>`;
}});

// ── Timeline chart ─────────────────────────────────────────────
const tl = DATA.timeline;
new Chart(document.getElementById('timelineChart'), {{
  type: 'line',
  data: {{
    labels: tl.months.map(m => m.slice(0,7)),
    datasets: STATES.map(s => ({{
      label: s,
      data: tl.series[s],
      borderColor: STATE_COLORS[s],
      backgroundColor: STATE_COLORS[s]+'22',
      fill: true,
      tension: 0.4,
      borderWidth: 2,
      pointRadius: 0,
    }}))
  }},
  options: {{
    responsive: true,
    interaction: {{ mode:'index', intersect:false }},
    plugins: {{ legend: {{ labels: {{ color:'#94a3b8', font:{{size:11}} }} }} }},
    scales: {{
      x: {{ ticks:{{ color:'#64748b', maxTicksLimit:8, font:{{size:10}} }},
            grid:{{ color:'#1f2d42' }} }},
      y: {{ ticks:{{ color:'#64748b', font:{{size:10}} }},
            grid:{{ color:'#1f2d42' }} }},
    }}
  }}
}});

// ── State donut ────────────────────────────────────────────────
const sc = DATA.state_counts;
new Chart(document.getElementById('stateDonut'), {{
  type: 'doughnut',
  data: {{
    labels: STATES,
    datasets: [{{
      data: STATES.map(s => sc[s] || 0),
      backgroundColor: STATES.map(s => STATE_COLORS[s]+'cc'),
      borderColor: '#111827',
      borderWidth: 3,
      hoverOffset: 6,
    }}]
  }},
  options: {{
    cutout: '62%',
    plugins: {{
      legend: {{ position:'right', labels:{{ color:'#94a3b8', font:{{size:11}}, padding:12 }} }}
    }}
  }}
}});

// ── Transition matrix ──────────────────────────────────────────
const tm = DATA.transition_matrix;
const mtbl = document.getElementById('matrixTable');
let hdr = '<thead><tr><th></th>' + STATES.map(s=>`<th>${{s}}</th>`).join('') + '</tr></thead>';
let body = '<tbody>';
STATES.forEach(from => {{
  body += `<tr><td class="row-label">${{from}}</td>`;
  STATES.forEach(to => {{
    const v = tm[from]?.[to] || 0;
    const intensity = Math.pow(v, 0.5);
    const col = STATE_COLORS[to];
    const bg = hexToRgba(col, intensity * 0.7);
    const textCol = v > 0.4 ? '#fff' : '#94a3b8';
    body += `<td style="background:${{bg}};color:${{textCol}}" title="${{from}}→${{to}}: ${{(v*100).toFixed(2)}}%">
      ${{v > 0 ? v.toFixed(3) : '—'}}
    </td>`;
  }});
  body += '</tr>';
}});
body += '</tbody>';
mtbl.innerHTML = hdr + body;

// ── PD chart ───────────────────────────────────────────────────
const pd = DATA.pd_by_state;
const pdStates = STATES.filter(s => s !== 'Default');
new Chart(document.getElementById('pdChart'), {{
  type: 'bar',
  data: {{
    labels: pdStates,
    datasets: [
      {{ label:'Baseline', data: pdStates.map(s => +(pd[s]?.base*100||0).toFixed(2)),
         backgroundColor: '#3b82f688', borderColor:'#3b82f6', borderWidth:1.5,
         borderRadius:4 }},
      {{ label:'Stressed', data: pdStates.map(s => +(pd[s]?.stress*100||0).toFixed(2)),
         backgroundColor: '#ef444488', borderColor:'#ef4444', borderWidth:1.5,
         borderRadius:4 }},
    ]
  }},
  options: {{
    responsive:true,
    plugins: {{ legend:{{ labels:{{ color:'#94a3b8', font:{{size:11}} }} }} }},
    scales: {{
      x: {{ ticks:{{ color:'#64748b' }}, grid:{{ color:'#1f2d42' }} }},
      y: {{
        ticks:{{ color:'#64748b', callback: v => v+'%' }},
        grid:{{ color:'#1f2d42' }},
        title:{{ display:true, text:'12-month PD (%)', color:'#64748b', font:{{size:10}} }}
      }}
    }}
  }}
}});

// ── EL by state chart ──────────────────────────────────────────
const se = DATA.state_el;
new Chart(document.getElementById('elStateChart'), {{
  type: 'bar',
  data: {{
    labels: se.map(r=>r.state),
    datasets: [
      {{ label:'Baseline EL', data: se.map(r=>r.el_base),
         backgroundColor: se.map(r=>STATE_COLORS[r.state]+'88'),
         borderColor: se.map(r=>STATE_COLORS[r.state]),
         borderWidth:1.5, borderRadius:4 }},
      {{ label:'Stressed EL', data: se.map(r=>r.el_stress),
         backgroundColor: se.map(r=>STATE_COLORS[r.state]+'33'),
         borderColor: se.map(r=>STATE_COLORS[r.state]),
         borderWidth:1.5, borderRadius:4, borderDash:[4,2] }},
    ]
  }},
  options: {{
    responsive:true,
    plugins:{{ legend:{{ labels:{{ color:'#94a3b8', font:{{size:11}} }} }} }},
    scales: {{
      x: {{ ticks:{{ color:'#64748b' }}, grid:{{ color:'#1f2d42' }} }},
      y: {{
        ticks:{{ color:'#64748b', callback: v=>'$'+fmt(v) }},
        grid:{{ color:'#1f2d42' }}
      }}
    }}
  }}
}});

// ── Stress bars ────────────────────────────────────────────────
const maxEL = Math.max(...DATA.seg_el.map(r=>r.el_stress));
const stressDiv = document.getElementById('stressBars');
DATA.seg_el.forEach(r => {{
  const bPct = (r.el_base / maxEL * 100).toFixed(1);
  const sPct = (r.el_stress / maxEL * 100).toFixed(1);
  const col = SEG_COLORS[r.segment] || '#64748b';
  stressDiv.innerHTML += `
    <div class="stress-row">
      <div class="stress-label">${{r.segment}}</div>
      <div class="stress-bars">
        <div class="bar-track">
          <div class="bar-fill" style="width:${{bPct}}%;background:${{col}}99"></div>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${{sPct}}%;background:${{col}};opacity:0.7"></div>
        </div>
      </div>
      <div class="stress-vals">
        <div style="color:#94a3b8">${{fmt(r.el_base)}}</div>
        <div style="color:#ef4444">${{fmt(r.el_stress)}}</div>
      </div>
    </div>`;
}});

// ── Segment chart ──────────────────────────────────────────────
new Chart(document.getElementById('segChart'), {{
  type: 'bar',
  data: {{
    labels: DATA.seg_el.map(r=>r.segment),
    datasets: [
      {{ label:'Baseline', data: DATA.seg_el.map(r=>r.el_base),
         backgroundColor: DATA.seg_el.map(r=>SEG_COLORS[r.segment]+'88'),
         borderColor: DATA.seg_el.map(r=>SEG_COLORS[r.segment]),
         borderWidth:1.5, borderRadius:4 }},
      {{ label:'Stressed', data: DATA.seg_el.map(r=>r.el_stress),
         backgroundColor: DATA.seg_el.map(r=>SEG_COLORS[r.segment]+'33'),
         borderColor: DATA.seg_el.map(r=>SEG_COLORS[r.segment]),
         borderWidth:1.5, borderRadius:4 }},
    ]
  }},
  options: {{
    responsive:true,
    plugins:{{ legend:{{ labels:{{ color:'#94a3b8', font:{{size:11}} }} }} }},
    scales: {{
      x: {{ ticks:{{ color:'#64748b' }}, grid:{{ color:'#1f2d42' }} }},
      y: {{ ticks:{{ color:'#64748b', callback:v=>'$'+fmt(v) }}, grid:{{ color:'#1f2d42' }} }}
    }}
  }}
}});

// ── Top borrowers table ────────────────────────────────────────
const tbl = document.getElementById('topTable');
tbl.innerHTML = `
  <thead><tr>
    <th>Borrower</th><th>State</th><th>Segment</th>
    <th>EAD</th><th>Stress PD</th><th>Base EL</th><th>Stress EL</th><th>Δ</th>
  </tr></thead>
  <tbody>
    ${{DATA.top_borrowers.map((r,i) => `
      <tr>
        <td><span style="color:#64748b;font-size:10px">#${{i+1}}</span> &nbsp;Borrower ${{r.id}}</td>
        <td><span class="pill pill-${{r.state}}">${{r.state}}</span></td>
        <td><span class="pill pill-${{r.segment}}">${{r.segment}}</span></td>
        <td>$${{r.ead.toLocaleString('en-US',{{minimumFractionDigits:0}})}}</td>
        <td style="color:#ef4444">${{(r.pd_stress*100).toFixed(0)}}%</td>
        <td>$${{r.el_base.toLocaleString('en-US',{{minimumFractionDigits:0}})}}</td>
        <td style="color:#ef4444;font-weight:500">$${{r.el_stress.toLocaleString('en-US',{{minimumFractionDigits:0}})}}</td>
        <td style="color:#f59e0b">+$${{(r.el_stress - r.el_base).toLocaleString('en-US',{{minimumFractionDigits:0}})}}</td>
      </tr>`).join('')}}
  </tbody>`;

// ── Helpers ────────────────────────────────────────────────────
function fmt(n) {{
  if (n >= 1e6) return (n/1e6).toFixed(2)+'M';
  if (n >= 1e3) return (n/1e3).toFixed(1)+'K';
  return n.toFixed(0);
}}
function pct(n, d) {{ return (n/d*100).toFixed(1)+'%'; }}
function hexToRgba(hex, alpha) {{
  const r = parseInt(hex.slice(1,3),16);
  const g = parseInt(hex.slice(3,5),16);
  const b = parseInt(hex.slice(5,7),16);
  return `rgba(${{r}},${{g}},${{b}},${{alpha}})`;
}}
</script>
</body>
</html>"""
    return html


def main():
    print("Loading data from credit_risk.db...")
    data = load_data(DB_PATH)

    print("Building dashboard...")
    html = build_html(data)

    # Write to outputs/ and open in browser
    output_path = os.path.join(OUTPUT_DIR, "dashboard.html")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Dashboard saved to {output_path}")
    print("Opening in browser...")
    webbrowser.open(f"file://{output_path}")
    print("✓ Done.")


if __name__ == "__main__":
    main()
