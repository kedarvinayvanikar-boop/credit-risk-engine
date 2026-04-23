"""
run_all.py — run the full pipeline in one click.
"""
import subprocess, sys, os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

scripts = [
    "src/01_generate_portfolio.py",
    "src/02_engineer_features.py",
    "src/03_assign_states.py",
    "src/04_build_transitions.py",
    "src/05_estimate_matrix.py",
    "src/06_project_pd.py",
    "src/07_compute_expected_loss.py",
    "src/08_stress_and_report.py",
    "src/09_dashboard.py",
]

for script in scripts:
    print(f"\n{'='*55}\n  {script}\n{'='*55}")
    subprocess.run([sys.executable, script], check=True)

print("\n✓ Pipeline complete — dashboard opening in browser.")
