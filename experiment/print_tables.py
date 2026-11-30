"""Print exact aggregated tables from raw_data/summary_report.json for manuscript verification."""
import json
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw_data"
s = json.loads((RAW / "summary_report.json").read_text())

print("=== TABLE: VALIDATION (0 ms MuJoCo Digital Twin vs Isaac) ===")
for r in s["validation"]:
    print(f"  {r['robot']:2s} {r['actor']:7s} dvx={r['dv_x']:+5.2f} | comp={r['completed']} surv={r['survived_s']:6.2f}s | W={r['world_mm']:6.1f} P={r['pelvis_mm']:5.1f} Q={r['joint_rad']:.4f} Pow={r['power_w']:5.1f}W Tau={r['torque_rms_nm']:5.2f}Nm")

print("\n=== TABLE: SUSTAINED DELAY SWEEP (EXPORT ACTORS) ===")
for r in s["delay_sweep"]:
    if r["actor"] == "export":
        print(f"  {r['robot']:2s} {r['receiver']:11s} {r['profile']:6s} | comp={r['completed']} surv={r['survived_s']:6.2f}s ({r['term']:9s}) | D_wb={r['wb_dev_mm']:6.1f} D_wr={r['wrist_dev_mm']:6.1f} | dTau={r['torque_rate_nm']:5.2f} Pow={r['power_w']:5.1f}W Tilt={r['max_tilt_deg']:5.1f}deg")

print("\n=== TABLE: SUSTAINED DELAY SWEEP (INITIAL ACTORS, HOLD ONLY) ===")
for r in s["delay_sweep"]:
    if r["actor"] == "initial" and r["receiver"] == "hold":
        print(f"  {r['robot']:2s} {r['receiver']:11s} {r['profile']:6s} | comp={r['completed']} surv={r['survived_s']:6.2f}s ({r['term']:9s}) | D_wb={r['wb_dev_mm']:6.1f} D_wr={r['wrist_dev_mm']:6.1f}")

print("\n=== TABLE: INDUSTRIAL CHANNELS x 16 SEEDS x 5 RECEIVERS ===")
for robot in ("a3", "g1"):
    print(f"\n--- {robot.upper()} ---")
    for prof, recs in s["network_rta"][robot].items():
        for rec, d in recs.items():
            wbc = f"{d['median_wb_dev_comp_mm']:5.1f}" if d['median_wb_dev_comp_mm'] is not None else "  ---"
            wrc = f"{d['median_wrist_dev_comp_mm']:5.1f}" if d['median_wrist_dev_comp_mm'] is not None else "  ---"
            print(f"  {prof:11s} {rec:11s} | comp={d['completed_count']:2d}/16 ({d['completion_pct']:5.1f}%) | surv={d['median_surv_s']:6.2f}s [{d['iqr_surv_s'][0]:6.1f},{d['iqr_surv_s'][1]:6.1f}] | age={d['median_age_ms']:5.2f}ms loc={d['median_local_pct']:5.2f}% (consec={d['max_consec_local_med']:.0f}) | D_wb={d['median_wb_dev_mm']:5.1f}({wbc}) D_wr={d['median_wrist_dev_mm']:5.1f}({wrc}) | dTau={d['median_torque_rate_nm']:5.2f} Pow={d['median_power_w']:5.1f}W")

print("\n=== TABLE: FAILURE SUPPORT-PHASE BREAKDOWN ===")
for robot, fp in s["failure_phases"].items():
    print(f"  {robot.upper()} (total falls = {fp['total_fails']}, in A3-G1 disagree = {fp['fail_counts']['in_disagree']}):")
    for k in ("transition_0.4s", "single_support", "double_support"):
        b = fp["baseline_pct"][k]
        f = fp["fail_pct"][k]
        c = fp["fail_counts"][k]
        print(f"    {k:16s}: time_share={b:5.1f}% | falls={c:3d} ({f:5.1f}%) | enrichment={f/max(b,0.01):.2f}x")

print("\n=== TABLE: CPU INFERENCE LATENCY ===")
for r in s["latency"]:
    print(f"  {r['model']:8s} {r['backend']:14s} | mean={r['mean_ms']:.4f} med={r['median_ms']:.4f} p95={r['p95_ms']:.4f} p99={r['p99_ms']:.4f} p99.9={r['p999_ms']:.4f} max={r['max_ms']:.4f} headroom={r['budget_20ms_headroom_pct']:.2f}%")
