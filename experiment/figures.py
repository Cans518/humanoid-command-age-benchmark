"""Generate all publication-grade data figures and summary tables from raw_data/.

Produces (in ../source/):
  - fig_delay_cliff.pdf      : Sustained delay stability cliff vs. fixed-torso & split placement
  - fig_channel_rta.pdf      : Industrial channels x 16 seeds x 5 receivers (A3 & G1) + Pareto
  - fig_timeseries.pdf       : 50 Hz temporal mechanism of burst/fade collapse vs. RTA recovery
  - fig_support_latency.pdf  : Support-phase failure concentration & measured CPU latency CCDF

Archived summary_report.json is used for checking the derived aggregates.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw_data"
OUT = HERE.parent / "source"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.2,
    "axes.labelsize": 8.2,
    "axes.titlesize": 8.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Unified refined IEEE publication palette (harmonized with companion web site)
C_A3 = "#1B5E8A"
C_G1 = "#C85A17"
C_SPLIT = "#0E8A72"
C_ARM = "#5A6B7C"
C_HOLD = "#B82E2E"
C_TAU2 = "#D4880F"
C_TAU1 = "#1D6FA5"
C_TAU0 = "#0E8A72"
C_PURP = "#5B4B9E"


def read_csv(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def flt(r, k):
    return float(r[k])


def build_summary_and_plots():
    val_rows = read_csv(RAW / "validation_results.csv")
    del_rows = read_csv(RAW / "delay_sweep_results.csv")
    net_rows = read_csv(RAW / "network_rta_results.csv")
    arm_rows = [r for r in read_csv(HERE / "arm_results.csv") if r["actor"] == "export"]
    lat_summary = json.loads((RAW / "inference_latency_summary.json").read_text())
    lat_raw = np.load(RAW / "inference_latency_raw.npz")
    traces = np.load(RAW / "timeseries_traces.npz")

    summary = {"validation": [], "delay_sweep": [], "network_rta": {}, "failure_phases": {}, "latency": lat_summary}

    # --- Summary: Validation ---
    for r in val_rows:
        summary["validation"].append({
            "robot": r["robot"], "actor": r["actor"], "dv_x": flt(r, "dv_x"),
            "completed": int(r["completed"]), "survived_s": flt(r, "survived_s"),
            "world_mm": flt(r, "world_rmse_mm"), "pelvis_mm": flt(r, "pelvis_rel_rmse_mm"),
            "joint_rad": flt(r, "joint_rmse_rad"), "power_w": flt(r, "mean_pos_power_w"),
            "torque_rms_nm": flt(r, "torque_rms_nm"),
        })

    # --- Summary: Delay Sweep ---
    for r in del_rows:
        summary["delay_sweep"].append({
            "robot": r["robot"], "actor": r["actor"], "profile": r["profile"],
            "receiver": r["receiver"], "completed": int(r["completed"]),
            "survived_s": flt(r, "survived_s"), "term": r["term_reason"],
            "wb_dev_mm": flt(r, "wb_dev_fresh_mm"), "wrist_dev_mm": flt(r, "wrist_dev_fresh_mm"),
            "world_mm": flt(r, "world_rmse_mm"), "pelvis_mm": flt(r, "pelvis_rel_rmse_mm"),
            "torque_rate_nm": flt(r, "torque_rate_rms_nm"), "power_w": flt(r, "mean_pos_power_w"),
            "max_tilt_deg": flt(r, "max_torso_tilt_deg"),
        })

    # --- Summary: Network & RTA ---
    profiles = ["spaced_5pct", "burst_5pct", "tsn_jitter", "urllc_mixed", "ge_wireless"]
    receivers = ["hold", "rta_tau2", "rta_tau1", "rta_tau0", "split_upper"]
    for robot in ("a3", "g1"):
        summary["network_rta"][robot] = {}
        for prof in profiles:
            summary["network_rta"][robot][prof] = {}
            for rec in receivers:
                grp = [r for r in net_rows if r["robot"] == robot and r["profile"] == prof and r["receiver"] == rec]
                comp = [int(r["completed"]) for r in grp]
                surv = [flt(r, "survived_s") for r in grp]
                loc = [flt(r, "local_pct") for r in grp]
                age = [flt(r, "mean_age_ms") for r in grp]
                max_age = [flt(r, "max_age_ms") for r in grp]
                wb_d = [flt(r, "wb_dev_fresh_mm") for r in grp]
                wr_d = [flt(r, "wrist_dev_fresh_mm") for r in grp]
                wr_d_comp = [flt(r, "wrist_dev_fresh_mm") for r in grp if int(r["completed"]) == 1]
                wb_d_comp = [flt(r, "wb_dev_fresh_mm") for r in grp if int(r["completed"]) == 1]
                pow_w = [flt(r, "mean_pos_power_w") for r in grp]
                trate = [flt(r, "torque_rate_rms_nm") for r in grp]
                tilt = [flt(r, "max_torso_tilt_deg") for r in grp]
                summary["network_rta"][robot][prof][rec] = dict(
                    n=len(grp),
                    completion_pct=100.0 * float(np.mean(comp)),
                    completed_count=int(np.sum(comp)),
                    median_surv_s=float(np.median(surv)),
                    iqr_surv_s=[float(np.quantile(surv, 0.25)), float(np.quantile(surv, 0.75))],
                    median_age_ms=float(np.median(age)),
                    median_max_age_ms=float(np.median(max_age)),
                    median_local_pct=float(np.median(loc)),
                    max_consec_local_med=float(np.median([int(r["max_consec_local"]) for r in grp])),
                    median_wb_dev_mm=float(np.median(wb_d)),
                    median_wrist_dev_mm=float(np.median(wr_d)),
                    median_wb_dev_comp_mm=float(np.median(wb_d_comp)) if wb_d_comp else None,
                    median_wrist_dev_comp_mm=float(np.median(wr_d_comp)) if wr_d_comp else None,
                    median_power_w=float(np.median(pow_w)),
                    median_torque_rate_nm=float(np.median(trate)),
                    median_max_tilt_deg=float(np.median(tilt)),
                )

    # --- Failure support-phase breakdown across all failed whole-body runs ---
    a3_pc = traces["a3_planned_contact"]
    g1_pc = traces["g1_planned_contact"]
    for robot, pc in [("a3", a3_pc), ("g1", g1_pc)]:
        single = (pc[1:, 0] ^ pc[1:, 1]).astype(bool)
        trans_idx = np.where(np.any(pc[1:] != pc[:-1], axis=1))[0]
        near_trans = np.zeros(7409, dtype=bool)
        for ti in trans_idx:
            near_trans[max(0, ti - 20):min(7409, ti + 21)] = True
        base_trans = 100.0 * float(np.mean(near_trans))
        base_ss = 100.0 * float(np.mean(single & (~near_trans)))
        base_ds = 100.0 * float(np.mean((~single) & (~near_trans)))

        fails = [r for r in net_rows if r["robot"] == robot and int(r["completed"]) == 0]
        n_f = len(fails)
        c_trans = sum(1 for r in fails if r["fail_phase"] == "transition_0.4s")
        c_ss = sum(1 for r in fails if r["fail_phase"] == "single_support")
        c_ds = sum(1 for r in fails if r["fail_phase"] == "double_support")
        c_dis = sum(int(r["fail_in_disagree"]) for r in fails)
        summary["failure_phases"][robot] = dict(
            total_fails=n_f,
            baseline_pct={"transition_0.4s": base_trans, "single_support": base_ss, "double_support": base_ds},
            fail_counts={"transition_0.4s": c_trans, "single_support": c_ss, "double_support": c_ds, "in_disagree": c_dis},
            fail_pct={
                "transition_0.4s": 100.0 * c_trans / max(n_f, 1),
                "single_support": 100.0 * c_ss / max(n_f, 1),
                "double_support": 100.0 * c_ds / max(n_f, 1),
            },
        )

    archived = json.loads((RAW / "summary_report.json").read_text())
    if summary != archived:
        raise ValueError("Derived metrics differ from archived summary_report.json")
    OUT.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # FIGURE 3: Sustained Command Delay Stability Cliff vs. Split & Arm-Only
    # =========================================================================
    delays = [0, 20, 40, 60, 80]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), layout="constrained")

    def get_del(robot, rec, key, actor="export"):
        vals = []
        for d in (0, 1, 2, 3, 4):
            r = next(x for x in del_rows if x["robot"] == robot and x["actor"] == actor
                     and x["profile"] == f"delay{d}" and x["receiver"] == rec)
            vals.append(flt(r, key))
        return vals

    # (a) Survival duration
    ax = axes[0]
    ax.plot(delays, get_del("a3", "hold", "survived_s"), "o-", color=C_A3, lw=1.7, ms=4.8, label="A3 Full-Body")
    ax.plot(delays, get_del("g1", "hold", "survived_s"), "s-", color=C_G1, lw=1.7, ms=4.8, label="G1 Full-Body (+bal.)")
    ax.plot(delays, get_del("a3", "split_upper", "survived_s"), "^--", color=C_A3, lw=1.25, ms=4.4, alpha=0.85, label="A3 Split (Arms Net)")
    ax.plot(delays, get_del("g1", "split_upper", "survived_s"), "v--", color=C_G1, lw=1.25, ms=4.4, alpha=0.85, label="G1 Split (Arms Net)")
    ax.axhline(148.18, color="#94a3b8", ls=":", lw=0.9)
    ax.set(xlabel="Sustained delay (ms)", ylabel="Survival time (s)", xticks=delays, ylim=(-6, 164))
    ax.set_title("(a) Whole-Body Stability Cliff", fontweight="bold", fontsize=8.0)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", loc="center right",
              bbox_to_anchor=(1.0, 0.56), fontsize=6.2, handlelength=1.6)

    # (b) Wrist deviation D: Split whole-body vs. Fixed-torso arm
    ax = axes[1]
    arm_d_x = [0, 20, 40, 80]
    arm_d_y = [flt(next(r for r in arm_rows if r["profile"] == f"delay{d}"), "rms_to_fresh_mm") for d in (0, 1, 2, 4)]
    ax.plot(arm_d_x, arm_d_y, "D:", color=C_ARM, lw=1.4, ms=4.4, label="A3 Fixed-Torso Arm")
    ax.plot(delays, get_del("a3", "split_upper", "wrist_dev_fresh_mm"), "^-", color=C_A3, lw=1.55, ms=4.6, label="A3 Whole-Body Split")
    ax.plot(delays, get_del("g1", "split_upper", "wrist_dev_fresh_mm"), "v-", color=C_G1, lw=1.55, ms=4.6, label="G1 Whole-Body Split")
    ax.set(xlabel="Sustained delay (ms)", ylabel="Wrist dev. $D_{\\mathrm{wrist}}$ (mm)", xticks=delays, ylim=(-18, 465))
    ax.set_title("(b) Wrist Dev.: Split vs. Fixed-Arm", fontweight="bold", fontsize=8.0)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", loc="upper left", fontsize=6.3, handlelength=1.6)

    # (c) Actuator torque-rate jitter under delay
    ax = axes[2]
    ax.plot(delays, get_del("a3", "hold", "torque_rate_rms_nm"), "o-", color=C_A3, lw=1.7, ms=4.8, label="A3 Full-Body")
    ax.plot(delays, get_del("g1", "hold", "torque_rate_rms_nm"), "s-", color=C_G1, lw=1.7, ms=4.8, label="G1 Full-Body")
    ax.plot(delays, get_del("a3", "split_upper", "torque_rate_rms_nm"), "^--", color=C_A3, lw=1.25, ms=4.4, alpha=0.85, label="A3 Split")
    ax.plot(delays, get_del("g1", "split_upper", "torque_rate_rms_nm"), "v--", color=C_G1, lw=1.25, ms=4.4, alpha=0.85, label="G1 Split")
    ax.set(xlabel="Sustained delay (ms)", ylabel="Torque-rate RMS (N$\\cdot$m/tick)", xticks=delays, ylim=(-1.5, 44))
    ax.set_title("(c) Actuator Torque-Rate Jitter", fontweight="bold", fontsize=8.0)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", loc="upper left", fontsize=6.3, handlelength=1.6)

    fig.savefig(OUT / "fig_delay_cliff.pdf")
    fig.savefig(RAW / "fig_delay_cliff_preview.png", dpi=220)
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: Industrial Channels x 16 Seeds x 5 Receivers (2x2 Grid)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.45), layout="constrained")
    prof_labels = ["Spaced\n(5%)", "Burst\n(5%)", "TSN\nJitter", "5G URLLC\nMixed", "Gilbert-\nElliott"]
    rec_meta = [
        ("hold", "Hold (Edge)", C_HOLD),
        ("rta_tau2", "RTA $\\tau\\leq 2$", C_TAU2),
        ("rta_tau1", "RTA $\\tau\\leq 1$", C_TAU1),
        ("rta_tau0", "RTA $\\tau=0$", C_TAU0),
        ("split_upper", "Split (Arms)", C_PURP),
    ]
    x = np.arange(len(profiles))
    w = 0.155

    for col, (robot, rshort) in enumerate([("a3", "AgiBot A3 (29 DOF)"), ("g1", "Unitree G1 (29 DOF, +bal.)")]):
        # Top row: Completion Rate (%)
        ax = axes[0, col]
        for j, (rec, lbl, color) in enumerate(rec_meta):
            vals = [summary["network_rta"][robot][p][rec]["completion_pct"] for p in profiles]
            offset = (j - 2) * w
            ax.bar(x + offset, vals, width=w * 0.92, color=color, alpha=0.90,
                   label=lbl if col == 0 else None, edgecolor="white", linewidth=0.4)
        ax.set(ylabel="148.18 s completion (%)" if col == 0 else "", xticks=x, xticklabels=prof_labels, ylim=(0, 112))
        ax.set_title(f"({'ab'[col]}) {robot.upper()}: Completion (16 seeds)", fontweight="bold", fontsize=8.0, color="#0F2942")
        ax.grid(axis="y", alpha=0.22)

        # Bottom row: Safety-Compute Pareto Frontier (Local invocation % vs. Completion Rate %)
        ax = axes[1, col]
        ch_style = [
            ("spaced_5pct", "Spaced (5%)", "o", "#1D6FA5", "-"),
            ("burst_5pct", "Burst (5%)", "s", "#B82E2E", "-"),
            ("tsn_jitter", "TSN Jitter", "^", "#D4880F", "--"),
            ("urllc_mixed", "5G URLLC Mix", "D", "#5B4B9E", "-"),
            ("ge_wireless", "Gilbert-Elliott", "P", "#0E8A72", "-."),
        ]
        for prof, plbl, mk, clr, ls in ch_style:
            xs = [summary["network_rta"][robot][prof][rec]["median_local_pct"] for rec in ("hold", "rta_tau2", "rta_tau1", "rta_tau0")]
            ys = [summary["network_rta"][robot][prof][rec]["completion_pct"] for rec in ("hold", "rta_tau2", "rta_tau1", "rta_tau0")]
            ax.plot(xs, ys, marker=mk, color=clr, ls=ls, lw=1.45, ms=4.8, alpha=0.94, label=plbl if col == 0 else None)
        ax.axhline(100.0, color="#94a3b8", ls=":", lw=0.85)
        ax.set(xlabel="Onboard RTA invocation (% of ticks)",
               ylabel="148.18 s completion (%)" if col == 0 else "",
               xlim=(-3, 73), ylim=(-6, 110))
        ax.set_title(f"({'cd'[col]}) {robot.upper()}: Completion vs. local calls", fontweight="bold", fontsize=8.0, color="#0F2942")
        ax.grid(True, alpha=0.20)
        if col == 0:
            ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
                      loc="lower right", fontsize=6.4, handlelength=1.6)

    # Shared legend for top bar charts
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=5, frameon=False, fontsize=7.2,
               columnspacing=1.0, handlelength=1.4)

    fig.savefig(OUT / "fig_channel_rta.pdf")
    fig.savefig(RAW / "fig_channel_rta_preview.png", dpi=220)
    plt.close(fig)

    # =========================================================================
    # FIGURE 5: 50 Hz Temporal Mechanism (Gilbert-Elliott Fade on A3 & 5G Mixed on G1)
    # =========================================================================
    sc_traces = np.load(RAW / "showcase_traces.npz")
    sc_meta = json.loads((RAW / "showcase_meta.json").read_text())

    fig, axes = plt.subplots(3, 2, figsize=(7.16, 4.25), layout="constrained",
                             gridspec_kw={"height_ratios": [0.95, 1.25, 1.15]})

    col_cfg = [
        ("a3", f"AgiBot A3: Gilbert-Elliott Wireless (Seed {sc_meta['a3']['seed']})"),
        ("g1", f"Unitree G1: 5G URLLC Mixed (Seed {sc_meta['g1']['seed']})"),
    ]
    for col, (rob, title_top) in enumerate(col_cfg):
        fail_tick = int(sc_traces[f"{rob}__hold__survived_ticks"])
        w_lo = max(0, fail_tick - 500)
        w_hi = min(7409, fail_tick + 250)
        t_ax = np.arange(w_lo, w_hi) * 0.02
        t_end = (np.arange(w_lo, w_hi) + 1) * 0.02
        pc_ref = sc_traces[f"{rob}__planned_contact"][1:]
        ss_win = (pc_ref[w_lo:w_hi, 0] ^ pc_ref[w_lo:w_hi, 1]).astype(bool)

        age_h = sc_traces[f"{rob}__hold__age_ms"][w_lo:w_hi]
        loc_t1 = sc_traces[f"{rob}__rta_tau1__local_flag"][w_lo:w_hi]

        # Row 0: Command age & local RTA triggers
        ax = axes[0, col]
        ax.fill_between(t_ax, 0, age_h, step="post", color="#F5D7C4", alpha=0.85)
        ax.step(t_ax, age_h, where="post", color="#C85A17", lw=0.95, label="Age $A_k$")
        ax.axhline(20, color=C_TAU1, ls="--", lw=0.85, label="$\\tau_{\\max}h=20$ ms")
        trig_t = t_ax[loc_t1 > 0]
        ymax_a = max(float(np.max(age_h)) * 1.38, 80.0)
        if len(trig_t):
            ax.scatter(trig_t, np.full_like(trig_t, ymax_a * 0.72), s=8, color=C_TAU1, marker="v", zorder=5, label="RTA call")
        ax.set_ylim(0, ymax_a)
        if col == 0:
            ax.set_ylabel("Age $A_k$ (ms)")
            ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                      loc="upper left", ncol=3, fontsize=6.3, handlelength=1.1, columnspacing=0.6)
        ax.set_title(f"({'ab'[col]}) {title_top}", fontweight="bold", fontsize=8.0, color="#0F2942")
        ax.grid(axis="y", alpha=0.22)
        ax.tick_params(labelbottom=False)

        # Row 1: Torso height error |Delta z| with 250 mm safety limit
        ax = axes[1, col]
        ax.fill_between(t_end, 0, 280, where=ss_win, color="#DCEAF4", alpha=0.72, label="Planned single support" if col == 0 else None)
        for rec, lbl, color, ls in [
            ("hold", "Hold", C_HOLD, "-"),
            ("rta_tau1", "RTA $\\tau\\leq 1$", C_TAU1, "-"),
            ("rta_tau0", "RTA $\\tau=0$", C_TAU0, "--"),
            ("split_upper", "Split", C_PURP, "-."),
        ]:
            y = sc_traces[f"{rob}__{rec}__anchor_z_err_mm"][w_lo:w_hi]
            ax.plot(t_end, y, color=color, ls=ls, lw=1.2, label=lbl if col == 0 else None)
        ax.axhline(250.0, color="#dc2626", ls=":", lw=1.0)
        ft_s = fail_tick * 0.02
        ax.axvline(ft_s, color=C_HOLD, ls="--", lw=0.9, alpha=0.8)
        ax.text(ft_s + 0.25, 232, f"Threshold\n{ft_s:.2f} s", ha="left", va="top", fontsize=6.5, color=C_HOLD, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
        ax.set_ylim(-5, 285)
        if col == 0:
            ax.set_ylabel("Torso $|\\Delta z|$ (mm)")
            ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                      loc="upper left", ncol=2, fontsize=6.0, handlelength=1.25, columnspacing=0.65)
        ax.grid(axis="y", alpha=0.22)
        ax.tick_params(labelbottom=False)

        # Row 2: Instantaneous positive mechanical power P+(t) (W)
        ax = axes[2, col]
        p_hold = sc_traces[f"{rob}__hold__pos_power_w"][w_lo:w_hi]
        p_t1 = sc_traces[f"{rob}__rta_tau1__pos_power_w"][w_lo:w_hi]
        p_sp = sc_traces[f"{rob}__split_upper__pos_power_w"][w_lo:w_hi]
        ymax_p = 1.06 * np.nanmax([np.nanmax(v) for v in (p_hold, p_t1, p_sp)])
        ax.fill_between(t_end, 0, ymax_p, where=ss_win, color="#DCEAF4", alpha=0.72)
        ax.plot(t_end, p_hold, color=C_HOLD, lw=1.05, alpha=0.9)
        ax.plot(t_end, p_t1, color=C_TAU1, lw=1.05)
        ax.plot(t_end, p_sp, color=C_PURP, ls="-.", lw=1.0)
        ax.axvline(ft_s, color=C_HOLD, ls="--", lw=0.9, alpha=0.8)
        ax.set(xlabel="Motion time $t$ (s)", ylim=(0, ymax_p))
        if col == 0:
            ax.set_ylabel("Pos. power $P_+$ (W)")
        ax.grid(axis="y", alpha=0.22)

    fig.savefig(OUT / "fig_timeseries.pdf")
    fig.savefig(RAW / "fig_timeseries_preview.png", dpi=220)
    plt.close(fig)

    # =========================================================================
    # FIGURE 6: Support-Phase Failure Localization & Real CPU Inference Latency
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.48), layout="constrained")

    # (a) Support-phase failure share vs. motion time share
    cats = ["Transition\n($\\pm 0.40$ s)", "Interior\nSingle-Sup.", "Interior\nDouble-Sup."]
    keys = ["transition_0.4s", "single_support", "double_support"]
    xc = np.arange(3)
    bw = 0.20
    a3_fp = summary["failure_phases"]["a3"]
    g1_fp = summary["failure_phases"]["g1"]
    ax1.bar(xc - 1.5 * bw, [a3_fp["baseline_pct"][k] for k in keys], width=bw * 0.92,
            color="#A8C6DC", label="A3 time share")
    ax1.bar(xc - 0.5 * bw, [a3_fp["fail_pct"][k] for k in keys], width=bw * 0.92,
            color=C_A3, label=f"A3 falls (n={a3_fp['total_fails']})")
    ax1.bar(xc + 0.5 * bw, [g1_fp["baseline_pct"][k] for k in keys], width=bw * 0.92,
            color="#F2C8AD", label="G1 time share")
    ax1.bar(xc + 1.5 * bw, [g1_fp["fail_pct"][k] for k in keys], width=bw * 0.92,
            color=C_G1, label=f"G1 falls (n={g1_fp['total_fails']})")
    ax1.text(1 - 0.5 * bw, a3_fp["fail_pct"]["single_support"] + 2.2, "3.85$\\times$",
             ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_A3)
    ax1.text(1 + 1.5 * bw, g1_fp["fail_pct"]["single_support"] + 2.2, "1.16$\\times$",
             ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_G1)
    ax1.set(ylabel="Share of frames / fall events (%)", xticks=xc, xticklabels=cats, ylim=(0, 88))
    ax1.set_title("(a) Pooled Terminations by Support Regime", fontweight="bold", fontsize=8.0, color="#0F2942")
    ax1.legend(frameon=False, fontsize=6.7, ncol=2, loc="upper left")
    ax1.grid(axis="y", alpha=0.22)

    # (b) Empirical CCDF (tail probability P(T_inf > t)) on log-y scale vs 20 ms budget
    series = [
        ("A3_final__NumPy-FP32-1T", "A3 NumPy-1T", C_A3, "-"),
        ("A3_final__PyTorch-CPU-1T", "A3 PyTorch-1T", C_A3, "--"),
        ("G1_final__NumPy-FP32-1T", "G1 NumPy-1T", C_G1, "-"),
        ("G1_final__PyTorch-CPU-1T", "G1 PyTorch-1T", C_G1, "--"),
    ]
    for key, lbl, color, ls in series:
        arr = np.sort(lat_raw[key])
        ccdf = 1.0 - np.arange(1, len(arr) + 1) / (len(arr) + 1.0)
        ax2.plot(arr, ccdf, color=color, ls=ls, lw=1.4, label=lbl)
    # Mark G1 ONNXRT P95 / P99 / P99.9 from summary
    onnx_row = next((r for r in lat_summary if r["backend"] == "ONNXRT-CPU-1T"), None)
    if onnx_row:
        ax2.scatter([onnx_row["median_ms"], onnx_row["p95_ms"], onnx_row["p99_ms"], onnx_row["p999_ms"]],
                    [0.5, 0.05, 0.01, 0.001], s=24, marker="D", color=C_SPLIT, zorder=5, label="G1 ONNXRT-1T")
    ax2.set_yscale("log")
    ax2.set_xscale("log")
    ax2.axvline(20.0, color="#dc2626", ls=":", lw=1.2)
    ax2.text(17.5, 0.25, "50 Hz tick\n(20 ms)", ha="right", va="center", fontsize=6.9, color="#dc2626", fontweight="bold")
    ax2.set(xlabel="Single-tick desktop CPU inference time (ms)", ylabel="Tail prob. $P(T_{\\mathrm{inf}} > t)$",
            xlim=(0.015, 28), ylim=(1e-4, 1.2))
    ax2.set_title("(b) Desktop CPU Inference Tail (7,409 Ticks)", fontweight="bold", fontsize=8.0)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
               loc="center right", bbox_to_anchor=(0.94, 0.34), fontsize=6.5)
    ax2.grid(True, which="both", alpha=0.18)

    fig.savefig(OUT / "fig_support_latency.pdf")
    fig.savefig(RAW / "fig_support_latency_preview.png", dpi=220)
    plt.close(fig)

    print("Generated four figures and checked their aggregates against the archive.", flush=True)


if __name__ == "__main__":
    build_summary_and_plots()
