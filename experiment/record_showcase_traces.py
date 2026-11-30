"""Record paired 50 Hz showcase traces where Hold collapses while RTA & Split recover."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from wholebody_benchmark import OUT_DIR, _get_ctx, execute_rollout


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    rows = list(csv.DictReader((OUT_DIR / "network_rta_results.csv").open()))
    chosen = {}
    for robot, profs in [("a3", ("ge_wireless", "burst_5pct", "urllc_mixed")),
                         ("g1", ("urllc_mixed", "ge_wireless", "burst_5pct"))]:
        for prof in profs:
            for seed in range(16):
                r_h = next(r for r in rows if r["robot"] == robot and r["profile"] == prof and int(r["seed"]) == seed and r["receiver"] == "hold")
                r_1 = next(r for r in rows if r["robot"] == robot and r["profile"] == prof and int(r["seed"]) == seed and r["receiver"] == "rta_tau1")
                r_s = next(r for r in rows if r["robot"] == robot and r["profile"] == prof and int(r["seed"]) == seed and r["receiver"] == "split_upper")
                if int(r_h["completed"]) == 0 and int(r_1["completed"]) == 1 and int(r_s["completed"]) == 1:
                    chosen[robot] = dict(profile=prof, seed=seed, hold_surv_s=float(r_h["survived_s"]), fail_phase=r_h["fail_phase"])
                    print(f"Chosen {robot}: {chosen[robot]}", flush=True)
                    break
            if robot in chosen:
                break

    bundle = {}
    for robot, spec in chosen.items():
        ctx = _get_ctx(robot, "export")
        _, fresh, _ = execute_rollout(ctx, "delay0", 0, "hold", dv_x=0.0, fresh_traj=None, record_trace=False)
        for rec in ("hold", "rta_tau1", "rta_tau0", "split_upper"):
            _, _, tr = execute_rollout(ctx, spec["profile"], spec["seed"], rec, dv_x=0.0, fresh_traj=fresh, record_trace=True)
            for k, v in tr.items():
                bundle[f"{robot}__{rec}__{k}"] = v
        bundle[f"{robot}__planned_contact"] = ctx["motion"]["planned_contact"].astype(np.uint8)
    np.savez_compressed(OUT_DIR / "showcase_traces.npz", **bundle)
    (OUT_DIR / "showcase_meta.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print("Saved showcase_traces.npz & showcase_meta.json", flush=True)


if __name__ == "__main__":
    main()
