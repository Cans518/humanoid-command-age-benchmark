"""Generate Figure 2: Cyber-Physical Communications-Aware Whole-Body Control & RTA Architecture."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "source"
PREVIEW = Path(__file__).resolve().parent / "raw_data"


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.16, 2.85))
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")

    def zone(x, y, w, h, title, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35",
                                    facecolor=fc, edgecolor=ec, linewidth=0.9, linestyle="--"))
        ax.text(x + w / 2, y + h - 1.25, title, ha="center", va="top",
                fontsize=6.7, fontweight="bold", color=ec)

    zone(0.8, 18.2, 33.8, 20.6, "EDGE COMPUTE TIER (50 Hz, h = 20 ms)", "#F2F7FB", "#1B5E8A")
    zone(36.4, 18.2, 22.8, 20.6, "INDUSTRIAL NETWORK FABRIC", "#FDF6F0", "#C85A17")
    zone(61.0, 1.2, 38.2, 37.6, "ONBOARD ROBOT TIER (AgiBot A3 / Unitree G1)", "#F0FAF7", "#0E8A72")

    def box(x, y, w, h, text, fc, ec="#334155", bold=False, fs=6.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35",
                                    facecolor=fc, edgecolor=ec, linewidth=0.95))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color="#0F2942", linespacing=1.28)

    def arrow(p1, p2, color="#334155", lw=1.05, ls="-"):
        ax.annotate("", xy=p2, xytext=p1,
                    arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, shrinkA=0, shrinkB=0,
                                    linestyle=ls))

    # Edge boxes
    box(2.0, 20.8, 13.8, 13.6, "Reference Motion\n(148.18 s, 50 Hz)\n$q_k^*,\\dot{q}_k^*$,\nanchor pose", "#E3EFF7", "#1B5E8A", fs=6.4)
    box(18.6, 20.8, 14.8, 13.6, "Edge Embodied\nPolicy $\\pi_\\theta$\nA3: 160$\\to$29\nG1: 164$\\to$29", "#CBE1F1", "#1B5E8A", bold=True, fs=6.4)

    # Network box
    box(37.8, 20.8, 20.0, 13.6, "Timestamped Channel\nSpaced / Burst / TSN /\n5G URLLC / Gilbert-Elliott\n$s_k=\\max\\{j: j+d_j\\leq k\\}$\n$A_k=(k-s_k)h$", "#FAE8DB", "#C85A17", fs=6.3)

    # Onboard boxes
    box(62.8, 23.4, 34.6, 11.4, "Command-Age RTA & Control Partition\n(i) Hold: $a_k=a_{s_k}$  |  (ii) RTA ($A_k>\\tau_{\\max}h$): local $\\pi_\\theta$\n(iii) Split: 15-DOF lower+waist onboard,\n14-DOF dual-arm networked", "#DDF3EC", "#0E8A72", fs=6.2)
    box(62.8, 12.2, 16.4, 8.0, "Local Policy Copy\nDesktop forward pass\nP99.9 $\\leq$ 0.324 ms", "#C6EBE0", "#0E8A72", fs=6.35)
    box(81.0, 12.2, 16.4, 8.0, "200 Hz Joint PD\nServos (4 substeps)\n$q^{\\mathrm{cmd}}=q^0+\\gamma a_k$", "#E8EEF4", "#334155", fs=6.35)
    box(62.8, 2.4, 34.6, 7.0, "29-DOF Floating-Base Digital Twin (MuJoCo)\nGround Contact $\\cdot$ Torso thresholds $\\cdot$ Torque & Power", "#F1F5F9", "#0F2942", bold=True, fs=6.15)

    # Feedback bus box (bottom left)
    box(2.0, 2.4, 55.8, 10.6, "Live Proprioceptive State Feedback (Ideal Uplink & Synchronized 50 Hz Tick)\nJoint encoders $(q_k, \\dot{q}_k)$, root linear/angular velocity, torso anchor pose,\nprevious applied action $a_{k-1}$, and G1 CoM-to-support balance proxy (4-D)", "#F8FAFC", "#475569", fs=6.35)

    # Arrows
    arrow((16.2, 27.6), (18.2, 27.6), "#1B5E8A")
    arrow((33.8, 27.6), (37.4, 27.6), "#C85A17")
    ax.text(35.6, 29.3, "$\\mathbf{a}_j$", ha="center", fontsize=6.8, color="#C85A17", fontweight="bold")
    arrow((58.2, 27.6), (62.4, 27.6), "#C85A17")
    ax.text(60.1, 30.1, "$\\mathbf{a}_{s_k}, A_k$", ha="center", fontsize=5.8, color="#C85A17", fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92))

    # RTA <-> Local policy
    arrow((69.8, 23.0), (69.8, 20.6), "#0E8A72")
    arrow((72.2, 20.6), (72.2, 23.0), "#0E8A72", ls="--")
    # RTA -> Servos
    arrow((89.2, 23.0), (89.2, 20.6), "#0E8A72")
    # Servos -> Plant
    arrow((89.2, 11.8), (89.2, 9.8), "#334155")
    # Plant -> Feedback bus
    arrow((62.4, 5.9), (58.2, 5.9), "#475569")
    # Feedback bus -> Edge actor
    arrow((26.0, 13.4), (26.0, 20.4), "#475569")
    # Feedback bus -> Local policy copy
    ax.plot([51.5, 51.5, 62.4], [13.4, 16.2, 16.2], color="#475569", lw=1.0)
    arrow((60.2, 16.2), (62.4, 16.2), "#475569")

    fig.subplots_adjust(0, 0, 1, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "control_loop.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(PREVIEW / "control_loop_preview.png", dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Saved crisp control_loop.pdf and preview.", flush=True)


if __name__ == "__main__":
    main()
