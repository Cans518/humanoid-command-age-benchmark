"""Create Figure 1: Dual-platform (A3 vs Unitree G1) whole-body motion task overview
from archived Isaac Lab execution video frames (A3.mp4, G1.mp4).

Crops the clean simulation viewport (excluding Chinese overlay headers) at four
dynamically distinct phases of the 148.18 s Tai Chi trajectory:
  (a) t = 10 s   : Double-support opening
  (b) t = 37 s  : Support-disagreement transition window
  (c) t = 75 s  : Mid-sequence weight transfer & dual-arm sweep
  (d) t = 126 s : High-margin single-leg stance (audit window 123.94-128.68 s)
"""
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "source"
RAW = Path(__file__).resolve().parent / "raw_data/video_frames"

PHASES = [
    (10, "t = 10 s\nDouble-support opening"),
    (37, "t = 37 s\nSupport-transition window"),
    (75, "t = 75 s\nWeight shift & arm sweep"),
    (126, "t = 126 s\nSingle-leg balance stance"),
]


def extract_frames():
    RAW.mkdir(parents=True, exist_ok=True)
    for sec, _ in PHASES:
        for tag, vid in [("a3", ROOT / "A3.mp4"), ("g1", ROOT / "G1.mp4")]:
            dst = RAW / f"{tag}_t{sec}.png"
            if not dst.exists():
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", str(sec), "-i", str(vid), "-frames:v", "1", str(dst)],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )


def crop_actual(img_path: Path):
    # Video is 960x544: top 32 px is header bar; left half (0..478) is actual execution
    # Focus tightly around robot body (horizontal 40..440, vertical 70..532)
    im = np.array(Image.open(img_path))
    return im[72:532, 36:444, :]


def main():
    extract_frames()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8.5,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.65), gridspec_kw={"wspace": 0.06, "hspace": 0.06})
    row_labels = [
        "AgiBot Expedition A3\n(58.0 kg, 29 DOF)\n160-dim obs",
        "Unitree G1\n(33.3 kg, 29 DOF)\n164 incl. balance",
    ]
    for r, tag in enumerate(["a3", "g1"]):
        for c, (sec, title) in enumerate(PHASES):
            ax = axes[r, c]
            crop = crop_actual(RAW / f"{tag}_t{sec}.png")
            ax.imshow(crop)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#1B5E8A" if r == 0 else "#C85A17")
                sp.set_linewidth(0.85)
            if r == 0:
                ax.set_title(title, fontsize=7.4, pad=4, color="#0F2942", fontweight="normal")
            if c == 0:
                ax.set_ylabel(row_labels[r], fontsize=7.6, color="#0F2942", fontweight="bold", labelpad=6)
            # Subtle corner badge for support regime
            badge = ["DS", "Trans.", "SS/Shift", "SS (High)"][c]
            ax.text(
                0.96, 0.05, badge, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.7, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F2942", alpha=0.78, edgecolor="none"),
            )
    fig.subplots_adjust(left=0.115, right=0.995, top=0.88, bottom=0.02)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_platforms.pdf", dpi=300)
    fig.savefig(RAW / "fig_platforms_preview.png", dpi=220)
    plt.close(fig)
    print("Saved fig_platforms.pdf and preview.", flush=True)


if __name__ == "__main__":
    main()
