import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d

from breakout_model import JET, folded_angle, jet_properties, weight

ROOT = Path(__file__).resolve().parent
EVENT_DIR = ROOT / "data" / "posteriors"
OUT_DIR = ROOT / "figures"
OUT_NAME = "inclination_per_gw_event"

BIN = 0.5
SMOOTH_DEG = 1.0
HALF_WIDTH = 0.46
INK = "#0b0b0b"
INK2 = "#52514e"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
LAYERS = [("all", "#8bb9ae"), ("p25", "#469080"), ("p50", "#00664f"), ("pfull", "#00382b")]
KEY = {"pfull": "Full (inside the cocoon)", "p50": "At least 50% of face-on", "p25": "At least 25% of face-on", "all": "Less than 25%"}


def density(theta_deg, weights, edges):
    h, _ = np.histogram(theta_deg, bins=edges, weights=weights)
    return gaussian_filter1d(h / (len(theta_deg) * BIN), SMOOTH_DEG / BIN, mode="reflect")


def main():
    edges = np.arange(0, 180 + BIN, BIN)
    centres = 0.5 * (edges[1:] + edges[:-1])
    events = []
    for path in sorted(EVENT_DIR.glob("*.npz")):
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        ok = np.isfinite(d["final_mass_source"]) & np.isfinite(d["final_spin"]) & np.isfinite(d["theta_jn"])
        th = d["theta_jn"][ok]
        tv = folded_angle(th)
        w = weight(tv, jet_properties(d["final_mass_source"][ok], d["final_spin"][ok])["beta_h"])
        masks = {"all": np.ones_like(w, dtype=bool), "p25": w >= 0.25, "p50": w >= 0.5, "pfull": tv <= JET["theta0"]}
        thd = np.degrees(th)
        e = {"name": meta["event"].split("_")[0]}
        for key, mask in masks.items():
            e[key] = density(thd, mask.astype(float), edges)
            e["P_" + key] = mask.mean()
        events.append(e)
    if len(events) != 19:
        raise SystemExit(f"found {len(events)} events, expected 19")
    events.sort(key=lambda e: (-e["P_p25"], -e["P_p50"]))
    scale = HALF_WIDTH / max(e["all"].max() for e in events)

    plt.rcParams.update({"font.size": 12, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(13, 4.9))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for i, e in enumerate(events):
        for key, colour in LAYERS:
            hw = e[key] * scale
            ax.fill_betweenx(centres, i - hw, i + hw, where=hw > 1e-4, color=colour, lw=0)
    ax.set_xlim(-0.6, len(events) - 0.4)
    ax.set_ylim(0, 180)
    ax.set_yticks(range(0, 181, 45))
    ax.set_xticks(range(len(events)))
    ax.set_xticklabels([e["name"] for e in events], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("$\\theta_{JN}$ (deg)")
    ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for y, text in [(4, "Face-on"), (90, "Edge-on"), (176, "Face-off")]:
        ax.text(len(events) - 0.3, y, text, color=INK2, fontsize=11, va="center", ha="left", clip_on=False)
    handles = [Patch(facecolor=colour, label=KEY[key]) for key, colour in reversed(LAYERS)]
    legend = ax.legend(handles=handles, title="Brightness reaching Earth", loc="lower left", bbox_to_anchor=(0, 1.03), ncol=4, columnspacing=1.8, frameon=False, fontsize=11, title_fontsize=11, handlelength=1.4, alignment="left", borderaxespad=0)
    legend.get_title().set_color(INK)
    for text in legend.get_texts():
        text.set_color(INK2)
    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        path = OUT_DIR / f"{OUT_NAME}.{ext}"
        fig.savefig(path, dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)
        print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
