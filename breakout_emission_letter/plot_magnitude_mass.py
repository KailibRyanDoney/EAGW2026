import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from breakout_model import BAND_LN, F_OP, HOST_NU_L_NU, MPC, PC, folded_angle, jet_properties, optical_mag, weight

ROOT = Path(__file__).resolve().parent
EVENT_DIR = ROOT / "data" / "posteriors"
REFERENCE_DIR = ROOT / "data" / "reference"
OUT_DIR = ROOT / "figures"
OUT_NAME = "magnitude_mass_distance_t24_hostline"

M_HOST = float(optical_mag(HOST_NU_L_NU * BAND_LN, 10 * PC))
GREEN = "#00664f"
RED = "#990000"
RED_ALPHA = 0.55
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
FIG_WIDTH = 7.95
FIG_HEIGHT = 7.55
APP_LIMITS = (25.1, 16.0)
ABS_LIMITS = (-20.4, -24.0)
MASS_LIMITS = (50, 232)
ZTF = 20.5
RUBIN = 24.7
TICK_SIZE = 9
LABEL_SIZE = 8.5
LINE_LABEL_SIZE = 9
LEGEND_SIZE = 10.5
AXIS_LABEL_SIZE = 11
MARKER_AREA = 35
LINE_WIDTH = 0.85
LABELS = {
    "GW241127": (86.5, 18.74, "left"),
    "GW191109": (110.5, 19.67, "left"),
    "GW190602": (114, 20.19, "left"),
    "GW231028": (147, 20.17, "left"),
    "GW231123": (219, 20.18, "right"),
    "GW231029": (97, 20.30, "right"),
    "GW190519": (97, 20.82, "right"),
    "GW230601": (97, 21.19, "right"),
    "GW230814": (97, 21.57, "right"),
    "GW190403": (97, 21.95, "right"),
    "GW241230": (115, 20.75, "left"),
    "GW190706": (115, 21.15, "left"),
    "GW190521": (150.5, 21.13, "left"),
    "GW190426": (176.5, 21.28, "left"),
    "GW231001": (111.3, 22.34, "center"),
    "GW230922": (121.5, 21.62, "left"),
    "GW200220": (144.5, 22.14, "left"),
    "GW231005": (124, 22.69, "center"),
    "GW230704": (136, 22.62, "left"),
}
LEADERS = {"GW230814", "GW241230", "GW190706", "GW231001", "GW231005"}


def style_axis(ax):
    ax.set_facecolor(SURFACE)
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.tick_params(which="major", direction="out", length=4.2, width=0.7, color=MUTED, labelsize=TICK_SIZE)
    ax.tick_params(which="minor", direction="out", length=2.1, width=0.55, color=MUTED)
    ax.spines["right"].set_visible(False)


def load(sample_dir):
    rows = []
    for path in sorted(sample_dir.glob("*.npz")):
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        ok = np.isfinite(d["final_mass_source"]) & np.isfinite(d["final_spin"]) & np.isfinite(d["luminosity_distance"]) & np.isfinite(d["theta_jn"])
        th, dl, mf, af = d["theta_jn"][ok], d["luminosity_distance"][ok] * MPC, d["final_mass_source"][ok], d["final_spin"][ok]
        out = jet_properties(mf, af)
        lum = F_OP * out["L_j"] * weight(folded_angle(th), out["beta_h"])
        rows.append({"name": meta["event"].split("_")[0], "mf": np.median(mf), "app": np.median(optical_mag(lum, dl)), "abs": np.median(optical_mag(lum, 10 * PC))})
    return rows


def main():
    rows = load(EVENT_DIR)
    refs = load(REFERENCE_DIR)
    if len(rows) != 19 or len(refs) != 1:
        raise SystemExit(f"found {len(rows)} events and {len(refs)} reference events, expected 19 and 1")

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": TICK_SIZE, "pdf.fonttype": 42, "axes.linewidth": 0.7, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    ratios = [abs(ABS_LIMITS[1] - ABS_LIMITS[0]), abs(APP_LIMITS[1] - APP_LIMITS[0])]
    fig, (ax_abs, ax_app) = plt.subplots(2, 1, sharex=True, figsize=(FIG_WIDTH, FIG_HEIGHT), gridspec_kw={"height_ratios": ratios, "hspace": 0.08})
    fig.patch.set_facecolor(SURFACE)
    for ax in (ax_abs, ax_app):
        style_axis(ax)
    ax_abs.set_ylim(*ABS_LIMITS)
    ax_app.set_ylim(*APP_LIMITS)
    ax_app.set_xlim(*MASS_LIMITS)
    ax_app.xaxis.set_major_locator(MultipleLocator(25))
    ax_app.xaxis.set_minor_locator(MultipleLocator(5))
    ax_abs.spines["bottom"].set_visible(False)
    ax_abs.spines["top"].set_visible(False)
    ax_app.spines["top"].set_visible(False)
    ax_abs.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    ax_app.axhline(ZTF, color=MUTED, lw=LINE_WIDTH, ls=(0, (5, 3)), zorder=1)
    ax_app.text(MASS_LIMITS[1] - 2, ZTF + 0.08, "ZTF limit (30 s)", color=INK2, fontsize=LINE_LABEL_SIZE, ha="right", va="top")
    ax_app.axhline(RUBIN, color=MUTED, lw=LINE_WIDTH, ls=(0, (1.5, 2.5)), zorder=1)
    ax_app.text(MASS_LIMITS[1] - 2, RUBIN - 0.06, "Rubin limit (30 s)", color=INK2, fontsize=LINE_LABEL_SIZE, ha="right", va="bottom")
    ax_abs.axhline(M_HOST, color=MUTED, lw=LINE_WIDTH, ls=(0, (6, 2, 1.5, 2)), zorder=1)
    ax_abs.text(MASS_LIMITS[1] - 2, M_HOST - 0.05, "Host AGN (pair 1)", color=INK2, fontsize=LINE_LABEL_SIZE, ha="right", va="bottom")
    label_box = {"boxstyle": "square,pad=0.1", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85}
    for r in refs:
        ax_abs.scatter(r["mf"], r["abs"], s=MARKER_AREA, marker="D", facecolor="none", edgecolor=RED, alpha=RED_ALPHA, linewidth=1.2, zorder=4)
        ax_app.scatter(r["mf"], r["app"], s=MARKER_AREA, facecolor=SURFACE, edgecolor=GREEN, linewidth=1.2, zorder=4)
        ax_abs.annotate(r["name"], (r["mf"], r["abs"]), xytext=(r["mf"] + 3.5, r["abs"]), fontsize=LABEL_SIZE, color=INK2, ha="left", va="center")
        ax_app.annotate(r["name"], (r["mf"], r["app"]), xytext=(r["mf"] + 3.5, r["app"]), fontsize=LABEL_SIZE, color=INK2, ha="left", va="center", bbox=label_box)
    for r in rows:
        ax_abs.scatter(r["mf"], r["abs"], s=MARKER_AREA, marker="D", color=RED, alpha=RED_ALPHA, linewidth=0, zorder=4)
        ax_app.scatter(r["mf"], r["app"], s=MARKER_AREA, color=GREEN, edgecolor=SURFACE, linewidth=1.0, zorder=4)
        lx, ly, ha = LABELS[r["name"]]
        leader = {"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkA": 0, "shrinkB": 3.5} if r["name"] in LEADERS else None
        ax_app.annotate(r["name"], (r["mf"], r["app"]), xytext=(lx, ly), fontsize=LABEL_SIZE, color=INK2, ha=ha, va="center", zorder=3, arrowprops=leader, bbox=label_box)

    slash = {"marker": [(-1, -0.6), (1, 0.6)], "markersize": 7, "linestyle": "none", "color": AXIS, "mec": AXIS, "mew": 0.7, "clip_on": False}
    ax_abs.plot([0], [0], transform=ax_abs.transAxes, **slash)
    ax_app.plot([0], [1], transform=ax_app.transAxes, **slash)

    ax_app.set_xlabel("Remnant mass, $M_f$ ($M_\\odot$, source frame)", fontsize=AXIS_LABEL_SIZE)
    fig.supylabel("Magnitude (AB, 600 nm)", fontsize=AXIS_LABEL_SIZE, color=INK, x=0.035)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=7.5, markerfacecolor=GREEN, markeredgecolor=SURFACE, label="Apparent"),
        Line2D([], [], marker="D", linestyle="none", markersize=6.5, markerfacecolor=RED, markeredgewidth=0, alpha=RED_ALPHA, label="Absolute"),
    ]
    legend = ax_abs.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, columnspacing=1.8, frameon=False, fontsize=LEGEND_SIZE, handletextpad=0.4, borderaxespad=0)
    for text in legend.get_texts():
        text.set_color(INK2)
    OUT_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        path = OUT_DIR / f"{OUT_NAME}.{ext}"
        fig.savefig(path, dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.05)
        print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
