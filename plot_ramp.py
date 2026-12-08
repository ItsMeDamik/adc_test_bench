"""Plot a ramp CSV (vd,code,...): transfer curve vs ideal, two zooms, and per-bit traces."""
import argparse
import numpy as np
import matplotlib.pyplot as plt

VREF_P, VREF_N, NBITS = 0.9, 0.1, 8
FS = VREF_P - VREF_N                 # differential full scale = +/-FS
LSB = 2 * FS / 2**NBITS              # 6.25 mV

INK, MUTED, BLUE, ORANGE, GREEN, GRID = "#1f2328", "#8a8f98", "#2a6fdb", "#c2410c", "#16a34a", "#e5e7eb"


def load(fname):
    d = np.genfromtxt(fname, delimiter=",", skip_header=1, usecols=(0, 1))
    return d[:, 0], d[:, 1].astype(int)


def ideal_code(vd, offset=0.0):
    return np.clip(np.floor((vd + FS - offset) / LSB), 0, 2**NBITS - 1).astype(int)


def get_bit(code, n):
    return (code >> n) & 1


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", help="save PNG here instead of showing")
    ap.add_argument("--stuck", type=int, default=None, help="bit forced to 0 in the 'masked ideal' overlay, e.g. 2")
    args = ap.parse_args()

    vd, code = load(args.csv)
    ideal = ideal_code(vd)
    masked = ideal_code(vd, offset=0.001) & ~(1 << args.stuck) if args.stuck is not None else None

    fig = plt.figure(figsize=(10, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[3, 2.2, 2], width_ratios=[2, 1])
    ax_top = fig.add_subplot(gs[0, :])
    ax_z1 = fig.add_subplot(gs[1, 0])
    ax_z2 = fig.add_subplot(gs[1, 1])
    ax_bits = fig.add_subplot(gs[2, :], sharex=ax_top)
    for ax in (ax_top, ax_z1, ax_z2, ax_bits):
        style(ax)

    # 1) transfer curve
    for x in (-FS, FS):
        ax_top.axvline(x, color=MUTED, ls="--", lw=1)
    ax_top.step(vd, ideal, where="post", color=ORANGE, lw=1.5, ls=":", label=f"ideal {NBITS}-bit (full scale ±{FS} V)")
    ax_top.step(vd, code, where="post", color=BLUE, lw=1.5, label="measured (median code)")
    ax_top.set_ylabel("code")
    ax_top.set_yticks(range(0, 2**NBITS + 1, 32))
    ax_top.set_ylim(-5, 2**NBITS + 6)
    ax_top.set_title(args.csv, loc="left", color=INK)
    ax_top.legend(frameon=False, loc="upper left", fontsize=9)

    # 2) zooms
    for ax, (lo, hi), title in ((ax_z1, (-0.80, -0.60), "zoom: −0.80 … −0.60 V"),
                                (ax_z2, (-0.07, 0.03), "zoom around mid-scale")):
        m = (vd >= lo) & (vd <= hi)
        ax.step(vd[m], ideal[m], where="post", color=ORANGE, lw=1.5, ls=":", label="ideal")
        if masked is not None:
            ax.step(vd[m], masked[m], where="post", color=GREEN, lw=3, alpha=0.35,
                    label=f"ideal with D{args.stuck} forced to 0")
        ax.step(vd[m], code[m], where="post", color=BLUE, lw=1.5, label="measured")
        ax.set_xlabel("vd (V)")
        ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax_z1.set_ylabel("code (zoom)")
    ax_z1.legend(frameon=False, fontsize=8, loc="upper left")

    # 3) per-bit traces
    for i, n in enumerate(range(NBITS - 1, -1, -1)):
        b = get_bit(code, n)
        ax_bits.step(vd, b * 0.7 + (NBITS - 1 - i), where="post", color=BLUE if b.any() else MUTED, lw=0.8)
    ax_bits.set_yticks([NBITS - 1 - i + 0.35 for i in range(NBITS)])
    ax_bits.set_yticklabels([f"DIO{n}" for n in range(NBITS - 1, -1, -1)])
    ax_bits.set_xlabel("vd (V)")
    ax_bits.set_ylabel("bit (grey = never 1)")

    fig.tight_layout()
    if args.out:
        fig.savefig(args.out, dpi=105)
        print("saved", args.out)
    else:
        plt.show()


if __name__ == "__main__":
    main()
