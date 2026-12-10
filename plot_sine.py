"""Plot a sine CSV (t,code): ADC output vs the input sine, folded period, and error.

The input waveform is not saved by save_sine(), so it is reconstructed with a
4-parameter sine fit to the unclipped samples (codes inside CLIP_LO..CLIP_HI).
Optionally pass --input <csv with t,vdiff> to overlay a measured input instead.
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from adc_analysis import read_run_csv

VREF_P, VREF_N, NBITS = 0.9, 0.1, 8
FS = VREF_P - VREF_N                 # differential full scale = +/-FS
LSB = 2 * FS / 2**NBITS              # 6.25 mV
CLIP_LO, CLIP_HI = 12, 2**NBITS - 6  # codes outside this are treated as clipped

INK, MUTED, BLUE, ORANGE, GREEN = "#1f2328", "#8a8f98", "#2a6fdb", "#c2410c", "#16a34a"
GRID, SHADE = "#e5e7eb", "#f3f4f6"


def code_to_v(code):
    return (code + 0.5) * LSB - FS


def sine_fit(t, x, mask):
    """4-parameter fit: coarse FFT guess, then 3-param least squares on a shrinking frequency grid."""
    n = len(x)
    spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n)))
    f0 = (np.argmax(spec[1:]) + 1) / (n * (t[1] - t[0]))

    def three(f):
        a = np.c_[np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)]
        p = np.linalg.lstsq(a[mask], x[mask], rcond=None)[0]
        return p, np.sum((a[mask] @ p - x[mask]) ** 2)

    lo, hi = f0 * 0.97, f0 * 1.03
    for _ in range(6):
        grid = np.linspace(lo, hi, 201)
        best = grid[np.argmin([three(f)[1] for f in grid])]
        step = grid[1] - grid[0]
        lo, hi = best - step, best + step
    p, _ = three(best)
    amp, phase = np.hypot(p[0], p[1]), np.arctan2(p[1], p[0])
    return best, amp, phase, p[2]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fs_band(ax):
    for y in (-FS, FS):
        ax.axhline(y, color=MUTED, ls="--", lw=1)
    lo, hi = ax.get_ylim()
    ax.axhspan(lo, -FS, color=SHADE, zorder=0)
    ax.axhspan(FS, hi, color=SHADE, zorder=0)
    ax.set_ylim(lo, hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--input", help="optional CSV (t, vdiff) of the measured input, same time base")
    ap.add_argument("--nominal", nargs=2, type=float, metavar=("AMP_PK", "CENTRE"),
                    help="also draw the intended differential input, e.g. --nominal 0.8 0 (V); phase taken from the fit")
    ap.add_argument("--periods", type=float, default=4, help="periods shown in the time plot")
    ap.add_argument("--out", help="save PNG here instead of showing")
    args = ap.parse_args()

    _, d = read_run_csv(args.csv)            # old "t, code" files and new "# key=value" files
    t, code = d["t"], d["code"].astype(float)
    ok = (code > CLIP_LO) & (code < CLIP_HI)
    f, amp, ph, off = sine_fit(t, code, ok)
    fs = 1 / (t[1] - t[0])

    def vin(tt):  # reconstructed input, in volts differential
        return code_to_v(off + amp * np.sin(2 * np.pi * f * tt + ph))

    vout = code_to_v(code)
    err = (code - (off + amp * np.sin(2 * np.pi * f * t + ph)))[ok]
    sinad = 20 * np.log10(amp / np.sqrt(2) / err.std())
    enob = (sinad - 1.76) / 6.02

    fig = plt.figure(figsize=(10, 10))
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 3, 2])
    ax_t, ax_f, ax_e = (fig.add_subplot(gs[i]) for i in range(3))
    for ax in (ax_t, ax_f, ax_e):
        style(ax)

    in_label = "input (measured)" if args.input else "input as seen by ADC (sine fit to its output)"

    # 1) time domain
    tmax = args.periods / f
    tt = np.linspace(0, tmax, 4000)
    if args.input:
        di = np.genfromtxt(args.input, delimiter=",", skip_header=1)
        m = di[:, 0] <= tmax
        ax_t.plot(di[m, 0] * 1e3, di[m, 1], color=ORANGE, lw=2, label=in_label)
    else:
        ax_t.plot(tt * 1e3, vin(tt), color=ORANGE, lw=2, label=in_label)
    if args.nominal:
        na, nc = args.nominal
        ax_t.plot(tt * 1e3, nc + na * np.sin(2 * np.pi * f * tt + ph), color=GREEN, lw=2, ls="--",
                  label=f"input as set ({na:.2f} V pk, centred at {nc:+.2f} V)")
    m = t <= tmax
    ax_t.step(t[m] * 1e3, vout[m], where="post", color=BLUE, lw=1, alpha=0.5)
    ax_t.plot(t[m] * 1e3, vout[m], "o", color=BLUE, ms=5, mec="white", mew=1, label="ADC output (code → V)")
    ax_t.set_xlabel("time (ms)")
    ax_t.set_ylabel("vd (V)")
    ax_t.set_ylim(-1.35, 1.45)
    fs_band(ax_t)
    ax_t.text(0, -FS - 0.03, "−full scale: input below here is clipped", color=MUTED, fontsize=8, va="top")
    ax_t.set_title(f"{args.csv}    fs = {fs/1e3:.2f} kS/s, fin = {f:.2f} Hz", loc="left", color=INK)
    ax_t.legend(frameon=False, loc="upper right", fontsize=9)

    # 2) folded onto one period: every sample at its phase
    phase = ((f * t + ph / (2 * np.pi)) % 1.0) * 360
    pp = np.linspace(0, 360, 721)
    ax_f.plot(pp, code_to_v(off + amp * np.sin(np.radians(pp))), color=ORANGE, lw=2, label="input as seen by ADC")
    if args.nominal:
        ax_f.plot(pp, nc + na * np.sin(np.radians(pp)), color=GREEN, lw=2, ls="--", label="input as set")
    ax_f.plot(phase, vout, "o", color=BLUE, ms=4, alpha=0.35, mec="none", label=f"ADC output, all {len(code)} samples")
    ax_f.set_xlim(0, 360)
    ax_f.set_xticks(range(0, 361, 45))
    ax_f.set_xlabel("input phase (deg)")
    ax_f.set_ylabel("vd (V)")
    ax_f.set_ylim(-1.35, 1.45)
    fs_band(ax_f)
    ax_f.set_title(f"folded onto one period  ·  input {amp*LSB:.3f} V pk, centred at {code_to_v(off):+.3f} V",
                   loc="left", fontsize=9, color=INK)
    ax_f.legend(frameon=False, loc="upper right", fontsize=9)

    # 3) error vs phase (unclipped only)
    ax_e.axhspan(-0.5, 0.5, color=SHADE, zorder=0)
    ax_e.axhline(0, color=MUTED, lw=1)
    ax_e.plot(phase[ok], err, "o", color=BLUE, ms=4, alpha=0.4, mec="none")
    ax_e.set_xlim(0, 360)
    ax_e.set_xticks(range(0, 361, 45))
    ax_e.set_xlabel("input phase (deg)")
    ax_e.set_ylabel("output − input (LSB)")
    ax_e.set_title(f"error, unclipped samples ({ok.sum()}/{len(code)})  ·  rms {err.std():.2f} LSB  ·  "
                   f"SINAD {sinad:.1f} dB  ·  ENOB {enob:.2f}   (shaded: ±½ LSB)", loc="left", fontsize=9, color=INK)

    fig.tight_layout()
    if args.out:
        fig.savefig(args.out, dpi=130)
        print("saved", args.out)
    else:
        plt.show()


if __name__ == "__main__":
    main()
