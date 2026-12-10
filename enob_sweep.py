"""Analyse ENOB-sweep runs saved by `digilent_controller.py --test enob`.

    python3 enob_sweep.py [folder]          (default: enob_runs)

For every run (<base>_codes.csv + <base>_input.csv) writes <base>.png with
  - the ADC output overlaid on the measured differential input,
  - the ADC error against that input (in LSB),
  - the output spectrum,
and for the whole folder enob_sweep.png (ENOB / SINAD / SFDR vs f_in, one line per fs)
plus enob_sweep.csv.
"""
import sys, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import adc_analysis as aa

INK, MUTED, BLUE, ORANGE, GREEN = "#1f2328", "#8a8f98", "#2a6fdb", "#c2410c", "#16a34a"
SERIES = [BLUE, ORANGE, GREEN, "#7c3aed", INK]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color="#e5e7eb", lw=0.8)
    ax.set_axisbelow(True)


def analyse_run(codes_path):
    meta, cd = aa.read_run_csv(codes_path)
    fs = float(meta["fs"])
    codes = cd["code"].astype(int)
    m = aa.enob_metrics(codes, fs)
    m["meta"], m["codes"] = meta, codes
    in_path = codes_path.replace("_codes.csv", "_input.csv")
    if os.path.exists(in_path):
        _, ind = aa.read_run_csv(in_path)
        t_in, vd = ind["t"], ind["vd"]
        d, vfit = aa.overlay_offset(m["fit"], t_in, vd)
        m.update(t_in=t_in, vd=vd, offset=d, vd_amp=vfit["amp"])
    return m


def plot_run(m, png):
    meta = m["meta"]
    fs = float(meta["fs"])
    codes_v = None
    fig, axs = plt.subplots(3, 1, figsize=(10, 9), gridspec_kw=dict(height_ratios=[3, 2, 2.4]))
    title = (f"fs {fs/1e3:g} kS/s, CLK {float(meta['clk_f'])/1e6:g} MHz ({meta['conv_cycles']} clk/conv), "
             f"fin {m['fin']:,.1f} Hz  |  ENOB {m['enob']:.2f}, SINAD {m['sinad']:.1f} dB, "
             f"SFDR {m['sfdr']:.1f} dB, THD {m['thd']:.1f} dB, clipped {m['clip_pct']:.1f}%")
    fig.suptitle(title, fontsize=9.5)

    ax = axs[0]
    if "t_in" in m:
        n = len(m["fit"]["model"])
        t_c = np.arange(n) / fs + m["offset"]
        win = t_c <= m["t_in"][-1]
        codes_v = aa.code_to_v(m["codes"])[win]
        ax.plot(m["t_in"] * 1e6, m["vd"], color=BLUE, lw=1, label="VIN+ - VIN- (scope)")
        ax.plot(t_c[win] * 1e6, codes_v, "o", ms=3.5, color=ORANGE, label="ADC samples")
        t_show = min(m["t_in"][-1], max(5 / m["fin"], 40 / fs))   # ~5 input periods
        ax.set_xlim(0, t_show * 1e6)
        ax.set_xlabel("time (us)")
        ax.set_title(f"overlay (ADC shifted by {m['offset']*1e6:.3f} us mod one period; "
                     f"scope vd {m['vd_amp']:.3f} V pk, ADC {m['amp_v']:.3f} V pk)", fontsize=9)
    else:
        ax.text(0.5, 0.5, "no _input.csv for this run", ha="center", transform=ax.transAxes)
    for y in (-aa.FS_V, aa.FS_V):
        ax.axhline(y, color=MUTED, ls="--", lw=0.8)
    ax.set_ylabel("V"); ax.legend(loc="upper right", fontsize=8); style(ax)

    ax = axs[1]
    if codes_v is not None:
        vd_at = np.interp(t_c[win], m["t_in"], m["vd"])
        err_lsb = (codes_v - vd_at) / aa.LSB
        ax.plot(t_c[win] * 1e6, err_lsb, ".", ms=3, color=ORANGE)
        ax.set_xlim(axs[0].get_xlim())
        ax.set_title(f"ADC - measured input: rms {np.std(err_lsb):.2f} LSB, mean {np.mean(err_lsb):+.2f} LSB "
                     "(includes scope noise and gain mismatch)", fontsize=9)
    ax.set_ylabel("error (LSB)"); ax.set_xlabel("time (us)"); style(ax)

    ax = axs[2]
    db = m["spectrum_db"]
    f = np.arange(len(db)) * fs / (2 * (len(db) - 1)) / 1e3
    ax.plot(f, db, color=BLUE, lw=0.8)
    ax.set_ylim(-120, 5); ax.set_xlim(0, f[-1])
    ax.set_xlabel("frequency (kHz)"); ax.set_ylabel("dBc"); style(ax)
    ax.set_title("output spectrum (Blackman-Harris)", fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "enob_runs"
    paths = sorted(glob.glob(os.path.join(folder, "*_codes.csv")))
    if not paths:
        sys.exit(f"no *_codes.csv in {folder}")
    rows = []
    for p in paths:
        m = analyse_run(p)
        plot_run(m, p.replace("_codes.csv", ".png"))
        meta = m["meta"]
        rows.append(dict(run=os.path.basename(p).replace("_codes.csv", ""), fs=float(meta["fs"]),
                         clk_f=float(meta["clk_f"]), fin=m["fin"], enob=m["enob"], enob_fs=m["enob_fs"],
                         sinad=m["sinad"], sfdr=m["sfdr"], thd=m["thd"], amp_v=m["amp_v"],
                         clip_pct=m["clip_pct"]))
        print(f"{rows[-1]['run']}: fin {m['fin']:,.1f} Hz, ENOB {m['enob']:.2f}, "
              f"SINAD {m['sinad']:.1f} dB, SFDR {m['sfdr']:.1f} dB, clipped {m['clip_pct']:.1f}%")

    keys = list(rows[0])
    with open(os.path.join(folder, "enob_sweep.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for i, fs in enumerate(sorted({r["fs"] for r in rows})):
        rs = sorted((r for r in rows if r["fs"] == fs), key=lambda r: r["fin"])
        fin = np.array([r["fin"] for r in rs])
        label = f"{fs/1e3:g} kS/s"
        for ax, key in zip(axs, ("enob", "sinad", "sfdr")):
            ax.plot(fin / fs, [r[key] for r in rs], "o-", color=SERIES[i % len(SERIES)], label=label)
    for ax, lab in zip(axs, ("ENOB (bits)", "SINAD (dB)", "SFDR (dB)")):
        ax.set_xlabel("f_in / fs"); ax.set_ylabel(lab); style(ax); ax.legend(fontsize=8)
    axs[0].axhline(aa.NBITS, color=MUTED, ls="--", lw=0.8)
    axs[0].set_ylim(min(4, min(r["enob"] for r in rows) - 0.3), aa.NBITS + 0.3)
    fig.suptitle("ENOB sweep (x axis is f_in/fs so the three sample rates line up; "
                 "f_in = 0.05..0.25 fs)", fontsize=10)
    fig.tight_layout()
    out = os.path.join(folder, "enob_sweep.png")
    fig.savefig(out, dpi=110)
    print(f"\nwrote {out}, {os.path.join(folder, 'enob_sweep.csv')} and one <run>.png per run")


if __name__ == "__main__":
    main()
