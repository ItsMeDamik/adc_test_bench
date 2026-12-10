"""Shared ADC analysis: sine fit, ENOB/SINAD/SFDR/THD, overlay alignment, run-file I/O.

Used by digilent_controller.py (quick ENOB after each run) and enob_sweep.py (plots).
"""
import numpy as np

NBITS = 8
FS_V = 0.8                       # differential full scale is +/-0.8 V
LSB = 2 * FS_V / 2**NBITS        # 6.25 mV


def code_to_v(code):
    return (np.asarray(code) + 0.5) * LSB - FS_V


def nearest_odd(x):
    """Nearest odd integer: odd J shares no factor with a power-of-2 N."""
    return int(2 * np.round((x - 1) / 2) + 1)


# ----- sine fitting -----
def _fit3(t, x, f, mask):
    a = np.c_[np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)]
    p = np.linalg.lstsq(a[mask], x[mask], rcond=None)[0]
    return p, a @ p


def sine_fit(t, x, mask=None, f0=None):
    """4-parameter sine fit (IEEE 1241 style). Returns dict(f, amp, phase, offset, model).

    phase is defined by  x ~ amp * sin(2*pi*f*t + phase) + offset.
    """
    t = np.asarray(t, float); x = np.asarray(x, float)
    if mask is None:
        mask = np.ones(len(x), bool)
    df = 1 / (len(t) * (t[1] - t[0]))                      # one FFT bin
    if f0 is None:
        spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x))))
        f0 = (np.argmax(spec[1:]) + 1) * df
    best, lo, hi = f0, max(f0 - 1.5 * df, df / 10), f0 + 1.5 * df
    for _ in range(8):
        grid = np.linspace(lo, hi, 201)
        err = [np.sum((_fit3(t, x, f, mask)[1][mask] - x[mask]) ** 2) for f in grid]
        best = grid[int(np.argmin(err))]
        step = grid[1] - grid[0]
        lo, hi = best - step, best + step
    p, model = _fit3(t, x, best, mask)
    return dict(f=best, amp=np.hypot(p[0], p[1]), phase=np.arctan2(p[1], p[0]),
                offset=p[2], model=model)


def sine_fit_fixed_f(t, x, f):
    """3-parameter fit at a known frequency."""
    t = np.asarray(t, float); x = np.asarray(x, float)
    p, model = _fit3(t, x, f, np.ones(len(x), bool))
    return dict(f=f, amp=np.hypot(p[0], p[1]), phase=np.arctan2(p[1], p[0]),
                offset=p[2], model=model)


# ----- dynamic metrics -----
def _bh4(n):
    k = np.arange(n) / n
    return (0.35875 - 0.48829 * np.cos(2 * np.pi * k) + 0.14128 * np.cos(4 * np.pi * k)
            - 0.01168 * np.cos(6 * np.pi * k))


def fft_metrics(codes, n_harm=5, span=5):
    """SNDR, SFDR, THD from a Blackman-Harris windowed FFT (works coherent or not)."""
    x = np.asarray(codes, float)
    n = len(x)
    X = np.abs(np.fft.rfft((x - x.mean()) * _bh4(n))) ** 2
    X[:span] = 0                                             # DC + window skirt
    k0 = int(np.argmax(X))

    def band(k):
        return slice(max(span, k - span), k + span + 1)

    sig = X[band(k0)].sum()
    rest = X.copy(); rest[band(k0)] = 0
    harm = 0.0
    for h in range(2, n_harm + 1):
        kh = (h * k0) % n
        kh = n - kh if kh > n // 2 else kh                   # fold into 0..n/2
        if kh > span and abs(kh - k0) > 2 * span:   # skip harmonics that alias onto the fundamental
            harm += X[band(kh)].sum()
    sndr = 10 * np.log10(sig / rest.sum())
    sfdr = 10 * np.log10(X[k0] / rest.max())
    thd = 10 * np.log10(harm / sig) if harm > 0 else -np.inf
    db = 10 * np.log10(X / X[k0] + 1e-20)
    return dict(sndr=sndr, sfdr=sfdr, thd=thd, k0=k0, spectrum_db=db)


def enob_metrics(codes, fs):
    """Sine-fit ENOB on unclipped samples + FFT metrics. codes: ints 0..255 at rate fs."""
    c = np.asarray(codes, int)
    n = len(c)
    t = np.arange(n) / fs
    unclipped = (c > 0) & (c < 2**NBITS - 1)
    fit = sine_fit(t, c, unclipped)
    resid = (c - fit["model"])[unclipped]
    sinad = 20 * np.log10((fit["amp"] / np.sqrt(2)) / np.std(resid))
    enob = (sinad - 1.76) / 6.02
    full_scale_codes = 2**NBITS / 2
    enob_fs = enob + np.log2(full_scale_codes / fit["amp"])   # normalised to a full-scale input
    m = fft_metrics(c)
    return dict(fin=fit["f"], amp_codes=fit["amp"], offset_codes=fit["offset"],
                amp_v=fit["amp"] * LSB, sinad=sinad, enob=enob, enob_fs=enob_fs,
                sndr_fft=m["sndr"], sfdr=m["sfdr"], thd=m["thd"],
                clip_pct=100 * (1 - unclipped.mean()), resid_rms_lsb=np.std(resid),
                fit=fit, spectrum_db=m["spectrum_db"])


def overlay_offset(code_fit, t_in, vd):
    """Time shift d so that code k (taken at k/fs) lines up with vd at k/fs + d.

    Uses the code fit's frequency for a 3-parameter fit of the scope trace; the answer
    is only defined modulo one input period, which is all an overlay needs.
    """
    f = code_fit["f"]
    vfit = sine_fit_fixed_f(t_in, vd, f)
    d = (code_fit["phase"] - vfit["phase"]) / (2 * np.pi * f)
    return d % (1 / f), vfit


# ----- run files: "# key=value" header lines, then a CSV with a column-name row -----
def write_run_csv(path, meta, columns, fmt):
    names = list(columns)
    data = np.column_stack([np.asarray(columns[k]) for k in names])
    header = "\n".join(f"# {k}={v}" for k, v in meta.items()) + "\n" + ",".join(names)
    np.savetxt(path, data, fmt=fmt, delimiter=",", header=header, comments="")


def read_run_csv(path):
    meta, n_meta = {}, 0
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            n_meta += 1
            k, _, v = line[1:].strip().partition("=")
            meta[k.strip()] = _num(v.strip())
    # genfromtxt would take the first "#" line as the column names, so skip them explicitly
    data = np.genfromtxt(path, delimiter=",", comments=None, skip_header=n_meta, names=True)
    return meta, data


def _num(s):
    try:
        f = float(s)
        return int(f) if f.is_integer() and "." not in s and "e" not in s.lower() else f
    except ValueError:
        return s
