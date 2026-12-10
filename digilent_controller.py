import dwfpy as dwf
import numpy as np
import matplotlib.pyplot as plt
import time
import os
import argparse
import bias
import adc_analysis as aa
from datetime import datetime

# ----- CONFIGURATION -----
SINE_AMP, SINE_OFFSET = 0.4, 0.5
CLK_AMP, CLK_OFFSET, CLK_F, CLK_CH = 0.85, 0.9, 1.6e6, 'ch1'
SCOPE_BUFFER_SIZE = 8192
SCOPE_WINDOW = 1e-3   # 1 ms: ~3 input periods, 100 conversions
SCOPE_SAMPLE_RATE = SCOPE_BUFFER_SIZE / SCOPE_WINDOW
LA_RATE, LA_N = 10e6, 4096   # 0.4 ms = 40 conversions
CONV_CYCLES = 16
START_CH = 'ch2'
LSB = 1.6 / 256
LIVE_WINDOW = 1e-3
DONE_EDGE = 'fall'   # LA samples D[7:0] on this DONE edge (pick the one where data is stable)
N_CONV, J = 1024, 31  # old --test sine

# LA pin map
DONE_PIN, D9_PIN, D10_PIN, CLK_PIN, START_PIN = 8, 9, 10, 11, 12
PIN_MAP = "D0-7=DIO0-7,DONE=DIO8,D9=DIO9,D10=DIO10,CLK=DIO11,START=DIO12"

# ENOB sweep
FS_CHOICES = {"100k": 100e3, "1M": 1e6, "2M": 2e6}
ENOB_CC = 12                                   # clocks per conversion
ENOB_N = 4096                                  # conversions per run
ENOB_RATIOS = (0.05, 0.10, 0.15, 0.20, 0.25)   # f_in / fs
ENOB_AMP_TARGET = 0.75                         # V peak, differential (-0.5 dBFS)
ENOB_SCOPE_N = 8192
ENOB_SCOPE_CONV = 200                          # conversions covered by the input capture
SCOPE_MAX_RATE = 100e6
RUN_DIR = "enob_runs"


def set_rate(clk_f, conv_cycles):
    """CLK, START and everything derived from them."""
    global CLK_F, CONV_CYCLES, START_F, START_SYM, START_PHASE, FIN
    CLK_F, CONV_CYCLES = clk_f, conv_cycles
    START_F = CLK_F / CONV_CYCLES
    START_SYM = 100 * (1 - 1 / CONV_CYCLES)      # mostly high, one-clock low pulse
    START_PHASE = 360 * (1 - 1 / CONV_CYCLES)    # dip at the start of each START period
    FIN = START_F * J / N_CONV

set_rate(CLK_F, CONV_CYCLES)

# ----- RAW WAVEFORMS SDK: LA sync mode, scope<->LA cross-trigger (not wrapped by dwfpy) -----
import sys
from ctypes import cdll, c_int, c_ubyte, c_double, c_uint16, byref, create_string_buffer
if sys.platform.startswith("win"):
    _dwf = cdll.dwf
elif sys.platform.startswith("darwin"):
    _dwf = cdll.LoadLibrary("/Library/Frameworks/dwf.framework/dwf")
else:
    _dwf = cdll.LoadLibrary("libdwf.so")
# values from the SDK's dwfconstants.py
_ACQMODE_SINGLE, _ACQMODE_RECORD = 0, 3
_TRIGSRC_NONE, _TRIGSRC_DETECTOR_DIGITAL_IN, _TRIGSRC_ANALOG_IN = 0, 3, 4
_STATE_ARMED, _STATE_DONE, _STATE_CONFIG, _STATE_PREFILL = 1, 2, 4, 5

def _call(fn, *args):
    if getattr(_dwf, fn)(*args) == 0:
        msg = create_string_buffer(512)
        _dwf.FDwfGetLastErrorMsg(msg)
        raise RuntimeError(f"{fn}: {msg.value.decode(errors='ignore')}")

def _hdwf(device):
    h = getattr(device, "handle", None)
    if h is None:
        h = device._hdwf
    return c_int(getattr(h, "value", h))

def la_buffer_max(device):
    v = c_int()
    _call("FDwfDigitalInBufferSizeInfo", _hdwf(device), byref(v))
    return v.value

_sync_single_ok = None   # None = untested; False = fall back to streaming

def _use_single(device, n):
    return _sync_single_ok is not False and n <= la_buffer_max(device)

def _di_sync_setup(h, n, trig_src, single):
    """LA in sync mode: one 16-bit word per DONE edge, n words after start."""
    _call("FDwfDigitalInReset", h)
    _call("FDwfDigitalInAcquisitionModeSet", h, c_int(_ACQMODE_SINGLE if single else _ACQMODE_RECORD))
    _call("FDwfDigitalInDividerSet", h, c_int(-1))           # -1 = sync mode
    _call("FDwfDigitalInSampleFormatSet", h, c_int(16))
    if single:
        _call("FDwfDigitalInBufferSizeSet", h, c_int(n))
    _call("FDwfDigitalInTriggerPositionSet", h, c_int(n))    # all samples after the start
    m = 1 << DONE_PIN
    rise, fall = (m, 0) if DONE_EDGE == 'rise' else (0, m)
    # in sync mode the trigger detector is the sampling condition
    _call("FDwfDigitalInTriggerSet", h, c_int(0), c_int(0), c_int(rise), c_int(fall))
    # what starts the acquisition: none = now, AnalogIn = the scope trigger
    _call("FDwfDigitalInTriggerSourceSet", h, c_ubyte(trig_src))

def _di_read_single(h, n, timeout):
    sts = c_ubyte()
    t0 = time.time()
    while True:
        _call("FDwfDigitalInStatus", h, c_int(1), byref(sts))
        if sts.value == _STATE_DONE:
            break
        if time.time() - t0 > timeout:
            raise TimeoutError("LA buffer never filled - is DONE toggling?")
    buf = (c_uint16 * n)()
    _call("FDwfDigitalInStatusData", h, buf, c_int(2 * n))
    return np.frombuffer(buf, dtype=np.uint16).copy()

def _di_read_record(h, n, timeout):
    buf = (c_uint16 * n)()
    got = 0
    sts, avail, lost, bad = c_ubyte(), c_int(), c_int(), c_int()
    t0 = time.time()
    while got < n:
        if time.time() - t0 > timeout:
            raise TimeoutError(f"LA: only {got}/{n} DONE edges seen - is DONE toggling?")
        _call("FDwfDigitalInStatus", h, c_int(1), byref(sts))
        if got == 0 and sts.value in (_STATE_CONFIG, _STATE_PREFILL, _STATE_ARMED):
            continue
        _call("FDwfDigitalInStatusRecord", h, byref(avail), byref(lost), byref(bad))
        if lost.value or bad.value:
            print(f"WARNING: lost {lost.value}, corrupted {bad.value}")
        got = min(got + lost.value, n)
        a = min(avail.value, n - got)
        if a:
            _call("FDwfDigitalInStatusData", h, byref(buf, 2 * got), c_int(2 * a))
            got += a
    return np.frombuffer(buf, dtype=np.uint16).copy()

def _single_failed(e):
    global _sync_single_ok
    print(f"NOTE: sync mode into the LA buffer failed ({e}); falling back to streaming.")
    _sync_single_ok = False

def la_words_on_done(device, n, timeout=5.0):
    """n consecutive conversions as raw 16-bit LA words, one per DONE edge. Starts now."""
    global _sync_single_ok
    h = _hdwf(device)
    while True:
        single = _use_single(device, n)
        _di_sync_setup(h, n, _TRIGSRC_NONE, single)
        _call("FDwfDigitalInConfigure", h, c_int(1), c_int(1))
        try:
            words = _di_read_single(h, n, timeout) if single else _di_read_record(h, n, timeout)
            if single:
                _sync_single_ok = True
            return words
        except TimeoutError as e:
            if not single or _sync_single_ok:
                raise
            _single_failed(e)
        finally:
            _dwf.FDwfDigitalInReset(h)   # leave the LA clean for dwfpy

def la_record_on_done(device, n, timeout=5.0):
    return (la_words_on_done(device, n, timeout) & 0xFF).astype(int)

def aligned_capture(device, n_codes, scope_rate, scope_n=ENOB_SCOPE_N, timeout=5.0):
    """Scope (VIN+, VIN-) and LA codes on one time base.

    The scope triggers on a DONE edge (the LA's trigger detector) and the LA starts on the
    scope trigger. Scope t=0 is the trigger, at the left edge of the buffer.
    Returns t_in, vinp, vinm, words, actual scope rate, LA mode.
    """
    global _sync_single_ok
    h = _hdwf(device)
    while True:
        single = _use_single(device, n_codes)
        _di_sync_setup(h, n_codes, _TRIGSRC_ANALOG_IN, single)
        _call("FDwfDigitalInConfigure", h, c_int(1), c_int(0))

        _call("FDwfAnalogInReset", h)
        _call("FDwfAnalogInFrequencySet", h, c_double(scope_rate))
        _call("FDwfAnalogInBufferSizeSet", h, c_int(scope_n))
        for ch in (0, 1):
            _call("FDwfAnalogInChannelEnableSet", h, c_int(ch), c_int(1))
            _call("FDwfAnalogInChannelRangeSet", h, c_int(ch), c_double(5.0))
            _call("FDwfAnalogInChannelOffsetSet", h, c_int(ch), c_double(0.0))
        rate = c_double()
        _call("FDwfAnalogInFrequencyGet", h, byref(rate))
        _call("FDwfAnalogInTriggerSourceSet", h, c_ubyte(_TRIGSRC_DETECTOR_DIGITAL_IN))
        _call("FDwfAnalogInTriggerAutoTimeoutSet", h, c_double(0.0))       # wait for DONE
        _call("FDwfAnalogInTriggerPositionSet", h, c_double(0.5 * scope_n / rate.value))  # T0 on the left
        _call("FDwfAnalogInConfigure", h, c_int(1), c_int(0))
        time.sleep(0.1)   # let the scope offsets settle
        try:
            _call("FDwfDigitalInConfigure", h, c_int(1), c_int(1))   # arm the LA first
            _call("FDwfAnalogInConfigure", h, c_int(1), c_int(1))    # then the scope
            sts = c_ubyte()
            t0 = time.time()
            while True:
                _call("FDwfAnalogInStatus", h, c_int(1), byref(sts))
                if sts.value == _STATE_DONE:
                    break
                if time.time() - t0 > timeout:
                    raise RuntimeError("scope never triggered - is DONE toggling?")
            v = []
            for ch in (0, 1):
                buf = (c_double * scope_n)()
                _call("FDwfAnalogInStatusData", h, c_int(ch), buf, c_int(scope_n))
                v.append(np.frombuffer(buf, dtype=np.float64).copy())
            try:
                words = _di_read_single(h, n_codes, timeout) if single else _di_read_record(h, n_codes, timeout)
            except TimeoutError as e:
                if not single or _sync_single_ok:
                    raise
                _single_failed(e)
                continue
            if single:
                _sync_single_ok = True
            t_in = np.arange(scope_n) / rate.value
            return t_in, v[0], v[1], words, rate.value, ("buffer" if single else "stream")
        finally:
            _dwf.FDwfDigitalInReset(h)
            _dwf.FDwfAnalogInReset(h)

def la_snapshot(device, rate, n=4096, timeout=2.0):
    """Free-running LA capture of all 16 DIO pins. Returns words, actual rate."""
    h = _hdwf(device)
    _call("FDwfDigitalInReset", h)
    hz = c_double()
    _call("FDwfDigitalInInternalClockInfo", h, byref(hz))
    div = max(1, int(round(hz.value / rate)))
    _call("FDwfDigitalInDividerSet", h, c_int(div))
    _call("FDwfDigitalInSampleFormatSet", h, c_int(16))
    _call("FDwfDigitalInBufferSizeSet", h, c_int(n))
    _call("FDwfDigitalInConfigure", h, c_int(1), c_int(1))
    try:
        return _di_read_single(h, n, timeout), hz.value / div
    finally:
        _dwf.FDwfDigitalInReset(h)

# ----- CLOCK GENERATION -----
def clk_and_start(device):
    ao = device.analog_output
    ao['ch1'].setup('square', frequency=CLK_F, amplitude=CLK_AMP, offset=CLK_OFFSET, start=False)
    ao['ch2'].setup('square', frequency=START_F, amplitude=CLK_AMP, offset=CLK_OFFSET,
                    symmetry=START_SYM, phase=START_PHASE, start=False)
    ao['ch2'].master = 0              # W2 is started by W1
    ao['ch2'].configure(start=False)
    ao['ch1'].configure(start=True)   # both outputs start on the same tick
    time.sleep(0.2)

# ----- INPUT SIGNAL GENERATION -----
def gen_vin_diff(device, func, freq, amp, vcm):
    gen_wave(device, 'ch1', func, freq, amp, vcm, phase=0)
    gen_wave(device, 'ch2', func, freq, amp, vcm, phase=180)
    device.analog_output['ch2'].master = 0
    device.analog_output['ch2'].configure(start=False)
    device.analog_output['ch1'].configure(start=True)
    time.sleep(0.2)

def gen_wave(device, ch, func, freq, amp, offset, phase=0):
    device.analog_output[ch].setup(func, frequency=freq, amplitude=amp, offset=offset, phase=phase)

# ----- LOGIC ANALYZER (free-running) -----
def la_capture(device, rate, N):
    data = device.digital_input.single(sample_rate=rate, sample_format=16, buffer_size=N, configure=True, start=True)
    return np.asarray(data, dtype=np.uint16)

def get_bit(data, pin):
    return ((data >> pin) & 1).astype(int)

def measure_freq(bits, rate):
    edges = np.flatnonzero(np.diff(bits.astype(int)) == 1)
    if len(edges) < 2:
        return 0.0
    return rate * (len(edges) - 1) / (edges[-1] - edges[0])

def timing_summary(words, rate):
    """Measured CLK/START/DONE frequencies and CLK edges per START period."""
    clk, start, done = (get_bit(words, p) for p in (CLK_PIN, START_PIN, DONE_PIN))
    s_fall = np.flatnonzero(np.diff(start) == -1)
    c_rise = np.flatnonzero(np.diff(clk) == 1)
    cps = [int(np.sum((c_rise >= a) & (c_rise < b))) for a, b in zip(s_fall[:-1], s_fall[1:])]
    return dict(clk_f_meas=measure_freq(clk, rate), start_f_meas=measure_freq(start, rate),
                done_f_meas=measure_freq(done, rate),
                clk_per_start=int(np.median(cps)) if cps else 0,
                done_high_pct=100 * done.mean())

def snapshot_rate():
    return 20e6 if CLK_F <= 2e6 else 100e6

def check_timing(device, verbose=True):
    words, rate = la_snapshot(device, snapshot_rate())
    ts = timing_summary(words, rate)
    if verbose:
        print(f"timing @ {rate/1e6:g} MS/s: CLK {ts['clk_f_meas']/1e6:.4f} MHz (set {CLK_F/1e6:g}), "
              f"START {ts['start_f_meas']/1e3:.2f} kHz, DONE {ts['done_f_meas']/1e3:.2f} kHz "
              f"(expect {START_F/1e3:g}), {ts['clk_per_start']} CLK/START (expect {CONV_CYCLES}), "
              f"DONE high {ts['done_high_pct']:.0f}%")
        if abs(ts['done_f_meas'] - START_F) > 0.01 * START_F:
            print("WARNING: DONE frequency doesn't match fs - check CLK/START/DONE wiring and levels")
        if ts['clk_per_start'] != CONV_CYCLES:
            print(f"WARNING: {ts['clk_per_start']} CLK edges per START period, expected {CONV_CYCLES} "
                  "(CLK on DIO11 / START on DIO12 connected?)")
    return words, rate, ts

# ----- OLD SINE TEST (live view + 1024-point save) -----
def align(codes, level=128):
    up = np.flatnonzero((codes[:-1] < level) & (codes[1:] >= level))
    return codes[up[0]:] if len(up) else codes

def live_sine(device):
    sc = device.analog_input
    sc['ch1'].setup(range=5.0); sc['ch2'].setup(range=5.0)
    sc.setup_edge_trigger(channel=0, slope='rising', level=SINE_OFFSET, mode='auto')
    t_in = np.arange(SCOPE_BUFFER_SIZE) / SCOPE_SAMPLE_RATE * 1e3
    n_codes = int(np.ceil(LIVE_WINDOW * START_F)) * 2   # 2x so align() still leaves a full window

    plt.ion()
    fig, (ax_in, ax_out) = plt.subplots(2, 1, sharex=True)
    l_p, = ax_in.plot(t_in, np.zeros_like(t_in), label='VIN+')
    l_n, = ax_in.plot(t_in, np.zeros_like(t_in), label='VIN-')
    l_d, = ax_in.plot(t_in, np.zeros_like(t_in), label='VIN+ - VIN-')
    l_adc, = ax_out.plot([], [], ".-", ms=3)
    ax_in.set_ylim(-1, 1.8); ax_in.legend(loc="upper right"); ax_in.set_ylabel("input (V)")
    ax_out.set_ylim(-0.85, 0.85); ax_out.set_ylabel("ADC -> vd (V)"); ax_out.set_xlabel("time (ms)")
    ax_out.set_xlim(0, SCOPE_WINDOW * 1e3)

    while plt.fignum_exists(fig.number):
        v1, v2 = capture(sc, SCOPE_SAMPLE_RATE, SCOPE_BUFFER_SIZE) #input
        codes = align(la_record_on_done(device, n_codes)) # output
        l_p.set_ydata(v1); l_n.set_ydata(v2); l_d.set_ydata(v1 - v2)
        t_out = np.arange(len(codes)) / START_F * 1e3
        l_adc.set_data(t_out, (codes + 0.5) * LSB - 0.8) # codes -> volts
        plt.pause(0.05)

def save_sine(device, label=""):
    codes = la_record_on_done(device, N_CONV)
    t = np.arange(len(codes)) / START_F
    fname = f"sine_{datetime.now():%Y%m%d_%H%M%S}{label}.csv"
    np.savetxt(fname, np.column_stack([t, codes]), fmt=["%.7f", "%d"], delimiter=",",
               header="t, code", comments="")
    print(f"Saved {fname} ({len(codes)} codes, fs={START_F:.0f}, fin={FIN:.4f}")

# ----- ENOB SWEEP -----
def enob_scope_rate():
    return min(ENOB_SCOPE_N * START_F / ENOB_SCOPE_CONV, SCOPE_MAX_RATE)

def live_aligned(device, f_set):
    """Live input/output overlay; close the window to continue."""
    n_codes = ENOB_SCOPE_CONV
    plt.ion()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    l_vd, = ax.plot([], [], color="#2a6fdb", lw=1, label="VIN+ - VIN- (scope)")
    l_c, = ax.step([], [], where="mid", color="#c2410c", lw=1, label="ADC")
    ax.set_ylim(-0.9, 0.9); ax.set_xlabel("time (us)"); ax.set_ylabel("V")
    ax.legend(loc="upper right"); ax.grid(alpha=0.3)
    ax.set_title(f"Live: generator at {f_set:,.2f} Hz - close the window to capture", fontsize=10)
    while plt.fignum_exists(fig.number):
        t_in, v1, v2, words, _, _ = aligned_capture(device, n_codes, enob_scope_rate())
        vd = v1 - v2
        codes = (words & 0xFF).astype(int)
        t_c = np.arange(n_codes) / START_F
        try:
            unclipped = (codes > 0) & (codes < 255)
            cfit = aa.sine_fit(t_c, codes, unclipped, f0=f_set)
            d, _ = aa.overlay_offset(cfit, t_in, vd)
        except Exception:
            d = 0.0
        l_vd.set_data(t_in * 1e6, vd)
        l_c.set_data((t_c + d) * 1e6, aa.code_to_v(codes))
        ax.set_xlim(0, t_in[-1] * 1e6)
        plt.pause(0.05)

def enob_run(device, fs_tag, ratio, f_target, J, f_set, notes, n=ENOB_N):
    """One frequency: timing snapshot, aligned codes+input capture, save, quick ENOB."""
    tw, trate, ts = check_timing(device, verbose=False)
    t_in, v1, v2, words, srate, la_mode = aligned_capture(device, n, enob_scope_rate())
    vd = v1 - v2
    codes = (words & 0xFF).astype(int)
    m = aa.enob_metrics(codes, START_F)
    t_c = np.arange(n) / START_F
    d, vfit = aa.overlay_offset(m["fit"], t_in, vd)

    os.makedirs(RUN_DIR, exist_ok=True)
    base = os.path.join(RUN_DIR, f"enob_fs{fs_tag}_J{J}_{datetime.now():%Y%m%d_%H%M%S}")
    meta = dict(date=datetime.now().isoformat(timespec="seconds"), test="enob", notes=notes,
                clk_f=CLK_F, conv_cycles=CONV_CYCLES, fs=START_F, n=n, j=J, ratio=ratio,
                fin_target=f_target, fin_set=f_set, done_edge=DONE_EDGE, pin_map=PIN_MAP,
                clk_f_meas=round(ts["clk_f_meas"], 1), start_f_meas=round(ts["start_f_meas"], 2),
                done_f_meas=round(ts["done_f_meas"], 2), clk_per_start=ts["clk_per_start"],
                done_high_pct=round(ts["done_high_pct"], 1), la_mode=la_mode,
                scope_rate=srate, vd_pk_meas=round(vfit["amp"], 4),
                vcm_meas=round(float(np.mean((v1 + v2) / 2)), 4),
                overlay_offset_s=f"{d:.4e}")
    aa.write_run_csv(base + "_codes.csv", meta,
                     dict(t=t_c, code=codes, d9=get_bit(words, D9_PIN), d10=get_bit(words, D10_PIN)),
                     fmt=["%.9f", "%d", "%d", "%d"])
    aa.write_run_csv(base + "_input.csv", meta, dict(t=t_in, vinp=v1, vinm=v2, vd=vd),
                     fmt=["%.9f", "%.5f", "%.5f", "%.5f"])
    aa.write_run_csv(base + "_timing.csv", dict(meta, snapshot_rate=trate),
                     dict(t=np.arange(len(tw)) / trate, code=tw & 0xFF, done=get_bit(tw, DONE_PIN),
                          d9=get_bit(tw, D9_PIN), d10=get_bit(tw, D10_PIN),
                          clk=get_bit(tw, CLK_PIN), start=get_bit(tw, START_PIN)),
                     fmt=["%.9f", "%d", "%d", "%d", "%d", "%d", "%d"])

    print(f"  saved {base}_{{codes,input,timing}}.csv  (LA {la_mode})")
    print(f"  fin fit {m['fin']:,.2f} Hz | ENOB {m['enob']:.2f} (FS-norm {m['enob_fs']:.2f}) | "
          f"SINAD {m['sinad']:.1f} dB | SFDR {m['sfdr']:.1f} dB | THD {m['thd']:.1f} dB | "
          f"amp {m['amp_v']:.3f} V pk | scope vd {vfit['amp']:.3f} V pk | clipped {m['clip_pct']:.1f}%")
    if m["clip_pct"] > 0.5:
        print("  WARNING: input clips - lower the generator amplitude and redo this point")
    if abs(m["fin"] - f_set) > 1e-3 * f_set:
        print(f"  WARNING: measured tone {m['fin']:,.2f} Hz != generator {f_set:,.2f} Hz "
              "(wrong frequency, or fs is not what the script thinks)")
    if abs(ts["done_f_meas"] - START_F) > 0.01 * START_F:
        print(f"  WARNING: DONE measured {ts['done_f_meas']/1e3:.2f} kHz, expected {START_F/1e3:g} kHz")
    return dict(base=os.path.basename(base), fs=START_F, j=J, fin_set=f_set, fin_fit=m["fin"],
                enob=m["enob"], enob_fs=m["enob_fs"], sinad=m["sinad"], sfdr=m["sfdr"],
                thd=m["thd"], amp_v=m["amp_v"], clip_pct=m["clip_pct"])

def enob_sweep(device, fs_tag, n=ENOB_N, ratios=ENOB_RATIOS, live=False, notes=""):
    fs = START_F
    print(f"\nENOB sweep: fs={fs/1e3:g} kS/s, CLK={CLK_F/1e6:g} MHz, {CONV_CYCLES} clk/conv, "
          f"N={n}, LA buffer max={la_buffer_max(device)}")
    check_timing(device)
    rows = []
    for i, r in enumerate(ratios, 1):
        J = aa.nearest_odd(r * n)
        f = J * fs / n
        ans = input(f"\n[{i}/{len(ratios)}] Set generator to {f:,.2f} Hz (target {r*fs/1e3:g} kHz, J={J}), "
                    f"~{ENOB_AMP_TARGET} V pk differential.\n"
                    "  Enter = done | type the frequency you actually set (Hz) | s = skip | q = quit: ").strip()
        if ans.lower() == "q":
            break
        if ans.lower() == "s":
            continue
        f_set = float(ans) if ans else f
        if live:
            live_aligned(device, f_set)
        rows.append(enob_run(device, fs_tag, r, r * fs, J, f_set, notes, n))

    if rows:
        path = os.path.join(RUN_DIR, f"enob_summary_fs{fs_tag}_{datetime.now():%Y%m%d_%H%M%S}.csv")
        keys = list(rows[0])
        with open(path, "w") as fh:
            fh.write(",".join(keys) + "\n")
            for row in rows:
                fh.write(",".join(f"{row[k]:.6g}" if isinstance(row[k], float) else str(row[k])
                                  for k in keys) + "\n")
        print(f"\n{'fin (Hz)':>12} {'ENOB':>6} {'SINAD':>7} {'SFDR':>6} {'clip%':>6}")
        for row in rows:
            print(f"{row['fin_fit']:12,.1f} {row['enob']:6.2f} {row['sinad']:7.1f} {row['sfdr']:6.1f} {row['clip_pct']:6.1f}")
        print(f"summary: {path}\nplots:   python3 enob_sweep.py {RUN_DIR}")

# ----- SCOPE -----
def capture(scope, rate, N):
    scope.single(sample_rate=rate, buffer_size=N, configure=True, start=True)
    return scope['ch1'].get_data(), scope['ch2'].get_data()

def scope(device, trigger_level):
    sc = device.analog_input
    t = np.arange(SCOPE_BUFFER_SIZE) / SCOPE_SAMPLE_RATE
    sc['ch1'].setup(range=5.0)
    sc['ch2'].setup(range=5.0)

    # Trigger
    sc.setup_edge_trigger(channel=0, slope='rising', level=trigger_level, mode='auto')

    plt.ion()
    fig, ax = plt.subplots()
    v1, v2 = capture(sc, SCOPE_SAMPLE_RATE, SCOPE_BUFFER_SIZE)
    l1, = ax.plot(t, v1, label='Channel 1')
    l2, = ax.plot(t, v2, label='Channel 2')
    ld, = ax.plot(t, v1-v2, label='Diff')
    lc, = ax.plot(t, (v1+v2) / 2, label='CM')
    ax.set_xlim(0, SCOPE_WINDOW)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel(f'Voltage (V)')
    ax.set_ylim(-2, 2) # fixed y-axis limits
    ax.legend()

    while plt.fignum_exists(fig.number):
        v1, v2 = capture(sc, SCOPE_SAMPLE_RATE, SCOPE_BUFFER_SIZE)
        l1.set_ydata(v1)
        l2.set_ydata(v2)
        ld.set_ydata(v1 - v2)
        lc.set_ydata((v1 + v2) / 2)
        plt.pause(0.05)
    print("diff pk-to-pk:", (v1 - v2).max() - (v1 - v2).min()) # expect ~1.52 V
    print("cm ripple:", ((v1 + v2) / 2).max() - ((v1 + v2) / 2).min()) # expect ~0.0 V

def stop_all(device):
    device.analog_output['ch1'].reset()
    device.analog_output['ch2'].reset()
    device.digital_output.reset()

def read_codes(device, rate, N):
    data = la_capture(device, rate, N)
    codes = (data & 0xFF).astype(np.uint8)
    done = get_bit(data, DONE_PIN)
    return codes, done # array of ints 0...255

def check_done(done, rate, expected_f):
    f = measure_freq(done, rate)
    print(f"done: {f:.0f} Hz (expected {expected_f:.0f} Hz), high {done.mean()*100:.1f}%")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", choices=["sine", "ramp", "dc", "enob"], default="dc")
    ap.add_argument("--fs", choices=list(FS_CHOICES),
                    help="sample rate; sets CLK = fs x clocks/conversion (required for --test enob)")
    ap.add_argument("--cc", type=int, help=f"clocks per conversion (default {ENOB_CC} with --fs, "
                                           f"else {CONV_CYCLES})")
    ap.add_argument("--n", type=int, default=ENOB_N, help="conversions per ENOB run")
    ap.add_argument("--live", action="store_true", help="enob: live overlay before each capture")
    ap.add_argument("--notes", default="", help="free text saved in every file header")
    args = ap.parse_args()
    if args.test == "enob" and not args.fs:
        ap.error("--test enob needs --fs (100k, 1M or 2M)")
    if "," in args.notes:
        ap.error("--notes can't contain commas")
    return args



# ----- TESTS -----
'''
Main tests:
1) DC.
    VIN+ and VIN- are supplied from USB-3114.
    W1 is the clock, W2 is the start signal.
2) Ramp test.
    VIN+ and VIN- are supplied from USB-3114.
    W1 is the clock, W2 is the start signal.
3) Sine test (live view + 1024-point save).
    VIN+ and VIN- are supplied externally.
    W1 is the clock, W2 is the start signal.
4) ENOB sweep:  python3 digilent_controller.py --test enob --fs 100k|1M|2M [--live] [--notes "..."]
    VIN+ / VIN- from the signal generator, also on scope CH1+ / CH2+ (CH1-, CH2- to GND).
    W1 = CLK, W2 = START. LA: DIO0-7 = D[7:0], DIO8 = DONE, DIO9/10 = D[9]/D[10],
    DIO11 = CLK, DIO12 = START.
    The script prompts for each frequency (J/N x fs, J odd); files go to enob_runs/.
'''


if __name__ == "__main__":
    args = parse_args()
    if args.fs:
        cc = args.cc or ENOB_CC
        set_rate(FS_CHOICES[args.fs] * cc, cc)
    elif args.cc:
        set_rate(CLK_F, args.cc)
    print(f"CLK {CLK_F/1e6:g} MHz, {CONV_CYCLES} clk/conv -> fs {START_F/1e3:g} kS/s")
    with dwf.Device() as device:
        print("Connected:", device.name, device.serial_number)
        bias.connect()
        try:
            bias.bias_up(bias.BIAS)
            if args.test == "ramp":
                clk_and_start(device)
                codes, done = read_codes(device, LA_RATE, LA_N)
                check_done(done, LA_RATE, START_F)
                rows = []
                for vd in np.arange(-0.85, 0.85, 0.001):
                    bias.set_vin_diff(bias.BIAS["vcm"], vd)
                    time.sleep(0.05)
                    codes, done = read_codes(device, LA_RATE, LA_N)
                    m = int(np.median(codes))
                    print(f"vd={vd:+.3f} V, code={m:3d}, bits={m:08b}")
                    rows.append((round(vd,4), m, f"{m:08b}", round(codes.mean(), 3), codes.min(), codes.max()))

                fname = f"ramp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                np.savetxt(fname, rows, fmt="%s", delimiter=",", header="vd,code,bits, mean, min, max", comments="")
                print("saved", fname)
            elif args.test == "dc":
                clk_and_start(device)
                codes, done = read_codes(device, LA_RATE, LA_N)
                check_done(done, LA_RATE, START_F)
                vd = 0.5
                bias.set_vin_diff(bias.BIAS["vcm"], vd)
                time.sleep(0.05)
                codes, done = read_codes(device, LA_RATE, LA_N)
                m = int(np.median(codes))
                print(f"vd={vd:+.3f} V, code={m:3d}, bits={m:08b}")
                scope(device, trigger_level=CLK_OFFSET)
            elif args.test == "sine":
                clk_and_start(device)
                codes, done = read_codes(device, LA_RATE, LA_N)
                check_done(done, LA_RATE, START_F)
                input("Turn ON the signal generator, then press Enter ...")
                live_sine(device)
                save_sine(device)
                input("Turn OFF the signal generator, then press Enter ...")
            elif args.test == "enob":
                clk_and_start(device)
                input("Turn ON the signal generator, then press Enter ...")
                enob_sweep(device, args.fs, n=args.n, live=args.live, notes=args.notes)
                input("Turn OFF the signal generator, then press Enter ...")
        finally:
            stop_all(device)
            bias.bias_down()
