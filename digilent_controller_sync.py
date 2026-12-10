"""
Synchronous version of digilent_controller.py.

Differences from digilent_controller.py:
  * CLK (W1) and START (W2) start on the same tick (W2 is a slave of W1),
    so their phase relationship is the same on every run.
  * The logic analyzer runs in SYNC mode: DONE is its sample clock, so every
    sample is exactly one conversion (no free-running sampling + edge guessing).
  * Live sine: the scope is triggered by a DONE edge and the LA is started by
    the scope trigger, so input and output share one time axis.
  * D[9] and D[10] are captured with every conversion.

LA wiring: DIO0-7 = D[7:0] (code), DIO8 = DONE, DIO9 = D[9], DIO10 = D[10].
"""
import dwfpy as dwf
import numpy as np
import matplotlib.pyplot as plt
import time
import sys
import argparse
import bias
from datetime import datetime
from ctypes import cdll, c_int, c_ubyte, c_double, c_uint16, byref, create_string_buffer

# ----- CONFIGURATION -----
SINE_AMP, SINE_OFFSET = 0.4, 0.5
CLK_AMP, CLK_OFFSET, CLK_F, CLK_CH = 0.85, 0.9, 1.6e6, 'ch1'
SCOPE_BUFFER_SIZE = 8192
SCOPE_WINDOW = 0.01
SCOPE_SAMPLE_RATE = SCOPE_BUFFER_SIZE / SCOPE_WINDOW
LA_RATE, LA_N = 10e6, 4096         # only for the free-running DONE frequency check
CONV_CYCLES = 16
START_F = CLK_F / CONV_CYCLES
START_SYM = 100 * (1 - 1 / CONV_CYCLES) # mostly high, and a short low pulse
START_PHASE = 360 * (1 - 1 / CONV_CYCLES) # dip at the start of each START period
                                          # (11.25 deg = half a CLK period; tune so START
                                          #  edges sit on CLK falling edges)
START_CH = 'ch2'
DONE_PIN = 8
D9_PIN, D10_PIN = 9, 10
DONE_EDGE = 'fall'   # DONE edge the LA samples on: pick the edge where D[7:0] is stable
LSB = 1.6 / 256
N_CONV, J = 1024, 31
FIN = START_F * J / N_CONV
RAMP_N = 32          # conversions per ramp step

# live sine view: scope buffer is centred on the trigger (a DONE edge at t=0) and
# spans -LIVE_WINDOW..+LIVE_WINDOW; the LA records codes from t=0 onward
LIVE_WINDOW = 1e-3   # 1 ms = 100 conversions at 100 kS/s
LIVE_SCOPE_N = 8192
LIVE_SCOPE_RATE = LIVE_SCOPE_N / (2 * LIVE_WINDOW)
LIVE_N_CODES = int(np.ceil(LIVE_WINDOW * START_F)) + 1
# time of the first LA code relative to the trigger, minus the ADC latency
# (input sampling instant -> DONE). It is a constant: tune it once so the
# dashed output overlay sits on top of VIN+ - VIN-.
OUT_T0 = 0.0

# ----- RAW WAVEFORMS SDK (for things dwfpy doesn't wrap: LA sync mode, cross-triggering) -----
if sys.platform.startswith("win"):
    _dwf = cdll.dwf
elif sys.platform.startswith("darwin"):
    _dwf = cdll.LoadLibrary("/Library/Frameworks/dwf.framework/dwf")
else:
    _dwf = cdll.LoadLibrary("libdwf.so")

# values from the SDK's dwfconstants.py
ACQMODE_RECORD = 3
TRIGSRC_NONE, TRIGSRC_DETECTOR_DIGITAL_IN, TRIGSRC_ANALOG_IN = 0, 3, 4
STATE_READY, STATE_ARMED, STATE_DONE, STATE_CONFIG, STATE_PREFILL = 0, 1, 2, 4, 5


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


def _di_sync_setup(h, n, trig_src):
    """LA in sync mode: one 16-bit sample per DONE edge, n samples after start."""
    _call("FDwfDigitalInReset", h)
    _call("FDwfDigitalInAcquisitionModeSet", h, c_int(ACQMODE_RECORD))
    _call("FDwfDigitalInDividerSet", h, c_int(-1))           # -1 = sync mode
    _call("FDwfDigitalInSampleFormatSet", h, c_int(16))
    _call("FDwfDigitalInTriggerPositionSet", h, c_int(n))
    m = 1 << DONE_PIN
    rise, fall = (m, 0) if DONE_EDGE == 'rise' else (0, m)
    # in sync mode the trigger detector is the sampling condition
    _call("FDwfDigitalInTriggerSet", h, c_int(0), c_int(0), c_int(rise), c_int(fall))
    # what starts the recording: none = immediately, AnalogIn = the scope trigger
    _call("FDwfDigitalInTriggerSourceSet", h, c_ubyte(trig_src))


def _di_read(h, n, timeout):
    buf = (c_uint16 * n)()
    got = 0
    sts, avail, lost, bad = c_ubyte(), c_int(), c_int(), c_int()
    t0 = time.time()
    while got < n:
        if time.time() - t0 > timeout:
            raise RuntimeError(f"LA: only {got}/{n} DONE edges seen - is DONE toggling?")
        _call("FDwfDigitalInStatus", h, c_int(1), byref(sts))
        if got == 0 and sts.value in (STATE_CONFIG, STATE_PREFILL, STATE_ARMED):
            continue  # not started yet
        _call("FDwfDigitalInStatusRecord", h, byref(avail), byref(lost), byref(bad))
        if lost.value or bad.value:
            print(f"WARNING: LA lost {lost.value}, corrupted {bad.value}")
        got = min(got + lost.value, n)
        a = min(avail.value, n - got)
        if a:
            _call("FDwfDigitalInStatusData", h, byref(buf, 2 * got), c_int(2 * a))
            got += a
    return np.frombuffer(buf, dtype=np.uint16).copy()


def la_record_on_done(device, n, timeout=5.0):
    """n conversions, one LA word per DONE edge. Starts immediately."""
    h = _hdwf(device)
    _di_sync_setup(h, n, TRIGSRC_NONE)
    _call("FDwfDigitalInConfigure", h, c_int(1), c_int(1))
    try:
        return _di_read(h, n, timeout)
    finally:
        _dwf.FDwfDigitalInReset(h)  # leave the LA clean for dwfpy


def split_word(data):
    """LA words -> (codes, D9, D10)."""
    return (data & 0xFF).astype(int), get_bit(data, D9_PIN), get_bit(data, D10_PIN)


# ----- ALIGNED SCOPE + LA (live sine) -----
def aligned_setup(device, n_codes, scope_rate, scope_n):
    """Scope triggers on a DONE edge (LA trigger detector); LA starts on the scope trigger."""
    h = _hdwf(device)
    _di_sync_setup(h, n_codes, TRIGSRC_ANALOG_IN)
    _call("FDwfDigitalInConfigure", h, c_int(1), c_int(0))

    _call("FDwfAnalogInReset", h)
    _call("FDwfAnalogInFrequencySet", h, c_double(scope_rate))
    _call("FDwfAnalogInBufferSizeSet", h, c_int(scope_n))
    for ch in (0, 1):
        _call("FDwfAnalogInChannelEnableSet", h, c_int(ch), c_int(1))
        _call("FDwfAnalogInChannelRangeSet", h, c_int(ch), c_double(5.0))
        _call("FDwfAnalogInChannelOffsetSet", h, c_int(ch), c_double(0.0))
    _call("FDwfAnalogInTriggerPositionSet", h, c_double(0.0))       # trigger mid-buffer
    _call("FDwfAnalogInTriggerAutoTimeoutSet", h, c_double(0.0))    # normal: wait for DONE
    _call("FDwfAnalogInTriggerSourceSet", h, c_ubyte(TRIGSRC_DETECTOR_DIGITAL_IN))
    _call("FDwfAnalogInConfigure", h, c_int(1), c_int(0))
    time.sleep(0.1)  # let the scope offsets settle
    return h


def aligned_capture(h, n_codes, scope_n, timeout=2.0):
    """One frame: (vin+, vin-, LA words). Scope t=0 is the DONE edge that started the LA."""
    _call("FDwfDigitalInConfigure", h, c_int(1), c_int(1))  # arm LA first
    _call("FDwfAnalogInConfigure", h, c_int(1), c_int(1))   # then the scope

    sts = c_ubyte()
    t0 = time.time()
    while True:
        _call("FDwfAnalogInStatus", h, c_int(1), byref(sts))
        if sts.value == STATE_DONE:
            break
        if time.time() - t0 > timeout:
            raise RuntimeError("scope never triggered - is DONE toggling?")
    v = []
    for ch in (0, 1):
        buf = (c_double * scope_n)()
        _call("FDwfAnalogInStatusData", h, c_int(ch), buf, c_int(scope_n))
        v.append(np.frombuffer(buf, dtype=np.float64).copy())
    words = _di_read(h, n_codes, timeout)
    return v[0], v[1], words


def aligned_reset(h):
    _dwf.FDwfDigitalInReset(h)
    _dwf.FDwfAnalogInReset(h)


# ----- CLOCK + START GENERATION (phase-locked) -----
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

# ----- LOGIC ANALYZER (free-running, only for the DONE frequency check) -----
def la_capture(device, rate, N):
    data = device.digital_input.single(sample_rate=rate, sample_format=16, buffer_size=N, configure=True, start=True)
    return np.asarray(data, dtype=np.uint16)

def get_bit(data, pin):
    return ((data >> pin) & 1).astype(int)

def measure_freq(bits, rate):
    edges = np.flatnonzero(np.diff(bits.astype(int)) == 1)
    if len(edges) < 2:
        return 0.0
    period = np.mean(np.diff(edges)) / rate
    return 1 / period

def check_done(device):
    done = get_bit(la_capture(device, LA_RATE, LA_N), DONE_PIN)
    f = measure_freq(done, LA_RATE)
    print(f"done: {f:.0f} Hz (expected {START_F:.0f} Hz), high {done.mean()*100:.1f}%")

def read_codes(device, n=RAMP_N):
    return split_word(la_record_on_done(device, n))  # codes, d9, d10

# ----- SINE -----
def live_sine(device):
    h = aligned_setup(device, LIVE_N_CODES, LIVE_SCOPE_RATE, LIVE_SCOPE_N)
    t_in = (np.arange(LIVE_SCOPE_N) - LIVE_SCOPE_N / 2) / LIVE_SCOPE_RATE * 1e3
    t_out = (np.arange(LIVE_N_CODES) / START_F + OUT_T0) * 1e3
    z_out = np.zeros(LIVE_N_CODES)

    plt.ion()
    fig, (ax_in, ax_out, ax_d) = plt.subplots(3, 1, sharex=True, figsize=(9, 8),
                                              gridspec_kw=dict(height_ratios=[3, 3, 1]))
    l_p, = ax_in.plot(t_in, np.zeros_like(t_in), label='VIN+')
    l_n, = ax_in.plot(t_in, np.zeros_like(t_in), label='VIN-')
    l_d, = ax_in.plot(t_in, np.zeros_like(t_in), label='VIN+ - VIN-')
    l_ov, = ax_in.step(t_out, z_out, 'k--', where='post', lw=1, label='ADC (overlay)')
    l_adc, = ax_out.step(t_out, z_out, where='post')
    l_adc_pts, = ax_out.plot(t_out, z_out, '.', ms=3)
    l_d9, = ax_d.step(t_out, z_out, where='post', label='D[9]')
    l_d10, = ax_d.step(t_out, z_out + 1.5, where='post', label='D[10]')

    ax_in.set_ylim(-1, 1.8); ax_in.legend(loc="upper right"); ax_in.set_ylabel("input (V)")
    ax_out.set_ylim(-0.85, 0.85); ax_out.set_ylabel("ADC -> vd (V)")
    ax_d.set_ylim(-0.3, 2.8); ax_d.set_yticks([0.5, 2.0], ['D[9]', 'D[10]'])
    ax_d.set_xlabel("time from DONE trigger (ms)")
    ax_d.set_xlim(0, LIVE_WINDOW * 1e3)
    for ax in (ax_in, ax_out, ax_d):
        ax.grid(alpha=0.3)

    try:
        while plt.fignum_exists(fig.number):
            v1, v2, words = aligned_capture(h, LIVE_N_CODES, LIVE_SCOPE_N)
            codes, d9, d10 = split_word(words)
            vd_out = (codes + 0.5) * LSB - 0.8   # codes -> volts
            l_p.set_ydata(v1); l_n.set_ydata(v2); l_d.set_ydata(v1 - v2)
            l_ov.set_ydata(vd_out); l_adc.set_ydata(vd_out); l_adc_pts.set_ydata(vd_out)
            l_d9.set_ydata(d9); l_d10.set_ydata(d10 + 1.5)
            plt.pause(0.05)
    finally:
        aligned_reset(h)

def save_sine(device, label=""):
    codes, d9, d10 = split_word(la_record_on_done(device, N_CONV))
    t = np.arange(len(codes)) / START_F

    fname = f"sine_{datetime.now():%Y%m%d_%H%M%S}{label}.csv"
    np.savetxt(fname, np.column_stack([t, codes, d9, d10]), fmt=["%.7f", "%d", "%d", "%d"],
               delimiter=",", header="t,code,d9,d10", comments="")
    print(f"Saved {fname} ({len(codes)} codes, fs={START_F:.0f}, fin={FIN:.4f})")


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

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", choices=["sine", "ramp", "dc"], default="dc")
    return ap.parse_args()


# ----- TESTS -----
'''
Main tests:
1) DC.
    VIN+ and VIN- are supplied from USB-3114.
    W1 is the clock, W2 is the start signal.
2) Ramp test.
    VIN+ and VIN- are supplied from USB-3114.
    W1 is the clock, W2 is the start signal.
3) Sine test.
    VIN+ and VIN- are supplied externally (scope ch1 = VIN+, ch2 = VIN-).
    W1 is the clock, W2 is the start signal.
'''


if __name__ == "__main__":
    args = parse_args()
    with dwf.Device() as device:
        print("Connected:", device.name, device.serial_number)
        bias.connect()
        try:
            bias.bias_up(bias.BIAS)
            clk_and_start(device)
            check_done(device)
            if args.test == "ramp":
                rows = []
                for vd in np.arange(-0.85, 0.85, 0.001):
                    bias.set_vin_diff(bias.BIAS["vcm"], vd)
                    time.sleep(0.05)
                    codes, d9, d10 = read_codes(device)
                    m = int(np.median(codes))
                    print(f"vd={vd:+.3f} V, code={m:3d}, bits={m:08b}, d9={d9.mean():.2f}, d10={d10.mean():.2f}")
                    rows.append((round(vd, 4), m, f"{m:08b}", round(codes.mean(), 3), codes.min(), codes.max(),
                                 round(d9.mean(), 3), round(d10.mean(), 3)))

                fname = f"ramp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                np.savetxt(fname, rows, fmt="%s", delimiter=",",
                           header="vd,code,bits,mean,min,max,d9,d10", comments="")
                print("saved", fname)
            elif args.test == "dc":
                vd = 0.5
                bias.set_vin_diff(bias.BIAS["vcm"], vd)
                time.sleep(0.05)
                codes, d9, d10 = read_codes(device)
                m = int(np.median(codes))
                print(f"vd={vd:+.3f} V, code={m:3d}, bits={m:08b}, d9={d9.mean():.2f}, d10={d10.mean():.2f}")
                scope(device, trigger_level=CLK_OFFSET)
            elif args.test == "sine":
                input("Turn ON the signal generator, then press Enter ...")
                live_sine(device)
                save_sine(device)
                input("Turn OFF the signal generator, then press Enter ...")
        finally:
            stop_all(device)
            bias.bias_down()
