import dwfpy as dwf
import numpy as np
import matplotlib.pyplot as plt
import time
import argparse
import bias
from datetime import datetime

# ----- CONFIGURATION -----
# SINE_F = 1e3
SINE_AMP, SINE_OFFSET = 0.4, 0.5
CLK_AMP, CLK_OFFSET, CLK_F, CLK_CH = 0.85, 0.9, 1.6e6, 'ch1'
SCOPE_BUFFER_SIZE = 8192
SCOPE_WINDOW = 1e-3   # 1 ms: ~3 input periods, 100 conversions
SCOPE_SAMPLE_RATE = SCOPE_BUFFER_SIZE / SCOPE_WINDOW
LA_RATE, LA_N = 10e6, 4096   # 0.4 ms = 40 conversions
CONV_CYCLES = 16
START_F = CLK_F / CONV_CYCLES
START_SYM = 100 * (1 - 1 / CONV_CYCLES) # mostly high, and a short low pulse
START_PHASE = 360 * (1 - 1 / CONV_CYCLES) # dip at the start of each START period
START_CH = 'ch2'
DONE_PIN = 8
LSB = 1.6 / 256
LIVE_WINDOW = 1e-3
DONE_EDGE = 'fall'   # sine test: LA samples D[7:0] on this DONE edge (pick the one where data is stable)
N_CONV, J = 1024, 31
FIN = START_F * J/ N_CONV

# ----- RAW WAVEFORMS SDK: LA sync mode (one sample per DONE edge), not wrapped by dwfpy -----
import sys
from ctypes import cdll, c_int, c_ubyte, c_uint16, byref, create_string_buffer
if sys.platform.startswith("win"):
    _dwf = cdll.dwf
elif sys.platform.startswith("darwin"):
    _dwf = cdll.LoadLibrary("/Library/Frameworks/dwf.framework/dwf")
else:
    _dwf = cdll.LoadLibrary("libdwf.so")
_ACQMODE_RECORD = 3                                   # SDK dwfconstants.py
_STATE_ARMED, _STATE_CONFIG, _STATE_PREFILL = 1, 4, 5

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

def la_record_on_done(device, n, timeout=5.0):
    """n consecutive conversions: the LA takes one 16-bit word per DONE edge."""
    h = _hdwf(device)
    _call("FDwfDigitalInReset", h)
    _call("FDwfDigitalInAcquisitionModeSet", h, c_int(_ACQMODE_RECORD))
    _call("FDwfDigitalInDividerSet", h, c_int(-1))           # -1 = sync mode
    _call("FDwfDigitalInSampleFormatSet", h, c_int(16))
    _call("FDwfDigitalInTriggerPositionSet", h, c_int(n))
    m = 1 << DONE_PIN
    rise, fall = (m, 0) if DONE_EDGE == 'rise' else (0, m)
    _call("FDwfDigitalInTriggerSet", h, c_int(0), c_int(0), c_int(rise), c_int(fall))
    _call("FDwfDigitalInConfigure", h, c_int(1), c_int(1))

    buf = (c_uint16 * n)()
    got = 0
    sts, avail, lost, bad = c_ubyte(), c_int(), c_int(), c_int()
    t0 = time.time()
    try:
        while got < n:
            if time.time() - t0 > timeout:
                raise RuntimeError(f"LA: only {got}/{n} DONE edges seen - is DONE toggling?")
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
    finally:
        _dwf.FDwfDigitalInReset(h)   # leave the LA clean for dwfpy
    return (np.frombuffer(buf, dtype=np.uint16) & 0xFF).astype(int)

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

def clk(device, ch, freq):
    device.analog_output[ch].setup('square', frequency=freq, amplitude=CLK_AMP, offset=CLK_OFFSET, start=True)
    time.sleep(0.2)

# ----- START SIGNAL GENERATION -----
def start(device, ch, freq):
    device.analog_output[ch].setup('square', frequency=freq, amplitude=CLK_AMP, offset=CLK_OFFSET, symmetry = START_SYM, phase = START_PHASE, start=True)
    time.sleep(0.2)

# ----- INPUT SIGNAL GENERATION -----
def gen_ramp(device, freq, amp, offset):
    pass

def gen_vin_diff(device, func, freq, amp, vcm):
    gen_wave(device, 'ch1', func, freq, amp, vcm, phase=0)
    gen_wave(device, 'ch2', func, freq, amp, vcm, phase=180)
    device.analog_output['ch2'].master = 0
    device.analog_output['ch2'].configure(start=False)
    device.analog_output['ch1'].configure(start=True)
    time.sleep(0.2)

def gen_wave(device, ch, func, freq, amp, offset, phase=0):
    device.analog_output[ch].setup(func, frequency=freq, amplitude=amp, offset=offset, phase=phase)

# ----- LOGIC ANALYZER -----
def la_capture(device, rate, N):
    data = device.digital_input.single(sample_rate=rate, sample_format=16, buffer_size=N, configure=True, start=True)
    return np.asarray(data, dtype=np.uint16)

def get_bit(data, pin):
    return (data >> pin) & 1

def measure_freq(bits, rate):
    edges = np.flatnonzero(np.diff(bits.astype(int)) == 1)
    if len(edges) < 2:
        return 0.0
    period = np.mean(np.diff(edges)) / rate
    return 1 / period

def la_record(device, rate, n):
    rec = device.digital_input.record(sample_rate=rate, sample_format=16, sample_count=n,
                                      configure=True, start=True)
    if rec.lost_samples or rec.corrupted_samples:
        print(f"WARNING: lost {rec.lost_samples}, corrupted {rec.corrupted_samples}")
    return np.asarray(rec.data_samples, dtype=np.uint16)

def codes_at_done(data, delay=1):
    done = get_bit(data, DONE_PIN)
    edges = np.flatnonzero(np.diff(done.astype(int)) == 1) + 1
    idx = edges + delay
    return (data[idx[idx < len(data)]] & 0xFF).astype(int)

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
    # ap.add_argument("--clk", choices=["W1", "ext"], default="ext")
    # ap.add_argument("--start", choices=["W2", "none"], default="none")
    ap.add_argument("--test", choices=["sine", "ramp", "dc"], default="dc")
    args = ap.parse_args()
    # if args.clk == "W1" and args.test == "sine":
    #     ap.error("W1 can't be both the clock and VIN+; use --clk ext")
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
3) Sine test.
    VIN+ and VIN- are supplied from Digilent (W1, W2).
    CLK and START are supplied externally.

    OR

    VIN+ and VIN- are supplied externally.
    W1 is the clock, W2 is the start signal.
'''


if __name__ == "__main__":
    args = parse_args()
    with dwf.Device() as device:
        print("Connected:", device.name, device.serial_number)
        bias.connect()
        try:
            bias.bias_up(bias.BIAS)
            if args.test == "ramp":
                # clk(device, CLK_CH, CLK_F)
                # start(device, START_CH, START_F)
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
                save_sine(device, "_D2stuck")
                input("Turn OFF the signal generator, then press Enter ...")
        finally:
            stop_all(device)
            bias.bias_down()