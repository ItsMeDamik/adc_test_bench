import dwfpy as dwf
import numpy as np
import matplotlib.pyplot as plt
import time
import argparse
import bias
from datetime import datetime

# ----- CONFIGURATION -----
SINE_F, SINE_AMP, SINE_OFFSET = 1000, 0.4, 0.5
CLK_AMP, CLK_OFFSET, CLK_F, CLK_CH = 0.85, 0.9, 1e5, 'ch1'
SCOPE_BUFFER_SIZE = 8192
SCOPE_WINDOW = 0.01
SCOPE_SAMPLE_RATE = SCOPE_BUFFER_SIZE / SCOPE_WINDOW
LA_RATE, LA_N = 1e6, 4096
CONV_CYCLES = 16
START_F = CLK_F / CONV_CYCLES
START_SYM = 100 * (1 - 1 / CONV_CYCLES) # mostly high, and a short low pulse
START_PHASE = 360 * (1 - 1 / CONV_CYCLES) # dip at the start of each START period
DONE_PIN = 8

# ----- CLOCK GENERATION -----
def clk(device, freq):
    device.analog_output[CLK_CH].setup('square', frequency=freq, amplitude=CLK_AMP, offset=CLK_OFFSET, start=True)
    time.sleep(0.2)

# ----- START SIGNAL GENERATION -----
def start(device):
    device.analog_output['ch2'].setup('square', frequency=START_F, amplitude=CLK_AMP, offset=CLK_OFFSET, symmetry = START_SYM, phase = START_PHASE, start=True)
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
            if args.test == "dc":
                clk(device, CLK_F)
                start(device)
                codes, done = read_codes(device, LA_RATE, LA_N)
                check_done(done, LA_RATE, START_F)
                vals = np.linspace(-0.75, 0.75, 17)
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
            elif args.test == "ramp":
                pass
            elif args.test == "sine":
                pass
            # scope(device, trigger_level=SINE_OFFSET)
        finally:
            stop_all(device)
            bias.bias_down()