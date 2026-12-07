from mcculw import ul
from mcculw.enums import ULRange, InterfaceType
import time

BOARD_NUM = 0
AO_RANGE = ULRange.UNI10VOLTS # USB-3114 output range: 0-10 V
FULL_SCALE_V = 10.0
MAX_COUNT = 65535             # 16-bit DAC
VDD_MAX = 2.5                 # HARD LIMIT
V_LIMIT = 1.8

BIAS = {"vdd": 2.5, "vref_p": 0.9, "vref_n": 0.1, "vcm": 0.5}
CH = {"vdd": 0, "vref_p": 2, "vref_n": 4, "vcm": 6, "vin_p": 8, "vin_n": 10}


def connect():
    """Find the USB-3114 and bind it to BOARD_NUM (no InstaCal config needed)."""
    ul.ignore_instacal()
    devices = ul.get_daq_device_inventory(InterfaceType.USB)
    dev = next((d for d in devices if "3114" in d.product_name), None)
    if dev is None:
        raise RuntimeError("USB-3114 not found")
    ul.create_daq_device(BOARD_NUM, dev)
    print(f"Connected: {dev.product_name} ({dev.unique_id})")


def set_vout(channel: int, volts: float):
    """Set a channel; clamped to [0, 1.8] V, or [0, VDD_MAX] for VDD."""
    volt_max = VDD_MAX if channel == CH["vdd"] else V_LIMIT
    vout = volts
    if volts > volt_max or volts < 0:
        print(f"WARNING: {volts} V requested, clamping to [0, {volt_max}] V")
        vout = max(0.0, min(volts, volt_max))
    count = int(vout / FULL_SCALE_V * MAX_COUNT)
    ul.a_out(BOARD_NUM, channel, AO_RANGE, count)
    actual = count * FULL_SCALE_V / MAX_COUNT
    # print(f"VOUT{channel} = {actual:.5f} V (code {count})")

def bias_up(cfg):
    """Set the bias voltages to the values in cfg."""
    for name in ("vdd", "vref_p", "vref_n", "vcm"):
        set_vout(CH[name], cfg[name])
        time.sleep(0.1)

def bias_down():
    """Zero all outputs: inputs first, VDD last."""
    for name in ("vin_p", "vin_n", "vcm", "vref_p", "vref_n", "vdd"):
        set_vout(CH[name], 0)
        time.sleep(0.1)

def set_vin_diff(vcm, vd):
    """Set the differential input voltage."""
    v_p = vcm + vd / 2
    v_n = vcm - vd / 2
    set_vout(CH["vin_p"], v_p)
    set_vout(CH["vin_n"], v_n)

if __name__ == "__main__":
    connect()
    try:
        bias_up(BIAS)
        set_vin_diff(0.5, 0.8)
        input("Check voltages with DMM, then press Enter to shut down...")
    finally:
        bias_down()