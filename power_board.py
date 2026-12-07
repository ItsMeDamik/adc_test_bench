"""
Minimal VOUT control for an MCC USB-3114 (Windows), with a hard 1.8 V ceiling.
"""
from mcculw import ul
from mcculw.enums import ULRange, InterfaceType

BOARD_NUM = 0
AO_RANGE = ULRange.UNI10VOLTS # USB-3114 output range: 0-10 V
FULL_SCALE_V = 10.0
MAX_COUNT = 65535             # 16-bit DAC

POWER_CHANNEL = 0
VREF_PLUS_CHANNEL = 2
VREF_MINUS_CHANNEL = 4
VCM_CHANNEL = 6
VIN_PLUS_CHANNEL = 8
VIN_MINUS_CHANNEL = 10
V_START_CHANNEL = 12
V_LIMIT = 1.8
VDD_LIMIT = 2.5
# Highest DAC code that does not exceed V_LIMIT (rounded DOWN, never up)
MAX_SAFE_COUNT = int(V_LIMIT / FULL_SCALE_V * MAX_COUNT)
MAX_SAFE_COUNT_VDD = int(VDD_LIMIT / FULL_SCALE_V * MAX_COUNT)

def connect():
    """Find the USB-3114 and bind it to BOARD_NUM (no InstaCal config needed)."""
    ul.ignore_instacal()
    devices = ul.get_daq_device_inventory(InterfaceType.USB)
    dev = next((d for d in devices if "3114" in d.product_name), None)
    if dev is None:
        raise RuntimeError("USB-3114 not found")
    ul.create_daq_device(BOARD_NUM, dev)
    print(f"Connected: {dev.product_name} ({dev.unique_id})")


def set_vout(volts: float, channel: int):
    """Set VOUT0. Anything above 1.8 V (or below 0 V) is clamped."""
    volt_max = VDD_LIMIT if channel == POWER_CHANNEL else V_LIMIT
    vout = volts
    if volts > volt_max or volts < 0:
        print(f"WARNING: {volts} V requested, clamping to [0, {volt_max}] V")
        vout = max(0.0, min(volts, volt_max))
    count = int(vout / FULL_SCALE_V * MAX_COUNT)
    ul.a_out(BOARD_NUM, channel, AO_RANGE, count)
    actual = count * FULL_SCALE_V / MAX_COUNT
    print(f"VOUT{channel} = {actual:.5f} V (code {count})")

def main():
    connect()
    try:
        while True:
            # pwr = input("POWER (VDD, VCC, V_BUFFER) volts (q to quit): ").strip()
            # if pwr.lower() == "q":
            #     break
            # vref_plus = input("VREF+ volts (q to quit): ").strip()
            # vref_minus = input("VREF- volts (q to quit): ").strip()
            # vcm = input("VCM volts (q to quit): ").strip()
            # vin_plus = input("VIN+ volts (q to quit): ").strip()
            # vin_minus = input("VIN- volts (q to quit): ").strip()
            # v_start = input("V_START volts (q to quit): ").strip()

            pwr = 2.5
            vref_plus = 0.9
            vref_minus = 0.1
            vcm = 0.5
            vin_plus = 0.9
            vin_minus = 0.1
            v_start = input("V_START volts (q to quit): ").strip()
            if v_start.lower() == "q":
                break

            try:
                set_vout(float(pwr), POWER_CHANNEL)
                set_vout(float(vref_plus), VREF_PLUS_CHANNEL)
                set_vout(float(vref_minus), VREF_MINUS_CHANNEL)
                set_vout(float(vcm), VCM_CHANNEL)
                set_vout(float(vin_plus), VIN_PLUS_CHANNEL)
                set_vout(float(vin_minus), VIN_MINUS_CHANNEL)
                set_vout(float(v_start), V_START_CHANNEL)
            except ValueError:
                print("Enter a number.")
    finally:
        ul.a_out(BOARD_NUM, V_START_CHANNEL, AO_RANGE, 0)   # return to 0 V on exit
        ul.a_out(BOARD_NUM, VIN_PLUS_CHANNEL, AO_RANGE, 0)   # return to 0 V on exit
        ul.a_out(BOARD_NUM, VIN_MINUS_CHANNEL, AO_RANGE, 0)   # return to 0 V on exit
        ul.a_out(BOARD_NUM, VCM_CHANNEL, AO_RANGE, 0)   # return to 0 V on exit
        ul.a_out(BOARD_NUM, VREF_MINUS_CHANNEL, AO_RANGE, 0)   # return to 0 V on exit
        ul.a_out(BOARD_NUM, VREF_PLUS_CHANNEL, AO_RANGE, 0)   # return to 0 V on exit
        ul.a_out(BOARD_NUM, POWER_CHANNEL, AO_RANGE, 0)   # return to 0 V on exit
        ul.release_daq_device(BOARD_NUM)
        print("VOUTs set to 0 V, device released.")


if __name__ == "__main__":
    main()
