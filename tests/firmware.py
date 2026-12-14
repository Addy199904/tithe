"""Small firmware tasks in Python, written by the original model and by compressed files, and checked by running them.

    python tests/firmware.py MODEL_FOLDER [FILE.tithe] [FILE.gguf] ...

Every task is tried several times with the usual chat settings, so the numbers say how often a model gets it right.
The functions below are the reference solutions. A model only sees the first lines of each, up to the description.
"""
import gc
import inspect
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tany  # noqa: F401, sets up the library path
import torch

from tany import ROOT, samples, score

TRIES = 12
score.MODS.update(("struct", "binascii"))                # harmless, and common in this kind of code


def crc16_modbus(data: bytes) -> int:
    """Return the CRC-16 checksum that Modbus RTU uses, as an integer."""
    c = 0xFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ 0xA001 if c & 1 else c >> 1
    return c


def crc8(data: bytes) -> int:
    """Return the CRC-8 of data: polynomial 0x07, start value 0, not reflected."""
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if c & 0x80 else c << 1
    return c


def nmea_checksum(sentence: str) -> str:
    """Return the checksum of an NMEA sentence such as "$GPGLL,5300.97,N,00259.98,E,125926,A*" as two uppercase hex digits.
    It is the XOR of all characters between "$" and "*"."""
    c = 0
    for x in sentence[1:sentence.index("*")]:
        c ^= ord(x)
    return f"{c:02X}"


def nmea_to_degrees(value: str, hemisphere: str) -> float:
    """Convert an NMEA latitude or longitude such as ("4807.038", "N") or ("01131.000", "W") to signed decimal degrees."""
    v = float(value)
    d = int(v / 100)
    return (d + (v - 100 * d) / 60) * (-1 if hemisphere in "SW" else 1)


def ntc_celsius(adc: int) -> float:
    """Return the temperature in degrees Celsius of a 10k NTC thermistor (beta 3950, 10k at 25 degrees Celsius).
    The NTC is between the ADC pin and ground, and a 10k resistor is between the ADC pin and the supply. adc is 1 to 1022 of 1023."""
    r = 10000 * adc / (1023 - adc)
    return 1 / (1 / 298.15 + math.log(r / 10000) / 3950) - 273.15


def quaternion_to_euler(w: float, x: float, y: float, z: float) -> tuple:
    """Return (roll, pitch, yaw) in radians of a unit quaternion, as flight controllers use them (ZYX order)."""
    return math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), math.asin(max(-1, min(1, 2 * (w * y - z * x)))), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap_180(angle: float) -> float:
    """Wrap an angle in degrees to the range from -180 (included) to 180 (not included)."""
    return (angle + 180) % 360 - 180


def sbus_channels(frame: bytes) -> list:
    """Decode a 25-byte SBUS frame: start byte 0x0F, 22 data bytes, flags, end byte.
    Return a list of the 16 channels. They are packed into the data bytes with 11 bits each, least significant bit first."""
    n = int.from_bytes(frame[1:23], "little")
    return [n >> 11 * i & 0x7FF for i in range(16)]


def to_int16(high: int, low: int) -> int:
    """Combine the high and low register bytes of a sensor into a signed 16-bit value."""
    n = high << 8 | low
    return n - 65536 if n & 0x8000 else n


def map_clamped(x: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    """Like Arduino's map(), but with decimals, and the result never leaves the range out_min to out_max."""
    return max(out_min, min(out_max, (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min))


def pid_step(error: float, integral: float, last_error: float, kp: float, ki: float, kd: float, dt: float, limit: float) -> tuple:
    """One step of a PID controller. First add error * dt to integral and clamp integral to the range -limit to limit.
    Return (output, integral). The output is the sum of the P, I and D parts."""
    integral = max(-limit, min(limit, integral + error * dt))
    return kp * error + ki * integral + kd * (error - last_error) / dt, integral


def cobs_encode(data: bytes) -> bytes:
    """Encode data with COBS (consistent overhead byte stuffing). Do not add the zero byte at the end. data is shorter than 250 bytes."""
    return b"".join(bytes([len(x) + 1]) + x for x in data.split(b"\0"))


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the distance in metres between two GPS positions in degrees. Use the haversine formula and an earth radius of 6371000 m."""
    a, b = math.radians(lat1), math.radians(lat2)
    h = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


def timer_registers(clock_hz: int, pwm_hz: int) -> tuple:
    """Return (prescaler, auto_reload) for an STM32 timer, so that clock_hz / ((prescaler + 1) * (auto_reload + 1)) is exactly pwm_hz.
    Both register values must be whole numbers from 0 to 65535."""
    n = clock_hz // pwm_hz
    return next((p - 1, n // p - 1) for p in range(1, 65537) if n % p == 0 and n // p <= 65536)


def debounce(samples: list, count: int) -> list:
    """samples are raw button readings, 0 or 1. Return the debounced state after every sample.
    The state starts at 0. It changes only after count readings in a row that differ from it."""
    s, n, out = 0, 0, []
    for x in samples:
        n = n + 1 if x != s else 0
        if n >= count:
            s, n = x, 0
        out.append(s)
    return out


def dshot_frame(throttle: int, telemetry: bool) -> int:
    """Return the 16-bit DShot frame: 11 bits of throttle, 1 telemetry bit, then a 4-bit checksum.
    The checksum is the XOR of the three 4-bit groups of the first 12 bits."""
    n = throttle << 1 | telemetry
    return n << 4 | (n ^ n >> 4 ^ n >> 8) & 15


CASES = {
    crc16_modbus: [(b"123456789",), (b"\x01\x03\x00\x00\x00\x0a",), (b"\xff",)],
    crc8: [(b"123456789",), (b"\x00\x01",), (b"",)],
    nmea_checksum: [("$GPGLL,5300.97914,N,00259.98174,E,125926,A*",), ("$PMTK220,100*",), ("$AA*",)],
    nmea_to_degrees: [("4807.038", "N"), ("01131.000", "W"), ("3351.500", "S"), ("00012.345", "E")],
    ntc_celsius: [(200,), (512,), (900,)],
    quaternion_to_euler: [(1, 0, 0, 0), (.9659258, .2588190, 0, 0), (.9659258, 0, .2588190, 0), (.9659258, 0, 0, .2588190), (.8223632, .0222600, .4396797, .3604234)],
    wrap_180: [(0,), (190,), (-190,), (540,), (180,), (-180,), (725.5,)],
    sbus_channels: [(b"\x0f" + bytes(range(7, 139, 6)) + b"\0\0",), (b"\x0f" + b"\xe0\x03\x1f\xf8\xc0\x07\x3e\xf0\x81\x0f\x7c" * 2 + b"\0\0",)],
    to_int16: [(0, 5), (0x7F, 0xFF), (0x80, 0), (0xFF, 0xFE)],
    map_clamped: [(512, 0, 1023, 0, 5), (1500, 1000, 2000, -1, 1), (2500, 1000, 2000, -1, 1), (0, 1000, 2000, 10, 20)],
    pid_step: [(2., 0., 1., 1., .5, .1, .01, 10.), (5., 9.99, 5., 2., 1., 0., .1, 10.), (-5., -9.99, 0., 2., 1., .2, .1, 10.)],
    cobs_encode: [(b"\x11\x22\x00\x33",), (b"\x00",), (b"\x00\x00",), (b"abc",), (b"\x11\x00\x00\x00",)],
    distance_m: [(9.9312, 76.2673, 8.5241, 76.9366), (0, 0, 0, 1), (52.5, 13.4, 52.5001, 13.4)],
    timer_registers: [(84000000, 50), (72000000, 20000), (16000000, 1)],
    debounce: [([0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0], 3), ([1, 1, 1], 1), ([1, 0, 1, 0], 2)],
    dshot_frame: [(1046, False), (48, True), (2047, True), (0, False)]}

NEAR = '''def near(a, b):
    if isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(near(x, y) for x, y in zip(a, b))
    return abs(a - b) < 1e-3 + 1e-6 * abs(b) if isinstance(b, float) else a == b


def check(candidate):
    for args, want in {}:
        assert near(candidate(*args), want), args
'''
TIMER = '''def check(candidate):
    for c, f in {}:
        p, a = candidate(c, f)
        assert p == int(p) and a == int(a) and 0 <= p < 65536 and 0 <= a < 65536 and (p + 1) * (a + 1) * f == c
'''


def problem(f):
    src = inspect.getsource(f)
    i = src.index('"""', src.index('"""') + 3) + 3
    test = TIMER.format(CASES[f]) if f is timer_registers else NEAR.format([(a, f(*a)) for a in CASES[f]])
    return dict(prompt=src[:i] + "\n", entry_point=f.__name__, test=test), "```python\nimport math\n" + src + "```"


if __name__ == "__main__":
    folder, files = sys.argv[1], sys.argv[2:]
    ps = [problem(f) for f in CASES]
    for p, own in ps:
        ok, why = score.run_python((p, own))
        assert ok, (p["entry_point"], why)
    print(f"all {len(ps)} reference solutions pass their checks", flush=True)
    got, jobs = {}, [p for p, _ in ps for _ in range(TRIES)]
    for src in ["original"] + files:
        R = score.open_model(src, folder, os.path.join(os.path.dirname(ROOT), "llama.cpp"))
        s = R.chat.sampling
        w, out = samples.Writer(R.m, R.cfg, R.chat), {}
        asks = [R.W.fix(R.chat.ids([dict(role="user", content=score.ASK.format(p["prompt"].rstrip()))])) for p in jobs]
        for out in w.many(asks, 640, seed=1, temperature=s.get("temperature", .7), top_p=s.get("top_p", .9), top_k=s.get("top_k", 40)):
            pass
        r = [score.run_python((p, R.tok.decode(out[i][len(asks[i]):])))[0] for i, p in enumerate(jobs)]
        got[os.path.basename(src)] = [sum(r[i:i + TRIES]) for i in range(0, len(r), TRIES)]
        print(f"{os.path.basename(src)}: {sum(r)} of {len(r)}", flush=True)
        R = w = None
        gc.collect()
        torch.cuda.empty_cache()
    print(f"\n| right out of {TRIES} tries | " + " | ".join(got) + " |\n|---|" + "---|" * len(got))
    for i, f in enumerate(CASES):
        print(f"| {f.__name__} | " + " | ".join(str(v[i]) for v in got.values()) + " |")
    print("| all | " + " | ".join(f"{sum(v)} of {len(jobs)}" for v in got.values()) + " |")
