import serial, struct, time, sys, glob
PORT = (glob.glob('/dev/ttyUSB*') or ['/dev/ttyUSB0'])[0]
NAMES = {1:'LF hip', 2:'LF knee', 3:'RF hip', 4:'RF knee', 5:'LB hip', 6:'LB knee', 7:'RB hip', 8:'RB knee'}
ser = serial.Serial(PORT, 115200, timeout=0.02)

def pkt(sid, cmd, params=b''):
    body = bytes([sid, len(params) + 3, cmd]) + params
    return b'\x55\x55' + body + bytes([(~sum(body)) & 0xFF])

def ask(sid, cmd, n):
    for _ in range(3):
        ser.reset_input_buffer(); ser.write(pkt(sid, cmd)); t0 = time.time(); buf = b''
        while time.time() - t0 < 0.1:
            buf += ser.read(32); i = buf.find(b'\x55\x55')
            while i >= 0 and len(buf) >= i + 4:
                end = i + 3 + buf[i + 3]
                if len(buf) < end: break
                f = buf[i:end]
                if f[2] == sid and f[4] == cmd: return f[5:5 + n]
                buf = buf[i + 2:]; i = buf.find(b'\x55\x55')
    return None

def pos(s):  d = ask(s, 28, 2); return struct.unpack('<h', d)[0] if d else None
def volt(s): d = ask(s, 27, 2); return struct.unpack('<H', d)[0] / 1000 if d else None
def temp(s): d = ask(s, 26, 1); return d[0] if d else None
def move(s, p, ms): ser.write(pkt(s, 1, struct.pack('<HH', p, ms))); time.sleep(0.005)

def check():
    ok = []
    for s in NAMES:
        p, v, t = pos(s), volt(s), temp(s)
        if p is None: print(f'ID {s} {NAMES[s]:8s} NO REPLY'); continue
        ok.append(s); print(f'ID {s} {NAMES[s]:8s} pos {p:4d}  {v:5.2f} V  {t} C')
    print(f'{len(ok)}/8 servos answering'); return ok

def boot():
    print('BOOT TEST'); ok = check(); fails = [s for s in NAMES if s not in ok]
    for s in ok:
        v, t, p0 = volt(s), temp(s), pos(s)
        if v < 10.0: print(f'ID {s} battery low ({v:.2f} V)'); fails.append(s); continue
        if t > 60:   print(f'ID {s} too hot ({t} C)'); fails.append(s); continue
        move(s, p0 + 60, 300); time.sleep(0.4); p1 = pos(s)
        move(s, p0, 300); time.sleep(0.4)
        moved = p1 is not None and abs(p1 - p0) > 30
        print(f'ID {s} {NAMES[s]:8s} wiggle {"PASS" if moved else "FAIL"} ({p0} -> {p1})')
        if not moved: fails.append(s)
    print('BOOT TEST PASSED' if not fails else f'BOOT TEST FAILED: IDs {sorted(set(fails))}')

def home():
    print('HOMING to 500')
    for s in NAMES: move(s, 500, 1500)
    time.sleep(1.8)
    for s in NAMES:
        p = pos(s); print(f'ID {s} {NAMES[s]:8s} {p}  {"OK" if p is not None and abs(p - 500) <= 10 else "CHECK"}')

{'check': check, 'boot': boot, 'home': home}[sys.argv[1] if len(sys.argv) > 1 else 'check']()
