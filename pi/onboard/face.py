import time, random, signal, subprocess, spidev, numpy as np
from gpiozero import DigitalOutputDevice
from PIL import Image, ImageDraw, ImageFont

RST, DC, BL = 27, 25, 18
W, H = 240, 320
FLIP = False
BLUE = (40, 60, 255)

rst, dc, bl = DigitalOutputDevice(RST), DigitalOutputDevice(DC), DigitalOutputDevice(BL)
spi = spidev.SpiDev(); spi.open(0, 0); spi.max_speed_hz = 24_000_000; spi.mode = 0

def cmd(c, *data):
    dc.off(); spi.writebytes([c])
    if data: dc.on(); spi.writebytes(list(data))

def init():
    rst.on(); time.sleep(0.01); rst.off(); time.sleep(0.01); rst.on(); time.sleep(0.12)
    cmd(0x36, 0x00); cmd(0x3A, 0x05)
    cmd(0xB2, 0x0C, 0x0C, 0x00, 0x33, 0x33); cmd(0xB7, 0x35); cmd(0xBB, 0x1F)
    cmd(0xC0, 0x2C); cmd(0xC2, 0x01); cmd(0xC3, 0x12); cmd(0xC4, 0x20); cmd(0xC6, 0x0F)
    cmd(0xD0, 0xA4, 0xA1)
    cmd(0xE0, 0xD0,0x08,0x11,0x08,0x0C,0x15,0x39,0x33,0x50,0x36,0x13,0x14,0x29,0x2D)
    cmd(0xE1, 0xD0,0x08,0x10,0x08,0x06,0x06,0x39,0x44,0x51,0x0B,0x16,0x14,0x2F,0x31)
    cmd(0x21); cmd(0x11); time.sleep(0.12); cmd(0x29); bl.on()

def show(img):
    img = img.rotate(-90 if FLIP else 90, expand=True)
    a = np.asarray(img.convert('RGB'), dtype=np.uint16)
    px = ((a[..., 0] >> 3) << 11) | ((a[..., 1] >> 2) << 5) | (a[..., 2] >> 3)
    cmd(0x2A, 0, 0, (W - 1) >> 8, (W - 1) & 0xFF)
    cmd(0x2B, 0, 0, (H - 1) >> 8, (H - 1) & 0xFF)
    dc.off(); spi.writebytes([0x2C]); dc.on(); spi.writebytes2(px.astype('>u2').tobytes())

def text_screen(msg):
    try: font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 34)
    except OSError: font = ImageFont.load_default()
    img = Image.new('RGB', (320, 240), 'black'); d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = d.textbbox((0, 0), msg, font=font)
    d.text(((320 - (x1 - x0)) // 2, (240 - (y1 - y0)) // 2), msg, fill=BLUE, font=font)
    show(img)

def show_ip():
    ip = ''
    for _ in range(30):
        out = subprocess.run(['hostname', '-I'], capture_output=True, text=True).stdout.split()
        if out: ip = out[0]; break
        time.sleep(1)
    text_screen(ip or 'no network'); time.sleep(8)

def face(open_frac=1.0, look=0):
    img = Image.new('RGB', (320, 240), 'black'); d = ImageDraw.Draw(img)
    for cx in (110, 210):
        w, h = 62, max(6, int(120 * open_frac)); x = cx + look * 25
        d.rounded_rectangle([x - w // 2, 120 - h // 2, x + w // 2, 120 + h // 2],
                            radius=min(28, h // 2), fill=BLUE)
    return img

def stop(*_): raise KeyboardInterrupt
signal.signal(signal.SIGTERM, stop)

init(); show_ip()
try:
    while True:
        look = random.choice([0, 0, 0, -1, 1])
        show(face(1.0, look)); time.sleep(random.uniform(1.5, 3.5))
        for f in (0.6, 0.2, 0.05, 0.2, 0.6, 1.0):
            show(face(f, look)); time.sleep(0.03)
except KeyboardInterrupt:
    show(Image.new('RGB', (320, 240), 'black')); bl.off()
