import smbus, time, struct
b = smbus.SMBus(1); A = 0x68
b.write_byte_data(A, 0x6B, 0)
for _ in range(40):
    d = b.read_i2c_block_data(A, 0x3B, 14)
    ax, ay, az, t, gx, gy, gz = struct.unpack('>hhhhhhh', bytes(d))
    print(f"accel g: {ax/16384:+.2f} {ay/16384:+.2f} {az/16384:+.2f}   gyro deg/s: {gx/131:+6.1f} {gy/131:+6.1f} {gz/131:+6.1f}")
    time.sleep(0.25)
