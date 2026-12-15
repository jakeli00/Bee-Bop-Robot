#!/bin/bash
# Copy code + policy to ~/rl_robot on your Pi: ./deploy.sh <pi-user>@<pi-ip>
set -euo pipefail
PI=${1:?usage: ./deploy.sh <pi-user>@<pi-ip>}
cd "$(dirname "$0")"
ssh "$PI" 'mkdir -p ~/rl_robot/logs'
scp robot.py agent.py swing.py ../pi_policy.py ../policies/trot_gentle_6M.npz "$PI":~/rl_robot/
ssh "$PI" 'cd ~/rl_robot && python3 -V && python3 -c "import numpy, serial; print(\"numpy\", numpy.__version__, \"| pyserial\", serial.VERSION)" && python3 -c "
import time, numpy as np
from pi_policy import NumpyPolicy
p = NumpyPolicy(\"trot_gentle_6M.npz\"); x = np.zeros(32, np.float32); t = time.perf_counter()
for _ in range(500): p.act(x)
print(\"policy.act %.2f ms on the Pi\" % ((time.perf_counter() - t) / 500 * 1000))"'
