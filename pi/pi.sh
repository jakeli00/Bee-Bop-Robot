#!/bin/bash
# Usage: pi/pi.sh deploy|logs <pi-user>@<pi-ip>
set -euo pipefail
CMD=${1:?usage: pi/pi.sh deploy|logs <pi-user>@<pi-ip>}
PI=${2:?usage: pi/pi.sh deploy|logs <pi-user>@<pi-ip>}
cd "$(dirname "$0")"
if [ "$CMD" = deploy ]; then
  ssh "$PI" 'mkdir -p ~/rl_robot/logs'
  scp robot.py ../pi_policy.py ../policies/trot_gentle_6M.npz "$PI":~/rl_robot/
  ssh "$PI" 'test -f ~/rl_robot/calib.json' || { scp calib.json "$PI":~/rl_robot/ && echo "restored calib.json"; }
  ssh "$PI" 'cd ~/rl_robot && python3 -c "import numpy, serial; print(\"numpy\", numpy.__version__, \"| pyserial\", serial.VERSION)"'
elif [ "$CMD" = logs ]; then
  mkdir -p logs
  rsync -av "$PI":~/rl_robot/logs/ logs/
  scp "$PI":~/rl_robot/calib.json calib.json 2>/dev/null && echo "backed up calib.json" || echo "(no calib.json on the Pi yet)"
else
  echo "usage: pi/pi.sh deploy|logs <pi-user>@<pi-ip>"; exit 1
fi
