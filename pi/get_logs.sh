#!/bin/bash
# Pull run logs + calib.json from your Pi: ./get_logs.sh <pi-user>@<pi-ip>
set -euo pipefail
PI=${1:?usage: ./get_logs.sh <pi-user>@<pi-ip>}
cd "$(dirname "$0")"
mkdir -p logs
rsync -av "$PI":~/rl_robot/logs/ logs/
scp "$PI":~/rl_robot/calib.json logs/calib_pi.json 2>/dev/null || echo "(no calib.json on the Pi yet)"
