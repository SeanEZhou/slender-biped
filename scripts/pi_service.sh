#!/usr/bin/env bash
# Run the phone server (robot_server.py) on the Raspberry Pi as a systemd service (the unit of
# hardware/leg_p0/software/robot_server.service): it starts at boot (no ssh needed for
# trials), restarts if it crashes, and logs to the journal. Run from the PC; the unit is written on the Pi with its own
# user and paths (nothing machine-specific in the repo).
#
#   scripts/pi_service.sh            # install / update and (re)start it
#   scripts/pi_service.sh status     # is it running? the last log lines
#   scripts/pi_service.sh stop       # stop it (and keep it from starting at boot: disable)
#
# Restarting the service ends a policy run it started: the script refuses while a runner is running.
# The app's SHUT DOWN (Settings, hold 3 s) needs passwordless sudo for poweroff (the Pi's first user has it).
set -euo pipefail
HOST=${PI_HOST:-biped}
case "${1:-install}" in
status) ssh "$HOST" 'systemctl --no-pager status robot_server | head -5; journalctl -u robot_server --no-pager -n 15'; exit ;;
stop)   ssh "$HOST" 'sudo -n systemctl disable --now robot_server'; exit ;;
esac
ssh "$HOST" 'bash -s' <<'EOF'
set -euo pipefail
if pgrep -f "^$HOME/venv-hw/bin/python -u policy_stand.py" >/dev/null || pgrep -f "^$HOME/venv-hw/bin/python -u pose_tool.py" >/dev/null; then
    echo "a policy run or pose mode is active: stop it first"; exit 1
fi
SW=$HOME/slender-biped/hardware/leg_p0/software
sudo -n tee /etc/systemd/system/robot_server.service >/dev/null <<UNIT
[Unit]
Description=Cinderella phone control server (robot_server.py)
After=network-online.target
Wants=network-online.target

[Service]
User=$(id -un)
WorkingDirectory=$SW
ExecStart=$HOME/venv-hw/bin/python -u robot_server.py
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
UNIT
# a server started by hand (nohup) holds the port: stop it first
pkill -f "^$HOME/venv-hw/bin/python robot_server.py" || true
pkill -f "^$HOME/venv-hw/bin/python -u robot_server.py" || true
sleep 1
sudo -n systemctl daemon-reload
sudo -n systemctl enable robot_server >/dev/null 2>&1
sudo -n systemctl restart robot_server
sleep 3
systemctl is-active robot_server && systemctl is-enabled robot_server
EOF
