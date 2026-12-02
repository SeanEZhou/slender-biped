#!/usr/bin/env bash
# Copy what the robot runner needs to the Raspberry Pi (ssh host "biped", see ~/.ssh/config), plus the named policies.
#
#   scripts/pi_sync.sh z9_as5 z9_t3          # code + models + these runs (config + latest checkpoint)
#   scripts/pi_sync.sh                       # code + models only
#
# On the Pi:  cd ~/slender-biped/hardware/leg_p0/software && ~/venv-hw/bin/python policy_stand.py ...
# Never sends logs, videos or frames (they stay on whichever machine recorded them).
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=${PI_HOST:-biped}
DEST=slender-biped

RS=(rsync -az --prune-empty-dirs
    --exclude '__pycache__/' --exclude '*.pyc'
    --exclude '*.mkv' --exclude '*.mp4' --exclude '*.avi' --exclude '*.mov' --exclude '*.gif'
    --exclude '*_frames.csv' --exclude '*_sheet.jpg' --exclude '*.csv' --exclude 'ex_*.json'
    --exclude 'video_test_*' --exclude 'robotvid/' --exclude 'keyframes/')

ssh "$HOST" "mkdir -p $DEST/runs $DEST/results $DEST/hardware/leg_p0 $DEST/hardware/imu"
"${RS[@]}" slender_biped models scripts "$HOST:$DEST/"
"${RS[@]}" --include '*.json' --exclude '*' results/ "$HOST:$DEST/results/"
# imu_mount.yaml: the Pi calibrates its own IMU (on its I2C pins); never overwrite it with the PC's. Likewise the servo
# zeros set on the phone's ZERO page (servo_zero.yaml and its history, 2026-12-01)
"${RS[@]}" --exclude imu_mount.yaml --exclude servo_zero.yaml --exclude servo_zero_history.csv --exclude servo_zero.tmp \
    hardware/leg_p0/software "$HOST:$DEST/hardware/leg_p0/"
"${RS[@]}" --include '*.py' --exclude '*' hardware/imu/ "$HOST:$DEST/hardware/imu/"
# the runner's default run: its config is read even when another policy runs
for run in hw_stand_push2 "$@"; do
    [ -d "runs/$run" ] || { echo "no runs/$run" >&2; exit 1; }
    ckpt=$(ls runs/"$run"/params_*M.pkl 2>/dev/null | sort | tail -1)
    [ -n "$ckpt" ] || ckpt=runs/$run/params.pkl
    ssh "$HOST" "mkdir -p $DEST/runs/$run"
    rsync -az "runs/$run/config.json" "$ckpt" "$HOST:$DEST/runs/$run/"
    echo "sent $run ($(basename "$ckpt"))"
done
