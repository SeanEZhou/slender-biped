# Cinderella phone app

Drive the robot from an Android phone: STAND UP / ACTIVATE / TERMINATE; FORWARD walks, LEFT / RIGHT turn in place (tap to
keep going, tap again to stop; or hold to move only while held). Three pieces:

| piece | where | what |
|---|---|---|
| server | `../software/robot_server.py` (runs on the Pi) | runs `policy_stand.py run ... --enable --start-still` in a pseudo-terminal and presses its keys for the app; standard library only |
| interface | `../software/phone_app/` | one page (black, the robot as white line art rendered from the CAD, Orbitron font, blue buttons); the server also serves it at `http://<pi>:8765/` |
| Android app | this folder | a full-screen WebView with the interface bundled; Android Studio project, no libraries |

## Run it
1. The server on the Pi. Once, from the PC: `scripts/pi_service.sh` installs it as a systemd service, so it starts at
   every boot and restarts if it crashes (`scripts/pi_service.sh status` shows its log, `... stop` disables it). Or
   by hand on the Pi:
   ```bash
   cd ~/slender-biped/hardware/leg_p0/software && ~/venv-hw/bin/python robot_server.py
   ```
2. On the phone (same Wi-Fi), either:
   - **browser:** open `http://<robot-ip>:8765/` in Chrome (menu > Add to Home screen for an icon), or
   - **app:** install the APK (below), open Cinderella; set the robot's address once in ⚙ (`<robot-ip>:8765`).

## Buttons
| button | does | runner key |
|---|---|---|
| STAND UP | torque on, legs to the stance pose; then it waits | starts the runner |
| ACTIVATE | engages the policy, standing in place (set the robot down where you want it first). It first re-zeroes the gyro once the robot is still (HOLD STILL, ~2 s; let go of it) | Enter |
| FORWARD | walks at the set speed with the walking policy (tap: until tapped again; hold: while held) | g / p |
| LEFT / RIGHT | keeps turning in place with the turning policy (⚙ > TURNING POLICY: z14_p for left turns, with ⚙ > SETTLE GATE OFF); switching between walking and turning, the robot stops, settles, then changes policy. Older walk + turn runs (z9_t3, z9_t4): one 45° turn | a / d (l / r) |
| TERMINATE | the policy stops; the robot holds the stance pose, torque on | q |
| ABORT | before ACTIVATE (or during HOLD STILL): back out, holding the stance | q |
| ⚙ > hold RELEASE TORQUE | torque off on all servos (the robot goes limp) | `biped_bench.py off` |
| ⚙ > hold SHUT DOWN THE PI (3 s) | torque off (the robot goes limp), then the Pi powers off; switch the power off once its green LED stops blinking (~20 s). Refused while a policy runs or pose mode is on | `sudo -n poweroff` |
| POSE | opens the pose page (only with no policy running): the legs as a front and a side wireframe, tilted by the IMU; tap a servo, then JOG it at the set speed or set its target; per joint HOLD (full torque), SOFT (low torque: push it by hand and it stays there) or FREE (torque off). SAVE KEYFRAME stores all 10 angles, tilt, loads and a note; REC records a demonstration at 50 Hz; GO moves to a saved keyframe. Files: `keyframes/` on the Pi | `pose_tool.py` |

Safety: while a button is on the app repeats it every 0.25 s (a dead-man: 0.7 s without one and the server sends p, and
the button turns itself off). If the
server dies, the runner reads its closed terminal as q. The runner's own stops (tilt, IMU, bus) still apply.
`robot_server.py --token SECRET` makes the server ignore anyone on the Wi-Fi without that token (⚙ > token).

## Build the APK
Android Studio: File > Open this folder, let it sync (it fetches Gradle 8.7 and the Android plugin), then
Build > Build App Bundle(s) / APK(s) > Build APK(s). The APK is `app/build/outputs/apk/debug/app-debug.apk`; copy it to
the phone and open it (allow installs from that source once). Command line, with JDK 17 and the Android SDK:
`gradle assembleDebug` in this folder. The build copies `../software/phone_app` into the app, so a change to the page
needs a rebuild of the APK (the browser route picks it up on reload after `scripts/pi_sync.sh`).
