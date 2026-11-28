# Cinderella phone app

Drive the robot from an Android phone: STAND UP / ACTIVATE / TERMINATE, tap FORWARD to walk (tap again to stop), LEFT / RIGHT to turn
45° in place. Three pieces:

| piece | where | what |
|---|---|---|
| server | `../software/robot_server.py` (runs on the Pi) | runs `policy_stand.py run ... --enable --start-still` in a pseudo-terminal and presses its keys for the app; standard library only |
| interface | `../software/phone_app/` | one page (black, the robot as white line art rendered from the CAD, Orbitron font, blue buttons); the server also serves it at `http://<pi>:8765/` |
| Android app | this folder | a full-screen WebView with the interface bundled; Android Studio project, no libraries |

## Run it
1. On the Pi (or install `robot_server.service` so it starts at boot):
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
| ACTIVATE | engages the policy, standing in place (set the robot down where you want it first) | Enter |
| FORWARD (toggle) | tap: walks at the set speed; tap again (STOP): stands | g / p |
| LEFT / RIGHT | turns 45° in place (only policies trained to turn; none turns reliably on the robot yet) | l / r |
| TERMINATE | the policy stops; the robot holds the stance pose, torque on | q |
| ABORT | before ACTIVATE: back out, holding the stance | q |
| ⚙ > hold RELEASE TORQUE | torque off on all servos (the robot goes limp) | `biped_bench.py off` |

Safety: while walking the app repeats FORWARD every 0.25 s (a dead-man: 0.7 s without one and the server sends p, and
the button turns itself off). If the
server dies, the runner reads its closed terminal as q. The runner's own stops (tilt, IMU, bus) still apply.
`robot_server.py --token SECRET` makes the server ignore anyone on the Wi-Fi without that token (⚙ > token).

## Build the APK
Android Studio: File > Open this folder, let it sync (it fetches Gradle 8.7 and the Android plugin), then
Build > Build App Bundle(s) / APK(s) > Build APK(s). The APK is `app/build/outputs/apk/debug/app-debug.apk`; copy it to
the phone and open it (allow installs from that source once). Command line, with JDK 17 and the Android SDK:
`gradle assembleDebug` in this folder. The build copies `../software/phone_app` into the app, so a change to the page
needs a rebuild of the APK (the browser route picks it up on reload after `scripts/pi_sync.sh`).
