# Speed-control robot: corrected copy

Bug-fixed versions of `traffic-sign-speed-control/` (that folder is left as it was). Same pins, same HTTP address, same keys.
Copy `main.py`, `camera.py`, `config.py` to the Pi. Run `server.py` on the laptop from this folder, with the model at
`model/traffic_sign_detector.pt` or `python server.py --model <weights>`.

| Bug in the original | What could happen | Fix |
|---|---|---|
| Raw keyboard mode swallowed Ctrl+C (`main.py`) | Ctrl+C did not stop the robot; only `q` did | `setcbreak`, so Ctrl+C works; `kill` also stops the motor |
| A limit was marked "sent" even when sending failed (`server.py`) | One Wi-Fi glitch and the Pi never heard about that limit | Only a confirmed limit counts as sent; failures are retried |
| Any number was accepted as a limit (`main.py`) | `-5` crashed the handler; `nan` silently removed the limit | Must be a finite number from 0 to 120, otherwise HTTP 400 |
| No confidence threshold, no confirmation (`server.py`) | One misread frame changed the speed; two signs in view made it flip back and forth | Confidence 0.5, nearest sign only, 3 frames in a row |
| Frames queued up in the video buffer (`server.py`) | The laptop reacted to seconds-old video | A reader thread keeps only the newest frame |
| One dropped frame ended the stream for good (`camera.py`, `server.py`) | Detection stopped while the robot kept driving | Both sides retry and reconnect |
| Every viewer read the camera directly (`camera.py`) | Two viewers stole each other's frames | One capture thread, shared by all viewers |
| Keys, knob and network changed the speed at the same time (`main.py`) | Lost key presses or a stale speed | One lock around the speed state |

Tested with mock pins and a fake camera (`tests/test_pi.py`), **not yet on the real Pi**.
