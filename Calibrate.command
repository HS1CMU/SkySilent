#!/bin/zsh
# Double-click in Finder. 40 short sentences appear one at a time: mouth each without sound. Space starts and
# stops a take, B redoes the last one, Q quits (progress is kept). About four minutes. Sit where you will use it:
# the lip readers are tuned to what the camera sees here. The first time this records `calib`; started again in
# another place or light it records `calib2`, and the bar then uses the newer one.
# The recordings stay in data/ on this Mac. Only the camera is opened, never the microphone.
source "${0:A:h}/launch.zsh"
uv run skysilent calibrate; bye $?
