#!/bin/zsh
# Double-click in Finder. Optional, after Calibrate.command: 80 further sentences, mouthed without sound, about
# eight minutes. Once all 80 are recorded the bar tunes the lip readers on them too (the next start takes longer,
# once). The recordings stay in data/ on this Mac. Only the camera is opened, never the microphone.
source "${0:A:h}/launch.zsh"
uv run skysilent record more; bye $?
