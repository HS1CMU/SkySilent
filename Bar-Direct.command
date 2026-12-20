#!/bin/zsh
# Double-click in Finder. Direct with three lip readers (Auto-AVSR, FLARE, BRAVEn): their guesses go into Skydive
# as they are and Skydive works out the sentence. No OpenAI API key is needed.
# The first start puts the text Skydive has to be told into your clipboard and says where to paste it.
# Terminal has to be switched on under System Settings > Privacy & Security > Accessibility; macOS asks.
source "${0:A:h}/launch.zsh"
bar --readers three --calib auto --send --direct
