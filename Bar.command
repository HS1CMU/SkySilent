#!/bin/zsh
# Double-click in Finder. The default way to start: Fast Direct. Hold right Option, mouth a sentence, let go.
# Two lip readers tuned on your calibration read it, and their guesses go into Skydive as they are: Skydive works
# out the sentence and carries it out. No OpenAI API key is needed.
# The first start puts the text Skydive has to be told into your clipboard and says where to paste it.
# With no Skydive on the screen the sentence is typed where the cursor is (combined by GPT-6.3 Astra if .env holds
# a key, else one reader's first guess).
# Terminal has to be switched on under System Settings > Privacy & Security > Accessibility; macOS asks.
source "${0:A:h}/launch.zsh"
bar --calib auto --fast --send --direct
