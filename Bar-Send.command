#!/bin/zsh
# Double-click in Finder. Three lip readers (Auto-AVSR, FLARE, BRAVEn), each tuned on your calibration, and
# GPT-6.3 Astra (your key in .env) combines their guesses into one sentence. The bar shows the sentence, then it
# goes into Skydive and is sent. Slower than Bar-Fast.command by about a second. Only the guessed text goes to OpenAI.
# Terminal has to be switched on under System Settings > Privacy & Security > Accessibility; macOS asks.
source "${0:A:h}/launch.zsh"
bar --readers three --calib auto --send
