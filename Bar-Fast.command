#!/bin/zsh
# Double-click in Finder. Fast, with GPT-6.3 Astra in between: two lip readers tuned on your calibration, and
# GPT-6.3 Astra (your key in .env, OpenAI's fast tier, twice the price) combines their guesses into one sentence. The
# bar shows the sentence, then it goes into Skydive and is sent. Only the guessed text goes to OpenAI.
# Terminal has to be switched on under System Settings > Privacy & Security > Accessibility; macOS asks.
source "${0:A:h}/launch.zsh"
bar --calib auto --fast --send
