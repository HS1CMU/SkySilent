#!/bin/zsh
# Double-click in Finder. Dictation only: hold right Option, mouth a sentence, let go, and it is typed where the
# cursor is, in whatever app is in front, even while Skydive is on the screen. No Return is pressed (add --return).
# Three lip readers and GPT-6.3 Astra (your key in .env).
# Terminal has to be switched on under System Settings > Privacy & Security > Accessibility; macOS asks.
source "${0:A:h}/launch.zsh"
bar --readers three --calib auto --type
