#!/bin/zsh
# Double-click in Finder. A dry run: the bar shows the sentence it read and sends nothing anywhere.
# Three lip readers and GPT-6.3 Astra (your key in .env). Good for a first look, and it needs no Accessibility.
source "${0:A:h}/launch.zsh"
bar --readers three --calib auto
