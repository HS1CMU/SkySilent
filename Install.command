#!/bin/zsh
# Double-click in Finder. Installs or repairs SkySilent: the Python packages and the lip-reading models (about 9 GB
# to download, 4 GB kept). The other launchers do this by themselves on their first start; run this one to fetch
# what was missed (BRAVEn, when Google Drive refused it) or to check that every file is whole.
source "${0:A:h}/launch.zsh"
install; echo; echo "Next: double-click Bar.command."; bye
