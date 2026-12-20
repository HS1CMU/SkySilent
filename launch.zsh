# Shared by the .command launchers: go to this folder, find uv, and install on the first start.
# Not meant to be run by itself.
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"

bye() { echo; echo "You can close this window."; exit ${1:-0}; }

if ! command -v uv >/dev/null; then
  echo "SkySilent needs uv, a small tool that installs Python and the packages (https://docs.astral.sh/uv/)."
  read "?Press Return to install uv with its official installer, or Control+C to stop. "
  curl -LsSf https://astral.sh/uv/install.sh | sh || { echo "uv was not installed. See https://docs.astral.sh/uv/ and start this again."; bye 1; }
  export PATH="$HOME/.local/bin:$PATH"
fi

installed() { [ -f models/face_landmarker.task ] && [ -f models/vsr_big/pytorch_model.pt ] && [ -f models/lm/model.pth ] && [ -f models/vsr/model.pth ]; }

install() {  # the packages and the lip-reading models; what is already there is skipped
  ./setup.sh
  installed || { echo; echo "The installation did not finish (see above). Start this again to go on where it stopped."; bye 1; }
}

if ! installed; then
  echo "First start: SkySilent has to download its lip-reading models, once."
  echo "About 9 GB comes down and 4 GB is kept in this folder; it takes a while. They are for non-commercial use only"
  echo "(THIRD_PARTY_NOTICES.md)."
  read "?Press Return to install now, or Control+C to stop. "
  install
fi

bar() {  # calibrate first if that was never done, then start the bar with the options given
  uv run skysilent calibrate --if-needed && uv run skysilent go "$@"
  bye $?
}
