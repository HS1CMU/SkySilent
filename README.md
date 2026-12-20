<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/wordmark-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/wordmark-light.png">
    <img src="assets/readme/wordmark-light.png" alt="SkySilent" width="320">
  </picture>
</h1>

<p align="center">
  <a href="LICENSE"><img src="assets/readme/license.png" alt="Code licensed under MIT" height="20"></a>
  <a href="#install"><img src="assets/readme/macos.png" alt="macOS on Apple silicon" height="20"></a>
  <a href="pyproject.toml"><img src="assets/readme/python.png" alt="Python 3.12" height="20"></a>
  <a href="#privacy"><img src="assets/readme/microphone.png" alt="Microphone off" height="20"></a>
  <a href="#launchers"><img src="assets/readme/key.png" alt="API key optional" height="20"></a>
</p>

<p align="center"><strong>Talking to your computer shouldn’t mean talking to everyone in the room.</strong></p>

<p align="center">
  <a href="https://www.skysilent.app/#demo">
    <img src="assets/readme/cafe.webp" width="500" alt="In a café, the speaker mouths “Change the shape and the color.” SkySilent reads his lips and Skydive turns a blue hourglass into a golden sphere.">
  </a>
</p>

<p align="center">
  <a href="https://www.skysilent.app/#demo"><strong>Watch the full demo</strong> (46s)</a> ·
  <a href="#install">Install</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="results/report.pdf">Research report</a>
</p>

SkySilent is a silent speech interface for [OpenAI Skydive](https://openai.com/index/meet-skydive/). Hold the right Option key <kbd>⌥</kbd>, mouth a command, and let go. Skydive acts on it. Hide Skydive and the same gesture becomes dictation at your cursor.

In a test with one speaker, Fast Direct completed **45 of 50 commands (90% task success)**. On a separate set of 40 sentences, Fast + Astra reached **93.3% word accuracy**.

SkySilent reads your lips through your Mac’s camera. **The microphone stays off. Video stays on your Mac.** Only text guesses go to Skydive or Astra. The default mode needs no separate API key.

## Install

You’ll need an **Apple silicon Mac**, about **12 GB free** during setup, and a signed-in copy of Skydive for computer control. SkySilent is an English-language research prototype that runs from Terminal.

Download the [ZIP](https://github.com/HS1CMU/SkySilent/archive/refs/heads/main.zip), unzip it and double-click **[Bar.command](Bar.command)**. Or run these commands in Terminal.

```sh
git clone https://github.com/HS1CMU/SkySilent.git
cd SkySilent
./Bar.command
```

1. **Install once.** Press Return when prompted. The launcher offers to install [uv](https://docs.astral.sh/uv/), which manages Python 3.12 and the packages. Expect a 9 GB download and about 6 GB of disk use after setup.
2. **Calibrate.** Allow Camera access for Terminal. Mouth 40 short sentences in your usual lighting. This takes about four minutes. Press <kbd>Space</kbd> to start and stop each take, <kbd>B</kbd> to redo one, or <kbd>Q</kbd> to quit and resume later.
3. **Connect Skydive.** The launcher copies a short instruction to your clipboard. Paste it into **Skydive → Settings → Custom instructions → Edit**, save, and return to Terminal. Allow Accessibility for Terminal when prompted.
4. **Try it.** When the cloud appears at the bottom of your screen, open a long page with Skydive visible. Hold <kbd>Right ⌥</kbd> by itself, silently mouth **“Scroll down the page”**, and release. The default launcher sends automatically.

The first launch tunes two lip readers to your face. Allow several minutes for this step. Tuning all three in Heavy mode took 6–9 minutes on an M4 MacBook Air. Subsequent launches reuse the tuned models.

<details>
<summary><strong>Manual setup, smaller downloads and API keys</strong></summary>

Install Git and [uv](https://docs.astral.sh/uv/) first. On a new Mac, `xcode-select --install` provides Git. Double-click [Install.command](Install.command) to run the installer, or use these commands to install, calibrate and launch.

```sh
./setup.sh
uv run skysilent calibrate
uv run skysilent go --calib auto --fast --send --direct
```

[setup.sh](setup.sh) uses [uv.lock](uv.lock), downloads weights at pinned revisions and checks their SHA-256 hashes. You can rerun it after an interrupted download.

- `./setup.sh --no-braven` saves about 2 GB of downloads. The two Fast launchers work without BRAVEn.
- `./setup.sh --no-flare` saves about 4.8 GB. The standard launchers require FLARE, so use this only for custom reader sets.
- `./setup.sh --usr` also fetches the optional USR 2.0 reader.

Astra launchers ask for your OpenAI API key once and save it in a Git-ignored `.env` file. You can also set `OPENAI_API_KEY` in your environment or copy [.env.example](.env.example) to `.env` and fill it in. API usage is billed separately from Skydive. `Bar-Fast.command` requests the fast tier.

The downloaded model weights are for **non-commercial use only**. See [third-party notices](THIRD_PARTY_NOTICES.md).

</details>

## The floating bar

<p align="center">
  <a href="https://www.skysilent.app/#demo"><img src="assets/readme/bar.png" width="810" alt="Three screenshots of the bar reading a request, showing guesses from Auto-AVSR, FLARE and BRAVEn, then sending “draw a spaceship from spacex” to Skydive. The resulting drawing is open in Paint."></a>
</p>

The line follows your lip movements. Each tile lights up as a reader returns its guesses. In the café demo, GPT-6.3 Astra turns “draw a space ship from a spacex” into “draw a spaceship from spacex.” Skydive draws it in Paint.

| Gesture | What happens |
| --- | --- |
| Hold and release <kbd>Right ⌥</kbd> with Skydive visible | SkySilent submits the request through **Listening** or **Talk or type**. It leaves an existing draft alone. |
| Do the same with Skydive hidden | SkySilent types at the cursor and adds a space. It leaves Return to you. |
| Hold <kbd>Right ⌥</kbd> again while it’s reading | Start over and discard the pending take. This can’t undo an action already sent. |
| Press <kbd>Ctrl</kbd> + <kbd>C</kbd> in Terminal | Quit the bar. |

### Launchers

**Fast** runs Auto-AVSR and FLARE. **Heavy** adds BRAVEn. Each reader offers up to five guesses. **Direct** sends those guesses to Skydive together. **Astra** asks GPT-6.3 Astra to turn them into one sentence first.

| Double-click | Readers | Output | API key |
| --- | --- | --- | --- |
| [Bar.command](Bar.command) | Fast | Direct to Skydive, default | No |
| [Bar-Direct.command](Bar-Direct.command) | Heavy | Direct to Skydive | No |
| [Bar-Fast.command](Bar-Fast.command) | Fast | Astra → Skydive or cursor | Yes |
| [Bar-Send.command](Bar-Send.command) | Heavy | Astra → Skydive or cursor | Yes |
| [Bar-Type.command](Bar-Type.command) | Heavy | Astra → cursor, even with Skydive open | Yes |
| [Bar-Dry.command](Bar-Dry.command) | Heavy | Astra → preview on the bar only | Yes |

With Skydive hidden, both Direct launchers use Astra for dictation if a key is available. Otherwise they type a single local reader’s first guess, which is less accurate.

<details>
<summary><strong>Review before sending and other command-line options</strong></summary>

To see the sentence before it goes to Skydive, use Astra with confirmation enabled. This requires an API key.

```sh
uv run skysilent go --calib auto --fast --send --confirm
```

Tap <kbd>Right ⌥</kbd> to accept or <kbd>Right ⌘</kbd> to discard. Direct mode has no finished sentence to review, so it can’t use `--confirm`.

Use `--type` for dictation, `--return` to press Return after dictation, `--bar-scale 2` for a larger bar or `--readers` to choose models. Experimental `--nod` interprets a silent nod or head shake while holding the key as a reply to Skydive. It hasn’t been validated on real nod recordings.

```sh
uv run skysilent go --help
```

</details>

## How it works

**“Change this chart to a bar chart.”** One reader guessed “change this chart to park chart.” The other guessed “change hands dot to bar chart.”

<p align="center">
  <a href="https://www.skysilent.app/replays/18-direct.mp4"><img src="assets/readme/excel.gif" width="600" alt="Fast Direct replay. Skydive selects an Excel line chart, opens Change Chart Type and replaces it with horizontal bars."></a>
  <br>
  <sub>Command 18 · Fast Direct · Excel · 4× replay · <a href="https://www.skysilent.app/replays/18-direct.mp4">Watch at original speed</a></sub>
</p>

One got “this chart” right. The other got “bar chart” right. With the spreadsheet on screen, Skydive put the two together and changed the chart.

- **On the Mac**, MediaPipe locates your mouth. The readers process 25 crops per second. Calibration trains small LoRA adapters for your face and leaves the original weights unchanged.
- **In Direct mode**, SkySilent enters the guesses as one line through macOS Accessibility. Skydive can use the screen to resolve ambiguous words.
- **In Astra mode**, Astra gets the text guesses and a fixed instruction. It reconstructs the sentence without seeing your screen.

[Explore the “Click Bluetooth” example](https://www.skysilent.app/#architecture) to see how both routes recovered a command that none of the 15 guesses matched.

## Benchmarks

### Did the computer do the right thing?

**Fast Direct completed 45 of 50 commands (90%).** Of those, 43 produced the exact requested result. Typing the reference commands into Skydive completed 49 of 50. All 50 recordings came from one speaker.

<p align="center">
  <a href="https://www.skysilent.app/#computer-use">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/readme/tasks-dark.svg">
      <img src="assets/readme/tasks-light.svg" alt="Task success and strict success across eight inputs. Fast Direct scored 90% and 86%, Fast + Astra 82% and 78%, and keyboard input 98% on both." width="880">
    </picture>
  </a>
</p>

**Task success** means Skydive acted on the right object and preserved the intended meaning. **Strict success** also requires exact wording. The difference between the two SkySilent modes was inconclusive in this sample.

[Compare the command replays](https://www.skysilent.app/#computer-use) · [See all 50 results](https://www.skysilent.app/#results) · [Read the study](results/report.pdf)

<details>
<summary>How the computer-use test was scored</summary>

The test included 17 commands held out during development, 12 free-form requests and 21 short commands. Each run started with an empty Skydive task history. Identical inputs shared a run, giving 228 distinct executions across eight methods. Four withheld inputs counted as misses.

The strict rule was set before testing. The task success measure was added after judging 18 commands and then applied to all 50 across all methods. The bars show 95% confidence intervals for task success. On 17 shared tasks, Fast Direct took a median of 8.7 seconds from the last lip movement to task completion.

</details>

### How accurately did it read the words?

After calibration on 120 sentences, **Fast + Astra reached 93.3% word accuracy** on 40 new sentences recorded silently in a café. It got 29 sentences exactly right, with a median of **1.94 seconds** from key release to finished text. With no speaker calibration, **Heavy + Astra reached 81.6%**.

<p align="center">
  <a href="https://www.skysilent.app/#accuracy">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/readme/speech-dark.svg">
      <img src="assets/readme/speech-light.svg" width="880" alt="Word accuracy versus seconds per word for 19 settings. Fast + Astra reached 93.3% at 0.283 seconds per word. Heavy + Astra reached 92.2% calibrated and 81.6% zero-shot.">
    </picture>
  </a>
</p>

Higher is more accurate. Further left is faster. The plot includes systems that return text. Direct timings stop when the guesses reach Skydive, before it interprets them.

<details>
<summary><strong>Calibration, other speakers and reproducible results</strong></summary>

The same speaker recorded all 40 test sentences separately from calibration. Word accuracy is one minus the word error rate. In the Fast + Astra run, four requests fell back to a local guess when the network failed. Those results are included.

| Readers with Astra | Calibration prompts | Word accuracy | Exact sentences |
| --- | ---: | ---: | ---: |
| FLARE alone | 0 | 67.4% | 17/40 |
| Heavy | 0 | 81.6% | 23/40 |
| Heavy | 40 | 90.8% | 28/40 |
| Heavy | 120 | 92.6% | 29/40 |
| Heavy, earlier search start | 120 | 92.2% | 28/40 |
| Fast | 120 | 93.3% | 29/40 |

The scatter plot uses the earlier search start for calibrated Heavy. That run took a median of 2.77 seconds per sentence. The separate Direct transcription runs are provisional because Skydive may have remembered earlier requests.

On [238 public recordings from two other speakers](https://huggingface.co/datasets/eschmechel/stormhacks-lipread-recordings), Heavy + Astra improved from 82.9% to 96.3% word accuracy after calibration. Exact matches rose from 168 to 203. These were everyday sentences with slightly exaggerated lip movements. This test measured transcription only.

Recount the six café runs from [the saved text and timings](results/README.md) with Python 3. No models, video or API key are needed.

```sh
python3 results/recount.py
```

The [report](results/report.pdf) includes the full comparisons. The repository contains only the six text runs above. The speaker’s test videos and the other speakers’ individual results stay unpublished.

</details>

## Privacy

SkySilent uses **Camera** for lip movement and **Accessibility** for keyboard shortcuts and text entry. It doesn’t request Microphone, Screen Recording or Full Disk Access.

| Data | Where it goes |
| --- | --- |
| Live camera frames | Processed in memory on your Mac and discarded after each take. The camera stays active while the bar runs. |
| Calibration recordings | Videos of your face and cropped images of your face and mouth stay in `data/takes/`. |
| Personalized readers | Stored locally in `data/tuned/`. |
| Text guesses | Direct sends them to Skydive. Astra modes, including dry runs, send them to `api.openai.com` with a fixed instruction. |
| Transcript history | `data/live/bar.log` records text, guesses, timing and delivery status in plain text. You can delete it at any time. |

SkySilent has no telemetry. Git ignores `data/` and `.env`. Skydive handles its own screen access and sends requests to OpenAI under your account settings. Anything typed into another app is subject to that app’s behavior.

## FAQ

**How reliable is it?** Short commands and exact dictation can be tricky. In one test, “plan for the spring trip” came out as “plan for the spring ship.” Try a [preview or confirmation](#launchers) when the wording matters. The main tests used one speaker on an M4 MacBook Air running macOS 26.

**What if I move to another room?** Run [Calibrate.command](Calibrate.command) in the new lighting. The bar uses the newest complete session. If you see `come closer`, move closer until your face is at least 200 pixels wide. [Calibrate-More.command](Calibrate-More.command) adds 80 optional prompts in about eight minutes.

**The bar doesn’t respond.** In **System Settings → Privacy & Security**, check Camera and Accessibility for the app you launch from, usually Terminal. Quit it completely and reopen it. Check whether Terminal’s Secure Keyboard Entry is hiding key presses. The first detected key prints `The keyboard is heard.`

**macOS won’t open the launcher.** If you downloaded a ZIP, try cloning the repository with Git. If Terminal reports that Git is missing, run `xcode-select --install` first.

**Skydive doesn’t understand the guesses.** Run `uv run skysilent instructions | pbcopy` and paste into Skydive’s Custom instructions again. The integration relies on the names of Skydive’s controls and can break if they change.

**BRAVEn failed to download.** Its host sometimes limits downloads. You can use either Fast launcher once the other weights are installed. Rerun `./setup.sh` later for the three-reader modes.

## Source and license

[Recorder](skysilent/record.py) · [Reader configurations](skysilent/versions.py) · [Text reconstruction](skysilent/combine.py) · [Floating bar](skysilent/bar.py) · [Skydive integration](skysilent/adapters/skydive.py) · [Custom model icons](skysilent/logos/README.md)

SkySilent’s code is [MIT licensed](LICENSE). The [model weights](THIRD_PARTY_NOTICES.md) are downloaded separately and restricted to **non-commercial use**.

Built by [Heath Sun](https://x.com/1HeathSun). SkySilent is an independent project with no affiliation, endorsement or sponsorship from OpenAI.
