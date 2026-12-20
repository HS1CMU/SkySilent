# The runs behind the README's numbers

Each file in `runs/` is one pass over the same 40 takes: the author mouthing 40 sentences without sound, in a café,
none of them in the calibration. A file holds text and timings only, no picture and no sound. For every take:

- `ref`: the sentence that was meant to be said
- `guesses`: each lip reader's five best guesses, best first
- `text`: the sentence GPT-6.3 Astra made of them
- `total_s` and its parts: seconds from letting go of the key to the finished sentence

| File | Lip readers | Tuned on | README row |
| --- | --- | --- | --- |
| `free2_three_here_more.json` | Auto-AVSR, FLARE, BRAVEn | 120 of the author's sentences (12 minutes) | 93% of words, 29 of 40 |
| `free2_three_here.json` | the same three | 40 sentences (4 minutes) | 91%, 28 of 40 |
| `free2_three_untuned.json` | the same three, public weights | nothing | 82%, 23 of 40 |
| `free2_single_flare.json` | FLARE alone, public weights | nothing | 67%, 17 of 40 |
| `free2_fast.json` | Auto-AVSR, FLARE (`--fast`) | 120 sentences | 93%, 29 of 40, median 1.9 s |
| `free2_three_sooner.json` | the three, after the searches were made to start sooner | 120 sentences | median 2.8 s (92%, 28 of 40) |

Count them again, with no model, video or key:

```sh
python3 results/recount.py
```

[report.pdf](report.pdf) is the full write-up, 16 pages: these runs beside 22 ways of reading the same 40 takes, speed
against accuracy, the two other speakers, what other projects report about themselves, and 50 commands carried out by
the real Skydive. It was written against the development version; of the runs it counts, only the six above are in
this repository. Its rows for the Direct modes carry a caution that they have yet to be measured again.

What is not here. The videos of the 40 takes: they show a face. The runs behind the two other people's rows: those
recordings come from a public set that carries no license, so nothing derived from them is republished. In
`free2_fast.json` the network was down for part of the run and four takes got one reader's first guess in place of
GPT's sentence (its `note` says so); the numbers are as it ran.
