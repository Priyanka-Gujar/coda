# Running the speech recognition benchmark on your Mac

Thank you for running this. It measures how accurately and how quickly
CODA's speech recognition models transcribe recordings in Brazilian
Portuguese, Bengali, Tsonga, Zulu and Sesotho on your Mac. We'll use the
results to choose models for laptops like yours.

The benchmark runs by itself. You set it up (about 20–30 minutes), start it,
and leave the Mac alone for **about 5–7 hours**. At the end it creates one zip
file for you to send back.

## What you need

- A Mac with Apple silicon (M1 or newer). Check under  > About This Mac.
- About 15 GB of free disk space.
- The charger. The benchmark only runs on mains power.
- An internet connection. About 9 GB of models download the first time.
- A free [Hugging Face](https://huggingface.co/join) account.
- The audio file we sent you, `wlk_bench_audio.zip`.

Every command below is typed in **Terminal** (Applications > Utilities >
Terminal). Paste one block at a time and press Return.

## 1. Install the tools

Skip any you already have.

1. **Homebrew**: follow the one-line install at <https://brew.sh>. When it
   finishes, run the two `echo`/`eval` lines it prints under "Next steps".
2. **ffmpeg**, which reads the audio files:
   ```bash
   brew install ffmpeg
   ```
3. **uv**, which installs Python and the packages:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Then close Terminal and open a new window.

## 2. Get the code and the audio

```bash
cd ~
git clone https://github.com/Priyanka-Gujar/coda.git coda-benchmark
cd coda-benchmark
git checkout wlk-streaming-benchmark
```

If your Mac asks to install the "command line developer tools", accept,
wait for the installation to finish, then run the block again.

Then unpack the audio. This assumes the zip is in your Downloads folder:

```bash
unzip ~/Downloads/wlk_bench_audio.zip -d benchmarks/lang_support
```

## 3. Give the benchmark access to the Bengali model

The Bengali model is free, but you must accept its terms first.

1. Sign in to Hugging Face. Open
   <https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual> and
   accept the terms on that page.
2. Create a token at <https://huggingface.co/settings/tokens>: click
   "Create new token", choose "Read", then create it and copy it.

You'll paste the token in step 4, after setup has installed the login tool.

## 4. Set up

```bash
benchmarks/lang_support/setup_wlk_bench.sh
```

This takes a few minutes. Then log in to Hugging Face, and paste the token
when asked. You can answer "n" to the git credential question.

```bash
.venv-bench/bin/hf auth login
```

Run the setup once more to confirm everything is ready:

```bash
benchmarks/lang_support/setup_wlk_bench.sh
```

It should end with **"Setup complete"** and a list of 47 runs. If it says
"Please fix these first", each line says what to do. Fix them and run it
again.

## 5. Run the benchmark

Before you start:

- **Plug in the charger.** If it isn't plugged in, the benchmark waits for
  it.
- **Keep the lid open**, and don't let the Mac sleep. The benchmark keeps it
  awake while it's plugged in, but closing the lid still puts it to sleep.
- **Turn off Low Power Mode** (System Settings > Battery).
- **Quit other apps, and don't use the Mac while it runs.** Other work slows
  the benchmark down and makes the timings wrong.

Then start it:

```bash
.venv-bench/bin/python benchmarks/lang_support/run_wlk_suite.py
```

The screen shows each run as it goes, like `[12/47] zu full-file ...`, with
its results. A run where the models are downloaded for the first time takes
longer. That's expected.

### If it stops

If you press Ctrl-C, the Mac restarts, or Terminal closes, **run the same
command again**. It skips the runs that already finished and carries on. To
see the progress without running anything:

```bash
.venv-bench/bin/python benchmarks/lang_support/run_wlk_suite.py --dry-run
```

If a run fails, the benchmark carries on with the next one. It retries the
failed runs once at the end, and lists any that still failed. Failures are
recorded in the results, so please send them back as they are.

## 6. Send the results back

When it finishes, the last lines show a path like:

```
Please send back this file:
  .../benchmarks/lang_support/results/wlk_streaming/Apple_M3_Pro_2026-12-01.zip
```

Please send us that zip file. It contains the transcripts, the timings, logs
and a description of your Mac's hardware (chip, memory, macOS version). The
logs include file paths, which show your Mac user name. Nothing else
personal is included.

## After you're done

The benchmark leaves the following on your Mac. Delete them whenever you
like:

- the `coda-benchmark` folder
- the downloaded models, in `~/.cache/huggingface` (about 9 GB)

Questions: Priyanka Gujar, p.gujar@northeastern.edu.
