"""Run the whole WLK streaming benchmark suite on this Mac, unattended.

Reads the runs from wlk_suite_runs.txt and runs each one through
wlk_stream_bench.py in its own process, in order. Before starting it checks the
machine and the data, and asks for the charger if the Mac is on battery. While
it runs it keeps the Mac awake, logs every run, and records progress, so
running the same command again resumes where it stopped. A run during which
the Mac slept or failed is retried once at the end. Finally it plots the
comparison and zips the results folder into the one file to send back.

From the repo root:

    .venv-bench/bin/python benchmarks/lang_support/run_wlk_suite.py
    .venv-bench/bin/python benchmarks/lang_support/run_wlk_suite.py --dry-run

Results go to results/wlk_streaming/<chip>/ (e.g. Apple_M4_Pro), or --label.
"""
import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS_FILE = HERE / "wlk_suite_runs.txt"
RESULTS_ROOT = HERE / "results" / "wlk_streaming"
BENCH = HERE / "wlk_stream_bench.py"
COMPARE = HERE / "wlk_compare.py"
LOCK = REPO / "mac" / "requirements.lock"
PYTHONPATH = os.pathsep.join([str(HERE), str(REPO / "src")])

# Packages whose versions decide the results, pinned by the Mac lock file
PINNED = ("whisperlivekit", "mlx", "mlx-whisper", "torch", "onnxruntime",
          "faster-whisper", "ctranslate2", "transformers")
# Models of about 9 GB are downloaded on first use, plus margin
MIN_FREE_GB = 15
# Wall time minus awake time above this during a run means the Mac slept
SLEEP_TOLERANCE_SEC = 30
POWER_POLL_SEC = 5
# WLK and model loaders log every step; the console shows the rest, the log
# file keeps everything
QUIET = re.compile(r"^(INFO|DEBUG):|Warning|warnings.warn")


# ---- the run list -----------------------------------------------------------

def read_runs(path):
    """Return the runs as (key, language, mode, model, options) in file order.

    The key is the line with its spacing normalized, so editing alignment in
    the file doesn't lose a run's progress.
    """
    runs = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        text = line.split("#", 1)[0].strip()
        if not text:
            continue
        language, mode, model, *options = shlex.split(text)
        if mode not in ("full-file", "wlk", "chunked"):
            raise SystemExit(f"{path}:{number}: unknown mode {mode!r}")
        runs.append((" ".join([language, mode, model, *options]), language,
                     mode, model, options))
    return runs


def command_for(language, mode, model, options, results_dir):
    command = [sys.executable, str(BENCH), "--language", language,
               "--results-dir", str(results_dir), *options, model]
    if mode == "full-file":
        command.insert(2, "--full-file")
    elif mode == "chunked":
        command.insert(2, "--chunked")
    return command


def option(options, name):
    """Every value of a repeatable option in a run's options."""
    return [options[i + 1] for i, value in enumerate(options[:-1])
            if value == name]


# ---- the machine ------------------------------------------------------------

def run_text(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True,
                              timeout=60).stdout
    except Exception:
        return ""


def on_ac_power():
    return "'AC Power'" in run_text("pmset", "-g", "batt")


def low_power_mode():
    match = re.search(r"lowpowermode\s+(\d)", run_text("pmset", "-g"))
    return bool(match and match.group(1) == "1")


def wait_for_power():
    """Ask for the charger and wait until the Mac is on AC power."""
    if on_ac_power():
        return
    print("\nThis Mac is running on battery. Please plug in the charger:"
          "\nbattery power changes the timings and the suite runs for hours."
          "\nWaiting for AC power (Ctrl-C to stop)...", flush=True)
    while not on_ac_power():
        time.sleep(POWER_POLL_SEC)
    print("On AC power, continuing.\n", flush=True)


def gpu_cores():
    match = re.search(r"Total Number of Cores:\s*(\d+)",
                      run_text("system_profiler", "SPDisplaysDataType"))
    return int(match.group(1)) if match else None


def package_versions():
    versions = {}
    for name in PINNED:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def machine_record():
    """What the timings depend on, saved as machine.json."""
    sys.path.insert(0, str(REPO / "benchmarks" / "hw_benchmark"))
    from hwinfo import hardware_info

    record = hardware_info()
    record.update({
        "model": run_text("sysctl", "-n", "hw.model").strip(),
        "gpu_cores": gpu_cores(),
        "ac_power": on_ac_power(),
        "low_power_mode": low_power_mode(),
        "python": platform.python_version(),
        "packages": package_versions(),
        "git_commit": run_text("git", "-C", str(REPO), "rev-parse",
                               "HEAD").strip(),
        "git_branch": run_text("git", "-C", str(REPO), "rev-parse",
                               "--abbrev-ref", "HEAD").strip(),
        # Tracked files edited since the commit, so the commit alone doesn't
        # describe the code that ran
        "git_dirty": bool(run_text("git", "-C", str(REPO), "status",
                                   "--porcelain", "--untracked-files=no")
                          .strip()),
    })
    return record


def default_label():
    chip = run_text("sysctl", "-n", "machdep.cpu.brand_string").strip()
    return re.sub(r"[^A-Za-z0-9]+", "_", chip).strip("_") or "unknown_mac"


def hf_cache():
    from huggingface_hub import constants
    return Path(constants.HF_HUB_CACHE)


def folder_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total / 1024 ** 2


# ---- checks before anything runs --------------------------------------------

def locked_versions():
    pins = {}
    for line in LOCK.read_text().splitlines():
        match = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)", line)
        if match:
            pins[match.group(1).lower()] = match.group(2)
    return pins


def check_machine(problems):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        problems.append("This suite needs a Mac with Apple silicon "
                        f"(found {platform.system()} {platform.machine()}).")
    if low_power_mode():
        problems.append("Low Power Mode is on; it slows the chip. Turn it off "
                        "in System Settings > Battery, then run again.")
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            problems.append(f"{tool} not found. Install it with: "
                            "brew install ffmpeg")
    cache = hf_cache()
    existing = next(p for p in (cache, *cache.parents) if p.exists())
    free_gb = shutil.disk_usage(existing).free / 1024 ** 3
    if free_gb < MIN_FREE_GB:
        problems.append(f"Only {free_gb:.0f} GB free on the disk holding "
                        f"{cache}; the models need about {MIN_FREE_GB} GB.")


def check_packages(problems):
    pins = locked_versions()
    for name, version in package_versions().items():
        pinned = pins.get(name.lower())
        if version is None:
            problems.append(f"Package {name} is not installed in this Python "
                            f"({sys.executable}); see the setup instructions.")
        elif pinned and version != pinned:
            problems.append(f"Package {name} is {version}, the lock file "
                            f"pins {pinned}; see the setup instructions.")


def dataset_of(language, options):
    return language, tuple(option(options, "--recording-set")) or None


def check_data(runs, problems):
    """Load every dataset the runs use, so a missing file fails now.

    Returns each dataset's shortest clip, which --smoke runs.
    """
    from dataset_io import clip_duration, load_samples

    shortest = {}
    needed = sorted({dataset_of(language, options)
                     for _, language, _, _, options in runs},
                    key=lambda d: (d[0], d[1] or ()))
    for language, sets in needed:
        try:
            samples = load_samples(language,
                                   recording_sets=list(sets) if sets else None)
        except Exception as exc:
            problems.append(f"Data for {language}: {exc}")
            continue
        unreadable = [s.audio_path.name for s in samples
                      if clip_duration(s.audio_path) is None]
        if unreadable:
            problems.append(f"ffprobe can't read {language} audio: "
                            f"{unreadable}")
        else:
            durations = {s.case_id: clip_duration(s.audio_path)
                         for s in samples}
            shortest[language, sets] = min(durations, key=durations.get)
            print(f"  data {language:6} {len(samples):3} clips, "
                  f"{sum(durations.values()) / 60:.1f} min"
                  + (f"  {list(sets)}" if sets else ""))
    return shortest


def check_gated_model(runs, problems):
    """indic-conformer is gated: its terms must be accepted on Hugging Face."""
    if not any(model == "indic-conformer" for _, _, _, model, _ in runs):
        return
    from huggingface_hub import auth_check, snapshot_download
    from coda.dialogue.indic_conformer import MODEL_ID, MODEL_REVISION

    try:
        snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                          local_files_only=True)
        return  # already downloaded
    except Exception:
        pass
    try:
        auth_check(MODEL_ID, token=os.environ.get("HF_TOKEN") or None)
    except Exception as exc:
        problems.append(
            f"No access to the gated model {MODEL_ID} ({type(exc).__name__})."
            f"\n    1. Sign in at https://huggingface.co/{MODEL_ID} and accept "
            "its terms.\n    2. Log in here with: .venv-bench/bin/hf auth "
            "login\n       (or set HF_TOKEN to a token with read access).")


def preflight(runs):
    print("Checking this Mac and the data...", flush=True)
    problems = []
    check_machine(problems)
    check_packages(problems)
    shortest = check_data(runs, problems)
    check_gated_model(runs, problems)
    return problems, shortest


# ---- running ----------------------------------------------------------------

def load_state(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save_state(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(path)


def log_name(index, language, mode, model, options):
    parts = [f"{index:02d}", language, mode, model,
             *[value.lstrip("-") for value in options]]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(parts)) + ".log"


def outputs_since(results_dir, language, started):
    """Result files of a language written since a run started."""
    folder = results_dir / language
    return [p for p in folder.glob("transcripts_*.json")
            if p.stat().st_mtime >= started] if folder.exists() else []


def empty_results(results_dir, language, started):
    """Result files written since a run started in which no clip has text.

    A transcriber that fails per chunk or per clip can log the error, return
    "" and still exit 0 (the app's chunked backend does), so a clean exit
    alone doesn't show that anything was transcribed.
    """
    folder = results_dir / language
    if not folder.exists():
        return []
    empty = []
    for path in [*folder.glob("transcripts_*.json"),
                 *folder.glob("partial/transcripts_*.json")]:
        if path.stat().st_mtime < started:
            continue
        clips = [clip for clip in json.loads(path.read_text()).get("clips", [])
                 if not clip.get("excluded")]
        if clips and not any(clip.get("hyp", "").strip() for clip in clips):
            empty.append(str(path.relative_to(results_dir)))
    return empty


def execute(index, total, run, results_dir, state, state_path):
    """Run one line; record done, failed or slept in the state."""
    key, language, mode, model, options = run
    wait_for_power()
    log_path = results_dir / "logs" / log_name(index, language, mode, model,
                                               options)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = command_for(language, mode, model, options, results_dir)
    env = dict(os.environ, PYTHONPATH=PYTHONPATH)
    print(f"\n[{index}/{total}] {key}", flush=True)

    cache_before = folder_mb(hf_cache())
    power_before = on_ac_power()
    wall_started = time.time()
    awake_started = time.clock_gettime(time.CLOCK_UPTIME_RAW)
    entry = {"status": "running", "log": str(log_path.relative_to(results_dir)),
             "started": datetime.datetime.now().isoformat(timespec="seconds")}
    state[key] = entry
    save_state(state_path, state)

    with log_path.open("w") as log, subprocess.Popen(
            command, cwd=REPO, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1) as child:
        log.write("$ " + shlex.join(command) + "\n")
        for line in child.stdout:
            log.write(line)
            log.flush()
            if not QUIET.search(line):
                print(line, end="", flush=True)
    returncode = child.returncode

    wall = time.time() - wall_started
    awake = time.clock_gettime(time.CLOCK_UPTIME_RAW) - awake_started
    slept = max(0.0, wall - awake)
    entry.update({
        "ended": datetime.datetime.now().isoformat(timespec="seconds"),
        "returncode": returncode,
        "wall_sec": round(wall, 1),
        "slept_sec": round(slept, 1),
        "ac_power_before": power_before,
        "ac_power_after": on_ac_power(),
        # Above zero, the run downloaded models and its load time includes it
        "downloaded_mb": round(max(0.0, folder_mb(hf_cache())
                                   - cache_before), 1),
    })
    empty = [] if returncode else empty_results(results_dir, language,
                                                wall_started)
    if returncode:
        entry["status"] = "failed"
    elif empty:
        entry["status"] = "failed"
        entry["empty_transcripts"] = empty
        print(f"No text in any clip of: {', '.join(empty)}", flush=True)
    elif slept > SLEEP_TOLERANCE_SEC:
        # A sleep mid-stream shows up as latency, so the result is set aside
        entry["status"] = "slept"
        aside = results_dir / "slept" / language
        aside.mkdir(parents=True, exist_ok=True)
        moved = []
        for path in outputs_since(results_dir, language, wall_started):
            target = aside / f"{path.stem}_{int(wall_started)}{path.suffix}"
            path.replace(target)
            moved.append(str(target.relative_to(results_dir)))
        entry["set_aside"] = moved
    else:
        entry["status"] = "done"
    save_state(state_path, state)
    print(f"[{index}/{total}] {entry['status']} in {wall / 60:.1f} min"
          + (f" (slept {slept / 60:.1f} min, will retry)"
             if entry["status"] == "slept" else "")
          + (f", downloaded {entry['downloaded_mb']:.0f} MB"
             if entry["downloaded_mb"] > 1 else ""), flush=True)
    return entry["status"]


def keep_awake():
    """Keep the Mac from sleeping while this process lives (AC power)."""
    return subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])


def finish(results_dir, label, state, runs):
    """Plot the comparison and zip the results folder."""
    print("\nPlotting the comparison...", flush=True)
    subprocess.run([sys.executable, str(COMPARE), "--results-dir",
                    str(results_dir)], cwd=REPO,
                   env=dict(os.environ, PYTHONPATH=PYTHONPATH))
    machine_path = results_dir / "machine.json"
    machine = json.loads(machine_path.read_text())
    machine["suite_ended"] = datetime.datetime.now().isoformat(
        timespec="seconds")
    machine_path.write_text(json.dumps(machine, indent=2) + "\n")
    stamp = datetime.date.today().isoformat()
    archive = shutil.make_archive(str(RESULTS_ROOT / f"{label}_{stamp}"),
                                  "zip", root_dir=RESULTS_ROOT,
                                  base_dir=label)
    not_done = [key for key, *_ in runs
                if state.get(key, {}).get("status") != "done"]
    print("\n" + "=" * 70)
    if not_done:
        print(f"{len(not_done)} run(s) did not finish:")
        for key in not_done:
            entry = state.get(key, {})
            print(f"  {entry.get('status', 'not run'):8} {key}  "
                  f"(log: {entry.get('log', '-')})")
        print("Run the same command again to retry them.")
    else:
        print(f"All {len(runs)} runs finished.")
    print(f"\nPlease send back this file:\n  {archive}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=RUNS_FILE,
                        help="run list (default: wlk_suite_runs.txt)")
    parser.add_argument("--language", action="append", dest="languages",
                        help="run only this language (repeatable)")
    parser.add_argument("--label", default=None,
                        help="results folder name (default: this Mac's chip, "
                             "e.g. Apple_M4_Pro)")
    parser.add_argument("--dry-run", action="store_true",
                        help="check the machine and data, list the runs and "
                             "their progress, and run nothing")
    parser.add_argument("--smoke", action="store_true",
                        help="run every line except the WLK 'ours' repeats on "
                             "each language's shortest clip only, into "
                             "<label>_smoke: downloads and loads every model "
                             "(about an hour with downloads), to find "
                             "problems before the real run")
    args = parser.parse_args()

    os.chdir(REPO)
    sys.path[:0] = [str(HERE), str(REPO / "src")]
    runs = read_runs(args.runs)
    if args.languages:
        runs = [run for run in runs if run[1] in args.languages]
        if not runs:
            raise SystemExit(f"No runs for {args.languages} in {args.runs}")
    label = (args.label or default_label()) + ("_smoke" if args.smoke else "")
    results_dir = RESULTS_ROOT / label
    state_path = results_dir / "suite_state.json"
    state = load_state(state_path)

    problems, shortest = preflight(runs)
    if args.smoke:
        # Same keys as the real runs, in their own folder; a dataset whose
        # check failed is already reported above. Runs with our WLK settings
        # load the same model through the same code as the upstream ones, with
        # two numbers changed, so they are left out.
        runs = [(key, language, mode, model, options
                 + ["--case", shortest[dataset_of(language, options)]])
                for key, language, mode, model, options in runs
                if dataset_of(language, options) in shortest
                and option(options, "--wlk-settings") != ["ours"]]
    if problems:
        print("\nPlease fix these first:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        if not args.dry_run:
            return 1

    pending = [run for run in runs
               if state.get(run[0], {}).get("status") != "done"]
    print(f"\nResults folder: {results_dir}")
    print(f"{len(runs) - len(pending)} of {len(runs)} runs already done, "
          f"{len(pending)} to run.")
    if args.dry_run:
        for index, (key, *_) in enumerate(runs, 1):
            print(f"  {index:2}. {state.get(key, {}).get('status', '-'):8} "
                  f"{key}")
        return 0 if not problems else 1

    wait_for_power()
    results_dir.mkdir(parents=True, exist_ok=True)
    machine_path = results_dir / "machine.json"
    machine = json.loads(machine_path.read_text()) \
        if machine_path.exists() else {}
    if not machine:
        machine = machine_record()
        machine["suite_started"] = datetime.datetime.now().isoformat(
            timespec="seconds")
    # A resumed suite records each session's machine state
    machine.setdefault("sessions", []).append(
        {"started": datetime.datetime.now().isoformat(timespec="seconds"),
         "ac_power": on_ac_power(), "low_power_mode": low_power_mode(),
         "packages": package_versions()})
    machine_path.write_text(json.dumps(machine, indent=2) + "\n")

    awake = keep_awake()
    index_of = {run[0]: index for index, run in enumerate(runs, 1)}
    try:
        # First every pending run in order, then one retry of any run that
        # failed or during which the Mac slept
        for attempt in (1, 2):
            todo = [run for run in runs
                    if state.get(run[0], {}).get("status") != "done"]
            if attempt == 2 and todo:
                print(f"\nRetrying {len(todo)} run(s) once...", flush=True)
            for run in todo:
                execute(index_of[run[0]], len(runs), run, results_dir, state,
                        state_path)
    except KeyboardInterrupt:
        for entry in state.values():
            if entry.get("status") == "running":
                entry["status"] = "interrupted"
        save_state(state_path, state)
        print("\nStopped. Run the same command again to resume.",
              file=sys.stderr)
        return 130
    finally:
        awake.terminate()
    if args.smoke:
        report_smoke(state, runs)
    else:
        finish(results_dir, label, state, runs)
    return 0


def report_smoke(state, runs):
    """List what failed; one clip per run is a check, not a result."""
    failed = [key for key, *_ in runs
              if state.get(key, {}).get("status") != "done"]
    print("\n" + "=" * 70)
    if failed:
        print(f"Smoke run: {len(failed)} of {len(runs)} run(s) failed:")
        for key in failed:
            print(f"  {key}  (log: {state.get(key, {}).get('log', '-')})")
    else:
        print(f"Smoke run: all {len(runs)} runs downloaded, loaded and "
              "transcribed a clip.")
    print("=" * 70)


if __name__ == "__main__":
    sys.exit(main())
