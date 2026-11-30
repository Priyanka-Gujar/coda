"""Stream the language-support clips through the whisper-livekit backend.

Each clip is fed to the app's WhisperLiveKitTranscriber engine at real-time
speed, as the browser would send it. Feeding a file faster than real time
starves WLK and gives misleading WER. The committed text is scored with the
same normalization as the full-file benchmark (run_benchmark.score), and the
latency from speech to committed text is recorded.

WLK fixes the language and model when its engine is built, and the engine is a
process-wide singleton, so every (language, model) pair runs in its own child
process configured through CODA_DIALOGUE__* environment variables.

With --chunked, the same paced audio goes through the app's chunked path
instead (ChunkedTranscriber.stream: fixed DEFAULT_CHUNK_DURATION-second chunks,
each transcribed once), for the live fallback where WLK can't keep up. As in
the app, chunked backends get no pause silence, so a final piece shorter than
one chunk is never transcribed.

Each WLK run names its Whisper backend (--wlk-backend), WLK settings variant
(--wlk-settings: WLK's own defaults, or ours) and, for the CTC models, torch
device (--device). They are set for that run only, never in the app's settings,
and every run sets them explicitly so a site profile selected through .env
can't change them.

Results go to results/wlk_streaming/<language>/transcripts_<engine>.json, in
run_benchmark's format, so plot_engines.py --results_dir can read them. The
engine name carries the variant, so variants never overwrite each other:
wlk-<model>-<fw|mlx>-<settings> for Whisper, wlk-<model>-<device>-<settings>
for a CTC model, and chunked-<model>.

From the repo root, keeping the Mac awake (sleep distorts WLK's timing):

    PYTHONPATH="$PYTHONPATH:benchmarks/lang_support:src" caffeinate -i \
        python benchmarks/lang_support/wlk_stream_bench.py --language pt_br \
        --wlk-backend mlx-whisper --wlk-settings upstream large-v3-turbo
    # a CTC model on the Apple GPU
    PYTHONPATH="$PYTHONPATH:benchmarks/lang_support:src" caffeinate -i \
        python benchmarks/lang_support/wlk_stream_bench.py --language zu \
        --device mps w2v-bert-zulu
    # Bengali recording set 1 only (indic-conformer runs on ONNX, so cpu)
    PYTHONPATH="$PYTHONPATH:benchmarks/lang_support:src" caffeinate -i \
        python benchmarks/lang_support/wlk_stream_bench.py --language bn \
        --recording-set set1 indic-conformer
    # same-model full-file baseline
    PYTHONPATH="$PYTHONPATH:benchmarks/lang_support:src" caffeinate -i \
        python benchmarks/lang_support/wlk_stream_bench.py --language pt_br \
        --full-file mlx-whisper-large-v3-turbo
"""
import argparse
import asyncio
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from dataset_io import load_samples
from engines import SAMPLE_RATE, load_audio
from reporting import hardware
from run_benchmark import label, load_adapter, score, summary

# Dataset tag to the dialogue.language code the app is configured with
APP_LANGUAGES = {"bn": "bn", "pt_br": "pt", "ts": "ts", "zu": "zu", "st": "st"}

BYTES_PER_SEC = SAMPLE_RATE * 2  # s16le mono
# The browser sends one ScriptProcessor buffer per WebSocket message:
# createScriptProcessor(4096, 1, 1) at 16 kHz in
# src/coda/app/templates/index.html, i.e. 256 ms of audio per block
BLOCK_SAMPLES = 4096
# Silence the server feeds at pause so WLK commits what is left in its buffer
TAIL_SILENCE_SEC = 1.0

# Everything this study writes: full-file baselines and WLK runs side by side,
# as transcripts_<engine>.json, so reporting.load_results and plot_engines can
# read a language's directory directly
RESULTS = Path(__file__).parent / "results" / "wlk_streaming"

# --chunked: model name -> (transcriber backend, its model). Anything not listed
# runs on the faster-whisper backend, which also loads the app's fine-tunes.
CHUNKED_BACKENDS = {"indic-conformer": ("indic-conformer", "ctc")}

# --wlk-settings: TranscriptionEngine arguments of each variant. upstream keeps
# WLK's defaults (confidence_validation False, buffer_trimming_sec 15), as the
# app does; ours is what this study first ran with.
WLK_SETTINGS = {"upstream": {},
                "ours": {"confidence_validation": True,
                         "buffer_trimming_sec": 8.0}}
# --wlk-backend to its tag in the engine name
WLK_BACKENDS = {"faster-whisper": "fw", "mlx-whisper": "mlx"}


def chunked_backend(model):
    return CHUNKED_BACKENDS.get(model, ("faster-whisper", model))


def to_pcm(audio):
    """Float32 samples to s16le bytes, scaled rather than truncated."""
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def raw_lines(response):
    """Return the response's text lines as Segment objects, in to_dict order.

    to_dict() keeps the lines with text (or speaker -2) and rounds their times
    to whole seconds. The raw Segments keep fractional end times, which latency
    needs, so they are aligned with the serialized lines by the same filter.
    """
    return [line for line in response.lines
            if line.text or line.speaker == -2]


async def stream_clip(engine, pcm, speed=1.0):
    """Stream one clip at `speed` x real time; return text, events and timing.

    Mirrors WhisperLiveKitTranscriber.stream() and reuses its
    _events_from_response, so the committed text is what the app would show.
    """
    from whisperlivekit import AudioProcessor
    from coda.dialogue.whisper_livekit import _events_from_response

    processor = AudioProcessor(transcription_engine=engine)
    processor.tokens_alignment._retention_seconds = math.inf
    results = await processor.create_tasks()

    block = BLOCK_SAMPLES * 2  # s16le
    audio = pcm + bytes(int(BYTES_PER_SEC * TAIL_SILENCE_SEC))
    started = time.monotonic()
    wall_started = time.time()

    async def feed():
        sent = 0
        for offset in range(0, len(audio), block):
            # Pace against the absolute start so sleep overshoot doesn't add up
            due = started + sent / BYTES_PER_SEC / speed
            delay = due - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            chunk = audio[offset:offset + block]
            await processor.process_audio(chunk)
            sent += len(chunk)
        await processor.process_audio(b"")

    feeder = asyncio.create_task(feed())
    state = {"emitted": {}, "preview": ""}
    events = []
    revisions = 0
    max_reported_lag = 0.0
    last_buffer = ""
    try:
        async for response in results:
            now = time.monotonic()
            msg = response.to_dict()
            lines = raw_lines(response)
            before = dict(state["emitted"])
            committed = [e for e in _events_from_response(msg, state)
                         if e.committed]
            changed = [i for i, line in enumerate(msg["lines"])
                       if (line.get("text") or "").strip()
                       and state["emitted"].get(line.get("start"))
                       != before.get(line.get("start"))]
            for i in changed:
                prev = before.get(msg["lines"][i].get("start"), "")
                if prev and not state["emitted"][msg["lines"][i]["start"]] \
                        .startswith(prev):
                    revisions += 1
            # One latency per changed line: when its new text appeared, against
            # when the speech it ends on was spoken (audio time / speed)
            line_ends = [lines[i].end for i in changed if i < len(lines)]
            for event, end in zip(committed, line_ends):
                spoken = end / speed
                events.append({"text": event.text,
                               "audio_end_sec": round(end, 2),
                               "emit_sec": round(now - started, 2),
                               "latency_sec": round(now - started - spoken, 2)})
            max_reported_lag = max(max_reported_lag, float(
                msg.get("remaining_time_transcription") or 0))
            last_buffer = (msg.get("buffer_transcription") or "").strip()
    finally:
        await feeder
        await processor.cleanup()
    return {
        "hyp": " ".join(e["text"] for e in events),
        "events": events,
        "revisions": revisions,
        "uncommitted_tail": last_buffer,
        "wall_sec": round(time.monotonic() - started, 2),
        "wall_started": wall_started,
        "max_reported_lag_sec": round(max_reported_lag, 2),
    }


async def stream_chunked(transcriber, pcm, language, speed=1.0):
    """Stream one clip through a ChunkedTranscriber at `speed` x real time.

    Uses the app's own ChunkedTranscriber.stream(), so chunking is exactly the
    app's. While a chunk is transcribed the loop doesn't read audio; blocks
    that fall due meanwhile are sent as soon as it reads again, as a socket
    queue would deliver them.
    """
    from coda.dialogue import DEFAULT_CHUNK_DURATION

    block = BLOCK_SAMPLES * 2  # s16le
    started = time.monotonic()

    async def audio():
        sent = 0
        for offset in range(0, len(pcm), block):
            due = started + sent / BYTES_PER_SEC / speed
            delay = due - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            chunk = pcm[offset:offset + block]
            yield chunk
            sent += len(chunk)

    events = []
    chunks = 0
    async for event in transcriber.stream(audio(), language=language):
        now = time.monotonic()
        chunks += 1
        # The k-th chunk ends k chunk lengths into the audio
        end = chunks * DEFAULT_CHUNK_DURATION
        if event.text.strip():
            events.append({"text": event.text.strip(),
                           "audio_end_sec": round(end, 2),
                           "emit_sec": round(now - started, 2),
                           "latency_sec": round(now - started - end / speed,
                                                2)})
    return {
        "hyp": " ".join(e["text"] for e in events),
        "events": events,
        "chunks": chunks,
        "wall_sec": round(time.monotonic() - started, 2),
    }


def latency_stats(events, audio_sec, speed):
    latencies = [e["latency_sec"] for e in events]
    if not latencies:
        return {}
    ordered = sorted(latencies)
    p90 = ordered[min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))]
    last_emit = max(e["emit_sec"] for e in events)
    return {"latency_median_sec": round(statistics.median(latencies), 2),
            "latency_p90_sec": round(p90, 2),
            "latency_max_sec": round(max(latencies), 2),
            # From the end of the speech to the last committed text
            "end_lag_sec": round(last_emit - audio_sec / speed, 2),
            "n_commits": len(latencies)}


def engine_details(transcriber):
    """Record what the engine actually runs with, for the results file."""
    # Read back from the built engine, not settings, to confirm WLK got them
    config = transcriber._engine.config
    details = {field: getattr(config, field) for field in
               ("backend", "backend_policy", "confidence_validation",
                "buffer_trimming", "buffer_trimming_sec", "min_chunk_size",
                "vac")}
    details["whisperlivekit"] = importlib.metadata.version("whisperlivekit")
    asr = getattr(transcriber._engine, "asr", None)
    ct2 = getattr(getattr(asr, "model", None), "model", None)
    for field in ("device", "compute_type"):
        if hasattr(ct2, field):
            details[field] = getattr(ct2, field)
    # A CTC model records the torch device it was put on
    if "device" not in details and hasattr(asr, "device"):
        details["device"] = str(asr.device)
    details["decode_language"] = getattr(asr, "original_language", None)
    return details


def chunked_details(transcriber, backend, model):
    """Record what the chunked backend actually runs with."""
    from coda.dialogue import DEFAULT_CHUNK_DURATION

    details = {"backend": backend, "model": model,
               "chunk_duration_sec": DEFAULT_CHUNK_DURATION}
    for field in ("device", "compute_type", "vad_filter", "decoding"):
        if hasattr(transcriber, field):
            details[field] = getattr(transcriber, field)
    return details


def apply_wlk_settings(variant):
    """Pass the variant's arguments to every TranscriptionEngine built.

    The app builds the engine with keyword arguments only, which WLK turns into
    its config, so adding them here reaches the Whisper and CTC backends alike
    without changing the app.
    """
    overrides = WLK_SETTINGS[variant]
    if not overrides:
        return
    from whisperlivekit.core import TranscriptionEngine

    original = TranscriptionEngine._do_init

    def _do_init(self, config=None, **kwargs):
        return original(self, config, **{**kwargs, **overrides})

    TranscriptionEngine._do_init = _do_init


def engine_name(model, speed, chunked, variant):
    """Name a run by everything that distinguishes it."""
    from coda.config import settings
    from coda.dialogue.whisper_livekit import CTC_MODELS

    if chunked:
        name = f"chunked-{model}"
    else:
        tag = settings.dialogue.device if model in CTC_MODELS \
            else WLK_BACKENDS[settings.dialogue.whisper_livekit.backend]
        name = f"wlk-{model}-{tag}-{variant}"
    return name + ("" if speed == 1.0 else f"-x{speed:g}")


def run_child(language, model, speed, cases=None, chunked=False,
              recording_sets=None, variant="upstream"):
    """Build the engine once, stream every clip, score, and write results."""
    from coda.config import settings
    from coda.dialogue import create_transcriber
    from coda.dialogue.whisper_livekit import WhisperLiveKitTranscriber

    adapter = load_adapter(language)
    samples = load_samples(language, recording_sets=recording_sets)
    if cases:
        unknown = set(cases) - {s.case_id for s in samples}
        if unknown:
            raise ValueError(f"Unknown cases {sorted(unknown)}")
        samples = [s for s in samples if s.case_id in cases]

    started = time.time()
    if chunked:
        backend, backend_model = chunked_backend(model)
        transcriber = create_transcriber(backend=backend, model=backend_model)
    else:
        apply_wlk_settings(variant)
        transcriber = WhisperLiveKitTranscriber.create(model=model)
    load_sec = round(time.time() - started, 1)
    details = chunked_details(transcriber, backend, backend_model) \
        if chunked else engine_details(transcriber)
    print(f"engine: {model} lang={settings.dialogue.language} "
          f"load={load_sec}s {details}", flush=True)

    clips = []
    for sample in samples:
        audio = load_audio(sample.audio_path)
        audio_sec = len(audio) / SAMPLE_RATE
        if chunked:
            result = asyncio.run(stream_chunked(
                transcriber, to_pcm(audio), settings.dialogue.language, speed))
        else:
            result = asyncio.run(stream_clip(transcriber._engine,
                                             to_pcm(audio), speed))
        clip = {"case_id": sample.case_id}
        if sample.recording_set:
            clip["recording_set"] = sample.recording_set
        if sample.reference is not None:
            clip.update(score(adapter, sample.case_id, sample.reference,
                              result["hyp"], False))
        clip.update({"audio_sec": round(audio_sec, 1),
                     "wall_sec": result["wall_sec"],
                     **latency_stats(result["events"], audio_sec, speed)})
        for field in ("max_reported_lag_sec", "revisions", "uncommitted_tail",
                      "chunks"):
            if field in result:
                clip[field] = result[field]
        if sample.reference is not None:
            clip["ref"] = sample.reference
            clip["ref_norm"] = adapter.normalize(sample.reference, False)
        clip["hyp"] = result["hyp"]
        clip["hyp_norm"] = adapter.normalize(result["hyp"], False)
        clip["events"] = result["events"]
        clips.append(clip)
        scored = f"WER={clip['wer']:.3f} CER={clip['cer']:.3f}" \
            if "wer" in clip else "unscored"
        print(f"  {label(sample):<16} {scored}  "
              f"median_lat={clip.get('latency_median_sec')}s  "
              f"end_lag={clip.get('end_lag_sec')}s  "
              f"wall={clip['wall_sec']}s/{audio_sec:.1f}s", flush=True)

    print(f"  {summary(clips)}", flush=True)
    # A subset of cases is a debugging run, kept out of the plotted directory
    output = RESULTS / language / ("partial" if cases else "")
    output.mkdir(parents=True, exist_ok=True)
    mode = "chunked" if chunked else "wlk"
    engine = engine_name(model, speed, chunked, variant)
    path = output / f"transcripts_{engine}.json"
    path.write_text(json.dumps(
        {"engine": engine, "model": model, "language": language,
         "app_language": settings.dialogue.language, "speed": speed,
         "block_samples": BLOCK_SAMPLES,
         # Chunked backends get no pause silence (see the module docstring)
         "tail_silence_sec": 0.0 if chunked else TAIL_SILENCE_SEC,
         "wlk_settings": None if chunked else variant,
         "cases": cases, "recording_sets": recording_sets,
         "hardware": hardware(),
         mode: details, "load_sec": load_sec, "clips": clips},
        ensure_ascii=False, indent=2) + "\n")
    print(f"  results -> {path}", flush=True)


def run_full_file(args):
    """Run full-file engines from the language's runner into RESULTS.

    Same engines, scoring and file format as run_benchmark, only written under
    results/wlk_streaming/<language> so a rerun at WLK's compute type never
    overwrites the existing results/<language> baselines.

    run_benchmark names a result by engine alone, so with a torch device other
    than cpu the engines are renamed <engine>-<device> (e.g. w2v-bert-zulu-mps)
    to keep the cpu result. Pass only torch engines with such a device; MLX
    and CTranslate2 engines ignore it but would still be renamed.
    """
    import importlib
    import run_benchmark

    run_benchmark.RESULTS_DIR = RESULTS
    adapter = load_adapter(args.language)
    runner = importlib.import_module(run_benchmark.RUNNERS[args.language])
    engine_args = argparse.Namespace(
        language=adapter.ASR_LANGUAGE, device=args.device,
        fw_device=args.fw_device, compute_type=args.compute_type)
    options = {"strip_accents": False, "device": args.device,
               "fw_device": args.fw_device, "compute_type": args.compute_type}
    registry = runner.build_engines(engine_args)
    models = args.models
    if args.device != "cpu":
        registry = {f"{name}-{args.device}": make
                    for name, make in registry.items()}
        models = [f"{model}-{args.device}" for model in models]
    if args.cases:
        # --case: only those clips, as for streaming, without changing
        # run_benchmark (it reads them through its own load_samples name)
        load_all = run_benchmark.load_samples

        def load_cases(language, recording_sets=None):
            samples = load_all(language, recording_sets=recording_sets)
            unknown = set(args.cases) - {s.case_id for s in samples}
            if unknown:
                raise ValueError(f"Unknown cases {sorted(unknown)}")
            return [s for s in samples if s.case_id in args.cases]

        run_benchmark.load_samples = load_cases
    started = time.time()
    run_benchmark.run(args.language, registry, models,
                      recording_sets=args.recording_sets, **options)
    # run_benchmark reports an engine that fails to load and carries on, so a
    # missing result is turned into a failure here, for run_wlk_suite
    missing = []
    for model in models:
        path = RESULTS / args.language / f"transcripts_{model}.json"
        if not path.exists() or path.stat().st_mtime < started:
            missing.append(model)
            continue
        # run_benchmark doesn't record the torch device, so add it here
        result = json.loads(path.read_text())
        result["device"] = args.device
        result["cases"] = args.cases
        path.write_text(json.dumps(result, ensure_ascii=False,
                                   indent=2) + "\n")
        # A subset of cases is a debugging run, kept out of the plotted
        # directory as for streaming
        if args.cases:
            partial = path.parent / "partial"
            partial.mkdir(exist_ok=True)
            path.replace(partial / path.name)
    if missing:
        print(f"no result written for {missing}", flush=True)
        return 1
    return 0


def run_parent(args):
    """Run each model in a fresh process, since the WLK engine can't be rebuilt."""
    env = dict(os.environ)
    env["CODA_DIALOGUE__LANGUAGE"] = APP_LANGUAGES[args.language]
    env["CODA_DIALOGUE__WHISPER_LIVEKIT__BACKEND"] = args.wlk_backend
    env["CODA_DIALOGUE__DEVICE"] = args.device
    failed = []
    for model in args.models:
        env["CODA_DIALOGUE__TRANSCRIBER_BACKEND"] = \
            chunked_backend(model)[0] if args.chunked else "whisper-livekit"
        mode = "chunked" if args.chunked else "wlk"
        print(f"\n=== {args.language} / {mode} {model} ===", flush=True)
        command = [sys.executable, __file__, "--child", "--language",
                   args.language, "--speed", str(args.speed),
                   "--wlk-settings", args.wlk_settings,
                   "--results-dir", str(RESULTS), model]
        if args.chunked:
            command.append("--chunked")
        for case in args.cases or ():
            command += ["--case", case]
        for recording_set in args.recording_sets or ():
            command += ["--recording-set", recording_set]
        if subprocess.run(command, env=env).returncode:
            failed.append(model)
    if failed:
        print(f"\nFAILED: {failed}", flush=True)
        return 1
    return 0


def main():
    # --results-dir replaces the module default for every function below
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("models", nargs="+",
                        help="WhisperLiveKitTranscriber model names, e.g. "
                             "small large-v3 anv-tso-turbo")
    parser.add_argument("--language", choices=APP_LANGUAGES, required=True)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="multiple of real time to feed audio at; only "
                             "for a starvation control run (default 1.0)")
    parser.add_argument("--case", action="append", dest="cases",
                        help="run only this case_id (repeatable), streaming "
                             "or --full-file; results go to <language>/partial")
    parser.add_argument("--recording-set", action="append",
                        dest="recording_sets",
                        help="run only this recording set of a dataset "
                             "recorded more than once, e.g. set1 for bn "
                             "(repeatable; default: every set)")
    parser.add_argument("--wlk-backend", choices=WLK_BACKENDS,
                        default="faster-whisper",
                        help="WLK's Whisper backend; CTC models use their "
                             "own (default: faster-whisper, as the app)")
    parser.add_argument("--wlk-settings", choices=WLK_SETTINGS,
                        default="upstream",
                        help="upstream: WLK's defaults, as the app; ours: "
                             "confidence_validation on, buffer_trimming_sec "
                             "8 (default: upstream)")
    parser.add_argument("--chunked", action="store_true",
                        help="stream through the app's chunked backend "
                             "(faster-whisper, or indic-conformer for that "
                             "model) instead of WLK")
    parser.add_argument("--full-file", action="store_true",
                        help="run the named full-file engines from the "
                             "language's runner (e.g. faster-whisper-small) "
                             "instead of streaming, for the comparison baseline")
    # WLK's faster-whisper backend uses device and compute type "auto", which
    # is CPU int8_float32 on a Mac without CUDA; match it for full-file runs
    parser.add_argument("--compute-type", default="int8_float32",
                        help="full-file faster-whisper compute type")
    parser.add_argument("--fw-device", default="cpu",
                        help="full-file faster-whisper device")
    parser.add_argument("--device", default="cpu",
                        help="torch device, e.g. cpu or mps, of full-file "
                             "engines and of the streamed CTC models")
    parser.add_argument("--results-dir", type=Path, default=RESULTS,
                        help="write results under this directory instead "
                             "(default: results/wlk_streaming), e.g. one per "
                             "machine")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    RESULTS = args.results_dir
    if args.chunked and args.wlk_settings != "upstream":
        parser.error("--wlk-settings applies to WLK runs, not --chunked")
    if args.full_file:
        return run_full_file(args)
    if args.child:
        [model] = args.models
        return run_child(args.language, model, args.speed, args.cases,
                         args.chunked, args.recording_sets, args.wlk_settings)
    return run_parent(args)


if __name__ == "__main__":
    sys.exit(main())
