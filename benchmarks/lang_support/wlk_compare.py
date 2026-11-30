"""Compare live (WLK and chunked) results with the same model's full-file ones.

Reads results/wlk_streaming/<lang>/ (written by wlk_stream_bench.py), or
--results-dir. Each live run is identified from the details its file records
(model, backend, WLK settings variant, device), and runs are grouped one row
per language, model and backend, e.g. "pt_br large-v3-turbo · MLX". A row pairs
the live runs with the same model's full-file result on the same backend:

  MLX             mlx-whisper-<size>, or <fine-tune>-mlx
  faster-whisper  faster-whisper-<size>, or <fine-tune>-ct2
  CTC on <device> <model>, or <model>-<device> off cpu

Result files from before the settings variants (no wlk_settings field) are
skipped, as are live runs on other recording sets than their full-file result.
Prints a table, writes comparison.csv, and saves three plots to <dir>/plots/:

  accuracy.png          WER | CER per row: full file, WLK upstream, chunked,
                        WLK ours
  accuracy_vs_time.png  WER | CER against processing time / audio length; full
                        file, WLK upstream and chunked only, as a fourth colour
                        can't be told apart from the others on a scatter
  latency.png           per-clip median latency to committed text (log scale)

The headline metric is CER for Tsonga and WER otherwise.
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

RESULTS = Path(__file__).parent / "results" / "wlk_streaming"
LANGUAGES = ("pt_br", "bn", "ts", "zu", "st")
HEADLINE = {"ts": "cer"}

# Stock Whisper sizes; any other Whisper model is one of the app's fine-tunes
STOCK_WHISPER = {"tiny", "base", "small", "medium", "large-v2", "large-v3",
                 "large-v3-turbo"}
# WLK's Whisper backends by the tag wlk_stream_bench names them with; any other
# backend is a CTC model, tagged by its torch device
WHISPER_BACKENDS = {"mlx-whisper": "mlx", "faster-whisper": "fw"}
TAG_NAMES = {"mlx": "MLX", "fw": "faster-whisper"}

# Reference palette slots 1-4 (light surface), plus chart chrome. Each mode
# keeps its slot, and modes are drawn in slot order: slots 1-4 pass the
# palette's checks only as neighbours in that order, so orange (WLK upstream)
# and yellow (WLK ours) never touch.
SURFACE, INK, INK_2, MUTED, GRID = \
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
MODES = (("full_file", "Full file", "#2a78d6"),
         ("wlk_upstream", "WLK, upstream settings (real time)", "#eb6834"),
         ("chunked", "Chunked, 3 s (real time)", "#1baf7a"),
         ("wlk_ours", "WLK, our settings (real time)", "#eda100"))
LIVE_MODES = ("wlk_upstream", "chunked", "wlk_ours")
# Only the first three slots stay distinct when every pair is on screen
SCATTER_MODES = MODES[:3]
# One typographic point as a fraction of the scatter's axes height (~370 pt)
PT = 1 / 370
METRICS = (("wer", "WER"), ("cer", "CER"))


def full_file_name(model, tag):
    """The full-file engine of a model on the backend a row's tag names."""
    if tag == "mlx":
        return f"mlx-whisper-{model}" if model in STOCK_WHISPER \
            else f"{model}-mlx"
    if tag == "fw":
        return f"faster-whisper-{model}" if model in STOCK_WHISPER \
            else f"{model}-ct2"
    # A CTC model; full-file runs off cpu carry the device in their name
    return model if tag == "cpu" else f"{model}-{tag}"


def scored(clips):
    """Clips that count toward the mean (the runner's exclusions dropped)."""
    return [c for c in clips if not c.get("excluded")]


def live_run(result):
    """Return (mode, tag) of a live result, or None for a full-file one.

    Raises LookupError for a live result from before the settings variants.
    """
    for kind in ("wlk", "chunked"):
        if kind not in result:
            continue
        if "wlk_settings" not in result:
            raise LookupError("written before the WLK settings variants")
        details = result[kind]
        backend = details["backend"]
        if backend in WHISPER_BACKENDS:
            tag = WHISPER_BACKENDS[backend]
        else:
            # A CTC model, by its torch device (mps, not mps:0)
            tag = str(details.get("device") or "cpu").split(":")[0]
        mode = f"wlk_{result['wlk_settings']}" if kind == "wlk" \
            else "chunked"
        return mode, tag
    return None


def summarize(clips, live):
    """Mean WER/CER, median time per audio second, and live latency."""
    row = {"wer": statistics.mean(c["wer"] for c in clips),
           "cer": statistics.mean(c["cer"] for c in clips),
           "n": len(clips)}
    if live:
        row["time"] = statistics.median(c["wall_sec"] / c["audio_sec"]
                                        for c in clips)
        # A clip with no committed text has no latency
        latencies = [c["latency_median_sec"] for c in clips
                     if "latency_median_sec" in c]
        row["clip_latencies"] = latencies
        if latencies:
            row["latency_median_sec"] = statistics.median(latencies)
            row["end_lag_median_sec"] = statistics.median(
                c["end_lag_sec"] for c in clips if "end_lag_sec" in c)
    else:
        # Median, as for the live modes, so one slow clip doesn't dominate
        row["time"] = statistics.median(c["rtf"] for c in clips)
    return row


def load_rows(results_dir, languages):
    """One row per (language, model, backend) with a full-file and >= 1 live
    result on the same recording sets."""
    rows = []
    for language in languages:
        folder = results_dir / language
        full_files, live = {}, {}
        for path in sorted(folder.glob("transcripts_*.json")):
            result = json.loads(path.read_text())
            try:
                run = live_run(result)
            except LookupError as exc:
                print(f"skip {language}/{path.name}: {exc}")
                continue
            if run is None:
                full_files[result["engine"]] = result
            else:
                mode, tag = run
                runs = live.setdefault((result["model"], tag), {})
                if mode in runs:
                    print(f"skip {language}/{path.name}: duplicates "
                          f"{runs[mode]['engine']} ({mode})")
                    continue
                runs[mode] = result
        for (model, tag), runs in sorted(live.items()):
            name = f"{language}/{model} · {TAG_NAMES.get(tag, tag)}"
            full = full_files.get(full_file_name(model, tag))
            if full is None:
                print(f"skip {name}: no full-file result "
                      f"{full_file_name(model, tag)}")
                continue
            row = {"language": language, "model": model, "tag": tag,
                   "metric": HEADLINE.get(language, "wer"),
                   "full_file": summarize(scored(full["clips"]), live=False)}
            for mode, result in runs.items():
                if result.get("recording_sets") != full.get("recording_sets"):
                    print(f"skip {name} {mode}: recording sets "
                          f"{result.get('recording_sets')} vs full file "
                          f"{full.get('recording_sets')}")
                    continue
                row[mode] = summarize(scored(result["clips"]), live=True)
            if any(mode in row for mode in LIVE_MODES):
                rows.append(row)
    return rows


def run_label(r):
    return f"{r['language']}  {r['model']} · {TAG_NAMES.get(r['tag'], r['tag'])}"


# Table columns: (heading, mode, key, format)
COLUMNS = [("full", "full_file", None, "7.3f"),
           ("wlk up", "wlk_upstream", None, "7.3f"),
           ("chunked", "chunked", None, "7.3f"),
           ("wlk ours", "wlk_ours", None, "7.3f"),
           ("lat up", "wlk_upstream", "latency_median_sec", "7.1f"),
           ("lat chk", "chunked", "latency_median_sec", "7.1f"),
           ("lat ours", "wlk_ours", "latency_median_sec", "7.1f")]


def print_table(rows):
    print(f"{'lang':6} {'model':16} {'backend':15} {'metric':6} "
          + " ".join(f"{heading:>8}" for heading, *_ in COLUMNS))
    for r in rows:
        cells = [format(r[mode][key or r["metric"]], fmt)
                 if (key or r["metric"]) in r.get(mode, {}) else "—"
                 for _, mode, key, fmt in COLUMNS]
        print(f"{r['language']:6} {r['model']:16} "
              f"{TAG_NAMES.get(r['tag'], r['tag']):15} "
              f"{r['metric'].upper():6} "
              + " ".join(f"{cell:>8}" for cell in cells))


def write_csv(rows, path):
    fields = ["language", "model", "backend", "metric"]
    keys = ("n", "wer", "cer", "time", "latency_median_sec",
            "end_lag_median_sec")
    fields += [f"{mode}_{key}" for mode, _, _ in MODES for key in keys
               if not (mode == "full_file" and key in keys[4:])]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            out = {"language": r["language"], "model": r["model"],
                   "backend": TAG_NAMES.get(r["tag"], r["tag"]),
                   "metric": r["metric"]}
            for mode, _, _ in MODES:
                for key in keys:
                    value = r.get(mode, {}).get(key)
                    if f"{mode}_{key}" in fields and value is not None:
                        out[f"{mode}_{key}"] = round(value, 4) \
                            if isinstance(value, float) else value
            writer.writerow(out)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_accuracy(rows, path, cap):
    """WER | CER panels, one bar per available mode for each model."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 1.05 * len(rows) + 1.8),
                             sharey=True, facecolor=SURFACE)
    height = 0.2
    ys = list(range(len(rows)))[::-1]
    # Top to bottom in slot order, a 0.02 gap between bars
    offsets = {mode: (1.5 - i) * (height + 0.02)
               for i, (mode, _, _) in enumerate(MODES)}
    for ax, (metric, name) in zip(axes, METRICS):
        style(ax)
        for mode, label, color in MODES:
            present = [(y, r[mode][metric]) for y, r in zip(ys, rows)
                       if mode in r]
            ax.barh([y + offsets[mode] for y, _ in present],
                    [min(v, cap) for _, v in present], height=height,
                    color=color, label=label)
            for y, v in present:
                # Bars past the cap are cut; their value is written at the cap
                text = f"{v:.3f}" + ("  (axis cut)" if v > cap else "")
                ax.text(min(v, cap) + cap * 0.01, y + offsets[mode], text,
                        va="center", fontsize=7.5, color=INK_2)
        ax.set_xlim(0, cap * 1.22)
        ax.set_xlabel(f"Mean {name} (lower is better)", color=INK_2)
        ax.set_title(name, loc="left", color=INK)
    axes[0].set_yticks(ys, [run_label(r) for r in rows], color=INK)
    # Only the modes drawn, each with its own colour (an empty barh has none)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=label)
               for mode, label, color in MODES
               if any(mode in r for r in rows)]
    axes[1].legend(handles=handles, loc="upper right", frameon=False,
                   labelcolor=INK_2)
    fig.suptitle("Full-file vs live accuracy (a missing bar = not run)",
                 x=0.01, ha="left", color=INK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_accuracy_vs_time(rows, path, cap):
    """WER | CER against processing time / audio length, SCATTER_MODES only.

    Full file uses median per-clip RTF, the live modes median per-clip wall /
    audio, so all read as how many seconds of compute one second of audio took.
    """
    import matplotlib.pyplot as plt

    # Rows with a live point among the scatter's modes
    rows = [r for r in rows
            if any(m in r for m, _, _ in SCATTER_MODES[1:])]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), facecolor=SURFACE)
    for number, r in enumerate(rows, 1):
        r["number"] = number
    xs = [r[m]["time"] for r in rows for m, _, _ in SCATTER_MODES if m in r]
    lo, hi = min(xs) / 1.6, max(xs) * 3
    span = math.log10(hi) - math.log10(lo)
    for ax, (metric, name) in zip(axes, METRICS):
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.axvline(1.0, color=MUTED, linestyle="--", linewidth=1, zorder=1)
        ax.text(1.0, cap * 1.02, " real time", color=MUTED, fontsize=8,
                va="bottom")
        # Boxes (x0, x1, y0, y1) in axes fractions that labels must avoid:
        # every data point first, then each label as it's placed
        placed = []
        for r in rows:
            for m, _, _ in SCATTER_MODES:
                if m in r:
                    qx = (math.log10(r[m]["time"]) - math.log10(lo)) / span
                    qy = min(r[m][metric], cap) / (cap * 1.1)
                    placed.append((qx - 0.012, qx + 0.012,
                                   qy - 0.015, qy + 0.015))
        for r in rows:
            points = [(m, color, r[m]["time"], min(r[m][metric], cap))
                      for m, _, color in SCATTER_MODES if m in r]
            # Joins one model's results across modes
            ax.plot([p[2] for p in points], [p[3] for p in points],
                    color=GRID, linewidth=2, zorder=2)
            for _, color, x, y in points:
                ax.scatter(x, y, s=60, color=color, edgecolors=SURFACE,
                           linewidths=1.5, zorder=3)
            # Number the WLK point (or the chunked one if WLK wasn't run); the
            # key beside the plot names each number. Try a few spots beside
            # the point and take the first whose box overlaps nothing placed
            # (axes fractions; a number is ~0.025 wide and ~0.03 tall)
            _, _, x, y = points[1]
            px = (math.log10(x) - math.log10(lo)) / span
            py = y / (cap * 1.1)
            for dx, dy in ((5, 3), (-5, 3), (5, -11), (-5, -11), (5, 12),
                           (-5, 12), (5, -20), (-5, -20)):
                x0 = px + 0.012 if dx > 0 else px - 0.037
                box = (x0, x0 + 0.025, py + dy * PT, py + (dy + 9) * PT)
                if not any(box[0] < b[1] and b[0] < box[1] and
                           box[2] < b[3] and b[2] < box[3] for b in placed):
                    break
            placed.append(box)
            ax.annotate(str(r["number"]), (x, y), xytext=(dx, dy),
                        textcoords="offset points", fontsize=8.5, color=INK,
                        fontweight="bold", ha="left" if dx > 0 else "right")
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ticks = [t for t in (0.1, 0.3, 1, 3, 10, 30, 100) if lo <= t <= hi]
        ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(0, cap * 1.1)
        ax.set_xlabel("Processing time / audio length (median per clip, log)",
                      color=INK_2)
        ax.set_ylabel(f"Mean {name} (lower is better)", color=INK_2)
        ax.set_title(name, loc="left", color=INK)
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=8,
                          markerfacecolor=color, markeredgecolor=SURFACE,
                          label=label) for mode, label, color in SCATTER_MODES
               if any(mode in r for r in rows)]
    # Upper left, clear of the real-time line's label
    axes[1].legend(handles=handles, loc="upper left", frameon=False,
                   labelcolor=INK_2)
    fig.suptitle("Accuracy vs processing time (WLK at upstream settings; "
                 "numbers mark the live point; lines join a model's modes)",
                 x=0.01, ha="left", color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    # Key: number -> model, with any value cut at the axis limit
    key = []
    for r in rows:
        cut = [name for metric, name in METRICS
               if any(r[m][metric] > cap for m, _, _ in SCATTER_MODES if m in r)]
        key.append(f"{r['number']}  {run_label(r)}" + ("  (cut)" if cut else ""))
    fig.text(0.87, 0.88, "\n".join(key), va="top", ha="left", fontsize=9,
             color=INK_2, linespacing=1.7)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def seconds(value):
    """Two significant figures under 10 s, whole seconds above."""
    return f"{value:.2g}s" if value < 10 else f"{value:.0f}s"


def plot_latency(rows, path):
    """One row of per-clip median latencies per live run.

    Rows are grouped by mode in slot order, so only neighbouring slots touch.
    """
    import matplotlib.pyplot as plt

    runs = [(r, mode, color) for mode, _, color in MODES[1:]
            for r in rows if mode in r and r[mode]["clip_latencies"]]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(runs) + 1.6),
                           facecolor=SURFACE)
    style(ax)
    ys = list(range(len(runs)))[::-1]
    for y, (r, mode, color) in zip(ys, runs):
        latencies = r[mode]["clip_latencies"]
        ax.scatter(latencies, [y] * len(latencies), s=36, color=color,
                   edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.text(max(latencies) * 1.25, y,
                f"median {seconds(r[mode]['latency_median_sec'])}",
                va="center", fontsize=8, color=INK_2)
    ax.set_xscale("log")
    mode_names = {"wlk_upstream": "WLK upstream", "chunked": "chunked",
                  "wlk_ours": "WLK ours"}
    ax.set_yticks(ys, [f"{run_label(r)}  ({mode_names[m]})"
                       for r, m, _ in runs], color=INK)
    lo = min(min(r[m]["clip_latencies"]) for r, m, _ in runs)
    hi = max(max(r[m]["clip_latencies"]) for r, m, _ in runs)
    ax.set_xlim(lo / 1.5, hi * 4)
    ticks = [(0.01, "0.01 s"), (0.1, "0.1 s"), (1, "1 s"), (10, "10 s"),
             (60, "1 min"), (600, "10 min"), (3600, "1 h")]
    ticks = [(t, s) for t, s in ticks if lo / 1.5 <= t <= hi * 4]
    ax.set_xticks([t for t, _ in ticks], [s for _, s in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Per-clip median latency to committed text, seconds (log)",
                  color=INK_2)
    # No legend: each row's label names its mode, so colour isn't the only cue
    ax.set_title("Live latency (one dot per clip)", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--language", choices=(*LANGUAGES, "all"),
                        default="all")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--cap", type=float, default=1.2,
                        help="error-rate axis limit; longer bars are cut")
    args = parser.parse_args()
    languages = LANGUAGES if args.language == "all" else (args.language,)
    rows = load_rows(args.results_dir, languages)
    if not rows:
        raise SystemExit(f"no live/full-file pairs under {args.results_dir}")
    out_dir = args.out_dir or args.results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    print_table(rows)
    write_csv(rows, out_dir / "comparison.csv")
    plot_accuracy(rows, out_dir / "accuracy.png", args.cap)
    plot_accuracy_vs_time(rows, out_dir / "accuracy_vs_time.png", args.cap)
    plot_latency(rows, out_dir / "latency.png")
    print(f"wrote comparison.csv, accuracy.png, accuracy_vs_time.png, "
          f"latency.png -> {out_dir}")


if __name__ == "__main__":
    main()
