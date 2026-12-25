"""LazyCut scene exports. Projects select data, never executable paths or scripts."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
import time

import lazycut_rooks as adapter


def read_scene(data):
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Expected a LazyCut v1 project")
    if data.get("scene") != "rooks-0.14":
        raise ValueError("Unknown scene adapter")
    if set(data) - {"version", "scene", "width", "height", "fps", "driver", "jobs"}:
        raise ValueError("Unknown scene option or mixed timeline")
    if any(type(data.get(k)) is not int for k in ("width", "height", "fps")) or (
            data["width"], data["height"], data["fps"]) not in ((1920, 1080, 30), (1280, 720, 30)):
        raise ValueError("This scene supports 1920x1080 or 1280x720 at 30 fps")
    jobs, driver = data.get("jobs", 2), data.get("driver", "auto")
    if type(jobs) is not int or not 1 <= jobs <= 4:
        raise ValueError("jobs must be 1..4")
    if driver not in ("auto", *adapter.DRIVERS):
        raise ValueError("Unknown Vulkan driver")
    return dict(data, frames=277, seconds=277 / 30, jobs=jobs, driver=driver)


def check_images(directory, width, height, frames):
    """Reject empty, invalid and frozen probes before considering speed."""
    from PIL import Image
    seen, previews = set(), []
    with Image.open(directory / 'background.png') as bg:
        background = sha256(bg.convert('RGB').tobytes()).digest()
    for n in frames:
        with Image.open(directory / f'{n:04d}.png') as im:
            if im.size != (width, height):
                raise ValueError(f"Wrong dimensions at {n}")
            rgb = im.convert('RGB')
            key = sha256(rgb.tobytes()).digest()
            if all(hi-lo <= 1 for lo, hi in rgb.getextrema()) or key == background:
                raise ValueError(f"Blank test frame {n}")
            if key in seen:
                raise ValueError(f"Repeated test frame {n}")
            seen.add(key)
            previews.append(rgb.resize((160, 90), Image.Resampling.BOX))
    return previews


def select_candidates(records, thumbnails):
    """A three-way comparison can isolate an outlier without nominating a golden driver."""
    import numpy as np
    if len(thumbnails) >= 3:
        arrays = {k: np.array([np.asarray(f) for f in frames], dtype=np.float32)
                  for k, frames in thumbnails.items()}
        for record in records:
            d = record['driver']
            if d not in arrays:
                continue
            distances = {k: float(np.abs(arrays[d]-x).mean(axis=(1, 2, 3)).max())
                         for k, x in arrays.items() if k != d}
            record["probe_mae"] = distances
            if min(distances.values()) > 5:
                record.update(ok=False, reason="Probe differs from both other renderers")
    return sorted((r for r in records if r["ok"]), key=lambda r: r["ms_per_frame"])


def calibrate(options, runtime, work, threads, ticks, records):
    requested = options["driver"]
    names = list(adapter.DRIVERS) if requested == "auto" else [requested]
    previews = {}
    for d in names:
        rec = dict(driver=d, ok=False, reason=None, ms_per_frame=None)
        records.append(rec)
        out = work / ('probe-' + d)
        out.mkdir()
        try:
            result = adapter.capture(runtime, work, d, options['width'], options['height'],
                                     threads, ticks, out, adapter.PROBES)
            pictures = check_images(out, options["width"], options["height"], adapter.PROBES)
            if not (work / 'background.png').exists():
                shutil.copyfile(out / 'background.png', work / 'background.png')
            previews[d] = pictures
            rec.update(ok=True, ms_per_frame=round(median(x['wall_ms'] for x in result['timing']), 3),
                       renderer=result["renderer"], samples=result["timing"],
                       chromium=result['chromium'], bg_sha256=result['bg_sha256'])
        except Exception as exc:
            rec["reason"] = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
        print(f'Probe {d}: {rec["ms_per_frame"] or rec["reason"]}', file=sys.stderr, flush=True)
    return select_candidates(records, previews)


def partition(count, jobs):
    return [list(range(i, count, jobs)) for i in range(jobs)]


def capture_all(options, runtime, work, threads, ticks, candidate, directory):
    jobs, driver = options["jobs"], candidate["driver"]
    barrier = Barrier(jobs)

    def process(indices):
        # Each Playwright instance owns a separate Chromium process and WebGL context.
        try:
            return adapter.capture(runtime, work, driver, options["width"], options["height"],
                                   threads, ticks, directory, indices, barrier, True)
        except Exception:
            barrier.abort()
            raise

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        workers = list(pool.map(process, partition(len(ticks), jobs)))
    timing, poses = [], []
    for worker, indices in zip(workers, partition(len(ticks), jobs)):
        if worker["renderer"] != candidate["renderer"] or worker["bg_sha256"] != candidate["bg_sha256"]:
            raise ValueError("Renderer or background changed after calibration")
        if [(r["frame"], r["tick"]) for r in worker["timing"]] != [(n, ticks[n]) for n in indices]:
            raise ValueError('Incomplete or reordered worker sequence')
        timing.extend(worker["timing"])
        poses.extend(worker["poses"])
    start, end = min(w["start"] for w in workers), max(w["end"] for w in workers)
    return dict(render_s=round(end-start, 4), workers=[len(w["timing"]) for w in workers],
                launch_delta_ms=round(1000*(max(w["start"] for w in workers)-start), 2),
                timing=sorted(timing, key=lambda x: x["frame"]),
                poses=sorted(poses, key=lambda x: x["frame"]))


def execute(cmd, work):
    p = subprocess.run(cmd, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       errors='replace', timeout=1200)
    if p.returncode:
        raise ValueError(p.stderr[-1000:] or f"{cmd[0]} failed")
    return p.stdout


def encode(directory, options, work):
    """Only a verified frame sequence reaches the encoder. Decode the output and compare it."""
    fps, count = options["fps"], options["frames"]
    inp = ["-framerate", str(fps), "-start_number", "0", "-i", str(directory / "%04d.png")]
    base = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n"]
    target = work / 'result.mp4'
    execute([*base, *inp, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
             "-af", f"atrim=end_sample={count*48000//fps}", "-c:a", "aac", "-c:v", "libx264",
             "-threads", "5", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(target)], work)
    streams = json.loads(execute(["ffprobe", "-v", "error", "-of", "json", "-show_streams",
                                  str(target)], work))["streams"]
    v = streams[0]
    if (len(streams) != 2 or v['codec_name'] != 'h264' or streams[1]['codec_name'] != 'aac'
            or v['width'] != options['width'] or v['height'] != options['height']
            or int(v.get('nb_frames', 0)) != count or v['avg_frame_rate'] != f'{fps}/1'):
        raise ValueError("Unexpected video format or frame count")
    execute([*base, *inp, "-i", str(target), "-filter_complex_threads", "2", "-filter_complex",
             "[0:v]format=yuv420p[ref];[1:v][ref]ssim=stats_file=ssim.log:shortest=1[q]",
             "-map", "[q]", "-f", "null", "-"], work)
    stats = [float(line.split('All:')[1].split()[0])
             for line in (work / 'ssim.log').read_text().splitlines() if 'All:' in line]
    if len(stats) != count or not all(.96 <= x <= 1.00001 for x in stats):
        raise ValueError("Missing decoded frames or SSIM below 0.96")
    return target, dict(decoded=len(stats), mean_ssim=sum(stats)/count, min_ssim=min(stats),
                        worst_frame=stats.index(min(stats)), ssim=stats)


def publish_report(report, path, work):
    tmp = work / 'report.json'
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    os.link(tmp, path)


def thread_count(jobs):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    return max(1, min(8, cpus) // jobs)


def render_scene(options, output, runtime, reference=None, keep_frames=False, strict_motion=False):
    try:
        from lazycut_qc import inspect_sequence
        import playwright.sync_api
    except ImportError as exc:
        raise ValueError("Install requirements-scene.txt for 3D rendering") from exc
    if not runtime:
        raise ValueError("Provide --runtime with a trusted, prepared local runtime")
    runtime, output = Path(runtime).resolve(strict=True), Path(output).absolute()
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose a new .mp4 output")
    report_path, kept = Path(str(output) + '.json'), Path(str(output) + '.frames')
    for name in [output, report_path] + ([kept] if keep_frames else []):
        if name.exists() or name.is_symlink():
            raise ValueError(f"Refusing to overwrite {name}")
    if reference is not None:
        reference = Path(reference).resolve(strict=True)
        if not reference.is_dir() or not all((reference / f'{n:04}.png').is_file()
                                             for n in range(options["frames"])):
            raise ValueError("Expected a complete numbered PNG reference directory")

    start = time.perf_counter()
    threads = thread_count(options["jobs"])
    report = dict(options, requested_driver=options["driver"], ok=False, candidates=[], attempts=[],
                  threads_per_job=threads, reference_used=reference is not None)
    with TemporaryDirectory(dir=output.parent) as folder:
        work = Path(folder)
        try:
            ticks = adapter.prepare(runtime, work, options['width'], threads)
            if len(ticks) != options["frames"]:
                raise ValueError("Scene clock does not match frame count")
            choices = calibrate(options, runtime, work, threads, ticks, report["candidates"])
            report["selection_s"] = round(time.perf_counter()-start, 4)
            if not choices:
                raise ValueError("No usable Vulkan driver")
            for chosen in choices:
                attempt = dict(driver=chosen["driver"], ok=False)
                report["attempts"].append(attempt)
                directory = work / ('frames-' + chosen["driver"])
                directory.mkdir()
                print(f'Rendering with {chosen["driver"]}, {options["jobs"]} processes',
                      file=sys.stderr, flush=True)
                t = time.perf_counter()
                try:
                    result = capture_all(options, runtime, work, threads, ticks, chosen, directory)
                    result['capture_s'] = round(time.perf_counter()-t, 4)
                    qc = inspect_sequence(directory, len(ticks), options["width"], options["height"],
                                          reference=reference)
                    attempt["qc"] = qc
                    if not qc["ok"]:
                        raise ValueError("Frame QC failed")
                    attempt["ok"] = True
                    report.update(result, driver=chosen["driver"], qc=qc)
                    break
                except Exception as exc:
                    attempt["reason"] = str(exc)[:500] or type(exc).__name__
                    shutil.rmtree(directory)
                    print(attempt["reason"], file=sys.stderr, flush=True)
            else:
                raise ValueError("All render attempts failed")
            # Animation defects are common to every driver. Check once, outside
            # the image retry loop, with all worker boundaries joined in time.
            from lazycut_motion import analyze
            motion = analyze(report.pop("poses"), options["fps"], ticks)
            report.update(motion=motion, motion_ok=motion["ok"], motion_summary=motion["summary"])
            if strict_motion and not motion["ok"]:
                raise ValueError("Motion QC failed")
            t = time.perf_counter()
            video, metrics = encode(directory, options, work)
            report.update(encode_verify_s=round(time.perf_counter()-t, 4), video=metrics)
            if keep_frames:
                kept.mkdir()
                for png in directory.glob("*.png"):
                    os.link(png, kept / png.name)
            report.update(ok=True, elapsed_s=round(time.perf_counter()-start, 4))
            publish_report(report, report_path, work)
            try:
                os.link(video, output)
            except Exception:
                if os.path.samefile(work/'report.json', report_path):
                    report_path.unlink()
                raise
        except Exception as exc:
            report.update(ok=False, elapsed_s=round(time.perf_counter()-start, 4),
                          reason=str(exc)[:500] or type(exc).__name__)
            if report["attempts"] and "qc" in report["attempts"][-1]:
                report["qc"] = report["attempts"][-1]["qc"]
            if not report_path.exists() and not report_path.is_symlink():
                publish_report(report, report_path, work)
            raise ValueError(f"{report['reason']} (see {report_path})") from exc
    return {k: v for k, v in report.items() if k not in ('timing', 'attempts', 'video', 'candidates', 'motion')}
