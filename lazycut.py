#!/usr/bin/env python3
"""LazyCut v1. Local, frame-based edits using ffmpeg and ffprobe on PATH."""
import argparse
import json
import math
import os
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

RATE = 48000
# Single media containers only. Never interpret a project input as a playlist.
INPUT = ['-protocol_whitelist', 'file', '-format_whitelist',
         'mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,flv,asf,mpeg,mpegts,ogg,mxf,dv']


def run(command):
    proc = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, encoding='utf-8', errors='replace')
    if proc.returncode:
        raise ValueError(proc.stderr.strip()[-1400:] or f'{command[0]} failed')
    return proc.stdout


def probe(path):
    return json.loads(run(['ffprobe', '-v', 'error', *INPUT, '-show_streams',
                           '-show_format', '-of', 'json', str(path)]))


def number(value, name, lo, hi, integral=False):
    if type(value) not in ((int,) if integral else (float, int)) or not lo <= value <= hi:
        raise ValueError(f'{name} must be {"an integer " if integral else ""}in [{lo}, {hi}]')
    return value


def nearest(x):
    return math.floor(x + Fraction(1, 2))


def frames(stream, info, fps):
    if 'duration_ts' in stream and 'time_base' in stream:
        duration = int(stream['duration_ts']) * Fraction(stream['time_base'])
    elif stream.get('tags', {}).get('DURATION'):
        # WebM may report the audio encoder's padding in the container duration.
        hours, minutes, seconds = stream['tags']['DURATION'].split(':')
        duration = (3600 * int(hours) + 60 * int(minutes) + Fraction(seconds)
                    - Fraction(stream.get('start_time', '0')))
    else:
        seconds = stream.get('duration') or info.get('format', {}).get('duration')
        if not seconds:
            raise ValueError('Unknown video duration')
        duration = Fraction(seconds)
    # A partial last frame may be included. Allow for six-place decimal timestamps.
    return math.ceil(duration * fps - Fraction(fps, 1000000))


def project(path):
    path = Path(path).resolve(strict=True)
    root = path.parent
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or type(data.get('version')) is not int or data['version'] != 1:
        raise ValueError('Expected a LazyCut version 1 project')
    fps = number(data.get('fps'), 'fps', 1, 240, True)
    width = number(data.get('width'), 'width', 2, 16384, True)
    height = number(data.get('height'), 'height', 2, 16384, True)
    if width % 2 or height % 2:
        raise ValueError('H.264 yuv420p requires even width and height')
    if not isinstance(data.get('clips'), list) or not data['clips']:
        raise ValueError('Expected a nonempty clips array')
    total = 0
    sources, timeline = {}, []
    for i, clip in enumerate(data['clips']):
        key = f'clips[{i}]'
        if not isinstance(clip, dict) or not isinstance(clip.get('src'), str):
            raise ValueError(f'{key}.src must be a relative file name')
        name = Path(clip['src'])
        if name.is_absolute() or '..' in name.parts or '\x00' in clip['src']:
            raise ValueError(f'{key}.src is outside the project')
        src = (root / name).resolve(strict=True)
        if root not in src.parents or not src.is_file():
            raise ValueError(f'{key}.src must be a file inside the project')
        if src not in sources:
            info = probe(src)
            streams = info.get('streams', [])
            v = next((s for s in streams if s.get('codec_type') == 'video'
                      and not s.get('disposition', {}).get('attached_pic')), None)
            if v is None:
                raise ValueError(f'{name} has no video stream')
            a = next((s for s in streams if s.get('codec_type') == 'audio'), None)
            sources[src] = (v, a, frames(v, info, fps))
        v, a, length = sources[src]
        start = number(clip.get('start'), key+'.start', 0, length-1, True)
        end = number(clip.get('end'), key+'.end', start+1, length, True)
        speed = number(clip.get('speed', 1), key+'.speed', .25, 4)
        gain = number(clip.get('gain', 1), key+'.gain', 0, 2)
        title = clip.get('title', name.stem)
        if not isinstance(title, str):
            raise ValueError(f'{key}.title must be a string')
        count = max(1, nearest(Fraction(end-start) / Fraction(str(speed))))
        timeline.append(dict(src=clip['src'], title=title, start=start, end=end, speed=speed,
                             gain=gain, audio=a is not None, offset=total, frames=count))
        total += count
    report = dict(version=1, fps=fps, width=width, height=height, frames=total,
                  seconds=total / fps, clips=timeline)
    return root, sources, report


def tempo(speed):
    # Factor extreme speeds so every time stretch stays within the useful
    # 0.5..2 range of atempo. Pitch is independent of the timeline speed.
    if speed > 2 or speed < .5:
        first = 2 if speed > 2 else .5
        return f'atempo={first},atempo={speed/first},'
    return '' if speed == 1 else f'atempo={speed},'


def command(root, sources, report, target):
    fps, w, h = report['fps'], report['width'], report['height']
    samples = lambda frames: nearest(Fraction(frames * RATE, fps))
    args = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-n', '-filter_complex_threads', '2']
    graph = []
    for i, c in enumerate(report['clips']):
        src = (root / c['src']).resolve(strict=True)
        v, a, _ = sources[src]
        args.extend([*INPUT, '-threads', '2', '-i', str(src)])
        start, end, length = c['start'], c['end'], c['frames']
        rate = Fraction(str(c['speed'])).limit_denominator(1000000)
        n = samples(c['offset'] + length) - samples(c['offset'])
        # Convert the input clock before trimming. Rounding retimed timestamps
        # up keeps the source frame at the in-point, even on a fast cut.
        graph.append(
            f"[{i}:{v['index']}]setpts=PTS-STARTPTS,fps={fps}:round=near:eof_action=pass,"
            f"trim=start_frame={start}:end_frame={end},settb=1/{fps*rate.numerator},"
            f"setpts=N*{rate.denominator},fps={fps}:round=up,"
            f"tpad=stop_mode=clone:stop={length},trim=end_frame={length},"
            f"scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,setpts=N[v{i}]")
        if a is None or c['gain'] == 0:
            chain = f'anullsrc=r={RATE}:cl=stereo,'
        else:
            delta = Fraction(a.get('start_time','0')) - Fraction(v.get('start_time','0'))
            lead = nearest(delta * RATE)
            shift = f'adelay={lead}S:all=1,' if lead > 0 else ''
            chain = (
                f"[{i}:{a['index']}]aresample={RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"{shift}apad,atrim=start_sample={samples(start)-min(0,lead)}:"
                f"end_sample={samples(end)-min(0,lead)},asetpts=N/SR/TB,"
                f"{tempo(c['speed'])}volume={c['gain']},apad,")
        graph.append(chain + f'atrim=end_sample={n},asetpts=N/SR/TB[a{i}]')
    size = len(report['clips'])
    # Independent concatenation avoids a 1-sample audio rounding discrepancy
    # accumulating into duplicated frames in long edits.
    for label, video, stamp in [('v', 1, f'settb=1/{fps},setpts=N'),
                                ('a', 0, 'asetpts=N/SR/TB')]:
        links = ''.join(f'[{label}{i}]' for i in range(size))
        graph.append(links + f'concat=n={size}:v={video}:a={1-video},{stamp}[{label}out]')
    return args + ['-filter_complex', ';'.join(graph), '-map', '[vout]', '-map', '[aout]',
                   '-c:v', 'libx264', '-threads', '4', '-crf', '19', '-preset', 'veryfast',
                   '-pix_fmt', 'yuv420p', '-r', str(fps), '-c:a', 'aac', '-ar', str(RATE),
                   '-ac', '2', '-b:a', '160k', '-movflags', '+faststart', str(target)]


def scene_settings(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if isinstance(data, dict) and "scene" in data:
        from lazycut_scene import read_scene
        return read_scene(data)


def render(path, output, *, runtime=None, reference=None, keep_frames=False, strict_motion=False):
    settings = scene_settings(path)
    if settings:
        from lazycut_scene import render_scene
        return render_scene(settings, output, runtime, reference, keep_frames, strict_motion)
    if runtime or reference or keep_frames or strict_motion:
        raise ValueError("Scene options require a scene project")
    root, sources, report = project(path)
    output = Path(output).absolute()
    if output.suffix.lower() != '.mp4':
        raise ValueError('Choose a new .mp4 output')
    if output.exists() or output.is_symlink():
        raise ValueError(f'Refusing to overwrite {output}')
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder) / 'export.mp4'
        run(command(root, sources, report, tmp))
        streams = probe(tmp)['streams']
        if (len(streams) != 2 or streams[0]['codec_name'] != 'h264' or
                streams[1]['codec_name'] != 'aac' or
                int(streams[0].get('nb_frames', 0)) != report['frames']):
            raise ValueError('Output stream or frame count mismatch')
        os.link(tmp, output)  # publish complete file only, never replace a concurrent output
    return dict(report, output=str(output))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    sub.add_parser('check').add_argument('project')
    export = sub.add_parser('render')
    export.add_argument('project')
    export.add_argument('output')
    export.add_argument('--runtime', help='Trusted local Vulkan and browser installation')
    export.add_argument('--reference', help='Numbered reference PNGs for scene QC')
    export.add_argument('--keep-frames', action='store_true', help='Save the verified scene PNGs')
    export.add_argument('--strict-motion', action='store_true', help='Block encoding on motion defects')
    motion = sub.add_parser('motion', help='Analyze rig and contacts without encoding')
    motion.add_argument('project')
    motion.add_argument('--runtime', required=True)
    motion.add_argument('--strict-motion', action='store_true', help='Exit 1 on motion defects')
    inspect = sub.add_parser('qc', help='Inspect existing scene PNGs without rendering')
    inspect.add_argument('project')
    inspect.add_argument('directory')
    inspect.add_argument('--reference', help='Optional approved PNG sequence')
    args = cli.parse_args()
    try:
        if args.mode == 'qc':
            settings = scene_settings(args.project)
            if not settings:
                raise ValueError("qc expects a scene project")
            try:
                from lazycut_qc import inspect_sequence
            except ImportError as exc:
                raise ValueError("Install requirements-scene.txt for QC") from exc
            result = inspect_sequence(args.directory, settings['frames'], settings['width'],
                                      settings['height'], reference=args.reference)
            report = dict(settings, qc=result, ok=result["ok"], candidates=[])
        elif args.mode == 'motion':
            settings = scene_settings(args.project)
            if not settings:
                raise ValueError("motion expects a scene project")
            from lazycut_rooks import scan
            from lazycut_motion import analyze
            try:
                poses, info = scan(settings, args.runtime)
            except ImportError as exc:
                raise ValueError("Install requirements-scene.txt for motion") from exc
            if len(poses) != settings['frames']:
                raise ValueError("Incomplete pose scan")
            result = analyze(poses, settings['fps'])
            report = dict(settings, renderer=info['renderer'], ok=result["ok"], motion=result)
        elif args.mode == 'check':
            report = scene_settings(args.project) or project(args.project)[2]
        else:
            report = render(args.project, args.output, runtime=args.runtime,
                            reference=args.reference, keep_frames=args.keep_frames,
                            strict_motion=args.strict_motion)
    except (ValueError, OSError, ZeroDivisionError, OverflowError) as exc:
        cli.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if (args.mode == 'qc' or (args.mode == 'motion' and args.strict_motion)) and not report['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
