"""Stack synchronized CFR renders. Use optional source audio once, without stretching."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess


def probe(path):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames",
        "-of", "json", str(path)])
    stream = json.loads(raw)["streams"][0]
    fps = Fraction(stream["avg_frame_rate"])
    if fps != Fraction(stream["r_frame_rate"]):
        raise ValueError("Export constant frame rate renders before stacking")
    return stream["width"], stream["height"], fps, int(stream["nb_read_frames"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clips", nargs="+", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--audio", type=Path)
    ap.add_argument("--offset", type=float, default=0., help="Audio seconds at first video frame")
    ap.add_argument("--width", type=int, help="Center crop each panel to this even width")
    args = ap.parse_args()
    if len(args.clips) not in (2, 3) or args.output.exists():
        ap.error("Choose two or three inputs and a new output path")
    meta = [probe(p) for p in args.clips]
    if len(set(meta)) != 1:
        ap.error("Inputs must match in resolution, frame count and fps")
    w, h, fps, frames = meta[0]
    crop = args.width if args.width is not None else w
    if not (0 < crop <= w) or crop % 2 or h % 2:
        ap.error("Use an even crop width within the source frame and an even height")
    cmd = ["ffmpeg", "-v", "error", "-n", "-xerror"]
    filters, inputs = [], []
    for i, path in enumerate(args.clips):
        cmd.extend(["-i", str(path)])
        filters.append(f"[{i}:v:0]setpts=PTS-STARTPTS,crop={crop}:{h},setsar=1[v{i}]")
        inputs.append(f"[v{i}]")
    n = len(inputs)
    filters.append("".join(inputs) + f"hstack=inputs={n},format=yuv420p[video]")
    maps = ["-map", "[video]"]
    if args.audio:
        cmd.extend(["-i", str(args.audio)])
        start = max(0., args.offset)
        delay = round(max(0., -args.offset) * 1000)
        duration = float(frames / fps)
        if delay >= duration * 1000:
            ap.error("Audio starts after the end of the clip")
        filters.append(f"[{n}:a:0]atrim=start={start},asetpts=PTS-STARTPTS,"
                       f"adelay={delay}:all=1,atrim=duration={duration:.9f}[audio]")
        maps.extend(["-map", "[audio]", "-c:a", "aac", "-b:a", "256k"])
    elif args.offset:
        ap.error("Use --offset with --audio")
    subprocess.run(cmd + ["-filter_complex", ";".join(filters)] + maps + [
        "-c:v", "libx264", "-crf", "15", "-movflags", "+faststart", str(args.output)], check=True)
    if probe(args.output) != (n * crop, h, fps, frames):
        raise RuntimeError("Output frame check failed")
    print(f"{args.output}  {frames} frames at {fps} fps")


if __name__ == "__main__":
    main()
