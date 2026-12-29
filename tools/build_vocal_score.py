"""Build a portable vocal performance file from a local PCM16 vocal stem."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmd_to_arkit.vocal import analyze_vocal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="Isolated 16-bit PCM vocal WAV")
    parser.add_argument("output", type=Path, help="A new JSON file")
    parser.add_argument("--cues", type=Path, help="JSON list of time, warmth and tender values")
    args = parser.parse_args()
    cues = []
    if args.cues:
        cues = json.loads(args.cues.read_text(encoding="utf-8-sig"))
        if isinstance(cues, dict):
            cues = cues["cues"]
        if not isinstance(cues, list):
            parser.error("Expected a JSON list of cue objects")
        last = -1.
        for c in cues:
            if not (0. <= c["time"] and c["time"] > last and
                    -1. <= c["warmth"] <= 1. and -1. <= c["tender"] <= 1.):
                parser.error("Use increasing nonnegative times and values in [-1, 1]")
            last = c["time"]
    score = analyze_vocal(args.wav)
    score = {"format": score["format"], "rate": score["rate"], "cues": cues, "voice": score["voice"]}
    with args.output.open("x", encoding="utf8") as out:
        json.dump(score, out, indent=1, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
