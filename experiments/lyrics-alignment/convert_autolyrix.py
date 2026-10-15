"""Validate AutoLyrixAlign's complete word sequence and export the common format."""

import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lyrics", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    lines = [line.strip() for line in args.lyrics.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    groups = [re.findall(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)*", line) for line in lines]
    expected = [word for group in groups for word in group]
    rows = [line.split() for line in (args.output_dir / "words.txt").read_text().splitlines() if line.strip()]
    if len(rows) != len(expected):
        parser.error(f"AutoLyrixAlign produced {len(rows)} of {len(expected)} required words")
    substitutions = []
    vocabulary = None
    for index, (row, word) in enumerate(zip(rows, expected)):
        if row[2].casefold() != word.casefold():
            # The released run_align.sh maps OOVs to ID 28, whose actual
            # vocabulary label is BREATH*. Keep its timing and expose the
            # substitution; never silently claim the model knew the word.
            if row[2] in ("<UNK>", "BREATH*"):
                if vocabulary is None:
                    lexicon = Path(__file__).parent / ".tools/vendor/NUSAutoLyrixAlign/data/lang_asru_PHON_final_mirex/words.txt"
                    vocabulary = {line.rsplit(None, 1)[0] for line in lexicon.read_text().splitlines()}
                if word.upper() in vocabulary:
                    parser.error(f"Unexpected OOV substitution for known word: {word}")
                substitutions.append({"index": index, "word": word, "label": row[2]})
            else:
                parser.error(f"Word sequence mismatch at {index}: {row[2]} != {word}")
    segments, index = [], 0
    for line, group in zip(lines, groups):
        words = [{"word": word, "start": float(rows[index + offset][0]), "end": float(rows[index + offset][1])}
                 for offset, word in enumerate(group)]
        segments.append({"text": line, "start": words[0]["start"], "end": words[-1]["end"], "words": words})
        index += len(group)
    from stable_whisper import WhisperResult
    result = WhisperResult({"segments": segments}, force_order=False, check_sorted=True)
    result.save_as_json(str(args.output_dir / "alignment.json"))
    result.to_srt_vtt(str(args.output_dir / "alignment.srt"), word_level=False)
    run = json.loads((args.output_dir / "run.json").read_text())
    run["unknown_words"] = substitutions
    run["word_count"] = len(expected)
    (args.output_dir / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
