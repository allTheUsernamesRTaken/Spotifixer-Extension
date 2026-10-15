"""Strict conversion of the released NUS transcript normalization and CTM.

Mirror PreProcessing.GetLyrics, including makin' -> MAKING, hyphen splits and
removed parenthetical tokens. Every source line remains in the result. No fuzzy
word matching or timestamp reference is used; all transformations are recorded.
"""
import math
from pathlib import Path
import re
from .core import ROOT

VOCABULARY = ROOT/"experiments/lyrics-alignment/.tools/vendor/NUSAutoLyrixAlign/data/lang_asru_PHON_final_mirex/words.txt"


def model_tokens(line):
    stripped = re.sub(r'[,\.!?"\n]','',line.lower())
    tokens,changes = [],[]
    for surface in stripped.split(' '):
        if not surface: continue
        normalized = surface
        if '(' in normalized or ')' in normalized:
            changes.append({"surface":surface,"model_tokens":[],"reason":"upstream_parenthetical_removal"})
            continue
        if normalized[-1] == "'": normalized = normalized.replace("'",'g')
        if normalized in ("'cause","'head"): normalized = normalized[1:]
        if normalized.startswith("'"): normalized = normalized[1:]
        normalized = normalized.replace('-',' ').replace('_',"'")
        expanded = normalized.upper().split()
        tokens.extend(expanded)
        if expanded != [surface.upper()]:
            changes.append({"surface":surface,"model_tokens":expanded,"reason":"upstream_GetLyrics_normalization"})
    return tokens,changes


def convert_ctm(lines,rows,duration,model_lines=None,vocabulary=None):
    if model_lines is None: model_lines = lines
    if len(lines)!=len(model_lines): raise ValueError("Prepared lyrics changed line count")
    normalize_display = lambda s: re.sub(r"\W+","",s.lower().replace("’","'").replace("‘","'"))
    if any(normalize_display(a)!=normalize_display(b) for a,b in zip(lines,model_lines)):
        raise ValueError("Prepared lyrics changed display text")
    targets,groups,normalizations = [],[],[]
    for index,line in enumerate(model_lines):
        tokens,changes = model_tokens(line)
        groups.append(tokens); targets.extend(tokens)
        normalizations.extend({"line_index":index,**change} for change in changes)
    if len(rows)!=len(targets):
        raise ValueError(f"NUS produced {len(rows)} of {len(targets)} normalized words; no partial scoring")
    if vocabulary is None:
        vocabulary = {line.rsplit(None,1)[0] for line in VOCABULARY.read_text().splitlines()}
    substitutions = []
    previous = -1.
    for index,(row,target) in enumerate(zip(rows,targets)):
        start,end = row["start"],row["end"]
        if not (math.isfinite(start) and math.isfinite(end) and 0<=start<=end<=duration+.05) or start<previous:
            raise ValueError("Invalid or nonmonotonic CTM boundary")
        previous = start
        if row["word"].upper()!=target:
            if row["word"] not in ("BREATH*","<UNK>") or target in vocabulary:
                raise ValueError(f"Word mismatch at {index}: {row['word']} != {target}")
            substitutions.append({"index":index,"word":target,"label":row["word"]})
    segments,offset = [],0
    oov_indices = {x["index"] for x in substitutions}
    for index,(text,tokens) in enumerate(zip(lines,groups)):
        selected = rows[offset:offset+len(tokens)]
        words = [{"word":token,"start":row["start"],"end":row["end"]} for token,row in zip(tokens,selected)]
        confident_enough = bool(selected) and selected[-1]["end"]>selected[0]["start"] and any(i not in oov_indices for i in range(offset,offset+len(tokens)))
        segments.append({"text":text,"start":selected[0]["start"] if confident_enough else None,
                         "end":selected[-1]["end"] if confident_enough else None,"words":words,
                         "enabled":confident_enough,"reason":None if confident_enough else "no_supported_timing"})
        offset += len(tokens)
    return {"segments":segments,"normalizations":normalizations,"unknown_words":substitutions,
            "normalized_word_count":len(targets),"unsupported_lines":sum(not s["enabled"] for s in segments)}
