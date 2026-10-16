"""Explicitly weak line-crop supervision with consensus voice masks.

No held-out test inputs accepted. Voice masks abstain near disputed boundaries;
agreement remains a pseudo-label, never a human accuracy claim.
"""
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import wave
import numpy as np
from data import HERE, atomic_json, sha256
from audit import check_splits, teacher_lines
from model import LABELS, RECEPTIVE, STRIDE, WINDOW


def text_ids(text):
    normalized = '|'.join(re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower().replace('’', "'")))
    return [LABELS.index(char) for char in normalized]


def validate_review(path, cohort):
    """Fail closed on incomplete/stale reviews; do not infer listening from clicks."""
    review = json.loads(path.read_text(encoding='utf-8'))
    if (review.get('selection_sha256') != sha256(cohort / 'selection.json')
            or review.get('method') not in ('human_listening_self_report','human_listening_spotcheck')
            or not review.get('reviewer', '').strip()):
        raise ValueError('A named, hash-matched listening review is required')
    plan = json.loads((cohort / 'selection.json').read_text(encoding='utf-8'))
    songs = {row['id']: row for row in plan['songs']}
    receipts = json.loads((cohort / 'mirror/audio-receipts.json').read_text(encoding='utf-8'))
    if review['method']=='human_listening_spotcheck':
        clips=review.get('clips',[]);seen=set();splits=set()
        if len(clips)<3: raise ValueError('Complete three listening spot checks')
        for clip in clips:
            identity=clip.get('id');index=clip.get('line')
            if (identity not in songs or type(index) is not int or not 0<=index<len(songs[identity]['weak_lines'])
                    or (identity,index) in seen):
                raise ValueError('Invalid/duplicate/non-pilot listening clip')
            seen.add((identity,index));splits.add(songs[identity]['split'])
            line=songs[identity]['weak_lines'][index]
            if (clip.get('wav_sha256')!=receipts['songs'][identity]['wav_sha256']
                    or clip.get('lyrics_sha256')!=songs[identity]['lyrics_sha256']
                    or clip.get('proposed_start')!=line['start'] or clip.get('proposed_end')!=line['end']):
                raise ValueError('Spot check refers to different audio/text/timings')
            if clip.get('words')!='yes' or clip.get('start')!='right' or clip.get('end')!='right':
                raise ValueError('Listening found uncertain/wrong supervision: repair the labeling recipe and recheck excerpts before fitting')
        if splits!={'train','valid'}: raise ValueError('Spot check must cover train and development')
        # Coarse judgments permit a bounded weak-label pilot, not exact human
        # timing supervision. Do not upgrade any whole song's label status.
        return {}
    accepted, counts = {}, {'train': 0, 'valid': 0}
    categories = {'exact_recording_match', 'lyric_correctness', 'global_timing_offset', 'sung_line_starts', 'singing_ends', 'instrumental_gaps'}
    for row in review.get('songs', []):
        identity = row['id']
        if identity not in songs or identity in accepted:
            raise ValueError('Review contains duplicate or non-pilot identity')
        source = songs[identity]
        if (row.get('wav_sha256') != receipts['songs'][identity]['wav_sha256']
                or row.get('lyrics_sha256') != source['lyrics_sha256']):
            raise ValueError('Review audio/lyrics changed')
        if set(row.get('checks', {})) != categories or not all(value is True for value in row['checks'].values()):
            raise ValueError('All six listening checks must be resolved explicitly')
        if len(row.get('lines', [])) != len(source['weak_lines']):
            raise ValueError('Review line count changed; repair text/source explicitly')
        previous = -1.
        for index, line in enumerate(row['lines']):
            if (line.get('index') != index or line.get('judgment') not in ('correct', 'corrected')
                    or line.get('text') != source['weak_lines'][index]['text']
                    or not all(isinstance(line.get(key), (int, float)) and math.isfinite(line[key]) for key in ('start', 'end'))
                    or not 0 <= line['start'] < line['end'] <= receipts['songs'][identity]['decoded_duration']
                    or line['start'] < previous):
                raise ValueError('Unresolved/wrong lyrics, invalid timing or ordering in review')
            previous = line['start']
        accepted[identity] = row
        counts[source['split']] += 1
    if len(accepted) < 6 or counts['train'] < 2 or counts['valid'] < 2:
        raise ValueError('Resolve six sample songs, including train and dev, before a pilot fit')
    return accepted


class Corpus:
    def __init__(self, cohort, review=None):
        self.cohort = cohort
        self.plan = json.loads((cohort / 'selection.json').read_text(encoding='utf-8'))
        held = json.loads((cohort / 'heldout-identities.json').read_text(encoding='utf-8'))
        check_splits(self.plan, held)
        receipts = json.loads((cohort / 'mirror/audio-receipts.json').read_text(encoding='utf-8'))
        if receipts.get('status') != 'complete' or receipts['selection_sha256'] != sha256(cohort / 'selection.json'):
            raise ValueError('Incomplete or changed acquisition')
        self.receipts = receipts
        self.reviews = validate_review(review, cohort) if review else {}
        self.teachers = teacher_lines(self.plan)
        self.songs = {row['id']: row for row in self.plan['songs']}
        self.records = {'train': [], 'valid': []}
        self.rejects = {}
        for song in self.plan['songs']:
            lines = self.reviews.get(song['id'], {}).get('lines', song['weak_lines'])
            duration = receipts['songs'][song['id']]['decoded_duration']
            for index, line in enumerate(lines):
                # No neighbor's labeled words in a crop. Avoid padding over
                # known overlap; unknown/missing words are a supervision risk.
                left = max(0, line['start']-.25, lines[index-1]['end'] if index else 0)
                right = min(duration, line['end']+.25, lines[index+1]['start'] if index+1 < len(lines) else duration)
                left = math.floor(left*16000/STRIDE)*STRIDE
                right = round(right*16000)
                targets = text_ids(line['text'])
                minimum = len(targets)+sum(a==b for a,b in zip(targets, targets[1:]))
                if (not targets or not 8000 <= right-left <= WINDOW
                        or (right-left-RECEPTIVE)//STRIDE+1 < minimum):
                    self.rejects['invalid_or_long_ctc_crop'] = self.rejects.get('invalid_or_long_ctc_crop', 0)+1
                    continue
                self.records[song['split']].append({'id': song['id'], 'line': index, 'left': left, 'right': right,
                    'targets': targets, 'text': line['text'], 'label_status': 'human_corrected_sample' if song['id'] in self.reviews else 'unreviewed_model_generated'})
            teachers = self.teachers.get(song['id'])
            if song['id'] in self.reviews or (teachers and len(teachers) == len(lines)):
                intervals = []
                for index, line in enumerate(lines):
                    other = line if song['id'] in self.reviews else teachers[index]
                    intervals.append((max(0,min(line['start'],other['start'])-.5),
                                      min(duration,max(line['end'],other['end'])+.5)))
                merged = []
                for start, end in sorted(intervals):
                    if merged and start <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(end,merged[-1][1]))
                    else:
                        merged.append((start,end))
                previous = 0.
                for start, end in merged+[(duration,duration)]:
                    left = math.ceil(previous*16000/STRIDE)*STRIDE
                    right = math.floor(start*16000/STRIDE)*STRIDE
                    while right-left >= 8000:
                        last = min(right,left+WINDOW)
                        self.records[song['split']].append({'id':song['id'],'line':-1,'left':left,'right':last,
                            'targets':[],'text':'','label_status':'human_reviewed_gap' if song['id'] in self.reviews else 'unreviewed_two_teacher_gap'})
                        left = last
                    previous = end

    @lru_cache(maxsize=4)
    def audio(self, identity):
        path = self.cohort / 'audio' / identity / 'audio.wav'
        if sha256(path) != self.receipts['songs'][identity]['wav_sha256']:
            raise ValueError('Immutable training audio changed')
        with wave.open(str(path)) as handle:
            if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (16000, 1, 2):
                raise ValueError('Expected 16 kHz mono PCM16')
            return np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2').astype(np.float32)/32768

    def example(self, record):
        identity = record['id']; left, right = record['left'], record['right']
        pcm = self.audio(identity)[left:right].copy()
        if len(pcm) != right-left:
            raise ValueError('Training crop truncated')
        times = (left+np.arange((len(pcm)-RECEPTIVE)//STRIDE+1)*STRIDE+RECEPTIVE/2)/16000
        labels = self.reviews.get(identity, {}).get('lines', self.songs[identity]['weak_lines'])
        target, known = np.zeros(len(times), dtype=np.float32), np.zeros(len(times), dtype=bool)
        teachers = self.teachers.get(identity)
        if identity in self.reviews or (teachers and len(teachers) == len(labels)):
            # Conservative interior positives and distant union-gap negatives.
            union = np.zeros(len(times), dtype=bool)
            positive = np.zeros(len(times), dtype=bool)
            for index, line in enumerate(labels):
                other = line if identity in self.reviews else teachers[index]
                union |= (times >= min(line['start'],other['start'])-.5) & (times <= max(line['end'],other['end'])+.5)
                positive |= (times >= max(line['start'],other['start'])+.15) & (times <= min(line['end'],other['end'])-.15)
            known = positive | ~union
            target[positive] = 1
        return pcm, np.asarray(record['targets'], dtype=np.int64), target, known
