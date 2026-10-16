"""Community-chart training inputs, with source identity and honest label status.

The three exposed recordings are an engineering diagnostic, not a 200-song pilot
or untouched evaluation. A positive owner spot check does not certify every note.
No alignment teacher or pretrained acoustic features are read.
"""
from functools import lru_cache
import json
import math
import wave
import numpy as np
from corpus import text_ids
from data import sha256
from model import RECEPTIVE, STRIDE, WINDOW


def check_owner_report(report, manifest_hash, identities):
    if (report.get('method')!='owner_chat_report_after_listening'
            or report.get('review_manifest_sha256')!=manifest_hash
            or report.get('song_level_spotcheck_result')!='provisionally_positive'
            or set(report.get('song_ids',[]))!=set(identities)
            or not report.get('owner_statement','').strip()
            or report.get('whole_song_accuracy_certified') is not False):
        raise ValueError('Expected the actual hash-matched owner song-level report; no synthetic QA or inferred gold labels')


def chart_crops(identity, chart, duration):
    """Keep complete supplied phrases, exclude neighboring words and long crops."""
    rows=[];phrases=chart['phrases']
    for index,line in enumerate(phrases):
        left=max(0,line['start']-.25,phrases[index-1]['end'] if index else 0)
        right=min(duration,line['end']+.25,phrases[index+1]['start'] if index+1<len(phrases) else duration)
        left=math.ceil(left*16000/STRIDE)*STRIDE;right=math.floor(right*16000)
        targets=text_ids(line['text'])
        minimum=len(targets)+sum(a==b for a,b in zip(targets,targets[1:]))
        if (targets and 8000<=right-left<=WINDOW
                and (right-left-RECEPTIVE)//STRIDE+1>=minimum):
            rows.append({'id':identity,'line':index,'left':left,'right':right,'targets':targets,
                         'text':line['text'],'label_status':'community_chart_song_spotchecked_not_word_verified'})
    # These are supplied-chart gaps, not certified absence of omitted vocals.
    intervals=[]
    for note in chart['notes']:
        start,end=max(0,note['start']-.5),min(duration,note['end']+.5)
        if intervals and start<=intervals[-1][1]: intervals[-1]=(intervals[-1][0],max(end,intervals[-1][1]))
        else: intervals.append((start,end))
    previous=0.
    for start,end in intervals+[(duration,duration)]:
        left=math.ceil(previous*16000/STRIDE)*STRIDE;right=math.floor(start*16000/STRIDE)*STRIDE
        while right-left>=8000:
            last=min(right,left+WINDOW)
            rows.append({'id':identity,'line':-1,'left':left,'right':last,'targets':[],'text':'',
                         'label_status':'community_chart_gap_not_certified_silence'})
            left=last
        previous=end
    return rows


class HumanCorpus:
    def __init__(self, cohort, review):
        self.cohort=cohort.resolve()
        manifest=cohort/'manifest.json';state=json.loads(manifest.read_text(encoding='utf-8'))
        songs=state['songs']
        check_owner_report(json.loads(review.read_text(encoding='utf-8')),sha256(manifest),songs)
        if state.get('status')!='complete' or set(songs)!={'human01','human02','human03'}:
            raise ValueError('This diagnostic accepts only the frozen three exposed chart/source pairs')
        self.plan={'source':'community_chart_diagnostic','evaluation_role':'exposed_regression_only'}
        self.records={'train':[],'valid':[]};self.songs={};artists=set()
        for identity,row in sorted(songs.items()):
            artist=row['artist'].casefold().strip()
            if artist in artists: raise ValueError('Artist overlap in diagnostic train/development split')
            artists.add(artist)
            audio=(cohort/row['audio'].lstrip('/')).resolve()
            if not audio.is_relative_to(self.cohort): raise ValueError('Audio outside frozen source directory')
            converted=audio.parent/'converted.json'
            if sha256(converted)!=row['converted_sha256']: raise ValueError('Converted supplied chart changed')
            chart=json.loads(converted.read_text(encoding='utf-8'))
            if row.get('automatic_alignment_applied') is not False: raise ValueError('Expected original chart timings')
            split='valid' if identity=='human03' else 'train'  # Frozen by identity, before observing losses.
            self.songs[identity]={'row':row,'audio':audio,'chart':chart,'split':split}
            self.records[split].extend(chart_crops(identity,chart,row['duration']))
        if not all(self.records.values()): raise ValueError('Empty diagnostic split')

    @lru_cache(maxsize=3)
    def audio(self,identity):
        song=self.songs[identity];path=song['audio']
        if sha256(path)!=song['row']['wav_sha256']: raise ValueError('Frozen source audio changed')
        with wave.open(str(path)) as handle:
            if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):
                raise ValueError('Expected normalized 16kHz mono PCM16')
            return np.frombuffer(handle.readframes(handle.getnframes()),dtype='<i2').astype(np.float32)/32768

    def example(self,record):
        left,right=record['left'],record['right'];pcm=self.audio(record['id'])[left:right].copy()
        if len(pcm)!=right-left: raise ValueError('Truncated source crop')
        times=(left+np.arange((len(pcm)-RECEPTIVE)//STRIDE+1)*STRIDE+RECEPTIVE/2)/16000
        positive=np.zeros(len(times),dtype=bool);near=np.zeros(len(times),dtype=bool)
        for note in self.songs[record['id']]['chart']['notes']:
            positive|=(times>=note['start']+.06)&(times<=note['end']-.06)
            near|=(times>=note['start']-.5)&(times<=note['end']+.5)
        return pcm,np.asarray(record['targets'],dtype=np.int64),positive.astype(np.float32),positive|~near
