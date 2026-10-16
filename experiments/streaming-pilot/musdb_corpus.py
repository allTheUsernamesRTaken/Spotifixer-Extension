"""Author-transcribed MUSDB sections for CTC, without fabricated word times.

Use exact annotated sections, not forced word splits. A vocal section can contain
pauses: its entire duration MUST NOT be labeled singing. Optional activity uses
deterministic energy in original vocal stems, a weak proxy distinct from human
lyrics/section labels. No stem or recording-wide statistic enters inference.
"""
from functools import lru_cache
import json
import math
import wave
import numpy as np
from corpus import text_ids
from data import sha256
from model import RECEPTIVE,STRIDE
from prepare_musdb import artist_key


def section_crops(identity,labels,duration):
    rows=[];rejected={}
    for index,section in enumerate(labels):
        kind=section['vocals']
        if not (section['clean_ctc_candidate'] or kind=='d' and not section['ambiguity_flag']):
            rejected['ambiguous_polyphonic_or_empty']=rejected.get('ambiguous_polyphonic_or_empty',0)+1;continue
        targets=text_ids(section['text']) if kind!='d' else []
        # Never extend a transcript's section into an unlabeled neighbor. Source
        # boundaries are coarse, so do not claim these crops have exact onsets.
        left=math.ceil(section['start']*16000/STRIDE)*STRIDE
        right=math.floor(min(duration,section['end'])*16000)
        minimum=len(targets)+sum(a==b for a,b in zip(targets,targets[1:]))
        if not .5*16000<=right-left<=12*16000 or kind!='d' and not targets or (right-left-RECEPTIVE)//STRIDE+1<minimum:
            rejected['duration_or_ctc']=rejected.get('duration_or_ctc',0)+1;continue
        # Overlap with a competing section invalidates an empty-CTC gap.
        if kind=='d' and any(s['vocals']!='d' and s['start']<right/16000 and s['end']>left/16000 for s in labels):
            rejected['overlapping_gap']=rejected.get('overlapping_gap',0)+1;continue
        rows.append({'id':identity,'line':index,'left':left,'right':right,'targets':targets,
                     'text':section['text'] if kind!='d' else '',
                     'label_status':'author_transcribed_section_not_exact_sung_boundaries',
                     'vocals':kind})
    return rows,rejected


class MusdbCorpus:
    def __init__(self,cohort,review=None,voice_proxy=True):
        self.cohort=cohort.resolve();manifest=cohort/'manifest.json'
        self.voice_proxy=voice_proxy
        state=json.loads(manifest.read_text(encoding='utf-8'))
        if state.get('status')!='complete' or not state.get('test_policy','').startswith('Directory metadata only'):
            raise ValueError('Expected completed exact-source preparation with sealed test payloads')
        self.plan={'source':'musdb_author_sections','evaluation_role':'train_development_no_word_timing_gold'}
        self.records={'train':[],'valid':[]};self.songs={};self.rejects={}
        held={artist_key(name.rsplit('/',1)[-1].replace('.stem.mp4','')) for name in state['test_identities']}
        groups={}
        if review is not None:
            report=json.loads(review.read_text(encoding='utf-8'))
            accepted_manifest=sha256(manifest);binding=state.get('listening_audit_binding')
            if binding and report.get('manifest_sha256')==binding['manifest_sha256']:
                for identity,original in binding['songs'].items():
                    current=next((s for s in state['songs'] if s['id']==identity),None)
                    if (current is None or any(current[k]!=original[k] for k in ('member','split'))
                            or any(current['hashes'][k]!=original['hashes'][k] for k in ('audio.wav','sections.json'))):
                        raise ValueError('Listening sample source changed while expanding corpus')
                accepted_manifest=binding['manifest_sha256']
            if (report.get('manifest_sha256')!=accepted_manifest or report.get('method') not in ('human_musdb_section_spotcheck','owner_chat_report_after_listening')
                    or not report.get('reviewer','').strip()):raise ValueError('Expected actual hash-matched section listening review')
            owner_report=report['method']=='owner_chat_report_after_listening'
            if owner_report:
                if (report.get('scope')!='all_12_prepared_checks' or report.get('checks_reviewed')!=12
                        or report.get('no_issues_reported') is not True or not report.get('owner_statement','').strip()
                        or report.get('whole_song_accuracy_certified') is not False
                        or report.get('exact_sung_boundaries_certified') is not False):
                    raise ValueError('Expected actual scoped owner report, not inferred gold labels')
            checked=report.get('songs',[])
            if owner_report and sum(len(s.get('checks',[])) for s in checked)!=12:
                raise ValueError('Owner report must bind the twelve actual source checks')
            if len(checked)<6 or len({s.get('id') for s in checked})!=len(checked):raise ValueError('Resolve six source recordings first')
            song_ids={s['id'] for s in state['songs']}
            for song in checked:
                if song.get('id') not in song_ids or len(song.get('checks',[]))<2:
                    raise ValueError('Invalid or incomplete source review')
                original=next(s for s in state['songs'] if s['id']==song['id'])
                if song.get('wav_sha256')!=original['hashes']['audio.wav'] or song.get('sections_sha256')!=original['hashes']['sections.json']:
                    raise ValueError('Review source hashes differ')
                labels=json.loads((cohort/original['directory']/'sections.json').read_text())
                seen=set()
                for check in song['checks']:
                    index=check.get('section_index')
                    if type(index) is not int or not 0<=index<len(labels) or index in seen:
                        raise ValueError('Invalid/duplicate listening section')
                    seen.add(index);label=labels[index]
                    if (check.get('start')!=label['start'] or check.get('end')!=label['end']
                            or check.get('text_sha256')!=__import__('hashlib').sha256(label['text'].encode()).hexdigest()):
                        raise ValueError('Review section identity differs')
                if not owner_report and any(c.get('words')!='right' or c.get('recording')!='right' or c.get('truncation')!='clear' for c in song['checks']):
                    raise ValueError('Unresolved source or transcription errors; quarantine before fit')
        for row in state['songs']:
            identity=row['id'];split=row['split'];key=row['artist_key']
            if split not in self.records or key in held or key in groups and groups[key]!=split:
                raise ValueError('Artist overlap or invalid split')
            groups[key]=split
            directory=(cohort/row['directory']).resolve()
            if not directory.is_relative_to(self.cohort):raise ValueError('Source outside frozen corpus')
            for name in ('sections.json','audio.wav')+(('original-vocals.wav',) if voice_proxy else ()):
                if sha256(directory/name)!=row['hashes'][name]:raise ValueError('Source sections/audio changed')
            labels=json.loads((directory/'sections.json').read_text())
            rows,rejects=section_crops(identity,labels,row['duration_seconds'])
            self.songs[identity]={'row':row,'audio':directory/'audio.wav','labels':labels,'split':split}
            self.records[split].extend(rows)
            for name,count in rejects.items():self.rejects[name]=self.rejects.get(name,0)+count
        if not all(self.records.values()):raise ValueError('Empty source train/dev split')
        if review is not None:
            reviewed={s['id'] for s in checked}
            if {self.songs[identity]['split'] for identity in reviewed}!={'train','valid'}:
                raise ValueError('Listening sample must cover both source splits')

    @lru_cache(maxsize=128)
    def audio(self,identity):
        path=self.songs[identity]['audio']
        with wave.open(str(path)) as handle:
            if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):
                raise ValueError('Expected16kHz mono PCM16 mixture')
            return np.frombuffer(handle.readframes(handle.getnframes()),dtype='<i2').astype(np.float32)/32768

    @lru_cache(maxsize=128)
    def activity_proxy(self,identity):
        """Full-track training-target statistics only; never replay input.

        Studio stem energy can include breaths/bleed and miss quiet singing.
        Mark positives only well above its low-energy floor, and abstain between
        thresholds. No automatic model generates lyric text or timing.
        """
        path=self.songs[identity]['audio'].with_name('original-vocals.wav')
        with wave.open(str(path)) as handle:
            if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):
                raise ValueError('Expected16kHz original vocal PCM')
            values=np.frombuffer(handle.readframes(handle.getnframes()),dtype='<i2').astype(np.float64)/32768
        if len(values)!=len(self.audio(identity)):raise ValueError('Mixture/vocal sample clocks differ')
        starts=np.arange(0,len(values)-RECEPTIVE+1,STRIDE)
        squared=np.r_[0,np.cumsum(values*values)]
        rms=np.sqrt(np.maximum(0,(squared[starts+RECEPTIVE]-squared[starts])/RECEPTIVE))
        reference=float(np.quantile(rms,.95)) if len(rms) else 0.
        return rms,max(.001,reference*.1),max(.0003,reference*.025)

    def example(self,record):
        left,right=record['left'],record['right'];pcm=self.audio(record['id'])[left:right].copy()
        if len(pcm)!=right-left:raise ValueError('Truncated mixture section')
        times=(left+np.arange((len(pcm)-RECEPTIVE)//STRIDE+1)*STRIDE+RECEPTIVE/2)/16000
        known=np.zeros(len(times),dtype=bool);voice=np.zeros(len(times),dtype=np.float32)
        source=self.songs[record['id']]['labels'][record['line']]
        interior=(times>=source['start']+.3)&(times<=source['end']-.3)
        if self.voice_proxy:
            rms,high,low=self.activity_proxy(record['id'])
            energy=rms[left//STRIDE:left//STRIDE+len(times)]
            if len(energy)!=len(times):raise ValueError('Vocal proxy clock differs')
            if record['vocals']=='d':known=interior&(energy<low)
            else:
                known=interior&(energy>high);voice[known]=1.
        elif record['vocals']=='d':known=interior
        return pcm,np.asarray(record['targets'],dtype=np.int64),voice,known
