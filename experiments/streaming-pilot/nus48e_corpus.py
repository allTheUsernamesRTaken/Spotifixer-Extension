"""Audited original sung-phone supervision, separate from the MUSDB lyric corpus."""
from functools import lru_cache
import json
from pathlib import Path
import wave
import numpy as np
from data import HERE,sha256
from model import STRIDE,RECEPTIVE
from nus48e import CLASSES


class NusCorpus:
    def __init__(self,prepared,audit,allow_pilot=False):
        self.root=Path(prepared).resolve();self.manifest=json.loads((self.root/'manifest.json').read_text())
        self.manifest_sha256=sha256(self.root/'manifest.json');self.audit_sha256=sha256(audit)
        review=json.loads(Path(audit).read_text())
        if (self.manifest['status']!='complete' or review['status']!='complete'
                or review['corpus_manifest_sha256']!=self.manifest_sha256 or tuple(self.manifest['classes'])!=CLASSES):
            raise ValueError('Require complete hash-matched prepared/audited sung source')
        if not allow_pilot and self.manifest['scope']!='full36train12dev supplementary sung-phone corpus':
            raise ValueError('Four-recording format pilot is not the full phonetic fit')
        counts={split:sum(r['split']==split for r in self.manifest['songs']) for split in ('train','valid')}
        expected={'train':2,'valid':2} if self.manifest['scope']=='four-recording engineering pilot' else {'train':36,'valid':12}
        singers={split:len({r['singer'] for r in self.manifest['songs'] if r['split']==split}) for split in ('train','valid')}
        expected_singers={'train':1,'valid':1} if sum(expected.values())==4 else {'train':9,'valid':3}
        identities=[r['id'] for r in self.manifest['songs']];reviewed=[r['id'] for r in review['recordings']]
        if (counts!=expected or singers!=expected_singers or len(set(identities))!=len(identities) or len(set(reviewed))!=len(reviewed)
                or set(reviewed)!=set(identities)):
            raise ValueError('Incomplete prepared scope or source activity review')
        if self.manifest['source_sha256']['nus48e.py']!=sha256(HERE/'nus48e.py'):
            raise ValueError('Source ambiguity/target implementation changed')
        accepted={r['id'] for r in review['recordings'] if r['decision']=='pass_activity_timing_triage'}
        self.songs={};self.splits={'train':[],'valid':[]};groups={};self.excluded=[]
        for row in self.manifest['songs']:
            identity=row['id'];split=row['split'];singer=row['singer']
            if split not in self.splits or singer in groups and groups[singer]!=split:
                raise ValueError('Singer crosses train/development')
            groups[singer]=split
            if identity not in accepted:self.excluded.append(identity);continue
            directory=(self.root/row['directory']).resolve()
            if not directory.is_relative_to(self.root):raise ValueError('Source outside prepared corpus')
            for name in ('source.wav','audio.wav','phones.txt','targets.npz'):
                if sha256(directory/name)!=row['hashes'][name]:raise ValueError('Prepared recording or labels changed')
            with np.load(directory/'targets.npz',allow_pickle=False) as archive:
                labels=archive['labels'];known=archive['known']
            expected=max(0,(row['prepared_samples']-RECEPTIVE)//STRIDE+1)
            if (labels.shape!=(expected,) or known.shape!=labels.shape or labels.dtype.kind!='i' or known.dtype!=bool
                    or np.any((labels>=len(CLASSES))|((labels<0)&(labels!=-100))) or not np.array_equal(known,labels>=0)):
                raise ValueError('Invalid human frame targets')
            self.songs[identity]={'row':row,'audio':directory/'audio.wav','labels':labels.copy(),'known':known.copy()}
            self.splits[split].append(identity)
        if not all(self.splits.values()):raise ValueError('Need nonempty singer-held-out train/dev')

    @lru_cache(maxsize=64)
    def audio(self,identity):
        with wave.open(str(self.songs[identity]['audio'])) as handle:
            if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):raise ValueError('Expected exact prepared PCM16')
            values=np.frombuffer(handle.readframes(handle.getnframes()),dtype='<i2').astype(np.float32)/32768
        if len(values)!=self.songs[identity]['row']['prepared_samples']:raise ValueError('Prepared clock changed')
        return values

    def example(self,identity,first,frames=200,prime_seconds=8.):
        song=self.songs[identity];total=len(song['labels'])
        if not isinstance(first,int) or first<0 or frames<1 or first+frames>total or not 0<=prime_seconds<=8:
            raise ValueError('Invalid original-frame crop')
        left=first*STRIDE;right=(first+frames-1)*STRIDE+RECEPTIVE
        begin=max(0,left-round(prime_seconds*16000))//STRIDE*STRIDE;values=self.audio(identity)
        return (values[left:right].copy(),values[begin:left].copy(),song['labels'][first:first+frames].copy(),
                {'id':identity,'first':first,'frames':frames,'left':left,'right':right,'prefix_left':begin})

    def fixed_validation(self,frames=200,per_song=8):
        records=[]
        for identity in self.splits['valid']:
            last=len(self.songs[identity]['labels'])-frames
            if last<0:continue
            for first in np.linspace(0,last,per_song,dtype=int):
                target=self.songs[identity]['labels'][first:first+frames]
                if np.any(target>=0):records.append({'id':identity,'first':int(first),'frames':frames})
        return records

    def class_counts(self):
        counts=np.zeros(len(CLASSES),dtype=np.int64)
        for identity in self.splits['train']:
            labels=self.songs[identity]['labels'];counts+=np.bincount(labels[labels>=0],minlength=len(CLASSES))
        return counts
