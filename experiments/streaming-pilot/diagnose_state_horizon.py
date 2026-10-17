"""Measure8s training priming versus continuous cached state on fixed dev audio.

Three longest accepted recordings, one per development singer, chosen from
duration metadata. Full-past priming is a phase/state parity control. Human
labels score fixed acoustic predictions; no lyric-highlighting success claim.
"""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from data import HERE,atomic_json,sha256
from model import STRIDE
from nus48e_corpus import NusCorpus
from phone_onset_model import PhoneOnsetEventAcoustic,supervised_onsets
from diagnose_onset_matching import received_full_outputs
from recovery import utc_now


def crop_outputs(model,pcm,prefix,positive_weight):
    with torch.no_grad():
        dense,onset,voice=supervised_onsets(model,torch.from_numpy(pcm)[None],torch.from_numpy(prefix)[None] if len(prefix) else None)
    return dense[0].log_softmax(-1).numpy(),(onset[0]-np.log(positive_weight)).sigmoid().numpy(),voice[0].sigmoid().numpy()


def diagnose(args):
    if args.output.exists():raise FileExistsError('Preserve frozen state-horizon diagnosis')
    torch.set_num_threads(4);corpus=NusCorpus(args.corpus,args.audit)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True);contract=saved['contract'];base=contract['parent_contract']
    if contract['architecture']!='mel_phone_frame_onset_events' or contract['nus_manifest_sha256']!=corpus.manifest_sha256:
        raise ValueError('Expected matching original own timed-onset source')
    for name in ('phone_onset_model.py','phone_model.py','mel_model.py','incremental_model.py','model.py'):
        if contract['sources'][name]!=sha256(HERE/name):raise ValueError('Acoustic implementation changed')
    weight=contract['onset_statistics']['positive_weight'];model=PhoneOnsetEventAcoustic(base['class_weights'],weight,contract['seed']).eval()
    model.load_state_dict(saved['model'],strict=True);by_singer={}
    for identity in corpus.splits['valid']:
        row=corpus.songs[identity]['row'];singer=row['singer']
        if singer not in by_singer or row['duration_seconds']>corpus.songs[by_singer[singer]]['row']['duration_seconds']:
            by_singer[singer]=identity
    scores=[];all_disagreements=all_frames=full_correct=limited_correct=0
    for identity in by_singer.values():
        raw,onset,voice=received_full_outputs(model,corpus.audio(identity));rows=[]
        if len(raw)!=len(corpus.songs[identity]['labels']):raise ValueError('Continuous original frame clock changed')
        fixed=[row for row in corpus.fixed_validation() if row['id']==identity]
        for record in fixed:
            pcm,prefix,target,_=corpus.example(identity,record['first'],record['frames']);first=record['first'];last=first+len(target)
            short,boundary,active=crop_outputs(model,pcm,prefix,weight);actual=raw[first:last]
            known=target>0;full_prediction=actual.argmax(-1);limited_prediction=short.argmax(-1)
            all_frames+=int(known.sum());full_correct+=int(np.sum((full_prediction==target)&known));limited_correct+=int(np.sum((limited_prediction==target)&known))
            disagreements=int(np.sum((full_prediction!=limited_prediction)&known));all_disagreements+=disagreements
            rows.append({**record,'start_seconds':first*.02,'voiced_frames':int(known.sum()),'voiced_class_disagreements':disagreements,
                'max_log_probability_difference':float(np.max(np.abs(actual-short))),
                'mean_log_probability_difference':float(np.mean(np.abs(actual-short))),
                'max_onset_probability_difference':float(np.max(np.abs(onset[first:last]-boundary))),
                'max_voice_probability_difference':float(np.max(np.abs(voice[first:last]-active))),
                'voice_gate_point6_disagreements':int(np.sum((voice[first:last]>=.6)!=(active>=.6)))})
        # Recompute the last crop with all past samples, preserving spectral phase.
        record=fixed[-1];pcm,_,_,_=corpus.example(identity,record['first'],record['frames'])
        full_prefix=corpus.audio(identity)[:record['first']*STRIDE];exact,events,activity=crop_outputs(model,pcm,full_prefix,weight)
        first=record['first'];last=first+record['frames']
        parity={'max_log_probability_difference':float(np.max(np.abs(exact-raw[first:last]))),
            'max_onset_probability_difference':float(np.max(np.abs(events-onset[first:last]))),
            'max_voice_probability_difference':float(np.max(np.abs(activity-voice[first:last])))}
        scores.append({'id':identity,'singer':corpus.songs[identity]['row']['singer'],
            'duration_seconds':corpus.songs[identity]['row']['duration_seconds'],'fixed_crops':rows,'full_past_parity':parity})
    report={'schema':1,'recorded_at':utc_now(),'mode':'fixed original dev acoustic state-horizon diagnostic, not highlighting or a new timing benchmark',
        'checkpoint_sha256':sha256(args.checkpoint),'checkpoint_step':saved['step'],'manifest_sha256':corpus.manifest_sha256,
        'audit_sha256':corpus.audit_sha256,'source_sha256':{name:sha256(HERE/name) for name in ('diagnose_state_horizon.py','diagnose_onset_matching.py','phone_onset_model.py','incremental_model.py')},
        'selection':'longest accepted development performance per singer by original metadata, before outcomes',
        'recordings':scores,'aggregate':{'voiced_frames':all_frames,'voiced_class_disagreements':all_disagreements,
            'continuous_raw_voiced_phone_accuracy':full_correct/max(1,all_frames),'eight_second_primed_raw_voiced_phone_accuracy':limited_correct/max(1,all_frames)},
        'limits':'three already exposed development performances/compositions overlap;24fixed4s windows;8s approximation measured only here, not all songs or mixtures; no model/tracker/normalization/threshold changed and no future audio enters either prediction'}
    args.output.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(__file__,args.output.with_suffix('.source.py'))
    atomic_json(args.output,report);print(json.dumps({'aggregate':report['aggregate'],'full_past_parity':[row['full_past_parity'] for row in scores]}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','corpus','audit','output'):parser.add_argument('--'+name,type=Path,required=True)
    diagnose(parser.parse_args())
