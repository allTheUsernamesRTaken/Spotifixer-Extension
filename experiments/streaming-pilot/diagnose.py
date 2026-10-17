"""CPU-only acoustic learning diagnosis on frozen train/dev sections.

No test inputs, tracker fitting or parameter updates. Empty greedy transcripts
and sensitivity controls help distinguish a loss decrease from useful learning.
These diagnostics are not first-listen highlighting quality.
"""
import argparse
import json
from pathlib import Path
import shutil
from time import time
import wave
import numpy as np
import torch
from data import HERE,atomic_json,sha256
from incremental_model import IncrementalAcoustic,supervised_chunk
from model import STRIDE
from musdb_corpus import MusdbCorpus
from train import edit_distance


def diagnose(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    args.output.mkdir(parents=True,exist_ok=False)
    checkpoint=args.output/'checkpoint.pt';shutil.copyfile(args.checkpoint,checkpoint)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if state['contract'].get('architecture') not in ('incremental','mel') or state['contract'].get('source')!='musdb':
        raise ValueError('Expected own incremental manual-section fit')
    torch.set_num_threads(4)
    if state['contract']['architecture']=='mel':
        from mel_model import MelAcoustic
        model=MelAcoustic().eval()
    else:model=IncrementalAcoustic().eval()
    model.load_state_dict(state['model'])
    corpus=MusdbCorpus(args.cohort,args.review)
    if sha256(args.cohort/'manifest.json')!=state['contract']['selection_sha256']:
        raise ValueError('Diagnostic source differs from fit')
    source=args.output/'source';source.mkdir()
    for name in ('diagnose.py','train.py','model.py','incremental_model.py','musdb_corpus.py','mel_model.py'):
        shutil.copyfile(HERE/name,source/name)
    run={'schema':1,'meaning':'learning diagnosis only; no first-listen quality claim','checkpoint_step':state['step'],
         'checkpoint_sha256':sha256(checkpoint),'checkpoint_source':str(args.checkpoint.resolve()),
         'cohort_sha256':sha256(args.cohort/'manifest.json'),'review_sha256':sha256(args.review),
         'source_sha256':{p.name:sha256(p) for p in source.iterdir()},'device':'cpu','records':[]}
    def emissions(record,values,reset=False,vocals=False):
        left=record['left'];start=max(0,left-round(state['contract']['context_priming_seconds']*16000))//STRIDE*STRIDE
        if vocals:
            # Exact co-packaged original studio stem, verified by MusdbCorpus;
            # oracle diagnostic input only, never available to live inference.
            with wave.open(str(corpus.songs[record['id']]['audio'].with_name('original-vocals.wav'))) as handle:
                handle.setpos(start);prefix=np.frombuffer(handle.readframes(left-start),dtype='<i2').astype(np.float32)/32768
                values=np.frombuffer(handle.readframes(record['right']-left),dtype='<i2').astype(np.float32)/32768
        else:prefix=corpus.audio(record['id'])[start:left]
        context=torch.from_numpy(prefix.copy())[None] if len(prefix) else None
        if reset:context=None
        with torch.inference_mode():return supervised_chunk(model,torch.from_numpy(values)[None],context)
    def ctc_score(log_probs,targets):
        value=torch.nn.functional.ctc_loss(log_probs.transpose(0,1),torch.tensor(targets,dtype=torch.int64),
                                          [log_probs.shape[1]],[len(targets)],reduction='sum',zero_infinity=False)
        return float(value)/max(1,len(targets))
    for split,records in corpus.records.items():
        selected=[]
        for vocal in (True,False):
            group=[r for r in records if bool(r['targets'])==vocal]
            if group:selected.extend(group[index] for index in np.linspace(0,len(group)-1,min(args.per_kind,len(group)),dtype=int))
        for record in selected:
            if time()>=args.deadline:raise TimeoutError('Work-period deadline')
            pcm,target,voice,known=corpus.example(record)
            logits,activity=emissions(record,pcm);probabilities=logits.log_softmax(-1)
            decoded=logits[0].argmax(-1);ids=[v for v in torch.unique_consecutive(decoded).tolist() if v]
            frame_probs=probabilities[0].exp().numpy();prediction=activity[0].sigmoid().numpy()
            row={k:record[k] for k in ('id','line','label_status')}
            row.update(split=split,characters=len(target),character_errors=edit_distance(ids,target.tolist()),
                decoded_characters=len(ids),frames=len(decoded),blank_fraction=float((decoded==0).float().mean()),
                mean_blank_probability=float(frame_probs[:,0].mean()),
                mean_logit_time_std=float(logits[0].std(dim=0).mean()),
                mean_voice_probability=float(prediction.mean()),
                proxy_positive_probability=float(prediction[known&(voice==1)].mean()) if np.any(known&(voice==1)) else None,
                proxy_negative_probability=float(prediction[known&(voice==0)].mean()) if np.any(known&(voice==0)) else None,
                correct_text_ctc=ctc_score(probabilities,record['targets']))
            if len(target):
                silent,_=emissions(record,np.zeros_like(pcm));silent_probs=silent.log_softmax(-1)
                reverse,_=emissions(record,pcm[::-1].copy())
                row.update(silent_audio_ctc=ctc_score(silent_probs,record['targets']),
                    reversed_audio_ctc=ctc_score(reverse.log_softmax(-1),record['targets']),
                    mean_probability_change_vs_silence=float(np.abs(frame_probs-silent_probs[0].exp().numpy()).mean()),
                    greedy_nonblank_frames=int((decoded!=0).sum()))
                if getattr(args,'extended_controls',False):
                    controls={}
                    for name,reset,vocals in (('reset_mixture',True,False),('primed_original_vocals',False,True),
                                              ('reset_original_vocals',True,True)):
                        control,_=emissions(record,pcm,reset=reset,vocals=vocals)
                        controls[name]=ctc_score(control.log_softmax(-1),record['targets'])
                    reversed_target=record['targets'][::-1]
                    # Audio/time reversal and target reversal preserve length and
                    # adjacent-repeat count. The interaction controls for a
                    # transcript prior that simply prefers English word order.
                    controls['real_audio_reversed_target_ctc']=ctc_score(probabilities,reversed_target)
                    controls['reversed_audio_reversed_target_ctc']=ctc_score(reverse.log_softmax(-1),reversed_target)
                    controls['temporal_text_interaction']=(controls['real_audio_reversed_target_ctc']-row['correct_text_ctc'])-(controls['reversed_audio_reversed_target_ctc']-row['reversed_audio_ctc'])
                    row['controls']=controls
            run['records'].append(row)
            atomic_json(args.output/'diagnosis.json',run)
    run['summary']={}
    for split in corpus.records:
        records=[r for r in run['records'] if r['split']==split];text=[r for r in records if r['characters']]
        run['summary'][split]={'examples':len(records),'text_examples':len(text),
            'character_error_rate':sum(r['character_errors'] for r in records)/max(1,sum(r['characters'] for r in records)),
            'empty_text_decodes':sum(r['decoded_characters']==0 for r in text),
            'mean_text_blank_probability':float(np.mean([r['mean_blank_probability'] for r in text])),
            'mean_text_logit_time_std':float(np.mean([r['mean_logit_time_std'] for r in text])),
            'mean_text_ctc':float(np.mean([r['correct_text_ctc'] for r in text])),
            'mean_silent_audio_ctc':float(np.mean([r['silent_audio_ctc'] for r in text])),
            'mean_reversed_audio_ctc':float(np.mean([r['reversed_audio_ctc'] for r in text])),
            'mean_probability_change_vs_silence':float(np.mean([r['mean_probability_change_vs_silence'] for r in text]))}
        if text and 'controls' in text[0]:
            run['summary'][split]['mean_controls']={key:float(np.mean([r['controls'][key] for r in text])) for key in text[0]['controls']}
    run['extended_controls']=bool(getattr(args,'extended_controls',False))
    run['control_limits']='Original vocals are oracle diagnostic inputs. Reset controls change history. Temporal interaction is a diagnostic, not accuracy or a significance test.'
    atomic_json(args.output/'diagnosis.json',run)
    print(json.dumps({'checkpoint_step':run['checkpoint_step'],'summary':run['summary']},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--cohort',type=Path,required=True)
    parser.add_argument('--review',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--per-kind',type=int,default=8);parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--extended-controls',action='store_true',help='Compare reset history, exact original vocals and audio/target reversal; oracle diagnosis only')
    args=parser.parse_args()
    if args.per_kind<1:parser.error('Need a nonempty diagnostic sample')
    diagnose(args)
