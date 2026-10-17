"""Frozen sequence deletions/insertions and peak correctness on NUS dev audio.

Clean, primed source diagnosis, not received highlighting or independent test.
Original manual phone intervals define sequence references; no teacher labels.
"""
import argparse
import json
from pathlib import Path
from time import time
import numpy as np
import torch
from data import HERE,atomic_json,sha256
from nus48e_corpus import NusCorpus
from nus_phone_sequences import NusPhoneSequences
from phone_sequence import PhoneSequenceAcoustic,sequence_supervised_chunk
from train import edit_distance


def edit_breakdown(reference,hypothesis):
    previous=[(j,(0,0,j)) for j in range(len(hypothesis)+1)]
    for i,wanted in enumerate(reference,1):
        row=[(i,(0,i,0))]
        for j,actual in enumerate(hypothesis,1):
            cost,counts=previous[j-1]
            substitution=(cost+(wanted!=actual),(counts[0]+(wanted!=actual),counts[1],counts[2]))
            cost,counts=previous[j];deletion=(cost+1,(counts[0],counts[1]+1,counts[2]))
            cost,counts=row[-1];insertion=(cost+1,(counts[0],counts[1],counts[2]+1))
            row.append(min((substitution,deletion,insertion),key=lambda value:value[0]))
        previous=row
    errors,(substitutions,deletions,insertions)=previous[-1]
    if errors!=edit_distance(reference,hypothesis):raise ValueError('Independent edit count differs')
    return {'errors':errors,'substitutions':substitutions,'deletions':deletions,'insertions':insertions,
        'reference_phones':len(reference),'emitted_phones':len(hypothesis)}


def diagnose(args):
    if args.output.exists():raise FileExistsError('Preserve frozen sequence diagnosis')
    torch.set_num_threads(2);digest=sha256(args.checkpoint)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True);contract=state['contract']
    if sha256(args.checkpoint)!=digest:raise ValueError('Use a frozen checkpoint')
    if contract['architecture'] not in ('mel_phone_frame_ce_sequence','mel_phone_frame_ce_independent_sequence'):raise ValueError('Expected separate trained CTC blank')
    for name in ('phone_sequence.py','phone_model.py','nus48e.py','nus48e_corpus.py','mel_model.py','incremental_model.py','model.py'):
        if contract['sources'][name]!=sha256(HERE/name):raise ValueError('Acoustic/source implementation changed: '+name)
    corpus=NusCorpus(args.corpus,args.audit);sequences=NusPhoneSequences(corpus)
    if contract['nus_manifest_sha256']!=corpus.manifest_sha256 or contract['audit_sha256']!=corpus.audit_sha256:
        raise ValueError('Original manual source changed')
    if contract['architecture']=='mel_phone_frame_ce_independent_sequence':
        from phone_separate_sequence import SeparatePhoneSequenceAcoustic
        if contract['sources']['phone_separate_sequence.py']!=sha256(HERE/'phone_separate_sequence.py'):raise ValueError('Independent sequence source changed')
        model=SeparatePhoneSequenceAcoustic(contract['seed']).eval()
    else:model=PhoneSequenceAcoustic(contract['seed']).eval()
    if args.initial_parent:
        if sha256(args.initial_parent)!=contract['parent_sha256']:raise ValueError('Own initial parent differs')
        parent=torch.load(args.initial_parent,map_location='cpu',weights_only=False)
        model.initialize_parent(parent['model'],contract['blank_initial_prior']);del parent
    else:model.load_state_dict(state['model'])
    step=0 if args.initial_parent else state['step'];del state
    totals={key:0 for key in ('errors','substitutions','deletions','insertions','reference_phones','emitted_phones')}
    rows=[];rejected={};known_peaks=correct_peaks=0
    with torch.no_grad():
        for record in corpus.fixed_validation():
            if time()>=args.deadline:raise TimeoutError('Work-period deadline')
            actual,reason=sequences.target(record)
            if actual is None:rejected[reason]=rejected.get(reason,0)+1;continue
            pcm,prefix,target,_=corpus.example(record['id'],record['first'],record['frames'])
            _,logits,_=sequence_supervised_chunk(model,torch.from_numpy(pcm)[None],torch.from_numpy(prefix)[None] if len(prefix) else None)
            greedy=logits[0].argmax(-1).numpy();peaks=np.flatnonzero((greedy!=0)&(greedy!=np.r_[-1,greedy[:-1]]))
            hypothesis=greedy[peaks].tolist();counts=edit_breakdown(actual['tokens'],hypothesis)
            for key,value in counts.items():totals[key]+=value
            known=target[peaks]>=0;known_peaks+=int(known.sum());correct_peaks+=int(np.sum(greedy[peaks][known]==target[peaks][known]))
            rows.append({'record':record,**counts})
    report={'schema':1,'meaning':'clean primed singer-held-out/composition-overlapping source diagnosis, not received highlighting',
        'source_sha256':sha256(Path(__file__)),'checkpoint_sha256':digest,'step':step,
        'initial_reconstruction':'same seeded fresh blank/own parent/prior as recorded step0' if args.initial_parent else None,
        'initial_parent_sha256':sha256(args.initial_parent) if args.initial_parent else None,
        'corpus_manifest_sha256':corpus.manifest_sha256,'activity_audit_sha256':corpus.audit_sha256,
        'counts':totals,'original_manual_phone_error_rate':totals['errors']/max(1,totals['reference_phones']),
        'greedy_peak_correctness_at_original_frame_center':{'known_peaks':known_peaks,'correct_peaks':correct_peaks,
            'accuracy':correct_peaks/max(1,known_peaks),'meaning':'first frame of each greedy nonblank run, compared with original dense phone center; CTC does not promise manual boundary alignment'},
        'rejections':rejected,'rows':rows}
    if sha256(args.checkpoint)!=digest:raise ValueError('Checkpoint mutated during diagnosis')
    atomic_json(args.output,report);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','corpus','audit','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--initial-parent',type=Path);parser.add_argument('--deadline',type=float,required=True);args=parser.parse_args()
    result=diagnose(args)
    print(json.dumps({key:result[key] for key in ('step','counts','original_manual_phone_error_rate','greedy_peak_correctness_at_original_frame_center')}),flush=True)
