"""ORACLE local phone-occurrence diagnosis; never a first-listen quality score.

Use accepted fixed NUS development crops and their human phone sequence as the
query. Cross model versus reference emissions and model versus reference
transitions. This deliberately reveals references to the diagnostic graph.
It cannot validate full-song recovery, supplied-word pronunciation or highlighting.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from data import HERE,atomic_json,sha256
from model import STRIDE,RECEPTIVE,SAMPLE_RATE
from nus48e import CLASSES
from nus48e_corpus import NusCorpus
from nus_phone_sequences import NusPhoneSequences
from phone_onset_model import PhoneOnsetAcoustic,supervised_onsets
from phone_onset_hmm import OnsetPhoneGraph
from phone_sequence_corpus import row_hash
from recovery import utc_now


def crop_reference(sequence,record):
    target,reason=sequence.target(record)
    if target is None:return None,reason
    if not target['tokens']:return None,'no_sung_phone_query'
    rows=sequence.intervals(record['id']);first=record['first'];frames=record['frames']
    centers=((first+np.arange(frames))*STRIDE+RECEPTIVE/2)/SAMPLE_RATE
    occurrence=np.full(frames,-1,dtype=np.int64);onset=np.zeros(frames,dtype=np.float64)
    for index,source in enumerate(target['source_interval_indices']):
        row=rows[source];inside=np.flatnonzero((centers>=row['start'])&(centers<row['end']))
        if not len(inside):return None,'target_phone_has_no_original_frame_center'
        occurrence[inside]=index;onset[inside[0]]=1.
    return {**target,'occurrence':occurrence,'onset':onset},None


def position_scores(tokens,likelihood,onset,voice,reference):
    graph=OnsetPhoneGraph(tokens,list(range(len(tokens))),len(tokens),np.full(40,.8))
    predicted=[]
    for dense,event,active in zip(likelihood,onset,voice):
        graph.step(dense,float(event),float(active))
        predicted.append(int(graph.lines[int(graph.mass.argmax())]))
    predicted=np.asarray(predicted);sung=reference>=0;gap=~sung
    return {'sung_frames':int(sung.sum()),'correct_occurrence_frames':int(np.sum((predicted==reference)&sung)),
        'gap_frames':int(gap.sum()),'gap_predicted_phone_frames':int(np.sum((predicted>=0)&gap)),
        'mean_absolute_phone_position_error':float(np.mean(np.abs(predicted[sung]-reference[sung]))) if sung.any() else None}


def diagnose(args):
    if args.output.exists():raise FileExistsError('Preserve frozen diagnosis')
    torch.set_num_threads(4);corpus=NusCorpus(args.corpus,args.audit);sequence=NusPhoneSequences(corpus)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True);contract=saved['contract'];base=contract['parent_contract']
    if contract['architecture']!='mel_phone_frame_onset_events' or contract['nus_manifest_sha256']!=corpus.manifest_sha256:
        raise ValueError('Wrong source/model family')
    for name in ('phone_onset_model.py','phone_model.py','nus48e.py','mel_model.py','incremental_model.py','model.py'):
        if contract['sources'][name]!=sha256(HERE/name):raise ValueError('Acoustic source changed: '+name)
    statistics=json.loads(args.statistics.read_text())
    if statistics['class_counts']!=base['class_counts'] or statistics['class_weights']!=base['class_weights']:
        raise ValueError('Original training statistics changed')
    model=PhoneOnsetAcoustic(contract['seed']).eval();model.load_state_dict(saved['model'],strict=True)
    weights=np.asarray(base['class_weights']);prior=np.asarray(statistics['class_prior'])
    positive_weight=contract['onset_statistics']['positive_weight'];results=[];excluded=[]
    accepted_query=[];counts=np.zeros((3,40),dtype=np.int64)
    for record in corpus.fixed_validation():
        reference,reason=crop_reference(sequence,record)
        if reason:excluded.append({**record,'reason':reason});continue
        accepted_query.append({**record,'source_interval_indices':reference['source_interval_indices'],'tokens':reference['tokens']})
        pcm,prefix,target,_=corpus.example(record['id'],record['first'],record['frames'])
        with torch.no_grad():
            dense,onset,voice=supervised_onsets(model,torch.from_numpy(pcm)[None],torch.from_numpy(prefix)[None] if len(prefix) else None)
            raw=dense[0].log_softmax(-1).numpy();model_onset=(onset[0]-np.log(positive_weight)).sigmoid().numpy();model_voice=voice[0].sigmoid().numpy()
        posterior=raw-np.log(weights);posterior-=np.logaddexp.reduce(posterior,axis=1,keepdims=True)
        likelihood=posterior-np.log(prior)
        oracle=np.full_like(raw,1e-4/39);oracle[np.arange(len(target)),target]=1-1e-4
        oracle_likelihood=np.log(oracle)-np.log(prior)
        # First-frame partial phone starts are deliberately supplied by the
        # oracle crop query; they are not claims of learned seek behavior.
        oracle_onset=np.clip(reference['onset'],1e-4,1-1e-4)
        oracle_voice=np.clip((target>0).astype(np.float64),1e-4,1-1e-4)
        arms={}
        for acoustic_name,acoustic in (('model',likelihood),('oracle',oracle_likelihood)):
            for transition_name,events,activity in (('model',model_onset,model_voice),('oracle',oracle_onset,oracle_voice)):
                name=acoustic_name+'_emissions_'+transition_name+'_transitions'
                arms[name]=position_scores(reference['tokens'],acoustic,events,activity,reference['occurrence'])
        for i,value in enumerate((target,posterior.argmax(1),likelihood.argmax(1))):counts[i]+=np.bincount(value,minlength=40)
        results.append({**record,'arms':arms})
    if not results:raise ValueError('No source-safe local query')
    aggregate={}
    for arm in results[0]['arms']:
        items=[row['arms'][arm] for row in results];total=sum(r['sung_frames'] for r in items);gap=sum(r['gap_frames'] for r in items)
        correct=sum(r['correct_occurrence_frames'] for r in items)
        aggregate[arm]={'sung_frames':total,'correct_occurrence_frames':correct,'phone_occurrence_accuracy':correct/max(1,total),
            'gap_frames':gap,'gap_phone_false_rate':sum(r['gap_predicted_phone_frames'] for r in items)/max(1,gap),
            'mean_absolute_phone_position_error':sum(r['mean_absolute_phone_position_error']*r['sung_frames'] for r in items if r['sung_frames'])/max(1,total)}
    report={'schema':1,'recorded_at':utc_now(),'mode':'ORACLE local phone-occurrence diagnosis, no latency/highlighting claim',
        'checkpoint_sha256':sha256(args.checkpoint),'checkpoint_step':saved['step'],'contract':contract,
        'manifest_sha256':corpus.manifest_sha256,'audit_sha256':corpus.audit_sha256,'statistics_sha256':sha256(args.statistics),
        'source_sha256':{name:sha256(HERE/name) for name in ('diagnose_onset_matching.py','phone_onset_hmm.py','phone_alignment.py','nus_phone_sequences.py')},
        'queries':accepted_query,'query_hash':row_hash(accepted_query),'excluded':excluded,'results':results,'aggregate':aggregate,
        'class_frame_counts':{'classes':CLASSES,'human':counts[0].tolist(),'model_posterior_argmax':counts[1].tolist(),'model_prior_corrected_argmax':counts[2].tolist()},
        'limits':'human sequence and exact crop scope are oracle inputs; graphs reset each4s, no recovery/display gates; source-safe subset/compositions overlap; oracle probabilities fixed.9999, no fitted thresholds; prior-corrected argmax is a likelihood diagnostic, not a calibrated classifier'}
    atomic_json(args.output,report);print(json.dumps({'crops':len(results),'aggregate':aggregate}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','statistics','corpus','audit','output'):parser.add_argument('--'+name,type=Path,required=True)
    diagnose(parser.parse_args())
