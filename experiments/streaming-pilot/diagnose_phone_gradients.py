"""Training-only gradient balance diagnostic; no optimizer update or test inputs.

Raw norms/cosines do not equal AdamW update magnitudes. This checks gross loss
scale imbalance, not recognition quality or a mandate to retune coefficients.
"""
import argparse
import json
from pathlib import Path
import random
import shutil
from time import time,perf_counter
import numpy as np
import torch
from data import HERE,atomic_json,sha256
from nus48e_corpus import NusCorpus
from musdb_corpus import MusdbCorpus
from phone_background import Backgrounds,AugmentedCorpus
from phone_sequence import PhoneSequenceAcoustic
from train_phone_ce import choose_record,cropped_loss
from train_phone_sequence import mixture_loss
from phone_sequence_corpus import row_hash
from continue_phone_sequence import sequence_loss_components


def diagnose(args):
    if time()>=args.deadline:raise TimeoutError('Work-period deadline')
    args.output.mkdir(parents=True,exist_ok=False);shutil.copyfile(args.checkpoint,args.output/'checkpoint.pt')
    shutil.copyfile(__file__,args.output/'probe-source.py')
    shutil.copyfile(HERE/'continue_phone_sequence.py',args.output/'component-source.py')
    state=torch.load(args.output/'checkpoint.pt',map_location='cpu',weights_only=False)
    if state['contract']['architecture']!='mel_phone_frame_ce_sequence':raise ValueError('Require own sequence model')
    for name,digest in state['contract']['sources'].items():
        if sha256(HERE/name)!=digest:raise ValueError('Source contract differs: '+name)
    torch.set_num_threads(4);model=PhoneSequenceAcoustic().eval();model.load_state_dict(state['model'])
    nus=NusCorpus(args.corpus,args.audit);mus=MusdbCorpus(args.mixtures,args.review);music=Backgrounds(args.backgrounds)
    if (nus.manifest_sha256!=state['contract']['nus_manifest_sha256']
            or sha256(args.mixtures/'manifest.json')!=state['contract']['mixture_manifest_sha256']
            or music.hash!=state['contract']['background_manifest_sha256']):raise ValueError('Training source differs')
    rows=json.loads(args.rows.read_text());weights=torch.tensor(state['contract']['class_weights'])
    if row_hash(rows)!=state['contract']['train_rows_sha256']:raise ValueError('Phonetic training labels changed')
    rng=random.Random(412);noise_rng=random.Random(1403);aug=AugmentedCorpus(nus,music,noise_rng)
    # Only the shared trunk: compare like parameter groups rather than a fresh
    # blank head against an already trained40class head.
    params=[p for name,p in model.named_parameters() if name.startswith(('features.','projection.','recurrent.'))]
    means={name:torch.zeros(sum(p.numel() for p in params)) for name in ('dense','sequence')};report=[];started=perf_counter()
    components={name:torch.zeros_like(means['dense']) for name in ('CTC','weak_activity')}
    for domain in ('dense','sequence'):
        for index in range(6):
            if time()>=args.deadline:raise TimeoutError('Work-period deadline')
            if domain=='dense':
                record=choose_record(nus,rng);aug.snr_db=None if index%2==0 else noise_rng.choice([5.,0.,-5.])
                value,_=cropped_loss(model,aug,record,weights,'cpu');receipt={**record,'overlay_db':aug.snr_db}
            else:
                record=rng.choice(rows)
                if mus.songs[record['id']]['split']!='train':raise ValueError('Gradients must use training only')
                value,detail=mixture_loss(model,mus,record,'cpu');receipt={'id':record['id'],'line':record['line'],'detail':detail}
                ctc,activity=sequence_loss_components(model,mus,record,'cpu')
                torch.testing.assert_close(ctc+.1*activity,value,atol=0,rtol=0)
                for name,component in (('CTC',ctc),('weak_activity',activity*.1)):
                    gradients=torch.autograd.grad(component,params,retain_graph=True)
                    flat=torch.cat([g.reshape(-1) for g in gradients]);components[name]+=flat.detach()/6
            gradients=torch.autograd.grad(value,params)
            flat=torch.cat([g.reshape(-1) for g in gradients]);means[domain]+=flat.detach()/6
            report.append({'domain':domain,'example':receipt,'loss':float(value.detach()),'shared_trunk_gradient_norm':float(flat.norm())})
    a,b=means.values();result={'schema':1,'checkpoint_step':state['step'],'checkpoint_sha256':sha256(args.output/'checkpoint.pt'),
        'meaning':'12fixed training-only examples, equal objective means. Raw gradient diagnostic only, not AdamW step balance or quality.',
        'dense_mean_trunk_norm':float(a.norm()),'sequence_mean_trunk_norm':float(b.norm()),
        'sequence_to_dense_norm_ratio':float(b.norm()/a.norm().clamp_min(1e-12)),
        'CTC_only_mean_trunk_norm':float(components['CTC'].norm()),
        'weak_activity_only_mean_trunk_norm':float(components['weak_activity'].norm()),
        'CTC_to_dense_norm_ratio':float(components['CTC'].norm()/a.norm().clamp_min(1e-12)),
        'mean_gradient_cosine':float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-12)),
        'elapsed_seconds':perf_counter()-started,'examples':report,'test_payloads_opened':False,
        'sources':{Path(__file__).name:sha256(args.output/'probe-source.py'),'continue_phone_sequence.py':sha256(args.output/'component-source.py')}}
    torch.testing.assert_close(components['CTC']+components['weak_activity'],means['sequence'],atol=2e-6,rtol=1e-4)
    atomic_json(args.output/'diagnosis.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('examples','sources')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','corpus','audit','mixtures','review','backgrounds','rows','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True);diagnose(parser.parse_args())
