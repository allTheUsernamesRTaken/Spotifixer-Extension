"""Serial laptop CPU/GPU probe; declared initialization, no model-quality claim.

Training duplicates one supplied-chart crop to measure throughput/memory. This
is deliberately not an accuracy, convergence or data-scaling experiment.
"""
import argparse
import gc
import json
import platform
import shutil
from time import perf_counter,time
import wave
import numpy as np
import torch
from data import HERE,ROOT,atomic_json,sha256
from recovery import process_lock,utc_now
from model import Acoustic,ReceivedStream,PACKET
from incremental_model import IncrementalAcoustic,IncrementalStream,supervised_chunk
from mel_model import MelAcoustic
from human_corpus import HumanCorpus


def sync(device):
    if device=='cuda':torch.cuda.synchronize()


def probe(args):
    if args.output.exists():raise FileExistsError('Preserve runtime receipt; use a fresh output')
    args.output.mkdir(parents=True);source=args.output/'source';source.mkdir()
    for name in ('benchmark_runtime.py','model.py','incremental_model.py','mel_model.py','emformer_model.py','human_corpus.py','corpus.py'):
        shutil.copyfile(HERE/name,source/name)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cohort=HERE/'results/human-review-v2';manifest=json.loads((cohort/'manifest.json').read_text(encoding='utf-8'))
    row=manifest['songs']['human03'];audio=cohort/row['audio'].lstrip('/')
    if sha256(audio)!=row['wav_sha256']:raise ValueError('Runtime recording changed')
    with wave.open(str(audio)) as handle:pcm=np.frombuffer(handle.readframes(PACKET*args.packets),dtype='<i2').astype(np.float32)/32768
    run={'schema':1,'status':'running','started_at':utc_now(),'pid':__import__('os').getpid(),
         'meaning':'runtime only; exposed recording; no accuracy/scaling result. Emformer has a pretrained encoder/fresh heads; others random weights.',
         'torch':torch.__version__,'cpu':platform.processor(),'threads':4,'tf32':False,
         'gpu':torch.cuda.get_device_name(0) if args.devices!='cpu' else None,'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory if args.devices!='cpu' else None,
         'audio_sha256':sha256(audio),'source_sha256':{p.name:sha256(p) for p in source.iterdir()},
         'packet_seconds':.24,'context_seconds':.04 if args.architecture=='emformer' else .24,
         'context_policy':'160ms main blocks,40ms right block,12.5ms STFT lookahead' if args.architecture=='emformer' else '240ms emission release delay',
         'requested_packets':args.packets,'cases':[]}
    def save():atomic_json(args.output/'runtime.json',run)
    def guard():
        if time()>=args.deadline or shutil.disk_usage(args.output).free<5*1024**3:raise TimeoutError('Deadline/headroom')
    save()
    candidates=[('windowed',lambda:Acoustic('scratch',0),ReceivedStream),
                ('incremental',lambda:IncrementalAcoustic(0),IncrementalStream),
                ('mel',lambda:MelAcoustic(0),IncrementalStream)]
    candidates=[row for row in candidates if args.architecture=='all' or row[0]==args.architecture]
    if args.architecture=='emformer':
        from emformer_model import EmformerAcoustic,EmformerStream
        candidates=[('emformer',lambda:EmformerAcoustic(),lambda model,device,**_:EmformerStream(model,device))]
    for architecture,factory,stream_type in candidates:
        for device in (('cpu','cuda') if args.devices=='both' else (args.devices,)):
            guard();started=perf_counter();model=factory().to(device).eval()
            sync(device);startup=perf_counter()-started;stream=stream_type(model,device,right_context=.24)
            for index in range(5):stream.accept(pcm[index*PACKET:(index+1)*PACKET])
            stream.reset();sync(device)
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            timings=[];retained=[];queued=[];previous=0.;measured_start=perf_counter()
            for index in range(len(pcm)//PACKET):
                guard()
                if perf_counter()-measured_start>=args.case_seconds:break
                begin=perf_counter();stream.accept(pcm[index*PACKET:(index+1)*PACKET]);sync(device)
                elapsed=perf_counter()-begin;timings.append(elapsed)
                endpoint=(index+1)*.24;inference_start=max(endpoint,previous);queued.append(inference_start-endpoint);previous=inference_start+elapsed
                retained.append(len(stream.buffer) if architecture=='windowed' else stream.retained_elements)
            steady=timings[34:]
            case={'architecture':architecture,'device':device,'parameters':sum(p.numel() for p in model.parameters()),
                  'model_load_seconds':startup,'packets':len(timings),'received_seconds':len(timings)*.24,
                  'steady_packets':len(steady),'steady_service_p50_seconds':float(np.median(steady)) if steady else None,
                  'steady_service_p95_seconds':float(np.quantile(steady,.95)) if steady else None,
                  'max_service_seconds':max(timings),'acoustic_real_time_factor':sum(timings)/(len(timings)*.24),
                  'packets_exceeding_cadence':sum(value>.24 for value in timings),'max_warm_queue_seconds':max(queued),
                  'retained_state_elements_max':max(retained),'retained_state_units':'float32 samples' if architecture=='windowed' else 'float32 raw/feature/hidden/pending elements',
                  'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None,
                  'tracker_capture_transport_included':False}
            run['cases'].append(case);save();print(json.dumps(case),flush=True)
            del stream,model;gc.collect()
            if device=='cuda':torch.cuda.empty_cache()
    if args.inference_only:
        run.update(status='complete',finished_at=utc_now());save();return
    corpus=HumanCorpus(cohort,ROOT/'docs/evidence/2026-10-16/human-chart-owner-spotcheck-v1.json')
    record=max((r for r in corpus.records['train'] if r['targets']),key=lambda r:r['right']-r['left'])
    values,target,voice,known=corpus.example(record)
    start=max(0,record['left']-8*16000)//320*320;context=corpus.audio(record['id'])[start:record['left']]
    for architecture,factory,_ in candidates:
        for batch in (1,4):
            guard();model=factory().cuda().train()
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.01)
            data=torch.from_numpy(values)[None].repeat(batch,1).cuda();targets=torch.from_numpy(target).repeat(batch).cuda()
            mask=torch.from_numpy(known).cuda();truth=torch.from_numpy(voice)[None].repeat(batch,1).cuda()
            prefix=torch.from_numpy(context.copy())[None].repeat(batch,1).cuda() if architecture!='windowed' and len(context) else None
            timings=[];torch.cuda.reset_peak_memory_stats()
            for index in range(args.training_steps+2):
                guard();sync('cuda');begin=perf_counter();optimizer.zero_grad(set_to_none=True)
                logits,activity=model(data) if architecture=='windowed' else supervised_chunk(model,data,prefix)
                if logits.shape[1]!=len(voice):raise ValueError('Priming changed the target frame clock')
                with torch.backends.cudnn.flags(enabled=False):
                    loss=torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0,1),targets,
                         [logits.shape[1]]*batch,[len(target)]*batch,reduction='mean',zero_infinity=False)
                if known.any():loss=loss+.1*torch.nn.functional.binary_cross_entropy_with_logits(activity[:,mask],truth[:,mask])
                if not torch.isfinite(loss):raise ValueError('Nonfinite training runtime loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                if not torch.isfinite(norm):raise ValueError('Nonfinite training gradients')
                optimizer.step();sync('cuda')
                if index>=2:timings.append(perf_counter()-begin)
            case={'architecture':architecture,'device':'cuda','kind':'training_runtime_only','batch_size':batch,
                  'timed_steps':len(timings),'crop_seconds':len(values)/16000,'priming_seconds':len(context)/16000 if prefix is not None else 0,
                  'median_step_seconds':float(np.median(timings)),'max_step_seconds':max(timings),
                  'examples_per_second':batch/float(np.median(timings)),
                  'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),
                  'source_crop':{key:record[key] for key in ('id','line','left','right','label_status')},
                  'duplicated_crop_for_runtime':True,'quality_result':False}
            run['cases'].append(case);save();print(json.dumps(case),flush=True)
            del model,optimizer,data,targets,prefix,logits,activity,loss;gc.collect();torch.cuda.empty_cache()
    run.update(status='complete',finished_at=utc_now());save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=__import__('pathlib').Path,required=True);parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--packets',type=int,default=128);parser.add_argument('--case-seconds',type=float,default=60.)
    parser.add_argument('--training-steps',type=int,default=10)
    parser.add_argument('--architecture',choices=['windowed','incremental','mel','emformer','all'],default='all')
    parser.add_argument('--devices',choices=['cpu','cuda','both'],default='both')
    parser.add_argument('--inference-only',action='store_true')
    args=parser.parse_args()
    if args.packets<60 or args.training_steps<3 or args.case_seconds<=0:parser.error('Insufficient/invalid runtime probe')
    if args.devices=='cpu' and not args.inference_only:parser.error('CPU-only currently measures inference; add --inference-only')
    if args.architecture=='emformer' and not args.inference_only:parser.error('Emformer training requires separately matched40ms supervision; use --inference-only for runtime')
    if args.devices=='cpu':probe(args)
    else:
        with process_lock(ROOT/'experiments/streaming-alignment/results/gpu.lock'):probe(args)
