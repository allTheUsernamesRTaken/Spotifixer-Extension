"""Select by10independent MODEL-generated validation alignments, never humans."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import numpy as np
from prepare_muljam import HERE,ROOT,atomic_json,sha256
sys.path.insert(0,str(ROOT))
from local_sync.convert import VOCABULARY,model_tokens
sys.path.insert(0,str(HERE.parent/'streaming-alignment'))
from evaluate import evaluate_directory


def make_silver_lines(identity,lyrics,teacher,manifest):
    batch=next(row for row in manifest['batches'].values() if identity in row['unknown_words'])
    run_path=teacher/batch['directory']/'run.json'
    if sha256(run_path)!=batch['teacher_run_sha256']: raise ValueError('Frozen teacher run changed')
    run=json.loads(run_path.read_text()); ctm=run_path.with_name('ctm')
    if run['status']!='complete' or sha256(ctm)!=run['ctm_sha256']: raise ValueError('Frozen MODEL-generated CTM changed')
    vocabulary={word:int(number) for word,number in (line.rsplit(None,1) for line in VOCABULARY.read_text().splitlines())}
    symbols={value:key for key,value in vocabulary.items()}
    oov=int((VOCABULARY.parent/'oov.int').read_text())
    words=[line.split() for line in ctm.read_text().splitlines() if line.split()[0]==identity]
    lines=[line.strip() for line in lyrics.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    expected=[]; sizes=[]
    for line in lines:
        tokens=model_tokens(line)[0]
        if not tokens: raise ValueError('Empty model line cannot silently disappear')
        sizes.append(len(tokens)); expected.extend(symbols[vocabulary.get(word,oov)] for word in tokens)
    if [word[4] for word in words]!=expected: raise ValueError('Model teacher word sequence differs from supplied lyric sequence')
    references=[]; first=0
    for text,size in zip(lines,sizes):
        chosen=words[first:first+size]; first+=size
        start=float(chosen[0][2]); end=float(chosen[-1][2])+float(chosen[-1][3])
        if end<=start or (references and start<references[-1]['end']-1e-5): raise ValueError('Invalid/nonmonotone MODEL line intervals')
        references.append({'text':text,'start':start,'end':end})
    return references,{'ctm_path':str(ctm.relative_to(ROOT)),'ctm_sha256':sha256(ctm),'teacher_run_sha256':sha256(run_path)}


def line_nll(events,reference,duration):
    # Same actual available intervals as the quality evaluator. Entire sung
    # denominator remains, including time before the first available event.
    total=sum(min(duration,line['end'])-line['start'] for line in reference)
    loss=0.; covered=0.
    for i,event in enumerate(events):
        start=event['available_at']; end=min(duration,events[i+1]['available_at'] if i+1<len(events) else duration)
        log_probs=event['line_log_probabilities']
        if len(log_probs)!=len(reference) or not np.isfinite(log_probs).all() or max(log_probs)>1e-8:
            raise ValueError('Invalid frozen line log masses')
        for index,line in enumerate(reference):
            overlap=max(0.,min(end,line['end'])-max(start,line['start']))
            loss-=max(float(log_probs[index]),float(np.log(1e-12)))*overlap; covered+=overlap
    if covered>total+1e-5: raise ValueError('Overlapping selection denominator')
    loss-=float(np.log(1e-12))*max(0.,total-covered)
    return loss/total


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'results/phone-duration-validation-v1')
    parser.add_argument('--teacher',type=Path,default=HERE/'results/muljam-dense-teacher-v1')
    parser.add_argument('--parameters',type=Path,default=HERE/'results/phone-duration-v1/parameters.json')
    args=parser.parse_args(); args.input=args.input.resolve(); args.teacher=args.teacher.resolve()
    selected_path=args.input/'selection.json'
    if selected_path.exists(): raise FileExistsError('Do not overwrite a frozen decoder selection')
    parameters=json.loads(args.parameters.read_text())
    experiment=json.loads((args.input/'experiment.json').read_text())
    if experiment['mode']!='validation' or experiment['parameters_sha256']!=sha256(args.parameters):
        raise ValueError('Full weak-validation predictions with fixed parameters required')
    frozen_path=args.input/'frozen.json'; frozen=json.loads(frozen_path.read_text())
    expected={(kind,variant,identity) for kind in ('linear','temporal') for variant in ('ctc_raw','hmm_raw','hmm_prior')
              for identity in parameters['validation_ids_not_fitted']}
    if len(frozen)!=60 or {(r['kind'],r['variant'],r['id']) for r in frozen}!=expected:
        raise ValueError('All60predictions must be frozen before weak validation scoring')
    for row in frozen:
        directory=ROOT/row['output']; metadata=json.loads((directory/'run.json').read_text())
        if (metadata['status']!='complete' or metadata['experiment_sha256']!=sha256(args.input/'experiment.json')
                or sha256(directory/'run.json')!=row['run_sha256'] or sha256(directory/'events.jsonl')!=row['prediction_sha256']):
            raise ValueError('Frozen weak-validation predictions changed')
    # Only now open MODEL-generated validation word times. No human reference
    # path is accepted or inferred by this program.
    manifest_path=args.teacher/'manifest.json'; manifest=json.loads(manifest_path.read_text())
    if sha256(manifest_path)!=parameters['teacher_manifest_sha256']: raise ValueError('Teacher changed')
    silver={}; provenance={}; candidates=defaultdict(list)
    for row in frozen:
        directory=ROOT/row['output']; metadata=json.loads((directory/'run.json').read_text()); identity=row['id']
        if identity not in silver:
            references,provenance[identity]=make_silver_lines(identity,Path(metadata['lyrics']),args.teacher,manifest)
            target=args.input/f'{identity}-silver-lines.json'
            if target.exists(): raise FileExistsError('Preserve existing model interval receipt')
            atomic_json(target,references); silver[identity]=target
        report=evaluate_directory(directory,silver[identity])
        events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
        nll=line_nll(events,json.loads(silver[identity].read_text()),metadata['audio_info']['duration_seconds'])
        candidates[(row['kind'],row['variant'])].append({'id':identity,'negative_log_line_mass':nll,
            'silver_correct_line_coverage':report['correct_line_coverage'],'silver_accuracy_when_predicting':report['accuracy_when_predicting'],
            'silver_nonsung_prediction_rate':report['nonsung_prediction_rate'],'silver_unacquired_lines':report['unacquired_lines'],
            'evaluation_sha256':sha256(directory/'evaluation.json')})
    ranking=[]
    for (kind,variant),songs in candidates.items():
        if len(songs)!=10: raise ValueError('All heldout artists required for each candidate')
        ranking.append({'kind':kind,'variant':variant,'mean_per_song_sung_line_nll':float(np.mean([s['negative_log_line_mass'] for s in songs])),
                        'mean_silver_coverage':float(np.mean([s['silver_correct_line_coverage'] for s in songs])),
                        'songs':songs})
    ranking.sort(key=lambda row:(row['mean_per_song_sung_line_nll'],row['kind'],row['variant']))
    selected={'kind':ranking[0]['kind'],'variant':ranking[0]['variant']}
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'plan_commit':'1cb31ef','selected':selected,
            'selection_rule':'Minimum equal-artist mean sung-line NLL on all10MODEL-generated validation CTMs, probability floor1e-12; lexical tie break',
            'quality_limit':'Silver validation only, not true lyric accuracy; no human text/times/annotations read or used',
            'parameters_sha256':sha256(args.parameters),'frozen_predictions_sha256':sha256(frozen_path),
            'experiment_sha256':sha256(args.input/'experiment.json'),'teacher_manifest_sha256':sha256(manifest_path),
            'source_sha256':sha256(__file__),'model_interval_provenance':provenance,'ranking':ranking}
    atomic_json(selected_path,result)
    source_path=args.input/'selection-source.py'
    source_path.write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'selected':selected,'ranking':[{k:v for k,v in row.items() if k!='songs'} for row in ranking]}),flush=True)


if __name__=='__main__': main()
