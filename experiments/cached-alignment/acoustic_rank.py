"""Fixed annotation-free acoustic abstention experiment. No learned risk weights."""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import wave
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from local_sync.convert import convert_ctm
from local_sync.lexicon_archive import digest
from evaluate_agreement import measure, aggregate, validate_reference_text


def read_scores(path):
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError('Acoustic score file exceeds local bound')
    scores = {}
    for match in re.finditer(r'(\S+)\s+\[([^\]]*)\]', path.read_text()):
        values = [float(s) for s in match[2].split()]
        if match[1] in scores or not values or not all(math.isfinite(s) for s in values):
            raise ValueError('Invalid or duplicate acoustic scores')
        scores[match[1]] = values
    if not scores:
        raise ValueError('Missing acoustic scores')
    return scores


def abstain(segments, acoustic, duration, fraction, outliers_only=False):
    if not 0 <= fraction <= .1 or abs(len(acoustic)*.03-duration) > .12:
        raise ValueError('Invalid fixed budget or mismatched acoustic frame count')
    if not acoustic or not all(math.isfinite(x) for x in acoustic):
        raise ValueError('Missing or nonfinite acoustic frames')
    means = {}
    for i, segment in enumerate(segments):
        if not segment['enabled']:
            continue
        left, right = int(segment['start']/.03), min(len(acoustic), math.ceil(segment['end']/.03))
        values = acoustic[left:right]
        if left < 0 or not values:
            raise ValueError('Supported line has no acoustic frames')
        means[i] = statistics.fmean(values)
    candidates = sorted(means, key=lambda i:(means[i],i))
    if outliers_only and len(means) >= 4:
        q1, _, q3 = statistics.quantiles(means.values(), n=4, method='inclusive')
        fence = q1 - 1.5*(q3-q1)
        candidates = [i for i in candidates if means[i] < fence]
    elif outliers_only:
        candidates = []
    reject = set(candidates[:math.floor(fraction*len(means))])
    return [{**s, 'enabled':s['enabled'] and i not in reject,
        'mean_aligned_acoustic_score':means.get(i),
        'reason':'low_relative_acoustic_score' if i in reject else s.get('reason')}
        for i,s in enumerate(segments)]


def prepare_predictions(directory, plan, output, verify_library=False):
    run = json.loads((directory/'run.json').read_text())
    if (run['status'] != 'complete' or digest(directory/'ctm') != run['ctm_sha256']
        or digest(directory/'frame-loglikes.txt') != run['frame_acoustic_scores_sha256']):
        raise ValueError('Incomplete or changed acoustic inference')
    jobs = json.loads((directory/'config.json').read_text())['jobs']
    if any('reference' in job for job in jobs):
        raise ValueError('Inference config must not contain annotations')
    rows = [s.split() for s in (directory/'ctm').read_text().splitlines()]
    scores = read_scores(directory/'frame-loglikes.txt')
    inputs = {entry['id']:entry for entry in run['inputs']}
    if len(inputs) != len(jobs) or set(inputs) != {job['id'] for job in jobs}:
        raise ValueError('Inference receipt differs from selected songs')
    prepared = []
    for job in jobs:
        if (digest(ROOT/job['audio']) != inputs[job['id']]['audio_sha256']
            or digest(ROOT/job['lyrics']) != inputs[job['id']]['lyrics_sha256']):
            raise ValueError('Audio or supplied lyrics changed after inference')
        with wave.open(str(ROOT/job['audio'])) as audio:
            duration = audio.getnframes()/audio.getframerate()
        lines = [s.strip() for s in (ROOT/job['lyrics']).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        model_lines = [s.strip() for s in (directory/'inputs'/job['id']/'lyrics.txt').read_text().splitlines() if s.strip()]
        selected = [{'word':r[4], 'start':float(r[2]), 'end':float(r[2])+float(r[3])} for r in rows if r[0] == job['id']]
        original = convert_ctm(lines, selected, duration, model_lines=model_lines)['segments']
        gated = abstain(original, scores[job['id']], duration, plan['fraction'], plan.get('outliers_only',False))
        if verify_library:
            from local_sync.acoustic_support import apply
            actual,_ = apply(original,scores[job['id']],duration)
            for accepted,expected in zip(actual,gated):
                for key in ['text','start','end','enabled','mean_aligned_acoustic_score']:
                    if accepted[key] != expected[key]: raise ValueError('Serving implementation differs from frozen prediction rule')
        with (output/(job['id']+'.json')).open('x') as saved:
            saved.write(json.dumps({'segments':gated,
            'mode':'annotation-free acoustic ranking; frozen before evaluation'}, indent=2))
        prepared.append((job, duration, original, gated))
    return prepared


def run(directories, plan_path, evaluation_configs, output, verify_library=False):
    output.mkdir(parents=True, exist_ok=False)
    source = output/'source'; source.mkdir()
    for p in [Path(__file__), plan_path, HERE/'evaluate_agreement.py', ROOT/'local_sync/convert.py',
              HERE.parent/'online-ctc/timeline.py', HERE.parent/'streaming-alignment/evaluate.py']:
        shutil.copyfile(p, source/p.name)
    if verify_library:
        shutil.copyfile(ROOT/'local_sync/acoustic_support.py',source/'acoustic_support.py')
    plan = json.loads(plan_path.read_text())
    if verify_library and (plan.get('outliers_only') is not True or plan['fraction'] != .05):
        raise ValueError('Library verification requires the frozen outlier profile')
    prepared = []
    for directory in directories:
        prepared.extend(prepare_predictions(directory,plan,output,verify_library))
    # Every candidate prediction exists before opening any reference configuration.
    references = {}
    for path in evaluation_configs:
        for job in json.loads(path.read_text())['jobs']:
            if job['id'] in references:
                raise ValueError('Duplicate evaluation song')
            references[job['id']] = job['reference']
    before, after, reference_hashes = [], [], {}
    for job, duration, original, gated in prepared:
        reference_path = ROOT/references[job['id']]
        reference_hashes[job['id']] = digest(reference_path)
        reference = json.loads(reference_path.read_text())
        validate_reference_text(reference, [s['text'] for s in original])
        for destination, segments in [(before,original),(after,gated)]:
            destination.append({'id':job['id'], **measure(segments,reference,duration)})
    baseline, candidate = aggregate(before), aggregate(after)
    gate = plan['integration_gate']
    passed = (candidate['correct_line_coverage'] >= gate['correct_line_coverage']
        and candidate['accuracy_when_predicting'] >= gate['accuracy_when_predicting']
        and candidate['accuracy_when_predicting']-baseline['accuracy_when_predicting'] >= gate['minimum_precision_gain'])
    cohorts = {}
    for prefix in sorted({re.match(r'[A-Za-z]+',s['id'])[0] for s in after}):
        group = aggregate([s for s in after if re.match(r'[A-Za-z]+',s['id'])[0] == prefix])
        cohorts[prefix] = {k:group[k] for k in ['correct_line_coverage','accuracy_when_predicting','unacquired_lines','line_count']}
    if 'cohort_gate' in plan:
        passed = passed and all(c['correct_line_coverage'] >= plan['cohort_gate']['correct_line_coverage']
            and c['accuracy_when_predicting'] >= plan['cohort_gate']['accuracy_when_predicting'] for c in cohorts.values())
    result = {'mode':plan['mode'], 'baseline':baseline, 'candidate':candidate, 'passes_frozen_gate':passed,
        'cohorts':cohorts,
        'library_predictions_identical':verify_library,
        'library_sha256':digest(ROOT/'local_sync/acoustic_support.py') if verify_library else None,
        'reference_sha256':reference_hashes,
        'prediction_sha256':{job['id']:digest(output/(job['id']+'.json')) for job,*_ in prepared},
        'source_inference':{str(d):digest(d/'run.json') for d in directories},
        'plan_sha256':digest(plan_path), 'evaluator_sha256':digest(Path(__file__))}
    (output/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:({m:result[k][m] for m in ['correct_line_coverage','accuracy_when_predicting','unacquired_lines']}
        if k in ['baseline','candidate'] else result[k]) for k in ['baseline','candidate','passes_frozen_gate']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,nargs='+',required=True)
    for name in ['plan','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--evaluation-configs',type=Path,nargs='+',required=True)
    p.add_argument('--verify-library',action='store_true')
    args = p.parse_args()
    run(args.input,args.plan,args.evaluation_configs,args.output,args.verify_library)
