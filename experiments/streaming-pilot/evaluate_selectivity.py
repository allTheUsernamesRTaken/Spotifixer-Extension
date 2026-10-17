"""Fixed confidence-filter diagnostics on immutable received prediction logs.

This reports every predefined threshold, selecting none for deployment. It can
only remove an existing display. Acoustic/tracker states and availability clocks
remain frozen. Conditional graph mass is not a calibrated correctness estimate.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from data import ROOT,atomic_json,sha256

THRESHOLDS=(0.,.95,.97,.99,.995,.999)


def filter_events(events,field,threshold):
    if field not in ('conditional_line_mass','line_mass') or not 0<=threshold<=1:
        raise ValueError('Invalid fixed selectivity diagnostic')
    filtered=[]
    for original in events:
        probability=original.get(field)
        if type(probability) not in (int,float) or not math.isfinite(probability) or not 0<=probability<=1+1e-6:
            raise ValueError('Missing or invalid conditional graph mass')
        event=dict(original)
        if event['line_index'] is not None and probability<threshold:
            event.update(line_index=None,boundary=None,revisions=[])
        filtered.append(event)
    return filtered


def evaluate_run(directory,references,field):
    # Read/fingerprint all prediction input before touching reference annotations.
    run_path=directory/'run.json';events_path=directory/'events.jsonl'
    hashes={'run':sha256(run_path),'events':sha256(events_path)}
    run=json.loads(run_path.read_text(encoding='utf-8'))
    if run['status']!='complete':raise ValueError('Require complete frozen received replay')
    if run.get('events_sha256',hashes['events'])!=hashes['events']:raise ValueError('Frozen event hash differs')
    events=[json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines()]
    variants=[filter_events(events,field,threshold) for threshold in THRESHOLDS]
    if hashes!={'run':sha256(run_path),'events':sha256(events_path)}:raise ValueError('Live input mutated')
    sys.path.insert(0,str(ROOT/'experiments/streaming-alignment'))
    from evaluate import evaluate,validate_reference_text
    reference=json.loads(references.read_text(encoding='utf-8'))
    lyrics=[line.strip() for line in Path(run['lyrics']).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    validate_reference_text(reference,lyrics)
    rows=[]
    for threshold,variant in zip(THRESHOLDS,variants):
        metrics=evaluate(variant,reference,run['audio_info']['duration_seconds'],run['status'])
        rows.append({'minimum_conditional_mass':threshold,**{key:metrics[key] for key in (
            'correct_line_coverage','display_precision','displayed_seconds','sung_abstention_rate',
            'unacquired_lines','predicted_nonsung_seconds','stable_acquisition_delay_seconds')}})
    if hashes!={'run':sha256(run_path),'events':sha256(events_path)}:raise ValueError('Live input mutated')
    return {'directory':str(directory.resolve()),'input_sha256':hashes,'reference_sha256':sha256(references),
        'confidence_field':field,'rows':rows}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('replay','references','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--field',choices=('conditional_line_mass','line_mass'),required=True);args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Preserve existing diagnostic')
    result=evaluate_run(args.replay,args.references,args.field)
    atomic_json(args.output,{'schema':1,'meaning':'post-hoc fixed selective-display diagnostic on exposed regression; no selected threshold or new model execution',
        'thresholds':THRESHOLDS,'source_sha256':sha256(Path(__file__)),
        'limits':'only removes existing displays; conditional mass is uncalibrated; original inference clocks retained, additional filter cost not measured; no final-test claim',**result})
    print(json.dumps(result['rows']),flush=True)
