"""Physical/source checks for original human CSD syllables, not new phone gold."""
import argparse
import csv
import io
import json
from pathlib import Path
import shutil
import wave
import numpy as np
from data import atomic_json,sha256
from recovery import utc_now


def syllables(text,duration):
    reader=csv.DictReader(io.StringIO(text.lstrip('\ufeff')))
    if reader.fieldnames!=['start','end','pitch','syllable']:raise ValueError('Unexpected original CSD note schema')
    rows=[]
    for number,row in enumerate(reader,2):
        start,end,pitch=map(float,(row['start'],row['end'],row['pitch']));phone=row['syllable'].strip()
        if (not np.isfinite([start,end,pitch]).all() or not 0<=start<end<=duration+.002
                or pitch!=int(pitch) or not 0<=pitch<=127 or not phone or any(not part for part in phone.split('_'))):
            raise ValueError('Invalid original syllable at row'+str(number))
        if rows and start<rows[-1]['start']:raise ValueError('Original note starts out of order; do not silently sort')
        flags=['overlapping_original_syllables'] if rows and start<rows[-1]['end']-1e-4 else []
        rows.append({'start':start,'end':end,'pitch':int(pitch),'syllable':phone,'flags':flags})
    if not rows:raise ValueError('No original syllables')
    return rows


def activity_triage(pcm,rows):
    starts=np.arange(0,len(pcm)-400+1,320);centers=(starts+200)/16000
    squares=np.r_[0,np.cumsum(pcm.astype(np.float64)**2)]
    rms=np.sqrt(np.maximum(0,(squares[starts+400]-squares[starts])/400))
    threshold=max(.001,float(np.quantile(rms,.95))*.05);energy=rms>=threshold
    count=np.zeros(len(centers),dtype=np.int64)
    for row in rows:count+=(centers>=row['start'])&(centers<row['end'])
    annotation=count>0
    def agreement(lag):
        source=annotation[:len(annotation)-lag] if lag>=0 else annotation[-lag:]
        acoustic=energy[lag:] if lag>=0 else energy[:len(energy)+lag]
        return float(2*np.sum(source&acoustic)/max(1,int(source.sum()+acoustic.sum())))
    shifts=list(range(-200,201));scores=[agreement(lag) for lag in shifts]
    best=min(range(len(shifts)),key=lambda index:(-scores[index],abs(shifts[index]),shifts[index]))
    initial=agreement(0);lag=shifts[best]*.02;gain=scores[best]-initial
    decision='quarantine_large_global_offset_candidate' if abs(lag)>.4 and gain>.05 else 'inspect_low_activity_agreement' if initial<.65 else 'pass_source_activity_triage'
    return {'source_activity_F1_at_original_times':initial,'best_global_activity_F1':scores[best],
        'best_global_lag_seconds':lag,'F1_gain':gain,'energy_threshold':threshold,'overlapping_frame_centers':int(np.sum(count>1)),
        'decision':decision,'meaning':'fixed energy/note occupancy correlation, not word/phone listening; positive lag means energy later than annotation; source times never changed'},centers,rms


def audit(args):
    manifest=args.sample/'manifest.json';source=json.loads(manifest.read_text())
    if source['status']!='complete':raise ValueError('Acquire all three source pairs first')
    args.output.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,args.output/'audit-source.py')
    reports=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for record in source['recordings']:
        directory=args.sample/record['directory']
        if any(sha256(directory/name)!=digest for name,digest in record['hashes'].items()):raise ValueError('Paired source/prepared file changed')
        rows=syllables((directory/'csv.csv').read_text(encoding='utf-8-sig'),record['source_duration_seconds'])
        phones=(directory/'txt.txt').read_text(encoding='utf-8-sig').split()
        text_match=[row['syllable'] for row in rows]==phones
        if not text_match:raise ValueError('CSV syllables and provided human phone sequence differ; inspect before training')
        with wave.open(str(directory/'audio.wav')) as handle:
            if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(16000,1,2):raise ValueError('Prepared source clock changed')
            pcm=np.frombuffer(handle.readframes(handle.getnframes()),dtype='<i2').astype(np.float32)/32768
        if len(pcm)!=record['prepared_samples']:raise ValueError('Prepared sample count differs')
        activity,centers,rms=activity_triage(pcm,rows)
        begin=max(0,rows[0]['start']-.5);end=min(record['prepared_duration_seconds'],rows[min(7,len(rows)-1)]['end']+.5)
        first=int(begin*16000);last=int(end*16000);stride=80
        figure,axes=plt.subplots(2,1,figsize=(13,5),sharex=True,gridspec_kw={'height_ratios':[2,1]})
        axes[0].plot(np.arange(first,last,stride)/16000,pcm[first:last:stride],lw=.6,color='#315c8a')
        for row in rows:
            if row['end']<=begin or row['start']>=end:continue
            for axis in axes:axis.axvspan(row['start'],row['end'],alpha=.12,color='#1a8b54')
            axes[0].axvline(row['start'],lw=.5,color='#1a8b54')
            axes[0].text((row['start']+row['end'])/2,1.02,row['syllable'],ha='center',va='bottom',fontsize=8,rotation=25,transform=axes[0].get_xaxis_transform())
        selected=(centers>=begin)&(centers<=end);axes[1].plot(centers[selected],rms[selected],lw=.9,color='#6a487d')
        axes[1].axhline(activity['energy_threshold'],lw=.7,color='#b45d28',ls='--')
        axes[0].set_ylabel('Amplitude');axes[1].set_ylabel('25ms RMS');axes[1].set_xlabel('Original recording seconds')
        axes[0].set_xlim(begin,end);figure.suptitle(record['id']+' — author syllable spans over original-clock waveform; not phone boundaries',y=1.02)
        figure.tight_layout();figure.savefig(args.output/(record['id']+'.png'),dpi=140,bbox_inches='tight');plt.close(figure)
        reports.append({'id':record['id'],'syllables':len(rows),'phones_in_source_sequence':sum(len(row['syllable'].split('_')) for row in rows),
            'symbols':sorted({phone for row in rows for phone in row['syllable'].split('_')}),'CSV_and_phone_text_sequences_equal':text_match,
            'source_flags':[{'index':index,'flags':row['flags']} for index,row in enumerate(rows) if row['flags']],
            'first_start':rows[0]['start'],'last_end':rows[-1]['end'],'source_duration_seconds':record['source_duration_seconds'],
            'clock_error_seconds':record['prepared_duration_seconds']-record['source_duration_seconds'],
            'activity':activity,'plot_sha256':sha256(args.output/(record['id']+'.png'))})
    report={'schema':1,'status':'complete','recorded_at':utc_now(),'source_manifest_sha256':sha256(manifest),
        'source_sha256':sha256(Path(__file__)),'recordings':reports,'source_times_changed':False,
        'new_human_listening_performed':False,'whole_lyric_accuracy_certified':False,'phone_time_gold_created':False,
        'limits':'three fixed-hash source pairs, one singer; matching original label streams and physical global activity is not semantic listening or word-by-word validation; note/syllable boundaries are not all-phone starts/ends; retain original human annotations'}
    atomic_json(args.output/'audit.json',report);print(json.dumps({'status':'complete','recordings':reports}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('sample','output'):parser.add_argument('--'+name,type=Path,required=True)
    audit(parser.parse_args())
