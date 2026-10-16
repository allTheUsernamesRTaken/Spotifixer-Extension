"""Convert supplied karaoke notes, without generating acoustic-model labels.

UltraStar BPM is implicitly quadrupled: seconds per chart tick = 15 / BPM.
Reject unsupported timing modes rather than guessing a recording offset.
"""
import math
import re


def parse(text):
    headers={match[1].upper():match[2].strip() for match in re.finditer(r'^#([A-Za-z0-9_]+):([^\r\n]*)',text,re.M)}
    if not all(headers.get(key) for key in ('TITLE','ARTIST','BPM')):
        raise ValueError('Missing title, artist or BPM')
    if headers.get('RELATIVE','NO').upper() not in ('NO','FALSE','0'):
        raise ValueError('Relative timing needs a separate verified converter')
    bpm=float(headers['BPM'].replace(',','.'));gap=float(headers.get('GAP','0').replace(',','.'))/1000
    if not math.isfinite(bpm+gap) or bpm<=0:
        raise ValueError('Invalid timing parameters')
    period=15/bpm
    notes,phrases,current=[],[],[]
    def finish():
        if current:
            words=[]
            for note in current:
                raw=note['text'];clean=raw.replace('~','')
                if not clean.strip():
                    if words: words[-1]['end']=note['end']
                    continue
                pieces=re.findall(r'\s+|\S+',clean)
                for piece in pieces:
                    if piece.isspace():
                        if words: words[-1]['closed']=True
                    elif not words or words[-1].get('closed'):
                        words.append({'text':piece,'start':note['start'],'end':note['end'],'closed':False})
                    else:
                        words[-1]['text']+=piece;words[-1]['end']=note['end']
            for word in words: word.pop('closed',None)
            if words:
                phrases.append({'index':len(phrases),'text':' '.join(word['text'] for word in words),
                                'start':current[0]['start'],'end':current[-1]['end'],'words':words})
            current.clear()
    for row in text.splitlines():
        row=row.rstrip('\r')
        if not row or row.startswith('#'): continue
        if row.startswith('B '): raise ValueError('Tempo changes need a separate verified converter')
        if row.startswith('P'):
            if row.strip()!='P1': raise ValueError('Multiple voices need explicit handling')
            continue
        if row.startswith('-'):
            finish();continue
        if row.strip()=='E': finish();continue
        match=re.fullmatch(r'([:*FRG])\s+(-?\d+)\s+(\d+)\s+(-?\d+)\s(.*)',row)
        if not match: raise ValueError('Unknown chart body line')
        beat,length,pitch=int(match[2]),int(match[3]),int(match[4])
        start,end=gap+beat*period,gap+(beat+length)*period
        if not 0<=start<end or (notes and start<notes[-1]['start']):
            raise ValueError('Invalid or nonmonotonic note timing')
        note={'kind':match[1],'beat':beat,'ticks':length,'pitch':pitch,'start':start,'end':end,'text':match[5]}
        notes.append(note);current.append(note)
    finish()
    if not phrases: raise ValueError('No supported lyric phrases')
    return {'headers':headers,'notes':notes,'phrases':phrases,'seconds_per_tick':period,
            'conversion':'supplied BPM*4 and GAP; no automatic acoustic alignment or offset correction'}


def snippets(chart):
    """Three brief excerpts spread across the supplied chart, <=9 quoted words."""
    vocalises={'oh','ah','ooh','aah','la','hey','woah','yeah','uh'}
    choices=[p for p in chart['phrases'] if len(p['words'])>=3
             and sum(re.sub(r'[^a-z]','',w['text'].lower()) not in vocalises for w in p['words'])>=2]
    if len(choices)<3: raise ValueError('Too few distinct supported lyric phrases')
    selected=[]
    for label,index in [('Early',0),('Middle',len(choices)//2),('Late',len(choices)-1)]:
        phrase=choices[index];words=phrase['words'][:3]
        selected.append({'id':label.lower(),'position':label,'phrase_index':phrase['index'],
                         'text':' '.join(w['text'] for w in words),'start':words[0]['start'],'end':words[-1]['end']})
    return selected
