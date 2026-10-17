"""Human-author words converted to canonical phones, with no new timing labels."""
import hashlib
import json
import re
import numpy as np
from phone_alignment import pronounce
from model import RECEPTIVE,STRIDE


def phone_rows(rows,dictionary=None):
    # Pronounce all distinct strings once: preserve every canonical word/phone.
    # Numeric or unsupported lyrics are explicitly excluded, never silently cut.
    texts=sorted({r['text'] for r in rows if r['text']});pronunciations={};rejected={};accepted=[]
    supported=[]
    for text in texts:
        if re.search(r'\d',text) or not re.search('[a-zA-Z]',text):
            pronunciations[text]=None
            rejected.setdefault('unsupported_text',[]).append({'text':text,'reason':'Empty/numeric lyric requires explicit normalization'})
        else:supported.append(text)
    if supported:
        try:
            tokens,line_ids,receipt=pronounce(supported,dictionary)
        except ValueError:
            # Rare unsupported phoneme: quarantine only the affected text.
            if dictionary is None:
                import nltk
                dictionary=nltk.corpus.cmudict.dict()
            for text in supported:
                try:part,_,detail=pronounce([text],dictionary)
                except ValueError as error:
                    pronunciations[text]=None
                    rejected.setdefault('unsupported_text',[]).append({'text':text,'reason':str(error)})
                else:pronunciations[text]=(part,detail)
        else:
            grouped=[[] for _ in supported];methods=[[] for _ in supported]
            for token,line in zip(tokens,line_ids):grouped[line].append(token)
            for word in receipt['words']:
                methods[word['line']].append({**word,'line':0})
            for index,text in enumerate(supported):
                pronunciations[text]=(grouped[index],{**receipt,'words':methods[index]})
    for row in rows:
        value=pronunciations.get(row['text']) if row['text'] else ([],None)
        if value is None:continue
        tokens,receipt=value
        frames=(row['right']-row['left']-RECEPTIVE)//STRIDE+1
        minimum=len(tokens)+sum(a==b for a,b in zip(tokens,tokens[1:]))
        if frames<max(1,minimum):
            rejected.setdefault('CTC_infeasible',[]).append({'id':row['id'],'line':row['line']});continue
        accepted.append({**row,'targets':tokens,'phonetic_provenance':receipt,
            'phone_label_status':'canonical_text_pronunciation_of_human_words_NOT_human_phone_times'})
    return accepted,rejected


def row_hash(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def mixture_example(corpus,record):
    pcm,_,voice,known=corpus.example(record)
    start=max(0,record['left']-8*16000)//STRIDE*STRIDE
    prefix=corpus.audio(record['id'])[start:record['left']].copy()
    return pcm,prefix,np.asarray(record['targets'],dtype=np.int64),voice,known
