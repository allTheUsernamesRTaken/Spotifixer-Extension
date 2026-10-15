"""Small song-specific singing lexicon from the already-cached CMU dictionary.

The released 4.18 GB L.fst dominates graph startup/memory. This alternative
retains CMU alternatives, three model genre phone sets, word-position phones and
1..4 vowel repetitions (Gupta et al., Interspeech 2018). It is a new lexicon,
not asserted numerically equivalent to the released expanded lexicon.
No audio or reference timestamps are inputs.
"""
from itertools import product
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from local_sync.convert import model_tokens, VOCABULARY

VOWELS={'AA','AE','AH','AO','AW','AY','EH','ER','EY','IH','IY','OW','OY','UH','UW'}


def variants(phones,max_repeats=4):
    choices=[range(1,max_repeats+1) if re.sub(r'\d','',p) in VOWELS else [1] for p in phones]
    combinations=1
    for choices_at_phone in choices: combinations*=len(choices_at_phone)
    if combinations>16384: raise ValueError('Word has too many vowel-duration variants')
    for counts in product(*choices):
        yield [p for p,n in zip(phones,counts) for _ in range(n)]


def write_lexicon(lines,output,max_repeats=4):
    import nltk
    # Raises a clear LookupError if a fresh install has no dictionary. Never
    # downloads NLTK resources implicitly.
    cmu=nltk.corpus.cmudict.dict()
    phonelist={s.rsplit(None,1)[0] for s in (VOCABULARY.parent/'phones.txt').read_text().splitlines()}
    words=sorted(set(w for line in lines for w in model_tokens(line)[0]))
    missing=[word for word in words if word.lower() not in cmu]
    g2p=None
    if missing:
        # g2p_en is already installed with cached resources in this checkout.
        from g2p_en import G2p
        g2p=G2p()
    inventory=[];count=0
    with (output/'lexicon.txt').open('w',encoding='ascii',newline='\n') as handle:
        for word in words:
            pronunciations=cmu.get(word.lower())
            method='cached_cmudict'
            if pronunciations is None:
                pronunciations=[[p for p in g2p(word.lower()) if re.fullmatch('[A-Z]+[012]?',p)]]
                method='cached_g2p_en_oov'
            seen=set()
            for pron in pronunciations:
                for expanded in variants(pron,max_repeats):
                    positions=['S'] if len(expanded)==1 else ['B']+['I']*(len(expanded)-2)+['E']
                    for genre in ['hip','met','pop']:
                        tagged=tuple(f'{phone}_{genre}_{pos}' for phone,pos in zip(expanded,positions))
                        if not tagged or any(phone not in phonelist for phone in tagged):
                            raise ValueError(f'Unsupported phonemes for {word}: {tagged}')
                        if tagged not in seen:
                            seen.add(tagged);handle.write(word+' '+' '.join(tagged)+'\n');count+=1
            inventory.append({'word':word,'method':method,'base_pronunciations':pronunciations,'expanded_variants':len(seen)})
    (output/'lexicon-inventory.json').write_text(json.dumps({'max_vowel_repeats':max_repeats,'variants':count,'words':inventory},indent=2),encoding='utf-8')
    return {'words':len(words),'variants':count,'oov':missing,'vowel_repeats':max_repeats}
