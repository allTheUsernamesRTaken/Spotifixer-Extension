"""Open-ended causal phoneme CTC forward sums, supplied plain lyrics only.

Conditional line path mass is not a calibrated correctness probability. No
terminal-state forcing, future audio, duration prior or hard progress commit.
"""
import re
import numpy as np


def pronounce(lines,classes):
    import nltk
    from local_sync.convert import model_tokens
    dictionary = nltk.corpus.cmudict.dict()
    vocabulary = {name:index for index,name in enumerate(classes)}
    tokens,line_ids,methods = [],[],[]
    g2p = None
    for index,line in enumerate(lines):
        words = model_tokens(line)[0]
        if not words: raise ValueError('Unsupported empty lyric line')
        for word in words:
            if word.lower() in dictionary:
                phones = dictionary[word.lower()][0]
                method = 'cached_cmudict_first'
            else:
                if g2p is None:
                    from g2p_en import G2p
                    g2p = G2p()
                phones = [value for value in g2p(word.lower()) if re.fullmatch(r'[A-Z]+[012]?',value)]
                method = 'cached_g2p_en'
            phones = [re.sub(r'\d','',value) for value in phones]
            if not phones or any(value not in vocabulary or not vocabulary[value] for value in phones):
                raise ValueError('Unsupported lyric pronunciation')
            tokens.extend(vocabulary[value] for value in phones)
            line_ids.extend([index]*len(phones))
            methods.append({'word':word,'method':method,'phones':phones,'line':index})
    return tokens,line_ids,methods


class Filter:
    def __init__(self,tokens,line_ids,line_count):
        if not tokens or len(tokens)!=len(line_ids) or min(tokens)<=0 or min(line_ids)<0 or max(line_ids)>=line_count:
            raise ValueError('Invalid lyric phoneme graph')
        self.labels = np.zeros(2*len(tokens)+1,dtype=np.int64)
        self.labels[1::2] = tokens
        self.line_for_state = np.r_[-1,np.repeat(line_ids,2)]
        self.skip = np.zeros(len(self.labels),dtype=bool)
        self.skip[3::2] = np.asarray(tokens[1:])!=np.asarray(tokens[:-1])
        self.mass = np.full(len(self.labels),-np.inf)
        self.mass[0] = 0.
        self.line_count = line_count
        self.frames = 0
        self.last_voice = -np.inf
        self.last_time = -1.

    def step(self,log_probs,frame_time):
        values = np.asarray(log_probs,dtype=np.float64)
        if values.ndim!=1 or len(values)<=int(self.labels.max()) or not np.isfinite(values).all() or frame_time<=self.last_time:
            raise ValueError('Invalid chronological phoneme observation')
        if abs(float(np.logaddexp.reduce(values)))>1e-4:
            raise ValueError('Expected normalized CTC log probabilities')
        stay = self.mass
        advance = np.r_[-np.inf,stay[:-1]]
        jump = np.r_[-np.inf,-np.inf,stay[:-2]]
        jump[~self.skip] = -np.inf
        updated = np.logaddexp(np.logaddexp(stay,advance),jump)+values[self.labels]
        self.mass = updated-np.logaddexp.reduce(updated)
        self.frames += 1
        self.last_time = frame_time
        if 1-np.exp(values[0])>=.5:
            self.last_voice = frame_time

    def predict(self,endpoint):
        totals = np.full(self.line_count+1,-np.inf)
        np.logaddexp.at(totals,self.line_for_state+1,self.mass)
        best = int(totals.argmax())
        line_mass = float(np.exp(totals[best]))
        recent = endpoint-self.last_voice<=1.2
        line = best-1 if best and line_mass>=.9 and recent else None
        return {'line_index':line,'reason':'phone_forward' if line is not None else 'uncertain_phone_forward',
                'best_line':best-1,'conditional_line_mass':line_mass,
                'evidence_age':min(1e6,endpoint-self.last_voice),'boundary':None,'revisions':[]}


def verify_forward():
    """Exhaustively enumerate small graph paths, independent of vector recurrence."""
    from itertools import product
    tokens,line_ids = [1,1,2],[0,0,1]
    tracker = Filter(tokens,line_ids,2)
    expected_labels=[0,1,0,1,0,2,0]
    if tracker.labels.tolist()!=expected_labels or tracker.skip[3] or not tracker.skip[5]:
        raise ValueError('Repeated-phone CTC graph topology failed')
    emissions = np.asarray([[.7,.2,.1],[.1,.8,.1],[.6,.3,.1],[.1,.2,.7]])
    paths = [(0,1.)]
    maximum = 0.
    for frame,probs in enumerate(emissions):
        following = []
        for state,weight in paths:
            for target in range(state,min(state+3,len(expected_labels))):
                if target==state+2 and (expected_labels[target]==0 or expected_labels[target]==expected_labels[state]): continue
                following.append((target,weight*probs[expected_labels[target]]))
        paths = following
        expected = np.zeros(len(tracker.labels))
        for state,weight in paths: expected[state]+=weight
        expected /= expected.sum()
        tracker.step(np.log(probs),(frame+1)*.03)
        maximum = max(maximum,float(np.max(np.abs(expected-np.exp(tracker.mass)))))
    if maximum>1e-12: raise ValueError('Independent exhaustive CTC path check failed')
    return {'passed':True,'maximum_state_mass_error':maximum,'paths_enumerated':len(paths),'repeated_phone_skip_checked':True}
