"""Received dense phone likelihoods matched to supplied lyrics, no time oracle.

Output0 is annotated silence. This is a left-to-right phone HMM, NOT CTC:
adjacent identical phones can advance without a blank. Aggregate training-only
dwell statistics allow stretched phones; gaps are optional explicit silences.
Graph mass remains conditional, not calibrated correctness.
"""
from dataclasses import dataclass
import hashlib
import json
import re
import numpy as np
from nus48e import CLASSES


def pronounce(lines,dictionary=None):
    if dictionary is None:
        import nltk
        dictionary=nltk.corpus.cmudict.dict()  # Cached only, no implicit download.
    source_hash=hashlib.sha256(json.dumps(dictionary,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    tokens=[];line_ids=[];methods=[];g2p=None
    for index,line in enumerate(lines):
        words=re.findall(r"[a-z]+(?:'[a-z]+)?",line.lower().replace('\u2019',"'"))
        if not words or re.search(r'\d',line):raise ValueError('Empty lyric or numeric lyric needs explicit normalization')
        for word in words:
            if word in dictionary:phones=dictionary[word][0];method='cached_CMU_first_pronunciation'
            else:
                if g2p is None:
                    from g2p_en import G2p
                    g2p=G2p()
                phones=[p for p in g2p(word) if re.fullmatch('[A-Z]+[012]?',p)];method='cached_g2p_text_only'
            phones=[re.sub(r'\d','',phone).upper() for phone in phones]
            if not phones or any(phone not in CLASSES[1:] for phone in phones):raise ValueError('Unsupported lyric pronunciation')
            tokens.extend(CLASSES.index(phone) for phone in phones);line_ids.extend([index]*len(phones))
            methods.append({'line':index,'word':word,'method':method,'phones':phones})
    return tokens,line_ids,{'dictionary_sha256':source_hash,'words':methods,
        'scope':'text-only first dictionary pronunciation/cached G2P, no acoustic or timing input; dialect/variants remain a limitation'}


@dataclass(frozen=True)
class Config:
    line_mass:float=.95
    voice_probability:float=.6
    phone_probability:float=.2
    voice_hold:float=.48
    recovery_seconds:float=4.
    recovery_interval:float=1.
    recovery_margin:float=.5
    prior_power:float=1.


class PhoneGraph:
    def __init__(self,tokens,line_ids,line_count,stay,search=False,local_line=None):
        if (not tokens or len(tokens)!=len(line_ids) or min(tokens)<=0 or max(tokens)>=40
                or min(line_ids)<0 or max(line_ids)>=line_count):raise ValueError('Invalid supplied phone graph')
        stay=np.asarray(stay,dtype=np.float64)
        if stay.shape!=(40,) or np.any((stay<=0)|(stay>=1)) or not np.isfinite(stay).all():raise ValueError('Invalid train-only dwell probabilities')
        self.labels=np.zeros(2*len(tokens)+1,dtype=np.int64);self.labels[1::2]=tokens
        self.lines=np.full(len(self.labels),-1,dtype=np.int64);self.lines[1::2]=line_ids
        self.line_count=line_count;self.mass=np.full(len(self.labels),-np.inf)
        self.loop=np.log(stay[self.labels]);self.advance=np.full(len(self.labels),-np.inf);self.skip=self.advance.copy()
        # From silence only its next phone; from phone an optional gap or next
        # phone. A final silence is absorbing. Each state's outgoing sum is1.
        self.loop[-1]=0.
        self.advance[1::2]=np.log1p(-stay[0])
        phone_leave=np.log1p(-stay[np.asarray(tokens)])
        self.advance[2::2]=phone_leave+np.log(.15)
        self.advance[-1]=phone_leave[-1]
        self.skip[3::2]=phone_leave[:-1]+np.log(.85)
        if search or local_line is not None:
            positions=np.arange(1,len(self.labels),2)
            if local_line is not None:positions=positions[self.lines[positions]==local_line]
            if not len(positions):raise ValueError('No supplied phones for local recovery')
            self.mass[positions]=-np.log(len(positions))
        else:self.mass[0]=0.
        self.score=0.;self.count=0

    def step(self,likelihoods):
        previous=self.mass
        values=np.logaddexp(np.logaddexp(previous+self.loop,
            np.r_[-np.inf,previous[:-1]]+self.advance),np.r_[-np.inf,-np.inf,previous[:-2]]+self.skip)
        values+=likelihoods[self.labels];normalizer=float(np.logaddexp.reduce(values))
        self.mass=values-normalizer;self.score+=normalizer;self.count+=1

    def posterior(self):
        values=np.full(self.line_count+1,-np.inf);np.logaddexp.at(values,self.lines+1,self.mass)
        return np.exp(values)


class PhoneTracker:
    def __init__(self,tokens,line_ids,line_count,statistics,config=Config()):
        if tuple(statistics['classes'])!=CLASSES:raise ValueError('Phone vocabulary differs')
        self.tokens=list(tokens);self.line_ids=list(line_ids);self.line_count=line_count;self.config=config
        signatures=[tuple(token for token,line in zip(tokens,line_ids) if line==index) for index in range(line_count)]
        self.duplicates={index for index,signature in enumerate(signatures) if signatures.count(signature)>1}
        self.stay=np.asarray(statistics['stay_probabilities']);self.prior=np.asarray(statistics['class_prior'],dtype=np.float64)
        self.weights=np.asarray(statistics['class_weights'],dtype=np.float64)
        if (self.prior.shape!=(40,) or self.weights.shape!=(40,) or np.any(self.prior<=0) or np.any(self.weights<=0)
                or not np.isfinite(self.prior+self.weights).all() or abs(self.prior.sum()-1)>1e-6):raise ValueError('Invalid training priors/weights')
        self.reset()

    def graph(self,search=False,local_line=None):
        return PhoneGraph(self.tokens,self.line_ids,self.line_count,self.stay,search,local_line)

    def reset(self,seeking=False):
        self.main=self.graph(search=seeking);self.history=[];self.last_time=-1.;self.endpoint=-1.
        self.last_voice=-1e6;self.last_phone=-1e6;self.next_recovery=None;self.recoveries=0
        self.localized=not seeking
        self.match_history=[]

    def accept(self,log_probs,voice,times,endpoint):
        probs=np.asarray(log_probs,dtype=np.float64);voice=np.asarray(voice,dtype=np.float64);times=np.asarray(times,dtype=np.float64)
        if (not np.isfinite(endpoint) or endpoint<=self.endpoint or probs.shape!=(len(times),40) or times.ndim!=1
                or voice.shape!=times.shape or not np.isfinite(probs).all() or not np.isfinite(times).all() or not np.isfinite(voice).all()
                or np.any((voice<0)|(voice>1)) or len(times) and (times[0]<=self.last_time or np.any(np.diff(times)<=0) or times[-1]>endpoint)
                or len(times) and np.max(np.abs(np.logaddexp.reduce(probs,axis=1)))>1e-4):raise ValueError('Invalid received dense phone chronology/probabilities')
        # Weighted CE learns q proportional to weight*posterior. Undo that factor
        # before using Bayes' train-prior correction for HMM acoustic likelihoods.
        posterior=probs-np.log(self.weights);posterior-=np.logaddexp.reduce(posterior,axis=1,keepdims=True)
        likelihoods=posterior-self.config.prior_power*np.log(self.prior)
        for row,post,activity,t in zip(likelihoods,posterior,voice,times):
            if self.next_recovery is None:self.next_recovery=float(t)+self.config.recovery_seconds
            before=self.main.score
            self.main.step(row)
            self.match_history.append((float(t),self.main.score-before))
            if activity>=self.config.voice_probability:self.last_voice=float(t)
            state=int(self.main.mass.argmax());label=self.main.labels[state]
            if label and np.exp(post[label])>=self.config.phone_probability:self.last_phone=float(t)
            self.history.append((float(t),row.copy(),float(activity),post.copy()))
        self.history=[r for r in self.history if r[0]>=endpoint-self.config.recovery_seconds]
        self.match_history=[r for r in self.match_history if r[0]>=endpoint-1.]
        if len(times):self.last_time=float(times[-1])
        self.endpoint=endpoint;mass=self.main.posterior();best=int(mass.argmax());recovered=False;improvement=None
        if self.next_recovery is not None and endpoint>=self.next_recovery and len(self.history)>=50:
            self.next_recovery=endpoint+self.config.recovery_interval
            global_graph=self.graph(search=True);local=self.graph(local_line=max(0,best-1));evidence=0
            for _,row,activity,post in self.history:
                global_graph.step(row);local.step(row)
                evidence+=int(activity>=self.config.voice_probability and post.argmax()!=0)
            fresh=global_graph.posterior();winner=int(fresh.argmax())
            improvement=(global_graph.score-local.score)/len(self.history)
            if winner and fresh[winner]>=.99 and evidence>=4 and improvement>=self.config.recovery_margin:
                self.main=global_graph;mass=fresh;best=winner;self.recoveries+=1;recovered=True;self.last_phone=endpoint
                self.localized=winner-1 not in self.duplicates
        # Finite graph ends can bias a global prior toward the later of identical
        # passages. Acoustic identity alone must not select an occurrence after
        # seeking/reacquisition. Distinctive acquired context can localize again.
        if (best>0 and best-1 not in self.duplicates and mass[best]>=.99
                and endpoint-self.last_phone<=1.2 and endpoint-self.last_voice<=self.config.voice_hold):
            self.localized=True
        gates={'line_mass':bool(best>0 and mass[best]>=self.config.line_mass),
            'recent_phone':bool(endpoint-self.last_phone<=1.2),'recent_voice':bool(endpoint-self.last_voice<=self.config.voice_hold),
            'distinct_occurrence':bool(self.localized or best-1 not in self.duplicates)}
        index=best-1 if all(gates.values()) else None
        return {'line_index':index,'best_line':best-1,'conditional_line_mass':float(mass[best]),'display_gates':gates,
            'reason':'received_dense_phone_HMM' if index is not None else 'abstain_uncertain_or_silence',
            'voice_age_seconds':min(1e6,endpoint-self.last_voice),'phone_age_seconds':min(1e6,endpoint-self.last_phone),
            'rolling_match_log_ratio':float(np.mean([r[1] for r in self.match_history])) if self.match_history else None,
            'recoveries':self.recoveries,'recovered':recovered,'recovery_score_margin':improvement,'boundary':None,'revisions':[]}
