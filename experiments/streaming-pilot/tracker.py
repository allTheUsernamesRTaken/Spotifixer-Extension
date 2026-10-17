"""Received-character CTC filtering and conservative rolling reacquisition.

Conditional graph mass is NOT calibrated correctness. Thresholds require dev
calibration at matched display precision; defaults are engineering placeholders.
No duration, reference times, completed alignment or future emissions accepted.
"""
from dataclasses import dataclass
import re
import numpy as np
from corpus import text_ids


@dataclass(frozen=True)
class Config:
    line_mass: float = .95
    voice_probability: float = .6
    voice_hold: float = .48
    recovery_seconds: float = 4.
    recovery_margin: float = .5
    recovery_interval: float = 1.
    lexical_probability: float = .2


class Graph:
    def __init__(self, lines, search=False):
        tokens, line_ids, starts, ends = [],[],[],[]
        for index,line in enumerate(lines):
            ids=text_ids(line)
            if not ids: raise ValueError('Unsupported empty lyric line')
            starts.append(2*len(tokens))
            tokens.extend(ids);line_ids.extend([index]*len(ids));ends.append(2*len(tokens))
            # Explicit word separator between line strings, assigned to gap.
            if index+1<len(lines): tokens.append(28);line_ids.append(-1)
        self.labels=np.zeros(2*len(tokens)+1,dtype=np.int64);self.labels[1::2]=tokens
        self.lines=np.r_[-1,np.repeat(line_ids,2)]
        self.lines[ends]=-1  # Line-end blank occupies a gap, not indefinite voice.
        self.starts=np.asarray(starts)
        self.skip=np.zeros(len(self.labels),dtype=bool)
        self.skip[3::2]=np.asarray(tokens[1:])!=np.asarray(tokens[:-1])
        self.mass=np.full(len(self.labels),-np.inf)
        if search:
            positions=self.search_positions()
            self.mass[positions]=-np.log(len(positions))
        else: self.mass[0]=0
        self.score=0.;self.count=0;self.line_count=len(lines)

    def search_positions(self,line=None):
        # Begin before any supplied character, allowing a seek into the middle
        # of a line. Keep distinct repeated occurrences; no time-based selection.
        positions=np.flatnonzero(self.lines[1::2]>=0 if line is None else self.lines[1::2]==line)*2
        return positions

    def step(self,log_probs):
        stay=self.mass
        advance=np.r_[-np.inf,stay[:-1]]
        skip=np.r_[-np.inf,-np.inf,stay[:-2]];skip[~self.skip]=-np.inf
        values=np.logaddexp(np.logaddexp(stay,advance),skip)+log_probs[self.labels]
        normalizer=float(np.logaddexp.reduce(values))
        self.mass=values-normalizer;self.score+=normalizer;self.count+=1

    def posterior(self):
        values=np.full(self.line_count+1,-np.inf)
        np.logaddexp.at(values,self.lines+1,self.mass)
        return np.exp(values)


class Tracker:
    def __init__(self,lines,config=Config()):
        self.lines=list(lines);self.config=config;self.reset()

    def reset(self,seeking=False):
        self.graph=Graph(self.lines,search=seeking)
        self.last_time=-1.;self.last_voice=-1e6;self.endpoint=-1.
        self.last_lexical=-1e6
        self.history=[];self.uncertain_since=None;self.recoveries=0
        self.next_recovery=None

    def accept(self,log_probs,voice,times,endpoint):
        probs=np.asarray(log_probs,dtype=np.float64)
        voice=np.asarray(voice,dtype=np.float64);times=np.asarray(times,dtype=np.float64)
        if (endpoint<=self.endpoint or probs.ndim!=2 or probs.shape!=(len(times),29)
                or voice.shape!=times.shape or not np.isfinite(probs).all()
                or not np.isfinite(voice).all() or not np.isfinite(times).all()
                or np.any((voice<0)|(voice>1)) or (len(times) and
                    (times[0]<=self.last_time or np.any(np.diff(times)<=0) or times[-1]>endpoint))
                or (len(probs) and np.max(np.abs(np.logaddexp.reduce(probs,axis=1)))>1e-4)):
            raise ValueError('Invalid chronological normalized acoustic observations')
        for row,activity,t in zip(probs,voice,times):
            if self.next_recovery is None:self.next_recovery=float(t)+self.config.recovery_seconds
            self.graph.step(row)
            if activity>=self.config.voice_probability: self.last_voice=float(t)
            state=int(self.graph.mass.argmax())
            label=int(self.graph.labels[state])
            if label and np.exp(row[label])>=self.config.lexical_probability: self.last_lexical=float(t)
            self.history.append((float(t),row.copy(),float(activity)))
        self.history=[row for row in self.history if row[0]>=endpoint-self.config.recovery_seconds]
        if len(times): self.last_time=float(times[-1])
        self.endpoint=endpoint
        posterior=self.graph.posterior();best=int(posterior.argmax())
        supported=best>0 and posterior[best]>=self.config.line_mass and endpoint-self.last_lexical<=1.2
        if supported: self.uncertain_since=None
        elif self.uncertain_since is None: self.uncertain_since=endpoint
        recovered=False
        # Periodically compare global and local rolling matchers even when the
        # constrained path seems confident: a wrong line with common letters can
        # otherwise keep resetting uncertainty forever. Both branches
        # are scored on exactly the same received frames, not their full histories.
        # It never resolves acoustically identical choruses by a guessed time.
        if (self.next_recovery is not None and endpoint>=self.next_recovery and len(self.history)>=50):
            self.next_recovery=endpoint+self.config.recovery_interval
            shadow=Graph(self.lines,search=True)
            anchor=Graph(self.lines)
            # Replay the retained main prior is unavailable; compare a fresh
            # local branch anywhere inside its most likely line to the global
            # matcher. Both priors allow partial-line starts on the same audio.
            old_best=int(posterior.argmax())-1
            anchor.mass[:]=-np.inf
            local_starts=anchor.search_positions(max(0,old_best))
            anchor.mass[local_starts]=-np.log(len(local_starts))
            evidence=0
            for _,row,activity in self.history:
                shadow.step(row);anchor.step(row)
                evidence+=int(activity>=self.config.voice_probability and row.argmax()!=0)
            fresh=shadow.posterior();winner=int(fresh.argmax())
            improvement=(shadow.score-anchor.score)/len(self.history)
            if (winner>0 and fresh[winner]>=.99 and evidence>=4
                    and improvement>=self.config.recovery_margin):
                self.graph=shadow;posterior=fresh;best=winner
                supported=True;recovered=True;self.recoveries+=1;self.uncertain_since=None
                self.last_lexical=endpoint
        recent=endpoint-self.last_voice<=self.config.voice_hold
        index=best-1 if supported and recent else None
        return {'line_index':index,'best_line':best-1,'conditional_line_mass':float(posterior[best]),
                'display_gates':{'line_mass':bool(best>0 and posterior[best]>=self.config.line_mass),
                                 'recent_lexical':bool(endpoint-self.last_lexical<=1.2),'recent_voice':bool(recent)},
                'reason':'received_ctc' if index is not None else 'abstain_uncertain_or_gap',
                'voice_age_seconds':min(1e6,endpoint-self.last_voice),'recovered':recovered,
                'lexical_age_seconds':min(1e6,endpoint-self.last_lexical),
                'recoveries':self.recoveries,'boundary':None,'revisions':[]}
