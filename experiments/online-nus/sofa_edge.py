"""Normalized boundary-conditioned phone graph; open end, supplied lyrics only."""
import numpy as np
from phone_tracker import Filter


class EdgeFilter(Filter):
    def __init__(self,pronunciations,classes,line_count):
        vocabulary={name:i for i,name in enumerate(classes)}
        labels=[0]; lines=[-1]
        for word_index,word in enumerate(pronunciations):
            labels.extend(vocabulary[p] for p in word['phones'])
            lines.extend([word['line']]*len(word['phones']))
            labels.append(0)
            same_line=(word_index+1<len(pronunciations)
                and pronunciations[word_index+1]['line']==word['line'])
            lines.append(word['line'] if same_line else -1)
        if len(labels)<3 or min(labels)<0 or max(labels)>=len(classes): raise ValueError('Invalid word graph')
        self.labels=np.asarray(labels,dtype=np.int64)
        self.line_for_state=np.asarray(lines,dtype=np.int64)
        self.skip=np.zeros(len(labels),dtype=bool)
        # Only skip an optional word SP, never an expected phone.
        self.skip[2:]=self.labels[1:-1]==0
        self.branch=np.ones(len(labels))
        self.branch[:-2]+=self.skip[2:]
        self.mass=np.full(len(labels),-np.inf)
        self.initial=np.full(len(labels),-np.inf); self.initial[:2]=np.log(.5)
        self.classes=len(classes); self.line_count=line_count
        self.frames=0; self.last_voice=-np.inf; self.last_time=-1.; self.previous_edge=0.

    def step(self,log_probs,frame_time,edge_probability):
        values=np.asarray(log_probs,dtype=np.float64)
        if (values.shape!=(self.classes,) or not np.isfinite(values).all() or frame_time<=self.last_time
                or abs(float(np.logaddexp.reduce(values)))>1e-4
                or not np.isfinite(edge_probability) or not 0<=edge_probability<=1):
            raise ValueError('Invalid chronological normalized frame/boundary evidence')
        edge=float(np.clip(edge_probability+self.previous_edge,1e-6,1-1e-6))
        if not self.frames:
            updated=self.initial+values[self.labels]
        else:
            stay=self.mass+np.log1p(-edge); stay[-1]=self.mass[-1]
            exits=self.mass+np.log(edge)-np.log(self.branch)
            advance=np.r_[-np.inf,exits[:-1]]
            jump=np.r_[-np.inf,-np.inf,exits[:-2]]; jump[~self.skip]=-np.inf
            updated=np.logaddexp(np.logaddexp(stay,advance),jump)+values[self.labels]
        self.mass=updated-np.logaddexp.reduce(updated)
        self.previous_edge=float(edge_probability); self.frames+=1; self.last_time=frame_time
        if 1-np.exp(values[0])>=.5: self.last_voice=frame_time


def verify_edge():
    """Independently enumerate every path with optional SP and repeated phones."""
    words=[{'phones':['A','A'],'line':0},{'phones':['B'],'line':1}]
    tracker=EdgeFilter(words,['SP','A','B'],2)
    labels=[0,1,1,0,2,0]
    if tracker.labels.tolist()!=labels: raise ValueError('Word graph mismatch')
    paths=[(0,.5),(1,.5)]; maximum=0.; stochastic=0.
    observations=np.asarray([[.7,.2,.1],[.1,.8,.1],[.6,.3,.1],[.1,.2,.7],[.2,.1,.7]])
    boundaries=[.1,.4,.8,.1,.7]; previous=0.
    for frame,(probabilities,boundary) in enumerate(zip(observations,boundaries)):
        transition=np.zeros((6,6)); edge=float(np.clip(previous+boundary,1e-6,1-1e-6))
        for state in range(5):
            destinations=[state+1]
            if state+2<6 and labels[state+1]==0: destinations.append(state+2)
            transition[state,state]=1-edge
            for destination in destinations: transition[state,destination]=edge/len(destinations)
        transition[5,5]=1.
        stochastic=max(stochastic,float(np.abs(transition.sum(1)-1).max()))
        if frame: paths=[(target,weight*transition[state,target]) for state,weight in paths for target in range(6) if transition[state,target]]
        paths=[(state,weight*probabilities[labels[state]]) for state,weight in paths]
        expected=np.zeros(6)
        for state,weight in paths: expected[state]+=weight
        expected/=expected.sum()
        tracker.step(np.log(probabilities),frame*.03,boundary)
        maximum=max(maximum,float(np.abs(expected-np.exp(tracker.mass)).max())); previous=boundary
    if maximum>1e-12 or stochastic>1e-15: raise ValueError('Independent boundary graph contract failed')
    # Silence denotes no current line at lyric boundaries, while a pause
    # between words within one supplied line must retain that line.
    for state in (3,5):
        tracker.mass[:]=-np.inf; tracker.mass[state]=0.; tracker.last_voice=0.
        if tracker.predict(.1)['line_index'] is not None: raise ValueError('Line/terminal SP kept an old highlight')
    inline=EdgeFilter([{'phones':['A'],'line':0},{'phones':['B'],'line':0}],['SP','A','B'],1)
    inline.mass[:]=-np.inf; inline.mass[2]=0.; inline.last_voice=0.
    if inline.predict(.1)['line_index']!=0: raise ValueError('Within-line SP lost its current line')
    return {'passed':True,'maximum_state_mass_error':maximum,'maximum_row_sum_error':stochastic,
            'enumerated_paths':len(paths),'checks':['optional word SP','repeated adjacent phone','absorbing terminal','open end','initial SP/phone mixture',
                'line/terminal silence clears highlight','intra-line silence retains line']}
