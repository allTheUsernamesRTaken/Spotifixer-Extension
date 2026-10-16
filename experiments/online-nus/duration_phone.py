"""Normalized, open-ended phone-duration HMM over supplied plain lyrics."""
import numpy as np
from phone_tracker import Filter


def line_log_probabilities(tracker):
    values=np.full(tracker.line_count+1,-np.inf)
    np.logaddexp.at(values,tracker.line_for_state+1,tracker.mass)
    return np.maximum(values[1:],np.log(1e-12))


class DurationFilter(Filter):
    def __init__(self,tokens,line_ids,line_count,parameters,priors=None):
        super().__init__(tokens,line_ids,line_count)
        p=np.asarray(parameters['phone_stay'],dtype=np.float64)
        initial=float(parameters['initial_background_probability'])
        leading=float(parameters['leading_background_stay'])
        gap=float(parameters['gap_probability'])
        if (p.ndim!=1 or len(p)<=max(tokens) or not np.isfinite(p).all()
                or not np.all((p>0)&(p<1)) or not all(0<x<1 for x in (initial,leading,gap))):
            raise ValueError('Invalid fitted duration probabilities')
        n=len(self.labels)
        self.classes=len(p)
        stay=p[self.labels].copy(); stay[0]=leading; stay[-1]=1.
        self.stay=np.log(stay)
        self.advance=np.full(n,-np.inf); self.jump=np.full(n,-np.inf)
        # Destination2*j+1 receives background exit; destination2*j+2
        # receives phone exit into the optional gap (forced at the last phone).
        for j,phone in enumerate(tokens):
            self.advance[2*j+1]=np.log1p(-stay[2*j])
            self.advance[2*j+2]=np.log1p(-p[phone])+(np.log(gap) if j<len(tokens)-1 else 0.)
            if j<len(tokens)-1:
                self.jump[2*j+3]=np.log1p(-p[phone])+np.log1p(-gap)
        self.initial=np.full(n,-np.inf)
        self.initial[0]=np.log(initial); self.initial[1]=np.log1p(-initial)
        self.log_priors=None
        if priors is not None:
            priors=np.asarray(priors,dtype=np.float64)
            if priors.shape!=p.shape or not np.isfinite(priors).all() or np.any(priors<=0) or abs(priors.sum()-1)>1e-8:
                raise ValueError('Expected normalized positive training posterior priors')
            self.log_priors=np.log(priors)

    def step(self,log_probs,frame_time):
        values=np.asarray(log_probs,dtype=np.float64)
        if (values.shape!=(self.classes,) or not np.isfinite(values).all() or frame_time<=self.last_time
                or abs(float(np.logaddexp.reduce(values)))>1e-4):
            raise ValueError('Invalid chronological normalized phone posterior')
        observation=values if self.log_priors is None else values-self.log_priors
        if not self.frames:
            updated=self.initial+observation[self.labels]
        else:
            stay=self.mass+self.stay
            advance=np.r_[-np.inf,self.mass[:-1]]+self.advance
            jump=np.r_[-np.inf,-np.inf,self.mass[:-2]]+self.jump
            updated=np.logaddexp(np.logaddexp(stay,advance),jump)+observation[self.labels]
        self.mass=updated-np.logaddexp.reduce(updated)
        self.frames+=1; self.last_time=frame_time
        # Evidence gating always uses the original normalized posterior, even
        # when likelihoods are prior-corrected inside the state recurrence.
        if 1-np.exp(values[0])>=.5: self.last_voice=frame_time


def verify_duration():
    """Enumerate all paths independently, including repeated-phone advances."""
    tokens=[1,1,2]; lines=[0,0,1]
    parameters={'phone_stay':[.7,.6,.3],'leading_background_stay':.8,
                'gap_probability':.25,'initial_background_probability':.75}
    maximum=0.; variants=[]
    for priors in (None,[.5,.2,.3]):
        tracker=DurationFilter(tokens,lines,2,parameters,priors)
        n=7; transition=np.zeros((n,n)); initial=np.zeros(n)
        initial[0]=.75; initial[1]=.25
        # Deliberately explicit independent transition construction.
        transition[0,0]=.8; transition[0,1]=.2
        for state in (1,3,5):
            self_loop=.6 if state in (1,3) else .3
            transition[state,state]=self_loop
            if state<5:
                transition[state,state+1]=(1-self_loop)*.25
                transition[state,state+2]=(1-self_loop)*.75
            else: transition[state,state+1]=1-self_loop
        for state in (2,4):
            transition[state,state]=.7; transition[state,state+1]=.3
        transition[6,6]=1.
        if not np.allclose(transition.sum(1),1,atol=1e-15): raise ValueError('HMM rows are not stochastic')
        labels=[0,1,0,1,0,2,0]
        paths=[(s,initial[s]) for s in range(n) if initial[s]]
        observations=np.asarray([[.7,.2,.1],[.1,.8,.1],[.6,.3,.1],[.1,.2,.7]])
        for frame,probs in enumerate(observations):
            if frame:
                paths=[(target,weight*transition[state,target]) for state,weight in paths for target in range(n) if transition[state,target]]
            likelihood=probs if priors is None else probs/priors
            paths=[(state,weight*likelihood[labels[state]]) for state,weight in paths]
            expected=np.zeros(n)
            for state,weight in paths: expected[state]+=weight
            expected/=expected.sum()
            tracker.step(np.log(probs),frame*.03)
            maximum=max(maximum,float(np.abs(expected-np.exp(tracker.mass)).max()))
        variants.append({'prior_corrected':priors is not None,'paths_enumerated':len(paths)})
    if maximum>1e-12: raise ValueError('Independent duration path enumeration failed')
    rng=np.random.default_rng(0)
    probabilities=rng.dirichlet([1,1,1],size=80)
    changed=probabilities.copy(); changed[40:]=rng.dirichlet([8,1,1],size=40)
    histories=[]
    for observations in (probabilities,changed):
        tracker=DurationFilter(tokens,lines,2,parameters,[.5,.2,.3]); states=[]
        for i,probs in enumerate(observations):
            tracker.step(np.log(probs),i*.03); states.append(tracker.mass.copy())
        histories.append(np.asarray(states))
    if not np.array_equal(histories[0][:40],histories[1][:40]) or np.array_equal(histories[0][40:],histories[1][40:]):
        raise ValueError('Duration received-prefix invariance or later sensitivity failed')
    return {'passed':True,'maximum_state_mass_error':maximum,'variants':variants,
            'checks':['normalized rows','repeated phone direct advance','optional background','absorbing terminal','nonuniform priors','future-prefix invariance and later sensitivity']}
