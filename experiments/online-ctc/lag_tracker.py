"""Fixed-lag Viterbi smoothing; uses received evidence, never future audio.

The predicted frame is explicitly older than the received prefix. A playback
delay must cover that age and measured compute, or coverage receives no credit.
"""
from collections import deque
import numpy as np
from tracker import Tracker,Config


class LagTracker(Tracker):
    def __init__(self, lines, labels, config=Config(), lag_seconds=2.):
        super().__init__(lines,labels,config)
        if lag_seconds < 0 or abs(lag_seconds/.02-round(lag_seconds/.02)) > 1e-6:
            raise ValueError("Lag must lie on the 20 ms feature grid")
        self.lag_frames = round(lag_seconds/.02)
        self.history = deque(maxlen=self.lag_frames+round(config.hold_seconds/.02)+2)
        self.latest = {"line_index":None,"reason":"warming_smoother","boundary":None,"revisions":[]}

    def accept(self, log_probs, times, endpoint, collect_timeline=False):
        if endpoint <= self.endpoint or len(log_probs) != len(times):
            raise ValueError("Nonmonotonic update or frame/time mismatch")
        if len(times) and (times[0] <= self.last_frame_time or times[-1] > endpoint
                           or not np.isfinite(log_probs).all() or not np.isfinite(times).all()
                           or (np.diff(times)<=0).any()):
            raise ValueError("Invalid received frames")
        n = len(self.scores)
        indices = np.arange(n)
        deletion_index = indices*.5
        timeline = []
        for frame,time in zip(log_probs,times):
            stay,origins = self.scores,indices.copy()
            if self.config.deletion_cost < 100:
                weighted = stay + deletion_index*self.config.deletion_cost
                maximum = np.maximum.accumulate(weighted)
                # The latest tied origin gives an equally likely, shorter deletion.
                candidates = np.where(weighted == maximum,indices,0)
                closure_origins = np.maximum.accumulate(candidates)
                closure = maximum-deletion_index*self.config.deletion_cost
                improve = closure > stay
                origins[improve] = closure_origins[improve]
                stay = np.maximum(stay,closure)
            advance = np.r_[-np.inf,stay[:-1]]
            jump = np.r_[-np.inf,-np.inf,stay[:-2]]
            jump[~self.skip] = -np.inf
            advance[1::2] += self.config.token_bonus
            jump[1::2] += self.config.token_bonus
            options = np.stack([stay,advance,jump])
            choices = options.argmax(0)
            predecessor = origins[np.maximum(0,indices-choices)].astype(np.int32)
            emission = frame[self.labels].copy()
            emission[::2] = np.maximum(emission[::2]+self.config.blank_bias,float(frame.max())-self.config.garbage_penalty)
            self.scores = options[choices,indices]+emission
            self.scores -= self.scores.max()
            self.history.append((predecessor,frame.copy(),float(time)))
            if len(self.history) <= self.lag_frames:
                continue
            history = list(self.history)
            ancestor = indices.copy()
            for previous,_,_ in reversed(history[-self.lag_frames:] if self.lag_frames else []):
                ancestor = previous[ancestor]
            line_for_ancestor = self.line_for_state[ancestor]
            line_scores = np.full(self.line_count+1,-np.inf)
            np.maximum.at(line_scores,line_for_ancestor+1,self.scores)
            best = int(line_scores.argmax())
            margin = min(1e6,float(line_scores[best]-np.max(np.delete(line_scores,best))))
            state = int(self.scores.argmax())
            evidence = None
            # Trace the best path for recent acoustic support near the old frame.
            for age,(previous,probs,at) in enumerate(reversed(history)):
                if age >= self.lag_frames:
                    label = self.labels[state]
                    if label and np.exp(probs[label]) >= self.config.evidence_probability:
                        evidence = at
                        break
                state = int(previous[state])
            model_time = history[-self.lag_frames-1][2]
            recent = evidence is not None and model_time-evidence <= self.config.hold_seconds
            line = best-1 if best>0 and margin>=self.config.margin and recent else None
            self.latest = {"model_time":model_time,"line_index":line,"reason":"smoothed_ctc" if line is not None else "uncertain_ctc",
                           "boundary":None,"revisions":[],"best_line":best-1,"alignment_score":margin,
                           "evidence_age":model_time-evidence if evidence is not None else 1e6}
            if collect_timeline:
                timeline.append(self.latest.copy())
        self.endpoint = endpoint
        if len(times):
            self.last_frame_time = float(times[-1])
        return {**self.latest,**({"timeline":timeline} if collect_timeline else {})}
