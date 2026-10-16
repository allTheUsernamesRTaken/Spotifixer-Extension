// Experimental online WFST filter with exponentially discounted past costs.
// Scores are not probabilities. No backtrace, reference timings or future
// acoustic frames are used. Compare against the cumulative-cost Kaldi baseline.
#ifndef SPOTIFIXER_RECENCY_H
#define SPOTIFIXER_RECENCY_H
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <vector>

class RecencyDecoder {
  struct Token { double cost; kaldi::int32 phone; };
  const fst::VectorFst<fst::StdArc> &graph_;
  const std::vector<kaldi::int32> &counts_;
  const kaldi::TransitionModel *transition_;
  double decay_,beam_,duration_;
  kaldi::int32 total_words_;
  kaldi::int32 max_active_,frames_=0;
  kaldi::int32 committed_=0;
  std::vector<Token> current_,next_;
  std::vector<kaldi::int32> active_,touched_,next_touched_;
  std::vector<bool> queued_;
  const double infinity_=std::numeric_limits<double>::infinity();

  void EpsilonClosure(std::vector<Token> &tokens,std::vector<kaldi::int32> &touched,double cutoff) {
    std::deque<kaldi::int32> queue;
    for (auto state:touched) { queue.push_back(state);queued_[state]=true; }
    size_t visits=0;
    while (!queue.empty()) {
      auto state=queue.front();queue.pop_front();queued_[state]=false;
      if (tokens[state].cost>cutoff) continue;
      if (++visits>10000000) KALDI_ERR << "Epsilon closure exceeded bound";
      for (fst::ArcIterator<fst::VectorFst<fst::StdArc>> arcs(graph_,state);!arcs.Done();arcs.Next()) {
        const auto &arc=arcs.Value();
        if (arc.ilabel) continue;
        double candidate=tokens[state].cost+arc.weight.Value();
        if (candidate<tokens[arc.nextstate].cost && candidate<=cutoff) {
          if (!std::isfinite(tokens[arc.nextstate].cost)) touched.push_back(arc.nextstate);
          tokens[arc.nextstate]={candidate,tokens[state].phone};
          if (!queued_[arc.nextstate]) { queued_[arc.nextstate]=true;queue.push_back(arc.nextstate); }
        }
      }
    }
  }
 public:
  RecencyDecoder(const fst::VectorFst<fst::StdArc> &graph,const std::vector<kaldi::int32> &counts,
                 const kaldi::TransitionModel *transition,double memory_seconds,double beam,kaldi::int32 max_active,
                 double known_duration=0.)
      :graph_(graph),counts_(counts),transition_(transition),
       decay_(memory_seconds>0 ? std::exp(-.03/memory_seconds) : 1.),beam_(beam),duration_(known_duration),
       total_words_(counts.empty() ? 0 : *std::max_element(counts.begin(),counts.end())),max_active_(max_active),
       current_(graph.NumStates(),{std::numeric_limits<double>::infinity(),-1}),
       next_(graph.NumStates(),{std::numeric_limits<double>::infinity(),-1}),queued_(graph.NumStates(),false) {
    if (beam<=0 || max_active<1 || counts.size()!=graph.NumStates()) KALDI_ERR << "Invalid filter configuration";
    if (!std::isfinite(known_duration) || known_duration<0 || (known_duration>0 && total_words_<1))
      KALDI_ERR << "Invalid known duration prior";
    for (kaldi::int32 s=0;s<graph.NumStates();++s)
      for (fst::ArcIterator<fst::VectorFst<fst::StdArc>> arcs(graph,s);!arcs.Done();arcs.Next())
        if (!arcs.Value().ilabel && arcs.Value().weight.Value()<0) KALDI_ERR << "Negative epsilon cost unsupported";
    current_[graph.Start()]={0.,-1};touched_.push_back(graph.Start());
    EpsilonClosure(current_,touched_,infinity_);active_=touched_;
  }

  template <class Lookup> void Step(Lookup likelihood) {
    double best=infinity_,next_best=infinity_;
    for (auto s:active_) best=std::min(best,current_[s].cost);
    if (!std::isfinite(best)) KALDI_ERR << "No active lyric path";
    for (auto s:active_) {
      double prior=decay_*(current_[s].cost-best);
      for (fst::ArcIterator<fst::VectorFst<fst::StdArc>> arcs(graph_,s);!arcs.Done();arcs.Next()) {
        const auto &arc=arcs.Value();
        if (!arc.ilabel) continue;
        double penalty=0.;
        if(duration_>0) {
          double expected=std::min(1.,(frames_+1)*.03/duration_);
          double deviation=(counts_[arc.nextstate]/double(total_words_)-expected)/.25;
          penalty=.5*deviation*deviation;
        }
        double candidate=prior+arc.weight.Value()-likelihood(arc.ilabel)+penalty;
        if (candidate<next_[arc.nextstate].cost) {
          if (!std::isfinite(next_[arc.nextstate].cost)) next_touched_.push_back(arc.nextstate);
          next_[arc.nextstate]={candidate,transition_ ? transition_->TransitionIdToPhone(arc.ilabel) : arc.ilabel};
          next_best=std::min(next_best,candidate);
        }
      }
    }
    if (!std::isfinite(next_best)) KALDI_ERR << "No emitting lyric path";
    EpsilonClosure(next_,next_touched_,next_best+beam_);
    std::vector<kaldi::int32> keep;
    for (auto s:next_touched_) if(next_[s].cost<=next_best+beam_) keep.push_back(s);
    if (keep.size()>max_active_) {
      std::nth_element(keep.begin(),keep.begin()+max_active_,keep.end(),[&](kaldi::int32 a,kaldi::int32 b){return next_[a].cost<next_[b].cost;});
      keep.resize(max_active_);
    }
    for (auto s:keep) next_[s].cost-=next_best;
    for (auto s:touched_) current_[s]={infinity_,-1};
    current_.swap(next_);touched_.swap(next_touched_);next_touched_.clear();active_.swap(keep);
    ++frames_;
  }

  void Advance(kaldi::DecodableInterface *decodable) {
    while(frames_<decodable->NumFramesReady()) {
      kaldi::int32 frame=frames_;
      Step([&](kaldi::int32 id){return decodable->LogLikelihood(frame,id);});
    }
  }
  kaldi::int32 Frames() const{return frames_;}
  kaldi::int32 BestState() const {
    return *std::min_element(active_.begin(),active_.end(),[&](kaldi::int32 a,kaldi::int32 b){return current_[a].cost<current_[b].cost;});
  }
  kaldi::int32 BestCount() const{return counts_[BestState()];}
  kaldi::int32 BestPhone() const{return current_[BestState()].phone;}
  kaldi::int32 CommittedPrefix() const{return committed_;}
  void CommitPrefix(kaldi::int32 minimum) {
    if (minimum<=committed_) return;
    std::vector<kaldi::int32> keep;
    for (auto s:active_) if(counts_[s]>=minimum) keep.push_back(s);
    if (keep.empty()) KALDI_ERR << "Commitment would remove every received hypothesis";
    active_.swap(keep);committed_=minimum;
  }
  std::map<kaldi::int32,double> PrefixCosts() const {
    std::map<kaldi::int32,double> costs;
    for (auto s:active_) {
      auto found=costs.find(counts_[s]);
      if (found==costs.end() || current_[s].cost<found->second) costs[counts_[s]]=current_[s].cost;
    }
    return costs;
  }
};
#endif
