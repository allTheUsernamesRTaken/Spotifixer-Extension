// Experimental normalized forward mass on a fixed lyric graph. No annotations,
// future frames, Viterbi commitment or calibrated correctness probability.
#ifndef SPOTIFIXER_FORWARD_H
#define SPOTIFIXER_FORWARD_H
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <vector>

class ForwardDecoder {
  const fst::VectorFst<fst::StdArc> &graph_;
  const std::vector<kaldi::int32> &counts_;
  const kaldi::TransitionModel *transition_;
  double beam_,max_pruned_=0.;
  bool normalize_graph_;
  kaldi::int32 max_active_,frames_=0;
  const double absent_=-std::numeric_limits<double>::infinity();
  std::vector<double> current_,voice_,raw_,raw_voice_,all_weight_,emit_weight_;
  std::vector<kaldi::int32> active_,rank_,touched_;
  std::vector<bool> queued_;

  static double Add(double a,double b) {
    if (!std::isfinite(a)) return b;
    if (!std::isfinite(b)) return a;
    double best=std::max(a,b);
    return best+std::log1p(std::exp(std::min(a,b)-best));
  }
  void Seed(kaldi::int32 state,double mass,double voiced) {
    if (!std::isfinite(raw_[state])) touched_.push_back(state);
    raw_[state]=Add(raw_[state],mass);
    raw_voice_[state]=Add(raw_voice_[state],voiced);
  }
  void Close() {
    using Item=std::pair<kaldi::int32,kaldi::int32>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> pending;
    for (auto s:touched_) { pending.push({rank_[s],s});queued_[s]=true; }
    std::vector<kaldi::int32> frontier;
    for (auto s:active_) { current_[s]=absent_;voice_[s]=absent_; }
    while (!pending.empty()) {
      auto s=pending.top().second;pending.pop();queued_[s]=false;
      if (std::isfinite(emit_weight_[s])) {
        double split=normalize_graph_ ? emit_weight_[s]-all_weight_[s] : 0.;
        current_[s]=raw_[s]+split;
        voice_[s]=raw_voice_[s]+split;
        frontier.push_back(s);
      }
      for (fst::ArcIterator<fst::VectorFst<fst::StdArc>> arcs(graph_,s);!arcs.Done();arcs.Next()) {
        const auto &arc=arcs.Value();
        if (arc.ilabel) continue;
        double split=-arc.weight.Value()-(normalize_graph_ ? all_weight_[s] : 0.);
        Seed(arc.nextstate,raw_[s]+split,raw_voice_[s]+split);
        if (!queued_[arc.nextstate]) {
          pending.push({rank_[arc.nextstate],arc.nextstate});queued_[arc.nextstate]=true;
        }
      }
    }
    for (auto s:touched_) { raw_[s]=absent_;raw_voice_[s]=absent_; }
    touched_.clear();
    double best=absent_,total=absent_;
    for (auto s:frontier) { best=std::max(best,current_[s]);total=Add(total,current_[s]); }
    if (!std::isfinite(best)) throw std::runtime_error("No emitting forward path");
    std::vector<kaldi::int32> keep;
    for (auto s:frontier) if (current_[s]>=best-beam_) keep.push_back(s);
    if (keep.size()>max_active_) {
      std::nth_element(keep.begin(),keep.begin()+max_active_,keep.end(),
          [&](kaldi::int32 a,kaldi::int32 b){return current_[a]>current_[b];});
      keep.resize(max_active_);
    }
    double retained=absent_;
    for (auto s:keep) retained=Add(retained,current_[s]);
    max_pruned_=std::max(max_pruned_,std::max(0.,1.-std::exp(retained-total)));
    for (auto s:keep) { current_[s]-=retained;voice_[s]-=retained; }
    // Values for discarded states are never read; active_ owns the frontier.
    active_.swap(keep);
  }
 public:
  ForwardDecoder(const fst::VectorFst<fst::StdArc> &graph,const std::vector<kaldi::int32> &counts,
                 const kaldi::TransitionModel *transition,double beam,kaldi::int32 max_active,bool normalize_graph=true)
      :graph_(graph),counts_(counts),transition_(transition),beam_(beam),normalize_graph_(normalize_graph),max_active_(max_active),
       current_(graph.NumStates(),absent_),voice_(graph.NumStates(),absent_),
       raw_(graph.NumStates(),absent_),raw_voice_(graph.NumStates(),absent_),
       all_weight_(graph.NumStates(),absent_),emit_weight_(graph.NumStates(),absent_),
       rank_(graph.NumStates(),-1),queued_(graph.NumStates(),false) {
    if (beam<=0 || max_active<1 || counts.size()!=graph.NumStates() || graph.Start()<0)
      throw std::runtime_error("Invalid forward filter configuration");
    std::vector<kaldi::int32> indegree(graph.NumStates(),0);
    for (kaldi::int32 s=0;s<graph.NumStates();++s) {
      if (graph.Final(s)!=fst::TropicalWeight::Zero()) all_weight_[s]=-graph.Final(s).Value();
      for (fst::ArcIterator<fst::VectorFst<fst::StdArc>> arcs(graph,s);!arcs.Done();arcs.Next()) {
        const auto &arc=arcs.Value();
        if (!std::isfinite(arc.weight.Value())) throw std::runtime_error("Nonfinite forward graph arc");
        all_weight_[s]=Add(all_weight_[s],-arc.weight.Value());
        if (arc.ilabel) emit_weight_[s]=Add(emit_weight_[s],-arc.weight.Value());
        else ++indegree[arc.nextstate];
      }
    }
    std::queue<kaldi::int32> ready;
    for (kaldi::int32 s=0;s<graph.NumStates();++s) if (!indegree[s]) ready.push(s);
    kaldi::int32 rank=0;
    while (!ready.empty()) {
      auto s=ready.front();ready.pop();rank_[s]=rank++;
      for (fst::ArcIterator<fst::VectorFst<fst::StdArc>> arcs(graph,s);!arcs.Done();arcs.Next()) {
        const auto &arc=arcs.Value();
        if (!arc.ilabel && --indegree[arc.nextstate]==0) ready.push(arc.nextstate);
      }
    }
    if (rank!=graph.NumStates()) throw std::runtime_error("Forward epsilon graph must be acyclic");
    Seed(graph.Start(),0.,absent_);Close();
  }
  template <class Lookup> void Step(Lookup likelihood) {
    for (auto s:active_) {
      for (fst::ArcIterator<fst::VectorFst<fst::StdArc>> arcs(graph_,s);!arcs.Done();arcs.Next()) {
        const auto &arc=arcs.Value();
        if (!arc.ilabel) continue;
        double mass=current_[s]-arc.weight.Value()-(normalize_graph_ ? emit_weight_[s] : 0.)+likelihood(arc.ilabel);
        auto phone=transition_ ? transition_->TransitionIdToPhone(arc.ilabel) : arc.ilabel;
        Seed(arc.nextstate,mass,phone>25 ? mass : absent_);
      }
    }
    Close();++frames_;
  }
  void Advance(kaldi::DecodableInterface *decodable) {
    while(frames_<decodable->NumFramesReady()) {
      auto frame=frames_;
      Step([&](kaldi::int32 id){return decodable->LogLikelihood(frame,id);});
    }
  }
  kaldi::int32 Frames() const {return frames_;}
  double MaxPrunedMass() const {return max_pruned_;}
  double VoiceMass() const {
    double mass=absent_;for(auto s:active_) mass=Add(mass,voice_[s]);
    return std::min(1.,std::exp(mass));
  }
  std::map<kaldi::int32,double> PrefixCosts() const {
    std::map<kaldi::int32,double> mass;
    for (auto s:active_) {
      auto count=counts_[s];auto found=mass.find(count);
      if (found==mass.end()) mass[count]=current_[s];
      else found->second=Add(found->second,current_[s]);
    }
    for (auto &p:mass) p.second=-p.second;
    return mass;
  }
  kaldi::int32 BestCount() const {
    auto costs=PrefixCosts();
    return std::min_element(costs.begin(),costs.end(),
        [](const std::pair<kaldi::int32,double>&a,const std::pair<kaldi::int32,double>&b){return a.second<b.second;})->first;
  }
};
#endif
