// Incremental lyric-constrained NUS acoustic decoding using Kaldi online2.
// Based on Kaldi online2-wav-nnet3-latgen-faster.cc (Apache-2.0,
// Johns Hopkins University / Daniel Povey; Api.ai / Ilya Platonov).
// Only PCM packets read from stdin are accepted by the feature pipeline.
// Protocol: little-endian uint32 sample count + float32 mono PCM (Kaldi scale).
// Count zero flushes; no future recording or annotation argument is accepted.
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include "online2/online-nnet3-decoding.h"
#include "online2/online-nnet2-feature-pipeline.h"
#include "fstext/fstext-lib.h"
#include "lat/lattice-functions.h"
#include "lat/word-align-lattice.h"
#include "nnet3/nnet-utils.h"
#include "recency.h"
#include "forward.h"

using namespace kaldi;

// A fixed transcript graph has one emitted-word-prefix length at every state.
// Check this property rather than infer prefix lengths from future best paths.
std::vector<int32> PrefixCounts(const fst::VectorFst<fst::StdArc> &graph) {
  std::vector<int32> count(graph.NumStates(),-1);
  std::queue<int32> pending;
  count[graph.Start()]=0;pending.push(graph.Start());
  while (!pending.empty()) {
    int32 state=pending.front();pending.pop();
    for (fst::ArcIterator<fst::VectorFst<fst::StdArc>> arcs(graph,state);!arcs.Done();arcs.Next()) {
      const auto &arc=arcs.Value();
      int32 next=count[state]+(arc.olabel!=0);
      if (count[arc.nextstate]<0) { count[arc.nextstate]=next;pending.push(arc.nextstate); }
      else if (count[arc.nextstate]!=next) KALDI_ERR << "Graph merges different lyric prefixes";
    }
  }
  return count;
}

// Optional semi-Markov phone-duration cap, represented explicitly in the FST.
// Silence stays unbounded. Each repeated vowel in the singing lexicon gets its
// own allowance. This is an experimental prior, not a reference-derived timer.
void BoundPhones(fst::VectorFst<fst::StdArc> *graph,const TransitionModel &transition,
                 const fst::SymbolTable &phones,double consonant,double vowel) {
  if (consonant<=0 && vowel<=0) return;
  const std::set<std::string> vowels={"AA","AE","AH","AO","AW","AY","EH","ER","EY","IH","IY","OW","OY","UH","UW"};
  int32 original=graph->NumStates();
  for (int32 s=0;s<original;++s) {
    std::vector<fst::StdArc> outgoing;
    int32 loop=-1;
    for (fst::ArcIterator<fst::VectorFst<fst::StdArc>> arcs(*graph,s);!arcs.Done();arcs.Next()) {
      const auto &arc=arcs.Value();
      if (arc.nextstate==s && arc.ilabel && transition.IsSelfLoop(arc.ilabel)) {
        if (loop>=0) KALDI_ERR << "Multiple HMM self loops on one state";
        loop=outgoing.size();
      }
      outgoing.push_back(arc);
    }
    if (loop<0) continue;
    int32 phone=transition.TransitionIdToPhone(outgoing[loop].ilabel);
    if (phone<=25) continue;  // released model silence/SPN families
    std::string name=phones.Find(phone);
    name=name.substr(0,name.find('_'));
    while (!name.empty() && std::isdigit(name.back())) name.pop_back();
    double seconds=vowels.count(name) ? vowel : consonant;
    if (seconds<=0) continue;
    int32 cap=std::max(1,static_cast<int32>(seconds/.03));
    std::vector<int32> copies(1,s);
    for (int32 i=1;i<cap;++i) copies.push_back(graph->AddState());
    for (int32 i=0;i<cap;++i) {
      graph->SetFinal(copies[i],graph->Final(s));
      graph->DeleteArcs(copies[i]);
      for (int32 j=0;j<outgoing.size();++j) {
        auto arc=outgoing[j];
        if (j==loop) {
          if (i+1==cap) continue;
          arc.nextstate=copies[i+1];
        }
        graph->AddArc(copies[i],arc);
      }
    }
  }
}

class PrefixDecoder: public LatticeFasterOnlineDecoder {
 public:
  PrefixDecoder(const fst::Fst<fst::StdArc> &graph,const LatticeFasterDecoderConfig &config)
      :LatticeFasterOnlineDecoder(graph,config) {}
  std::map<int32,double> PrefixCosts(const std::vector<int32> &counts) const {
    std::map<int32,double> result;
    for (const auto *elem=this->toks_.GetList();elem;elem=elem->tail) {
      int32 count=counts.at(elem->key);
      if (count<0) KALDI_ERR << "Token on unreachable graph state";
      double cost=elem->val->tot_cost;
      auto found=result.find(count);
      if (found==result.end() || cost<found->second) result[count]=cost;
    }
    return result;
  }
};

int main(int argc, char **argv) {
  using namespace kaldi;
  using Clock = std::chrono::steady_clock;
  try {
    if (argc==2 && std::string(argv[1])=="--self-test-recency") {
      fst::VectorFst<fst::StdArc> toy;
      for (int i=0;i<4;++i) toy.AddState();
      toy.SetStart(0);toy.SetFinal(2,fst::TropicalWeight::One());
      toy.AddArc(0,fst::StdArc(3,0,.1,0));
      toy.AddArc(0,fst::StdArc(0,0,.2,3));
      toy.AddArc(3,fst::StdArc(1,11,.2,1));
      toy.AddArc(0,fst::StdArc(1,11,0.,1));
      toy.AddArc(1,fst::StdArc(1,0,.1,1));
      toy.AddArc(1,fst::StdArc(2,22,0.,2));
      toy.AddArc(2,fst::StdArc(2,0,.1,2));
      auto count=PrefixCounts(toy);
      RecencyDecoder normal(toy,count,nullptr,5.,20.,10),shifted(toy,count,nullptr,5.,20.,10);
      std::vector<std::vector<double>> frames={{2.,-5.,-5.},{2.,-5.,-5.},{-5.,2.,-5.}};
      std::vector<int32> expected={1,1,2};
      for (size_t i=0;i<frames.size();++i) {
        normal.Step([&](int32 id){return frames[i][id-1];});
        shifted.Step([&](int32 id){return frames[i][id-1]+100.;});
        if (normal.BestCount()!=expected[i] || shifted.BestCount()!=expected[i]) KALDI_ERR << "Toy prefix decoding failed";
        auto a=normal.PrefixCosts(),b=shifted.PrefixCosts();
        if (a.size()!=b.size()) KALDI_ERR << "Offset changes reachable prefixes";
        for (const auto &p:a) if(std::abs(p.second-b.at(p.first))>1e-6) KALDI_ERR << "Logit offset changes relative costs";
      }
      if (normal.Frames()!=3) KALDI_ERR << "Incorrect received-frame count";
      normal.CommitPrefix(2);
      normal.Step([&](int32 id){return frames.back()[id-1];});
      if(normal.BestCount()<2 || normal.CommittedPrefix()!=2) KALDI_ERR << "Commitment floor regressed";
      fst::VectorFst<fst::StdArc> clock_toy;
      clock_toy.AddState();clock_toy.AddState();clock_toy.SetStart(0);
      clock_toy.SetFinal(1,fst::TropicalWeight::One());
      clock_toy.AddArc(0,fst::StdArc(3,0,0.,0));
      clock_toy.AddArc(0,fst::StdArc(1,11,0.,1));
      clock_toy.AddArc(1,fst::StdArc(1,0,0.,1));
      auto clock_counts=PrefixCounts(clock_toy);
      RecencyDecoder clock(clock_toy,clock_counts,nullptr,5.,100.,10,.03);
      RecencyDecoder clock_offset(clock_toy,clock_counts,nullptr,5.,100.,10,.03);
      clock.Step([](int32){return 0.;});clock_offset.Step([](int32){return 100.;});
      if(clock.BestCount()!=1 || clock_offset.BestCount()!=1) KALDI_ERR << "Soft duration penalty failed";
      auto ca=clock.PrefixCosts(),cb=clock_offset.PrefixCosts();
      for(auto p:ca) if(std::abs(p.second-cb.at(p.first))>1e-8) KALDI_ERR << "Clock prior depends on logit offset";
      std::cout << "{\"passed\":true,\"checks\":[\"epsilon paths\",\"received prefix positions\",\"logit offset invariance\"]}" << std::endl;
      return 0;
    }
    if (argc==2 && std::string(argv[1])=="--self-test-forward") {
      fst::VectorFst<fst::StdArc> toy;
      for(int i=0;i<6;++i) toy.AddState();
      toy.SetStart(0);toy.SetFinal(5,fst::TropicalWeight::One());
      toy.AddArc(0,fst::StdArc(0,0,.2,1));toy.AddArc(0,fst::StdArc(0,0,.7,2));
      toy.AddArc(1,fst::StdArc(31,11,.3,3));toy.AddArc(2,fst::StdArc(32,11,.1,4));
      toy.AddArc(3,fst::StdArc(31,0,.2,3));toy.AddArc(3,fst::StdArc(32,22,.6,5));
      toy.AddArc(4,fst::StdArc(32,0,.3,4));toy.AddArc(4,fst::StdArc(31,22,.9,5));
      toy.AddArc(5,fst::StdArc(32,0,.3,5));
      auto counts=PrefixCounts(toy);
      for(bool normalized:{true,false}) {
      ForwardDecoder normal(toy,counts,nullptr,100.,100,normalized),shifted(toy,counts,nullptr,100.,100,normalized),pruned(toy,counts,nullptr,100.,1,normalized);
      // Independent slow path enumeration splits epsilon choices once, then
      // each frontier chooses an emitting arc conditionally.
      struct Path {int32 state;double mass,voiced;};
      std::vector<Path> paths;
      std::function<void(Path,std::vector<Path>*)> close;
      close=[&](Path p,std::vector<Path>*result) {
        double all=toy.Final(p.state)==fst::TropicalWeight::Zero() ? 0. : std::exp(-double(toy.Final(p.state).Value()));
        double emitting=0.;
        for(fst::ArcIterator<fst::VectorFst<fst::StdArc>> a(toy,p.state);!a.Done();a.Next()) {
          double w=std::exp(-double(a.Value().weight.Value()));all+=w;if(a.Value().ilabel) emitting+=w;
        }
        double split=normalized ? emitting/all : 1.;
        if(emitting) result->push_back({p.state,p.mass*split,p.voiced*split});
        for(fst::ArcIterator<fst::VectorFst<fst::StdArc>> a(toy,p.state);!a.Done();a.Next())
          if(!a.Value().ilabel) {double q=std::exp(-double(a.Value().weight.Value()))/(normalized ? all : 1.);close({a.Value().nextstate,p.mass*q,p.voiced*q},result);}
      };
      close({0,1.,0.},&paths);
      std::vector<std::vector<double>> logits={{.2,-.5},{-.3,.7},{.9,-.8},{-.6,.4}};
      for(auto frame:logits) {
        normal.Step([&](int32 id){return frame[id-31];});
        shifted.Step([&](int32 id){return frame[id-31]+100.;});
        pruned.Step([&](int32 id){return frame[id-31];});
        std::vector<Path> next;
        for(auto p:paths) {
          double emitting=0.;
          for(fst::ArcIterator<fst::VectorFst<fst::StdArc>> a(toy,p.state);!a.Done();a.Next())
            if(a.Value().ilabel) emitting+=std::exp(-double(a.Value().weight.Value()));
          for(fst::ArcIterator<fst::VectorFst<fst::StdArc>> a(toy,p.state);!a.Done();a.Next()) {
            const auto &arc=a.Value();if(!arc.ilabel) continue;
            double mass=p.mass*std::exp(-arc.weight.Value()+frame[arc.ilabel-31])/(normalized ? emitting : 1.);
            close({arc.nextstate,mass,mass},&next);
          }
        }
        double total=0.;for(auto p:next) total+=p.mass;
        paths=next;std::map<int32,double> expected;
        for(auto &p:paths) {p.mass/=total;p.voiced/=total;expected[counts[p.state]]+=p.mass;}
        auto actual=normal.PrefixCosts(),offset=shifted.PrefixCosts();
        for(auto p:expected)
          if(std::abs(std::exp(-actual.at(p.first))-p.second)>1e-9 || std::abs(actual.at(p.first)-offset.at(p.first))>1e-9)
            KALDI_ERR << "Forward mass disagrees at prefix " << p.first << ": enumerated " << p.second << " actual " << std::exp(-actual.at(p.first)) << " offset cost " << offset.at(p.first);
        if(std::abs(normal.VoiceMass()-1.)>1e-9) KALDI_ERR << "Voiced mass lost";
      }
      if(pruned.MaxPrunedMass()<=0 || pruned.MaxPrunedMass()>1.) KALDI_ERR << "Pruning mass not reported";
      auto duplicate=toy;duplicate.AddArc(0,fst::StdArc(0,0,.2,1));
      ForwardDecoder duplicated(duplicate,counts,nullptr,100.,100);
      duplicated.Step([](int32){return 0.;});double sum=0.;
      for(auto p:duplicated.PrefixCosts()) sum+=std::exp(-p.second);
      if(std::abs(sum-1.)>1e-9) KALDI_ERR << "Duplicate epsilon paths create mass";
      auto cycle=toy;cycle.AddArc(1,fst::StdArc(0,0,0.,0));bool rejected=false;
      try {ForwardDecoder invalid(cycle,counts,nullptr,100.,100);} catch(const std::runtime_error&) {rejected=true;}
      if(!rejected) KALDI_ERR << "Epsilon cycle accepted";
      }
      std::cout << "{\"passed\":true,\"checks\":[\"enumerated epsilon paths\",\"logit offset invariance\",\"duplicate path conservation\",\"cycle rejection\",\"pruned mass accounting\"]}" << std::endl;
      return 0;
    }
    auto init = Clock::now();
    ParseOptions po("Received-packet-only lyric-constrained online decoder");
    OnlineNnet2FeaturePipelineConfig feature_opts;
    nnet3::NnetSimpleLoopedComputationOptions computation_opts;
    LatticeFasterDecoderConfig decoder_opts;
    bool endpoint_scores=false,forward_mass=false,partial_word_times=false,original_forward_weights=false;
    double consonant_max=0.,vowel_max=0.;
    double score_memory=0.,known_duration=0.;
    int32 commit_lag_words=0;
    double commit_stability=1.5;
    std::string phone_symbols,word_boundary_file;
    feature_opts.Register(&po);
    computation_opts.Register(&po);
    decoder_opts.Register(&po);
    po.Register("endpoint-scores", &endpoint_scores, "Report competing partial word-prefix costs");
    po.Register("forward-mass", &forward_mass, "Experimental locally normalized log-sum filter with no commitment");
    po.Register("original-forward-weights", &original_forward_weights, "Use original graph costs in forward sums, without local normalization");
    po.Register("partial-word-times", &partial_word_times, "Align complete words on the received best partial path");
    po.Register("word-boundary-file", &word_boundary_file, "Original phone word-boundary metadata for partial alignment");
    po.Register("consonant-max", &consonant_max, "Experimental max seconds per consonant HMM; 0 disables");
    po.Register("vowel-max", &vowel_max, "Experimental max seconds per vowel HMM; 0 disables");
    po.Register("phone-symbol-table", &phone_symbols, "Phone labels for optional duration prior");
    po.Register("score-memory", &score_memory, "Experimental score memory seconds; 0 uses the cumulative Kaldi decoder");
    po.Register("known-duration", &known_duration, "Optional player metadata seconds for a fixed soft progress prior; 0 disables");
    po.Register("commit-lag-words", &commit_lag_words, "Experimental causal progress floor; 0 disables");
    po.Register("commit-stability", &commit_stability, "Received decoded seconds required before committing past lyric progress");
    po.Read(argc, argv);
    if (po.NumArgs() != 2) { po.PrintUsage(); return 1; }
    if(commit_lag_words<0 || commit_stability<=0 || commit_stability>10 || (commit_lag_words && score_memory<=0))
      KALDI_ERR << "Invalid causal commitment settings";
    if(forward_mass && (score_memory>0 || commit_lag_words)) KALDI_ERR << "Forward mass has no discount or commitment";
    if(original_forward_weights && !forward_mass) KALDI_ERR << "Original forward weights require forward mass";
    if(partial_word_times && (forward_mass || score_memory>0 || word_boundary_file.empty()))
      KALDI_ERR << "Partial word times require the cumulative decoder and word-boundary metadata";
    if(!std::isfinite(known_duration) || known_duration<0 || (known_duration>0 && (score_memory<=0 || commit_lag_words)))
      KALDI_ERR << "Known-duration prior requires recency and no hard commitment";
    TransitionModel transition;
    nnet3::AmNnetSimple model;
    bool binary;
    Input ki(po.GetArg(1), &binary);
    transition.Read(ki.Stream(), binary);
    model.Read(ki.Stream(), binary);
    std::unique_ptr<WordBoundaryInfo> word_boundary;
    if(partial_word_times) word_boundary.reset(new WordBoundaryInfo(WordBoundaryInfoNewOpts(),word_boundary_file));
    nnet3::SetBatchnormTestMode(true, &model.GetNnet());
    nnet3::SetDropoutTestMode(true, &model.GetNnet());
    nnet3::CollapseModel(nnet3::CollapseModelConfig(), &model.GetNnet());
    nnet3::DecodableNnetSimpleLoopedInfo computation(computation_opts, &model);
    SequentialTableReader<fst::VectorFstHolder> graph("ark:" + po.GetArg(2));
    if (graph.Done()) KALDI_ERR << "Empty lyric graph";
    fst::VectorFst<fst::StdArc> active_graph(graph.Value());
    if (consonant_max>0 || vowel_max>0) {
      std::unique_ptr<fst::SymbolTable> phones(fst::SymbolTable::ReadText(phone_symbols));
      if (!phones) KALDI_ERR << "Missing phone labels";
      BoundPhones(&active_graph,transition,*phones,consonant_max,vowel_max);
    }
    auto prefix_counts=PrefixCounts(active_graph);
    std::vector<int32> stage_words;
    for (int32 s=0;s<active_graph.NumStates();++s)
      for (fst::ArcIterator<fst::VectorFst<fst::StdArc>> arcs(active_graph,s);!arcs.Done();arcs.Next()) {
        const auto &arc=arcs.Value();
        if (!arc.olabel) continue;
        int32 stage=prefix_counts[arc.nextstate]-1;
        if (stage<0) KALDI_ERR << "Invalid output stage";
        if (stage_words.size()<=stage) stage_words.resize(stage+1,0);
        if (stage_words[stage] && stage_words[stage]!=arc.olabel) KALDI_ERR << "Graph changes lyric word order";
        stage_words[stage]=arc.olabel;
      }
    OnlineNnet2FeaturePipelineInfo info(feature_opts);
    OnlineNnet2FeaturePipeline features(info);
    nnet3::DecodableAmNnetLoopedOnline decodable(transition,computation,
                                               features.InputFeature(),features.IvectorFeature());
    PrefixDecoder decoder(active_graph,decoder_opts);
    decoder.InitDecoding();
    std::unique_ptr<RecencyDecoder> recency;
    if (score_memory>0) recency.reset(new RecencyDecoder(active_graph,prefix_counts,&transition,score_memory,decoder_opts.beam,decoder_opts.max_active,known_duration));
    std::unique_ptr<ForwardDecoder> forward;
    if(forward_mass) forward.reset(new ForwardDecoder(active_graph,prefix_counts,&transition,decoder_opts.beam,decoder_opts.max_active,!original_forward_weights));
    std::cout << std::setprecision(12)
              << "{\"ready\":true,\"load_seconds\":"
              << std::chrono::duration<double>(Clock::now()-init).count()
              << ",\"graph_states\":" << active_graph.NumStates() << "}" << std::endl;
    int64 total = 0;
    std::deque<std::pair<double,int32>> commitment_history;
    while (true) {
      uint32 count;
      if (!std::cin.read(reinterpret_cast<char*>(&count), sizeof(count))) break;
      if (count > 16000) KALDI_ERR << "Packet exceeds one received second";
      Vector<BaseFloat> pcm(count);
      if (count && !std::cin.read(reinterpret_cast<char*>(pcm.Data()), count*sizeof(BaseFloat)))
        KALDI_ERR << "Truncated PCM packet";
      auto tick = Clock::now();
      if (count) features.AcceptWaveform(16000, pcm);
      else features.InputFinished();
      total += count;
      if (forward) forward->Advance(&decodable);
      else if (recency) recency->Advance(&decodable);
      else decoder.AdvanceDecoding(&decodable);
      Lattice best;
      std::vector<int32> alignment, words;
      LatticeWeight weight;
      int32 decoded_frames=forward ? forward->Frames() : recency ? recency->Frames() : decoder.NumFramesDecoded();
      if (forward && decoded_frames>0) words.assign(stage_words.begin(),stage_words.begin()+forward->BestCount());
      if (recency && decoded_frames>0) words.assign(stage_words.begin(),stage_words.begin()+recency->BestCount());
      if (!recency && !forward && decoded_frames > 0) {
        decoder.GetBestPath(&best, false);
        GetLinearSymbolSequence(best, &alignment, &words, &weight);
      }
      std::vector<int32> timed_words,timed_starts,timed_lengths;
      bool word_times_ok=false;
      if(partial_word_times && decoded_frames>0) {
        CompactLattice compact,aligned;
        ConvertLattice(best,&compact);
        // A forced partial final word may make WordAlignLattice return false
        // while still producing usable complete words. Validate the output
        // independently and omit zero-label silence/partial arcs.
        WordAlignLattice(compact,transition,*word_boundary,500000,&aligned);
        word_times_ok=CompactLatticeToWordAlignment(aligned,&timed_words,&timed_starts,&timed_lengths);
        size_t ordinal=0;
        for(auto word:timed_words) if(word) {
          if(ordinal>=stage_words.size() || word!=stage_words[ordinal]) word_times_ok=false;
          ++ordinal;
        }
      }
      int32 last_phone = forward ? (forward->VoiceMass()>=.5 ? 26 : 1) : recency ? recency->BestPhone() : (alignment.empty() ? -1 : transition.TransitionIdToPhone(alignment.back()));
      if(recency && commit_lag_words && decoded_frames>0) {
        double received_time=decoded_frames*.03;
        int32 candidate=last_phone>25 ? std::max<int32>(0,recency->BestCount()-commit_lag_words) : 0;
        commitment_history.push_back({received_time,candidate});
        while(commitment_history.size()>1 && commitment_history[1].first<=received_time-commit_stability)
          commitment_history.pop_front();
        if(!commitment_history.empty() && commitment_history.front().first<=received_time-commit_stability) {
          int32 minimum=candidate;
          for(const auto &item:commitment_history) minimum=std::min(minimum,item.second);
          recency->CommitPrefix(minimum);
        }
      }
      std::map<int32, double> prefix_costs;
      if (endpoint_scores && decoded_frames>0) {
        prefix_costs=forward ? forward->PrefixCosts() : recency ? recency->PrefixCosts() : decoder.PrefixCosts(prefix_counts);
      }
      std::cout << "{\"prefix_end\":" << total/16000.0
                << ",\"service_seconds\":" << std::chrono::duration<double>(Clock::now()-tick).count()
                << ",\"frames\":" << decoded_frames
                << ",\"last_phone\":" << last_phone
                << ",\"committed_prefix\":" << (recency ? recency->CommittedPrefix() : 0)
                << ",\"forward_mass\":" << (forward ? "true" : "false")
                << ",\"voice_mass\":" << (forward ? forward->VoiceMass() : -1.)
                << ",\"max_pruned_mass\":" << (forward ? forward->MaxPrunedMass() : -1.)
                << ",\"acoustic_cost\":" << (alignment.empty() ? 0 : weight.Value2())
                << ",\"words\":[";
      for (size_t i=0; i<words.size(); ++i) { if(i) std::cout << ','; std::cout << words[i]; }
      std::cout << "],\"endpoint_costs\":[";
      double minimum=std::numeric_limits<double>::infinity();
      for (const auto &p:prefix_costs) minimum=std::min(minimum,p.second);
      bool first=true;
      for (const auto &p:prefix_costs) {
        if (!first) std::cout << ',';
        first=false;
        std::cout << '[' << p.first << ',' << p.second-minimum << ']';
      }
      std::cout << "],\"word_times_ok\":" << (word_times_ok ? "true" : "false") << ",\"word_times\":[";
      first=true;
      if(word_times_ok) for(size_t i=0;i<timed_words.size();++i) if(timed_words[i]) {
        if(!first) std::cout << ',';first=false;
        std::cout << '[' << timed_words[i] << ',' << timed_starts[i]*.03 << ',' << (timed_starts[i]+timed_lengths[i])*.03 << ']';
      }
      std::cout << "]}" << std::endl;
      if (!count) break;
    }
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << std::endl; return 1; }
}
