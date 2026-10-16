// Weak supervision from NUS teacher transition IDs. No reference timing input.
// Kaldi API usage follows nnet3-am-train-transitions.cc (Apache-2.0,
// Johns Hopkins University / Daniel Povey); MAP replaces its MLE update and
// acoustic priors are deliberately left untouched.
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include "util/common-utils.h"
#include "hmm/transition-model.h"
#include "nnet3/am-nnet-simple.h"

using namespace kaldi;
using kaldi::nnet3::AmNnetSimple;

int main(int argc, char **argv) {
  try {
    ParseOptions po("MAP transitions from six fixed teacher artists; two silver-validation artists.\n"
                    "Usage: transition-map model-in alignments-rspecifier output-directory\n");
    bool adapt_silence = true;
    po.Register("adapt-silence", &adapt_silence, "Update released SIL/SPN phone families (IDs<=25)");
    po.Read(argc, argv);
    if (po.NumArgs() != 3) { po.PrintUsage(); return 1; }
    const std::string output = po.GetArg(3), model_path = output + "/final.mdl";
    if (std::ifstream(model_path).good()) KALDI_ERR << "Refusing to overwrite an adapted model";
    TransitionModel transition;
    AmNnetSimple acoustic;
    std::string acoustic_bytes;
    { bool binary; Input input(po.GetArg(1), &binary);
      if (!binary) KALDI_ERR << "Expected installed binary acoustic model";
      transition.Read(input.Stream(), binary);
      // Preserve the original neural-network/prior payload verbatim. Kaldi's
      // read/write serialization is not byte-stable for every component.
      acoustic_bytes.assign(std::istreambuf_iterator<char>(input.Stream()), std::istreambuf_iterator<char>());
      std::istringstream payload(acoustic_bytes); acoustic.Read(payload, true); }
    const std::set<std::string> train = {"eval01", "eval02", "eval03", "eval04", "eval05", "eval06"};
    const std::set<std::string> validation = {"eval07", "eval08"};
    std::set<std::string> seen;
    Vector<double> counts; transition.InitStats(&counts);
    std::map<std::string, std::vector<int32>> valid_paths;
    SequentialInt32VectorReader reader(po.GetArg(2));
    for (; !reader.Done(); reader.Next()) {
      const std::string key = reader.Key();
      if (!train.count(key) && !validation.count(key)) continue;
      if (!seen.insert(key).second) KALDI_ERR << "Duplicate teacher utterance";
      const auto &path = reader.Value();
      if (path.empty()) KALDI_ERR << "Empty teacher path";
      for (int32 id : path) {
        if (id < 1 || id > transition.NumTransitionIds()) KALDI_ERR << "Invalid teacher transition";
        if (train.count(key) && (adapt_silence || transition.TransitionIdToPhone(id) > 25))
          transition.Accumulate(1.0, id, &counts);
      }
      if (validation.count(key)) valid_paths[key] = path;
    }
    if (seen.size() != train.size() + validation.size()) KALDI_ERR << "Missing fixed teacher split";
    std::vector<double> before(transition.NumTransitionIds() + 1);
    for (int32 id = 1; id <= transition.NumTransitionIds(); ++id) before[id] = transition.GetTransitionProb(id);
    MapTransitionUpdateConfig config;  // frozen documented defaults: tau=5, no sharing
    BaseFloat improvement, frames;
    transition.MapUpdate(counts, config, &improvement, &frames);
    int32 changed = 0;
    double normalization_error = 0;
    std::ofstream stats(output + "/transition-stats.tsv");
    stats << std::setprecision(12) << "id\tstate\tphone\thmm_state\tself_loop\tcount\tbefore\tafter\n";
    for (int32 state = 1; state <= transition.NumTransitionStates(); ++state) {
      double sum = 0;
      for (int32 index = 0; index < transition.NumTransitionIndices(state); ++index) {
        int32 id = transition.PairToTransitionId(state, index);
        double after = transition.GetTransitionProb(id);
        if (!std::isfinite(after) || after <= 0) KALDI_ERR << "Invalid updated transition probability";
        sum += after; changed += std::abs(after - before[id]) > 1e-7;
        stats << id << '\t' << state << '\t' << transition.TransitionIdToPhone(id) << '\t'
              << transition.TransitionIdToHmmState(id) << '\t' << transition.IsSelfLoop(id) << '\t'
              << counts(id) << '\t' << before[id] << '\t' << after << '\n';
      }
      normalization_error = std::max(normalization_error, std::abs(sum - 1));
    }
    if (normalization_error > 1e-5) KALDI_ERR << "Updated transitions do not normalize";
    { Output file(model_path, true); transition.Write(file.Stream(), true);
      file.Stream().write(acoustic_bytes.data(), acoustic_bytes.size()); }
    TransitionModel reread_transition;
    std::string reread_acoustic_bytes;
    { bool binary; Input file(model_path, &binary);
      reread_transition.Read(file.Stream(), binary);
      reread_acoustic_bytes.assign(std::istreambuf_iterator<char>(file.Stream()), std::istreambuf_iterator<char>()); }
    if (!transition.Compatible(reread_transition)
        || acoustic_bytes != reread_acoustic_bytes) KALDI_ERR << "Acoustic model changed on roundtrip";
    std::ofstream report(output + "/training.json");
    report << std::setprecision(12) << "{\"tau\":" << config.tau
           << ",\"share_for_pdfs\":false,\"training_frames\":" << counts.Sum()
           << ",\"adapt_silence\":" << (adapt_silence ? "true" : "false")
           << ",\"training_transition_loglike_improvement\":" << improvement
           << ",\"changed_transitions\":" << changed
           << ",\"max_outgoing_normalization_error\":" << normalization_error
           << ",\"serialized_acoustic_model_equal\":true,\"validation\":[";
    bool first = true;
    for (const auto &item : valid_paths) {
      double old_likelihood = 0, new_likelihood = 0;
      for (int32 id : item.second) {
        old_likelihood += std::log(before[id]);
        new_likelihood += transition.GetTransitionLogProb(id);
      }
      if (!first) report << ',';
      first = false;
      report << "{\"id\":\"" << item.first << "\",\"frames\":" << item.second.size()
             << ",\"original_loglike_per_frame\":" << old_likelihood/item.second.size()
             << ",\"adapted_loglike_per_frame\":" << new_likelihood/item.second.size() << '}';
    }
    report << "]}\n";
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
