// Frozen weak-supervision preprocessing: no human timing/reference interface.
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include "util/common-utils.h"
#include "hmm/transition-model.h"
#include "nnet3/am-nnet-simple.h"
#include "nnet3/nnet-utils.h"
#include "fstext/fstext-lib.h"

using namespace kaldi;
using namespace kaldi::nnet3;

int main(int argc, char **argv) {
  try {
    ParseOptions po("Export fixed teacher labels and pretrained bottleneck.\n"
                    "Usage: prepare-phone-head model phones ali-rspecifier feats-rspecifier output-directory\n");
    po.Read(argc, argv);
    if (po.NumArgs() != 5) { po.PrintUsage(); return 1; }
    const std::string directory = po.GetArg(5);
    if (std::ifstream(directory + "/features.raw").good()) KALDI_ERR << "Refusing existing output";
    TransitionModel transition; AmNnetSimple model;
    { bool binary; Input input(po.GetArg(1), &binary);
      transition.Read(input.Stream(), binary); model.Read(input.Stream(), binary); }
    std::unique_ptr<fst::SymbolTable> symbols(fst::SymbolTable::ReadText(po.GetArg(2)));
    if (!symbols) KALDI_ERR << "Missing phone symbol table";
    std::map<int32, std::string> names;
    std::set<std::string> base_names;
    for (int32 id = 1; id <= transition.NumTransitionIds(); ++id) {
      int32 phone = transition.TransitionIdToPhone(id);
      std::string base = phone <= 25 ? "BACKGROUND" : symbols->Find(phone);
      if (phone > 25) {
        base = base.substr(0, base.find('_'));
        while (!base.empty() && std::isdigit(base.back())) base.pop_back();
      }
      if (base.empty()) KALDI_ERR << "Missing base phone label";
      names[phone] = base; base_names.insert(base);
    }
    std::map<std::string, int32> classes;
    std::vector<std::string> class_names = {"BACKGROUND"};
    for (const auto &base : base_names) if (base != "BACKGROUND") class_names.push_back(base);
    for (size_t i = 0; i < class_names.size(); ++i) classes[class_names[i]] = i;
    std::vector<int32> pdf_class(transition.NumPdfs(), -1);
    for (int32 id = 1; id <= transition.NumTransitionIds(); ++id) {
      int32 pdf = transition.TransitionIdToPdf(id), value = classes[names[transition.TransitionIdToPhone(id)]];
      if (pdf_class[pdf] >= 0 && pdf_class[pdf] != value) KALDI_ERR << "PDF mixes base phoneme classes: " << pdf;
      pdf_class[pdf] = value;
    }
    const std::set<std::string> selected = {"eval01", "eval02", "eval03", "eval04", "eval05", "eval06", "eval07", "eval08"};
    std::map<std::string, std::vector<int32>> labels;
    SequentialInt32VectorReader reader(po.GetArg(3));
    for (; !reader.Done(); reader.Next()) {
      if (!selected.count(reader.Key())) continue;
      if (labels.count(reader.Key())) KALDI_ERR << "Duplicate teacher utterance";
      auto &result = labels[reader.Key()];
      for (int32 id : reader.Value()) result.push_back(classes[names[transition.TransitionIdToPhone(id)]]);
    }
    if (labels.size() != selected.size()) KALDI_ERR << "Missing fixed teacher split";
    std::set<std::string> copied;
    { SequentialBaseFloatMatrixReader features(po.GetArg(4));
      BaseFloatMatrixWriter writer("ark:" + directory + "/input-features.ark");
      for (; !features.Done(); features.Next()) if (selected.count(features.Key())) {
        const auto &matrix = features.Value();
        if (matrix.NumCols() != 40 || (matrix.NumRows()+2)/3 != labels[features.Key()].size())
          KALDI_ERR << "Teacher and feature grids differ";
        writer.Write(features.Key(), matrix); copied.insert(features.Key());
      }
    }
    if (copied != selected) KALDI_ERR << "Missing selected features";
    // Keep the original frozen trunk through its 256-dim bottleneck.
    std::istringstream config("output-node name=output input=output.linear\n");
    model.GetNnet().ReadConfig(config);
    std::istringstream edits("remove-output-nodes name=output-xent\nremove-orphans\n");
    ReadEditConfig(edits, &model.GetNnet());
    if (model.NumPdfs() != 256) KALDI_ERR << "Unexpected pretrained bottleneck size";
    { Output file(directory + "/features.raw", true); model.GetNnet().Write(file.Stream(), true); }
    std::ofstream output(directory + "/labels.json");
    output << "{\"classes\":[";
    for (size_t i=0;i<class_names.size();++i) { if(i) output << ','; output << '"' << class_names[i] << '"'; }
    output << "],\"pdf_classes\":[";
    for (size_t i=0;i<pdf_class.size();++i) { if(i) output << ','; output << pdf_class[i]; }
    output << "],\"labels\":{";
    bool first = true;
    for (const auto &item : labels) {
      if (!first) output << ','; first=false; output << '"' << item.first << "\":[";
      for (size_t i=0;i<item.second.size();++i) { if(i) output << ','; output << item.second[i]; }
      output << ']';
    }
    output << "}}\n";
    std::cout << "{\"classes\":" << class_names.size() << ",\"pdfs\":" << pdf_class.size()
              << ",\"bottleneck\":256,\"teacher_artists\":" << labels.size() << "}\n";
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
