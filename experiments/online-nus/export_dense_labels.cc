// Model-generated transition alignments only. No reference/timestamp interface.
#include <fstream>
#include <map>
#include <set>
#include "util/common-utils.h"
#include "hmm/transition-model.h"
#include "fstext/fstext-lib.h"

int main(int argc,char **argv) {
  using namespace kaldi;
  try {
    ParseOptions options("Export model-only dense phone labels, ignoring SPN. Usage: export-dense-labels model phones ali-rspecifier output-json\n");
    options.Read(argc,argv);
    if(options.NumArgs()!=4) { options.PrintUsage(); return 1; }
    if(std::ifstream(options.GetArg(4)).good()) KALDI_ERR << "Refusing overwrite";
    TransitionModel model;
    { bool binary; Input input(options.GetArg(1),&binary); model.Read(input.Stream(),binary); }
    std::unique_ptr<fst::SymbolTable> symbols(fst::SymbolTable::ReadText(options.GetArg(2)));
    if(!symbols) KALDI_ERR << "Missing phone symbols";
    std::map<int32,std::string> names;
    std::set<std::string> bases;
    for(int32 id=1;id<=model.NumTransitionIds();++id) {
      int32 phone=model.TransitionIdToPhone(id);
      std::string symbol=symbols->Find(phone),base=phone<=25 ? "BACKGROUND" : symbol;
      if(phone>25) {
        base=base.substr(0,base.find('_'));
        while(!base.empty() && std::isdigit(base.back())) base.pop_back();
      }
      if(base.empty()) KALDI_ERR << "Unknown phone symbol";
      names[phone]=symbol.rfind("SPN",0)==0 ? "IGNORE" : base;
      if(names[phone]!="IGNORE") bases.insert(base);
    }
    std::vector<std::string> labels={"BACKGROUND"};
    for(const auto &base:bases) if(base!="BACKGROUND") labels.push_back(base);
    if(labels.size()!=40) KALDI_ERR << "Expected40classes";
    std::map<std::string,int32> classes;
    for(size_t i=0;i<labels.size();++i) classes[labels[i]]=i;
    classes["IGNORE"]=-1;
    std::ofstream output(options.GetArg(4));
    output << "{\"classes\":[";
    for(size_t i=0;i<labels.size();++i) { if(i) output << ','; output << '"' << labels[i] << '"'; }
    output << "],\"labels\":{";
    SequentialInt32VectorReader reader(options.GetArg(3));
    std::set<std::string> seen;
    int64 total=0,ignored=0; bool first=true;
    for(;!reader.Done();reader.Next()) {
      if(!seen.insert(reader.Key()).second || reader.Key().find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")!=std::string::npos)
        KALDI_ERR << "Duplicate/invalid teacher ID";
      if(!first) output << ','; first=false;
      output << '"' << reader.Key() << "\":[";
      for(size_t i=0;i<reader.Value().size();++i) {
        int32 transition=reader.Value()[i];
        if(transition<=0 || transition>model.NumTransitionIds()) KALDI_ERR << "Invalid transition";
        int32 value=classes[names[model.TransitionIdToPhone(transition)]];
        if(i) output << ','; output << value;
        ++total; ignored+=value<0;
      }
      output << ']';
    }
    output << "},\"frames\":" << total << ",\"ignored_spn_frames\":" << ignored << "}\n";
    if(!seen.size()) KALDI_ERR << "No teacher labels";
    std::cout << "{\"utterances\":" << seen.size() << ",\"frames\":" << total << ",\"ignored\":" << ignored << "}\n";
    return 0;
  } catch(const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
