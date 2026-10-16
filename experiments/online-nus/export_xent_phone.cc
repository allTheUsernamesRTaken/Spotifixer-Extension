// Exact pretrained auxiliary network and unambiguous model-only phone map.
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include "util/common-utils.h"
#include "hmm/transition-model.h"
#include "nnet3/am-nnet-simple.h"
#include "nnet3/nnet-utils.h"
#include "fstext/fstext-lib.h"

int main(int argc,char **argv) {
  using namespace kaldi;
  using namespace kaldi::nnet3;
  try {
    ParseOptions options("Export existing xent branch and model-only PDFphone map. Usage: export-xent-phone model phones output-directory\n");
    options.Read(argc,argv);
    if(options.NumArgs()!=3) { options.PrintUsage(); return 1; }
    const std::string directory=options.GetArg(3);
    if(std::ifstream(directory+"/xent.raw").good()) KALDI_ERR << "Refusing overwrite";
    TransitionModel transition; AmNnetSimple model;
    { bool binary; Input input(options.GetArg(1),&binary);
      transition.Read(input.Stream(),binary); model.Read(input.Stream(),binary); }
    std::unique_ptr<fst::SymbolTable> symbols(fst::SymbolTable::ReadText(options.GetArg(2)));
    if(!symbols) KALDI_ERR << "Missing original phone symbols";
    std::map<int32,std::string> names;
    std::set<std::string> bases;
    for(int32 id=1;id<=transition.NumTransitionIds();++id) {
      int32 phone=transition.TransitionIdToPhone(id);
      std::string base=phone<=25 ? "BACKGROUND" : symbols->Find(phone);
      if(phone>25) {
        base=base.substr(0,base.find('_'));
        while(!base.empty() && std::isdigit(base.back())) base.pop_back();
      }
      if(base.empty()) KALDI_ERR << "Empty base phone";
      names[phone]=base; bases.insert(base);
    }
    std::vector<std::string> labels={"BACKGROUND"};
    for(const auto &name:bases) if(name!="BACKGROUND") labels.push_back(name);
    if(labels.size()!=40) KALDI_ERR << "Expected40classes";
    std::map<std::string,int32> classes;
    for(size_t i=0;i<labels.size();++i) classes[labels[i]]=i;
    std::vector<int32> mapping(transition.NumPdfs(),-1),counts(40,0);
    for(int32 id=1;id<=transition.NumTransitionIds();++id) {
      int32 pdf=transition.TransitionIdToPdf(id),label=classes[names[transition.TransitionIdToPhone(id)]];
      if(mapping[pdf]>=0 && mapping[pdf]!=label) KALDI_ERR << "Ambiguous PDF phone";
      mapping[pdf]=label;
    }
    for(int32 value:mapping) { if(value<0) KALDI_ERR << "UnmappedPDF"; ++counts[value]; }
    for(int32 count:counts) if(!count) KALDI_ERR << "Empty phone group";
    std::istringstream edits("remove-output-nodes name=output\nrename-node old-name=output-xent new-name=output\nremove-orphans\n");
    ReadEditConfig(edits,&model.GetNnet());
    if(model.NumPdfs()!=5448 || model.NumPdfs()!=mapping.size()) KALDI_ERR << "Unexpected xent dimensions";
    SetBatchnormTestMode(true,&model.GetNnet()); SetDropoutTestMode(true,&model.GetNnet());
    Vector<BaseFloat> before(NumParameters(model.GetNnet())); VectorizeNnet(model.GetNnet(),&before);
    { Output output(directory+"/xent.raw",true); model.GetNnet().Write(output.Stream(),true); }
    Nnet actual; ReadKaldiObject(directory+"/xent.raw",&actual);
    if(NumParameters(actual)!=before.Dim()) KALDI_ERR << "Parameter count changed";
    Vector<BaseFloat> after(before.Dim()); VectorizeNnet(actual,&after); after.AddVec(-1,before);
    if(after.Norm(2)!=0) KALDI_ERR << "Pretrained parameters changed";
    std::ofstream map(directory+"/pdf-map.txt"),out(directory+"/mapping.json");
    for(int32 value:mapping) map << value << '\n';
    out << "{\"classes\":[";
    for(size_t i=0;i<labels.size();++i) { if(i) out << ','; out << '"' << labels[i] << '"'; }
    out << "],\"pdf_class_counts\":[";
    for(size_t i=0;i<counts.size();++i) { if(i) out << ','; out << counts[i]; }
    out << "],\"pdfs\":" << mapping.size() << ",\"exact_pretrained_parameters\":true,\"parameters\":" << before.Dim() << "}\n";
    std::cout << "{\"pdfs\":" << mapping.size() << ",\"classes\":40,\"exact_pretrained_parameters\":true,\"parameters\":" << before.Dim() << "}\n";
    return 0;
  } catch(const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
