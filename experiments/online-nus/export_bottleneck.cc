// Export only the untouched pretrained NUS trunk, no training labels/paths.
#include <sstream>
#include "util/common-utils.h"
#include "hmm/transition-model.h"
#include "nnet3/am-nnet-simple.h"
#include "nnet3/nnet-utils.h"

int main(int argc, char **argv) {
  using namespace kaldi;
  try {
    ParseOptions options("Export fixed original 256-dim NUS bottleneck. Usage: export-bottleneck model raw-output\n");
    options.Read(argc,argv);
    if (options.NumArgs()!=2) { options.PrintUsage(); return 1; }
    TransitionModel transition;
    nnet3::AmNnetSimple model;
    bool binary;
    Input input(options.GetArg(1),&binary);
    transition.Read(input.Stream(),binary);
    model.Read(input.Stream(),binary);
    std::istringstream config("output-node name=output input=output.linear\n");
    model.GetNnet().ReadConfig(config);
    std::istringstream edits("remove-output-nodes name=output-xent\nremove-orphans\n");
    nnet3::ReadEditConfig(edits,&model.GetNnet());
    nnet3::SetBatchnormTestMode(true,&model.GetNnet());
    nnet3::SetDropoutTestMode(true,&model.GetNnet());
    if(model.NumPdfs()!=256) KALDI_ERR << "Unexpected bottleneck dimension";
    Output output(options.GetArg(2),true);
    model.GetNnet().Write(output.Stream(),true);
    return 0;
  } catch(const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
