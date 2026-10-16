// Select the installed pretrained auxiliary head; no fitting or annotations.
#include <fstream>
#include <sstream>
#include "util/common-utils.h"
#include "hmm/transition-model.h"
#include "nnet3/am-nnet-simple.h"
#include "nnet3/nnet-utils.h"

using namespace kaldi;
using namespace kaldi::nnet3;

int main(int argc, char **argv) {
  try {
    ParseOptions options("Select and verify the installed cross-entropy head.\nUsage: extract-xent original-model output-model\n");
    options.Read(argc, argv);
    if (options.NumArgs() != 2) { options.PrintUsage(); return 1; }
    if (std::ifstream(options.GetArg(2)).good()) KALDI_ERR << "Refusing to overwrite model";
    TransitionModel transition;
    AmNnetSimple model;
    { bool binary; Input file(options.GetArg(1), &binary);
      transition.Read(file.Stream(), binary); model.Read(file.Stream(), binary); }
    int32 original_parameters = NumParameters(model.GetNnet());
    std::istringstream edits("remove-output-nodes name=output\n"
                             "rename-node old-name=output-xent new-name=output\nremove-orphans\n");
    ReadEditConfig(edits, &model.GetNnet());
    if (model.GetNnet().GetNodeIndex("output.affine") != -1
        || model.GetNnet().GetNodeIndex("output-xent.log-softmax") == -1
        || model.NumPdfs() != transition.NumPdfs()) KALDI_ERR << "Unexpected extracted head structure";
    Vector<BaseFloat> before(NumParameters(model.GetNnet()));
    VectorizeNnet(model.GetNnet(), &before);
    { Output file(options.GetArg(2), true); transition.Write(file.Stream(), true); model.Write(file.Stream(), true); }
    TransitionModel actual_transition; AmNnetSimple actual;
    { bool binary; Input file(options.GetArg(2), &binary);
      actual_transition.Read(file.Stream(), binary); actual.Read(file.Stream(), binary); }
    if (!transition.Compatible(actual_transition)) KALDI_ERR << "Transition mapping changed";
    for (int32 id = 1; id <= transition.NumTransitionIds(); ++id)
      if (transition.GetTransitionLogProb(id) != actual_transition.GetTransitionLogProb(id))
        KALDI_ERR << "Transition weights changed";
    if (before.Dim() != NumParameters(actual.GetNnet())) KALDI_ERR << "Parameter dimension changed";
    Vector<BaseFloat> after(before.Dim()); VectorizeNnet(actual.GetNnet(), &after);
    after.AddVec(-1, before);
    if (after.Norm(2) != 0) KALDI_ERR << "Pretrained parameters changed on serialization";
    std::cout << "{\"pdfs\":" << actual.NumPdfs() << ",\"original_parameters\":" << original_parameters
              << ",\"selected_parameters\":" << before.Dim()
              << ",\"unchanged_transition_model\":true,\"exact_pretrained_parameters\":true}\n";
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
