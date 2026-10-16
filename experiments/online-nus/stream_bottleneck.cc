// Received-PCM-only original NUS bottleneck, no audio path or transcript input.
// stdin: uint32 sample-count then float32 Kaldi-scaled16kmono; zero flushes.
// stdout: JSONheader newline then exactly frames*256 little-endian float32.
#include <chrono>
#include <iomanip>
#include <iostream>
#include <fstream>
#include "online2/online-nnet2-feature-pipeline.h"
#include "nnet3/decodable-online-looped.h"
#include "nnet3/nnet-utils.h"

int main(int argc,char **argv) {
  using namespace kaldi;
  using namespace kaldi::nnet3;
  using Clock=std::chrono::steady_clock;
  try {
    auto started=Clock::now();
    ParseOptions options("Received-only original NUS bottleneck. Usage: stream-bottleneck [options] features.raw\n");
    OnlineNnet2FeaturePipelineConfig feature_options;
    NnetSimpleLoopedComputationOptions compute_options;
    std::string map_path,probe_path;
    options.Register("pdf-class-map",&map_path,"Optional exact5448PDF->40phone map");
    options.Register("pdf-probe",&probe_path,"Optional first100raw/aggregatedframe probe output");
    feature_options.Register(&options);
    compute_options.Register(&options);
    options.Read(argc,argv);
    if(options.NumArgs()!=1) { options.PrintUsage(); return 1; }
    Nnet model;
    ReadKaldiObject(options.GetArg(1),&model);
    const int32 raw_dimensions=model.OutputDim("output"),dimensions=map_path.empty() ? 256 : 40;
    if(raw_dimensions!=(map_path.empty() ? 256 : 5448)) KALDI_ERR << "Unexpected frozen output dimension";
    std::vector<int32> mapping;
    if(!map_path.empty()) {
      std::ifstream input(map_path); int32 value;
      while(input >> value) { if(value<0 || value>=40) KALDI_ERR << "InvalidPDFmap"; mapping.push_back(value); }
      if(mapping.size()!=raw_dimensions) KALDI_ERR << "TruncatedPDFmap";
    }
    std::ofstream probe;
    if(!probe_path.empty()) {
      if(map_path.empty()) KALDI_ERR << "Probe requires phone aggregation";
      probe.open(probe_path,std::ios::binary);
      if(!probe.good()) KALDI_ERR << "Unable to open probe";
      probe.write(reinterpret_cast<const char*>(&raw_dimensions),sizeof(raw_dimensions));
      probe.write(reinterpret_cast<const char*>(&dimensions),sizeof(dimensions));
    }
    SetBatchnormTestMode(true,&model);
    SetDropoutTestMode(true,&model);
    CollapseModel(CollapseModelConfig(),&model);
    DecodableNnetSimpleLoopedInfo computation(compute_options,&model);
    OnlineNnet2FeaturePipelineInfo feature_info(feature_options);
    OnlineNnet2FeaturePipeline features(feature_info);
    DecodableNnetLoopedOnline decodable(computation,features.InputFeature(),features.IvectorFeature());
    std::cout << std::setprecision(12) << "{\"ready\":true,\"dimensions\":" << dimensions << ",\"load_seconds\":"
              << std::chrono::duration<double>(Clock::now()-started).count() << "}" << std::endl;
    int64 samples=0;
    int32 delivered=0;
    while(true) {
      uint32 count;
      if(!std::cin.read(reinterpret_cast<char*>(&count),sizeof(count))) break;
      if(count>16000) KALDI_ERR << "PCM packet exceeds one second";
      Vector<BaseFloat> pcm(count);
      if(count && !std::cin.read(reinterpret_cast<char*>(pcm.Data()),count*sizeof(BaseFloat))) KALDI_ERR << "Truncated PCM";
      for(int32 i=0;i<pcm.Dim();++i) if(!std::isfinite(pcm(i))) KALDI_ERR << "Nonfinite PCM";
      auto tick=Clock::now();
      if(count) features.AcceptWaveform(16000,pcm);
      else features.InputFinished();
      samples+=count;
      int32 ready=decodable.NumFramesReady();
      if(ready<delivered || ready-delivered>100) KALDI_ERR << "Invalid feature readiness";
      // Kaldi requires an empty matrix to have both dimensions zero. The first
      // received packets legitimately have no ready acoustic frames yet.
      Matrix<BaseFloat> values(ready-delivered,ready>delivered ? dimensions : 0);
      for(int32 frame=delivered;frame<ready;++frame) {
        std::vector<BaseFloat> raw(raw_dimensions);
        for(int32 dimension=0;dimension<raw_dimensions;++dimension) raw[dimension]=decodable.LogLikelihood(frame,dimension+1);
        if(mapping.empty()) {
          for(int32 dimension=0;dimension<dimensions;++dimension) values(frame-delivered,dimension)=raw[dimension];
        } else {
          std::vector<double> sum(40,0.);
          for(int32 dimension=0;dimension<raw_dimensions;++dimension) sum[mapping[dimension]]+=std::exp(static_cast<double>(raw[dimension]));
          double total=0.; for(double value:sum) total+=value;
          if(std::abs(total-1.)>1e-3) KALDI_ERR << "Xent outputs are not normalized";
          for(int32 dimension=0;dimension<dimensions;++dimension) {
            if(!(sum[dimension]>0)) KALDI_ERR << "Zero phone probability";
            values(frame-delivered,dimension)=std::log(sum[dimension]);
          }
          if(probe.is_open() && frame<100) {
            probe.write(reinterpret_cast<const char*>(&frame),sizeof(frame));
            probe.write(reinterpret_cast<const char*>(raw.data()),raw.size()*sizeof(BaseFloat));
            probe.write(reinterpret_cast<const char*>(values.RowData(frame-delivered)),dimensions*sizeof(BaseFloat));
          }
        }
      }
      auto seconds=std::chrono::duration<double>(Clock::now()-tick).count();
      std::cout << "{\"first_frame\":" << delivered << ",\"frames\":" << values.NumRows()
                << ",\"prefix_end\":" << samples/16000. << ",\"service_seconds\":" << seconds << "}" << std::endl;
      for(int32 row=0;row<values.NumRows();++row)
        std::cout.write(reinterpret_cast<const char*>(values.RowData(row)),dimensions*sizeof(BaseFloat));
      std::cout.flush();
      delivered=ready;
      if(!count) break;
    }
    return 0;
  } catch(const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
