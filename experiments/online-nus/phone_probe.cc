#include "util/common-utils.h"
using namespace kaldi;
int main(int argc, char **argv) {
  try {
    ParseOptions po("Fixed numerical export probe. Usage: phone-probe features-rspecifier output-wspecifier\n");
    po.Read(argc, argv);
    if (po.NumArgs() != 2) return 1;
    SequentialBaseFloatMatrixReader reader(po.GetArg(1));
    BaseFloatMatrixWriter writer(po.GetArg(2));
    for (; !reader.Done(); reader.Next()) if (reader.Key() == "eval07") {
      const auto &matrix = reader.Value();
      if (matrix.NumRows() < 500 || matrix.NumCols() != 40) KALDI_ERR << "Invalid fixed probe";
      Matrix<BaseFloat> probe(matrix.Range(0,500,0,40));
      writer.Write("probe", probe);
      return 0;
    }
    KALDI_ERR << "Probe artist absent";
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
