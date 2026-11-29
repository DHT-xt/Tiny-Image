#include <torch/extension.h>

std::vector<torch::Tensor> rms_fwd(torch::Tensor x, torch::Tensor w, double eps);
std::vector<torch::Tensor> rms_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor rstd);
std::vector<torch::Tensor> lnmod_fwd(torch::Tensor x, torch::Tensor sh, torch::Tensor sc, double eps);
std::vector<torch::Tensor> lnmod_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor sc, torch::Tensor mean,
                                     torch::Tensor rstd);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_fwd", &rms_fwd);
  m.def("rms_bwd", &rms_bwd);
  m.def("lnmod_fwd", &lnmod_fwd);
  m.def("lnmod_bwd", &lnmod_bwd);
}
