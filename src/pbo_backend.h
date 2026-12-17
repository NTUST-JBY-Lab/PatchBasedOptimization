#pragma once
// Backends that run the iterations of one pyramid level (alignStep + reconstructStep, repeated) on another
// device. The CPU path in pbo.cpp does not use this. No OpenCV / Eigen here so that pbo_cuda.cu can include it.
#include <memory>
#include <string>
#include <vector>

#include "pbo_kernels.h"

// One view at the current level, as host memory owned by the optimizer. T, M and the two NNFs are updated in place.
struct HostView {
  int w = 0, h = 0;
  const float* S = nullptr;
  float* T = nullptr;
  float* M = nullptr;
  const float* X = nullptr;
  const float* N = nullptr;
  const float* depth = nullptr;
  const int32_t* prim = nullptr;
  pbok::Proj proj{};
  std::vector<int32_t> neighbors;
  int32_t *stBx = nullptr, *stBy = nullptr;  // completeness NNF (S -> T)
  float* stD = nullptr;
  int32_t *tsBx = nullptr, *tsBy = nullptr;  // coherence NNF (T -> S)
  float* tsD = nullptr;
  int window = 0;  // PatchMatch search window half size
};

struct LevelParams {
  int iterations = 1;
  int pmPasses = 4;  // jump-flooding passes per PatchMatch call: steps 2^(passes-1) ... 1
  int radius = 3;
  float wC = 0.f, wH = 0.f, lambda = 0.f;
  pbok::Vis vis{};
  uint32_t seed = 1;
  int level = 0;
};

class LevelBackend {
 public:
  virtual ~LevelBackend() = default;
  virtual std::string name() const = 0;
  virtual void run(std::vector<HostView>& views, const LevelParams& p) = 0;
};

// Same algorithm as the CUDA backend, on the CPU (for checking without a GPU).
std::unique_ptr<LevelBackend> makeEmulationBackend();

// Returns nullptr and sets `why` if the program was built without CUDA or no usable GPU is present.
std::unique_ptr<LevelBackend> makeCudaBackend(std::string& why);

// Seed of one PatchMatch pass (shared by both backends so they make the same random choices).
inline uint32_t passSeed(const LevelParams& p, int view, int iter, int which, int pass) {
  uint32_t s = pbok::hash32(p.seed * 0x9E3779B9U + 0x632BE5ABU);
  s = pbok::hash32(s ^ uint32_t(p.level) * 0x85EBCA6BU);
  s = pbok::hash32(s ^ uint32_t(view) * 0xC2B2AE35U);
  s = pbok::hash32(s ^ uint32_t(iter) * 0x27D4EB2FU);
  s = pbok::hash32(s ^ uint32_t(which * 64 + pass) * 0x165667B1U);
  return s;
}
