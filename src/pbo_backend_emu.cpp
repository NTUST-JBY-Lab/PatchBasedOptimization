#include <algorithm>
#include <cstring>

#include "pbo_backend.h"

namespace {

pbok::ViewDev toDev(const HostView& v) {
  pbok::ViewDev d{};
  d.w = v.w;
  d.h = v.h;
  d.S = v.S;
  d.T = v.T;
  d.M = v.M;
  d.X = v.X;
  d.N = v.N;
  d.depth = v.depth;
  d.prim = v.prim;
  d.proj = v.proj;
  d.nb = v.neighbors.data();
  d.nbCount = int(v.neighbors.size());
  return d;
}

// PatchMatch on one NNF with the jump-flooding passes of pbo_kernels.h; the result ends up in `n`.
void patchMatchPasses(const float* A, const float* B, pbok::Nnf n, const pbok::PmCfg& c, const LevelParams& p,
                      int view, int iter, int which) {
  const size_t np = size_t(c.w) * c.h;
  std::vector<int32_t> bx(np), by(np);
  std::vector<float> d(np);
  pbok::Nnf tmp{bx.data(), by.data(), d.data()};
  for (int y = 0; y < c.h; ++y)
    for (int x = 0; x < c.w; ++x) pbok::pmEval(A, B, n, c, x, y);
  pbok::Nnf in = n, out = tmp;
  for (int pass = 0; pass < p.pmPasses; ++pass) {
    const int step = 1 << (p.pmPasses - 1 - pass);
    const uint32_t seed = passSeed(p, view, iter, which, pass);
    for (int y = 0; y < c.h; ++y)
      for (int x = 0; x < c.w; ++x) pbok::pmPass(A, B, in, out, c, step, seed, x, y);
    std::swap(in, out);
  }
  if (in.bx != n.bx) {  // odd number of passes: result is in the temporary buffer
    for (size_t i = 0; i < np; ++i) {
      if (!pbok::centreInside(c, int(i % c.w), int(i / c.w))) continue;
      n.bx[i] = in.bx[i];
      n.by[i] = in.by[i];
      n.d[i] = in.d[i];
    }
  }
}

class EmulationBackend : public LevelBackend {
 public:
  std::string name() const override { return "cuda-emulate (GPU algorithm on the CPU)"; }
  void run(std::vector<HostView>& views, const LevelParams& p) override {
    const int n = int(views.size());
    std::vector<pbok::ViewDev> dev(n);
    for (int i = 0; i < n; ++i) dev[i] = toDev(views[i]);
    for (int it = 0; it < p.iterations; ++it) {
#pragma omp parallel for schedule(dynamic)
      for (int i = 0; i < n; ++i) {
        const HostView& v = views[i];
        const pbok::PmCfg c{v.w, v.h, p.radius, v.window};
        patchMatchPasses(v.S, v.T, {v.stBx, v.stBy, v.stD}, c, p, i, it, 0);  // completeness: S -> T
        patchMatchPasses(v.T, v.S, {v.tsBx, v.tsBy, v.tsD}, c, p, i, it, 1);  // coherence:    T -> S
        std::vector<float> acc(size_t(v.w) * v.h * 3, 0.f), ws(size_t(v.w) * v.h, 0.f);
        for (int y = 0; y < v.h; ++y)
          for (int x = 0; x < v.w; ++x)
            pbok::voteCompleteness(v.S, {v.stBx, v.stBy, v.stD}, c, p.wC, acc.data(), ws.data(), x, y);
        for (int y = 0; y < v.h; ++y)
          for (int x = 0; x < v.w; ++x)
            pbok::voteCoherence(v.S, {v.tsBx, v.tsBy, v.tsD}, c, p.wH, acc.data(), ws.data(), x, y);
        for (int y = 0; y < v.h; ++y)
          for (int x = 0; x < v.w; ++x) pbok::finalizeT(dev.data(), i, p.vis, p.lambda, acc.data(), ws.data(), x, y);
      }
#pragma omp parallel for schedule(dynamic)
      for (int i = 0; i < n; ++i)
        for (int y = 0; y < views[i].h; ++y)
          for (int x = 0; x < views[i].w; ++x) pbok::reconstructM(dev.data(), i, p.vis, x, y);
    }
  }
};

}  // namespace

std::unique_ptr<LevelBackend> makeEmulationBackend() { return std::make_unique<EmulationBackend>(); }

#ifndef PBO_HAVE_CUDA
std::unique_ptr<LevelBackend> makeCudaBackend(std::string& why) {
  why = "this build has no CUDA support (CUDA toolkit not found when CMake was run, or PBO_WITH_CUDA=OFF)";
  return nullptr;
}
#endif
