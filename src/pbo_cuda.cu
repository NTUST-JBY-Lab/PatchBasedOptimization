// CUDA backend: runs the iterations of one pyramid level on the GPU (kernels in pbo_kernels.h).
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pbo_backend.h"

namespace {

void check(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  std::string msg = std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e);
  if (e == cudaErrorMemoryAllocation)
    msg += " (not enough GPU memory: lower --max-image-size, or use --device cpu)";
  throw std::runtime_error(msg);
}
#define CK(x) check((x), #x)

template <class T>
struct DevBuf {
  T* p = nullptr;
  size_t n = 0;
  DevBuf() = default;
  explicit DevBuf(size_t count) : n(count) { CK(cudaMalloc(&p, count * sizeof(T))); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
  DevBuf& operator=(DevBuf&& o) noexcept { std::swap(p, o.p); std::swap(n, o.n); return *this; }
  ~DevBuf() { if (p) cudaFree(p); }
  void upload(const T* h) { CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); }
  void download(T* h) const { CK(cudaMemcpy(h, p, n * sizeof(T), cudaMemcpyDeviceToHost)); }
  void zero() { CK(cudaMemset(p, 0, n * sizeof(T))); }
};

// ---- kernels: one thread per pixel ----
__global__ void kEval(const float* A, const float* B, pbok::Nnf n, pbok::PmCfg c) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < c.w && y < c.h) pbok::pmEval(A, B, n, c, x, y);
}
__global__ void kPass(const float* A, const float* B, pbok::Nnf in, pbok::Nnf out, pbok::PmCfg c, int step,
                      uint32_t seed) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < c.w && y < c.h) pbok::pmPass(A, B, in, out, c, step, seed, x, y);
}
__global__ void kCopyInside(pbok::Nnf from, pbok::Nnf to, pbok::PmCfg c) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (!pbok::centreInside(c, x, y)) return;
  const size_t i = (size_t)y * c.w + x;
  to.bx[i] = from.bx[i];
  to.by[i] = from.by[i];
  to.d[i] = from.d[i];
}
__global__ void kCompleteness(const float* S, pbok::Nnf st, pbok::PmCfg c, float wC, float* acc, float* ws) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < c.w && y < c.h) pbok::voteCompleteness(S, st, c, wC, acc, ws, x, y);
}
__global__ void kCoherence(const float* S, pbok::Nnf ts, pbok::PmCfg c, float wH, float* acc, float* ws) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < c.w && y < c.h) pbok::voteCoherence(S, ts, c, wH, acc, ws, x, y);
}
__global__ void kFinalize(const pbok::ViewDev* views, int i, pbok::Vis vis, float lambda, const float* acc,
                          const float* ws, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) pbok::finalizeT(views, i, vis, lambda, acc, ws, x, y);
}
__global__ void kReconstruct(const pbok::ViewDev* views, int i, pbok::Vis vis, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) pbok::reconstructM(views, i, vis, x, y);
}

struct DevView {
  DevBuf<float> S, T, M, X, N, depth;
  DevBuf<int32_t> prim, nb;
  DevBuf<int32_t> stBx, stBy, tsBx, tsBy;
  DevBuf<float> stD, tsD;
};

class CudaBackend : public LevelBackend {
 public:
  explicit CudaBackend(std::string name) : name_(std::move(name)) {}
  std::string name() const override { return name_; }

  void run(std::vector<HostView>& views, const LevelParams& p) override {
    const int n = int(views.size());
    std::vector<DevView> dv(n);
    std::vector<pbok::ViewDev> desc(n);
    size_t maxPix = 0;
    for (int i = 0; i < n; ++i) {
      const HostView& v = views[i];
      const size_t np = size_t(v.w) * v.h;
      maxPix = std::max(maxPix, np);
      DevView& d = dv[i];
      d.S = DevBuf<float>(3 * np); d.S.upload(v.S);
      d.T = DevBuf<float>(3 * np); d.T.upload(v.T);
      d.M = DevBuf<float>(3 * np); d.M.upload(v.M);
      d.X = DevBuf<float>(3 * np); d.X.upload(v.X);
      d.N = DevBuf<float>(3 * np); d.N.upload(v.N);
      d.depth = DevBuf<float>(np); d.depth.upload(v.depth);
      d.prim = DevBuf<int32_t>(np); d.prim.upload(v.prim);
      d.nb = DevBuf<int32_t>(std::max<size_t>(1, v.neighbors.size()));
      if (!v.neighbors.empty()) d.nb.upload(v.neighbors.data());
      d.stBx = DevBuf<int32_t>(np); d.stBx.upload(v.stBx);
      d.stBy = DevBuf<int32_t>(np); d.stBy.upload(v.stBy);
      d.stD = DevBuf<float>(np); d.stD.upload(v.stD);
      d.tsBx = DevBuf<int32_t>(np); d.tsBx.upload(v.tsBx);
      d.tsBy = DevBuf<int32_t>(np); d.tsBy.upload(v.tsBy);
      d.tsD = DevBuf<float>(np); d.tsD.upload(v.tsD);
      pbok::ViewDev& e = desc[i];
      e.w = v.w; e.h = v.h;
      e.S = d.S.p; e.T = d.T.p; e.M = d.M.p; e.X = d.X.p; e.N = d.N.p;
      e.depth = d.depth.p; e.prim = d.prim.p; e.proj = v.proj;
      e.nb = d.nb.p; e.nbCount = int(v.neighbors.size());
    }
    DevBuf<pbok::ViewDev> descDev(n);
    descDev.upload(desc.data());
    // Scratch shared by all views (views are processed one after another on the default stream).
    DevBuf<int32_t> tmpBx(maxPix), tmpBy(maxPix);
    DevBuf<float> tmpD(maxPix), acc(3 * maxPix), ws(maxPix);

    const dim3 block(16, 16);
    auto grid = [&](int w, int h) { return dim3((w + block.x - 1) / block.x, (h + block.y - 1) / block.y); };

    auto patchMatch = [&](const float* A, const float* B, pbok::Nnf nnf, const pbok::PmCfg& c, int view, int it,
                          int which) {
      const dim3 g = grid(c.w, c.h);
      kEval<<<g, block>>>(A, B, nnf, c);
      pbok::Nnf in = nnf, out{tmpBx.p, tmpBy.p, tmpD.p};
      for (int pass = 0; pass < p.pmPasses; ++pass) {
        const int step = 1 << (p.pmPasses - 1 - pass);
        kPass<<<g, block>>>(A, B, in, out, c, step, passSeed(p, view, it, which, pass));
        std::swap(in, out);
      }
      if (in.bx != nnf.bx) kCopyInside<<<g, block>>>(in, nnf, c);
    };

    for (int it = 0; it < p.iterations; ++it) {
      for (int i = 0; i < n; ++i) {  // Eq. 9: update every T_i
        const HostView& v = views[i];
        DevView& d = dv[i];
        const pbok::PmCfg c{v.w, v.h, p.radius, v.window};
        const pbok::Nnf st{d.stBx.p, d.stBy.p, d.stD.p}, ts{d.tsBx.p, d.tsBy.p, d.tsD.p};
        patchMatch(d.S.p, d.T.p, st, c, i, it, 0);  // completeness: S -> T
        patchMatch(d.T.p, d.S.p, ts, c, i, it, 1);  // coherence:    T -> S
        const size_t np = size_t(v.w) * v.h;
        CK(cudaMemsetAsync(acc.p, 0, 3 * np * sizeof(float)));
        CK(cudaMemsetAsync(ws.p, 0, np * sizeof(float)));
        const dim3 g = grid(v.w, v.h);
        kCompleteness<<<g, block>>>(d.S.p, st, c, p.wC, acc.p, ws.p);
        kCoherence<<<g, block>>>(d.S.p, ts, c, p.wH, acc.p, ws.p);
        kFinalize<<<g, block>>>(descDev.p, i, p.vis, p.lambda, acc.p, ws.p, v.w, v.h);
      }
      for (int i = 0; i < n; ++i)  // Eq. 10: update every M_i
        kReconstruct<<<grid(views[i].w, views[i].h), block>>>(descDev.p, i, p.vis, views[i].w, views[i].h);
      CK(cudaGetLastError());
    }
    CK(cudaDeviceSynchronize());

    for (int i = 0; i < n; ++i) {
      HostView& v = views[i];
      DevView& d = dv[i];
      d.T.download(v.T);
      d.M.download(v.M);
      d.stBx.download(v.stBx);
      d.stBy.download(v.stBy);
      d.stD.download(v.stD);
      d.tsBx.download(v.tsBx);
      d.tsBy.download(v.tsBy);
      d.tsD.download(v.tsD);
    }
  }

 private:
  std::string name_;
};

}  // namespace

std::unique_ptr<LevelBackend> makeCudaBackend(std::string& why) {
  int count = 0;
  const cudaError_t e = cudaGetDeviceCount(&count);
  if (e != cudaSuccess || count == 0) {
    why = e != cudaSuccess ? std::string("no usable CUDA device: ") + cudaGetErrorString(e) : "no CUDA device found";
    return nullptr;
  }
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
    why = "could not query the CUDA device";
    return nullptr;
  }
  char mem[32];
  std::snprintf(mem, sizeof(mem), "%.1f GB", prop.totalGlobalMem / 1073741824.0);
  return std::make_unique<CudaBackend>("cuda (" + std::string(prop.name) + ", " + mem + ")");
}
