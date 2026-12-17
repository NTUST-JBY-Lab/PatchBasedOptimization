#include "pbo.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

bool projectVisible(const Projector& proj, const GeoMap& geo, const float* X, const float* N, const VisParams& vp,
                    float& u, float& v, float& weight) {
  float z;
  if (!proj.project(X, u, v, z)) return false;
  if (u < 0.5f || v < 0.5f || u > proj.w - 0.5f || v > proj.h - 0.5f) return false;
  if (vp.occlusion != Occlusion::Depth) {
    // Without the z-buffer test, still refuse pixels that are invalid in the photo (padding / masked).
    const int ix = std::min(geo.w - 1, int(u)), iy = std::min(geo.h - 1, int(v));
    const size_t k = size_t(iy) * geo.w + ix;
    if (geo.depth[k] < 0.f) return false;
  }
  const float dx = proj.C[0] - X[0], dy = proj.C[1] - X[1], dz = proj.C[2] - X[2];
  const float d2 = dx * dx + dy * dy + dz * dz;
  const float cosd = N[0] * dx + N[1] * dy + N[2] * dz;  // cos * d
  if (vp.occlusion != Occlusion::None && cosd <= 0.f) return false;
  if (vp.occlusion == Occlusion::Depth) {
    // Visible if one of the 4 pixels around (u, v) has (almost) the same depth.
    const int x0 = int(std::floor(u - 0.5f)), y0 = int(std::floor(v - 0.5f));
    bool ok = false;
    for (int yy = y0; yy <= y0 + 1 && !ok; ++yy)
      for (int xx = x0; xx <= x0 + 1 && !ok; ++xx) {
        if (xx < 0 || yy < 0 || xx >= geo.w || yy >= geo.h) continue;
        const size_t k = size_t(yy) * geo.w + xx;
        if (geo.prim[k] < 0) continue;
        if (std::abs(geo.depth[k] - z) <= vp.depthTolerance * z) ok = true;
      }
    if (!ok) return false;
  }
  // w = cos^2(theta) / (d / dref)^2, with cos(theta) = cosd / d.
  const float cos2 = (cosd * cosd) / d2;
  weight = cos2 * (vp.distRef * vp.distRef) / d2;
  return weight > 0.f;
}

PatchBasedOptimizer::PatchBasedOptimizer(const std::vector<View>& views, const RayCaster& rc, const PboParams& params)
    : views_(views), rc_(rc), params_(params) {
  st_.resize(views.size());
  for (size_t i = 0; i < views.size(); ++i) {
    fullSize_.push_back(views[i].image.size());
    st_[i].rng = Rng(params.seed * 0x9E3779B97F4A7C15ull + i + 1);
  }
  if (params_.optimize && params_.device != Device::Cpu) {
    if (params_.device == Device::CudaEmulate) {
      backend_ = makeEmulationBackend();
    } else {
      std::string why;
      backend_ = makeCudaBackend(why);
      if (!backend_) {
        if (params_.device == Device::Cuda) throw std::runtime_error("--device cuda: " + why);
        std::cout << "  GPU not used: " << why << std::endl;
      }
    }
  }
}

std::string PatchBasedOptimizer::deviceName() const { return backend_ ? backend_->name() : "cpu"; }

void PatchBasedOptimizer::runBackend(int iterations) {
  std::vector<HostView> hv(st_.size());
  for (size_t i = 0; i < st_.size(); ++i) {
    ViewState& s = st_[i];
    CV_Assert(s.S.isContinuous() && s.T.isContinuous() && s.M.isContinuous());
    HostView& v = hv[i];
    v.w = s.w;
    v.h = s.h;
    v.S = s.S.ptr<float>();
    v.T = s.T.ptr<float>();
    v.M = s.M.ptr<float>();
    v.X = s.geo.X.data();
    v.N = s.geo.N.data();
    v.depth = s.geo.depth.data();
    v.prim = s.geo.prim.data();
    std::copy(s.proj.P, s.proj.P + 12, v.proj.P);
    std::copy(s.proj.C, s.proj.C + 3, v.proj.C);
    v.proj.w = s.proj.w;
    v.proj.h = s.proj.h;
    v.neighbors.assign(s.neighbors.begin(), s.neighbors.end());
    v.stBx = s.nnfST.bx.data();
    v.stBy = s.nnfST.by.data();
    v.stD = s.nnfST.d.data();
    v.tsBx = s.nnfTS.bx.data();
    v.tsBy = s.nnfTS.by.data();
    v.tsD = s.nnfTS.d.data();
    v.window = std::max(1, int(std::lround(0.5 * params_.searchWindow * std::sqrt(double(s.w) * s.h))));
  }
  LevelParams lp;
  lp.iterations = iterations;
  lp.pmPasses = std::max(1, params_.gpuPmPasses);
  lp.radius = params_.patchSize / 2;
  const float L = float(params_.patchSize * params_.patchSize);
  lp.wC = 1.f / L;
  lp.wH = params_.alpha / L;
  lp.lambda = params_.lambda;
  lp.vis.occlusion = params_.vis.occlusion == Occlusion::None ? 0 : (params_.vis.occlusion == Occlusion::Backface ? 1 : 2);
  lp.vis.depthTol = params_.vis.depthTolerance;
  lp.vis.distRef = params_.vis.distRef;
  lp.seed = uint32_t(params_.seed);
  lp.level = level_;
  backend_->run(hv, lp);
}

void PatchBasedOptimizer::setupLevel(int level) {
  const int L = params_.scales;
  for (size_t i = 0; i < st_.size(); ++i) {
    ViewState& s = st_[i];
    const cv::Size full = fullSize_[i];
    const double shortSide = std::min(full.width, full.height);
    // Scale ratio between consecutive levels: (x / 64)^(1/(L-1)), coarsest short side = 64.
    const double ratio = L > 1 ? std::pow(std::max(1.0, shortSide / params_.coarsestSize), 1.0 / (L - 1)) : 1.0;
    const double down = std::pow(ratio, L - 1 - level);
    int w = std::max(2 * (params_.patchSize / 2) + 2, int(std::lround(full.width / down)));
    int h = std::max(2 * (params_.patchSize / 2) + 2, int(std::lround(full.height / down)));
    if (level == L - 1) {
      w = full.width;
      h = full.height;
    }
    const cv::Mat Tprev = s.T, Mprev = s.M;
    const NNF stPrev = s.nnfST, tsPrev = s.nnfTS;
    s.w = w;
    s.h = h;
    if (w == full.width && h == full.height) s.S = views_[i].image.clone();
    else cv::resize(views_[i].image, s.S, cv::Size(w, h), 0, 0, cv::INTER_AREA);
    s.geo = rc_.render(views_[i], w, h);
    {  // pixels that are invalid in the photo (padding, alpha = 0) are treated as "no surface seen"
      cv::Mat m = views_[i].mask;
      if (!m.empty() && cv::countNonZero(m) < int(m.total())) {
        if (m.size() != cv::Size(w, h)) {
          cv::Mat r;
          cv::resize(m, r, cv::Size(w, h), 0, 0, cv::INTER_AREA);
          m = r >= 255;
        }
        for (int y = 0; y < h; ++y)
          for (int x = 0; x < w; ++x)
            if (!m.at<uint8_t>(y, x)) {
              s.geo.prim[size_t(y) * w + x] = -1;
              s.geo.depth[size_t(y) * w + x] = -1.f;  // marks "masked" (0 = plain miss)
            }
      }
    }
    s.proj = views_[i].projector(w, h);

    PatchMatchParams pm;
    pm.radius = params_.patchSize / 2;
    pm.window = std::max(1, int(std::lround(0.5 * params_.searchWindow * std::sqrt(double(w) * h))));
    if (Tprev.empty()) {
      s.T = s.S.clone();
      s.M = s.S.clone();
      nnfRandomInit(s.nnfST, w, h, pm, s.rng);
      nnfRandomInit(s.nnfTS, w, h, pm, s.rng);
    } else {
      cv::resize(Tprev, s.T, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
      cv::resize(Mprev, s.M, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
      nnfUpsample(stPrev, s.nnfST, w, h, pm, s.rng);
      nnfUpsample(tsPrev, s.nnfTS, w, h, pm, s.rng);
    }
  }
}

void PatchBasedOptimizer::selectNeighbors() {
  const int n = int(st_.size());
  std::vector<std::vector<int>> overlap(n, std::vector<int>(n, 0));
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < n; ++i) {
    const ViewState& s = st_[i];
    for (size_t idx = 0; idx < size_t(s.w) * s.h; ++idx) {
      if (!s.geo.valid(int(idx))) continue;
      for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        float u, v, w;
        if (projectVisible(st_[j].proj, st_[j].geo, &s.geo.X[3 * idx], &s.geo.N[3 * idx], params_.vis, u, v, w))
          overlap[i][j]++;
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    std::vector<int> order;
    for (int j = 0; j < n; ++j)
      if (j != i && overlap[i][j] > 0) order.push_back(j);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return overlap[i][a] > overlap[i][b]; });
    if (params_.neighbors > 0 && int(order.size()) > params_.neighbors) order.resize(params_.neighbors);
    st_[i].neighbors = order;
  }
}

float PatchBasedOptimizer::gatherWeighted(int i, size_t idx, bool useT, float out[3]) const {
  const ViewState& s = st_[i];
  const float* X = &s.geo.X[3 * idx];
  const float* N = &s.geo.N[3 * idx];
  float acc[3] = {0, 0, 0}, wsum = 0.f;
  // j = i: x_ii is the pixel itself.
  {
    float u, v, w;
    if (projectVisible(s.proj, s.geo, X, N, params_.vis, u, v, w)) {
      const float* c = (useT ? s.T : s.M).ptr<float>() + 3 * idx;
      for (int k = 0; k < 3; ++k) acc[k] += w * c[k];
      wsum += w;
    }
  }
  for (int j : s.neighbors) {
    const ViewState& o = st_[j];
    float u, v, w;
    if (!projectVisible(o.proj, o.geo, X, N, params_.vis, u, v, w)) continue;
    float c[3];
    sampleBilinear(useT ? o.T : o.M, u, v, c);
    for (int k = 0; k < 3; ++k) acc[k] += w * c[k];
    wsum += w;
  }
  if (wsum > 0.f)
    for (int k = 0; k < 3; ++k) out[k] = acc[k] / wsum;
  return wsum;
}

void PatchBasedOptimizer::alignStep() {
  const int n = int(st_.size());
  const int r = params_.patchSize / 2;
  const float L = float(params_.patchSize * params_.patchSize);
  const float wC = 1.f / L, wH = params_.alpha / L, lambda = params_.lambda;
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < n; ++i) {
    ViewState& s = st_[i];
    PatchMatchParams pm;
    pm.radius = r;
    pm.window = std::max(1, int(std::lround(0.5 * params_.searchWindow * std::sqrt(double(s.w) * s.h))));
    pm.iterations = params_.pmIterations;
    const int sweep = int(s.rng.next() & 1);
    patchMatch(s.S, s.T, s.nnfST, pm, s.rng, sweep);  // completeness: S -> T
    patchMatch(s.T, s.S, s.nnfTS, pm, s.rng, sweep);  // coherence:    T -> S
    cv::Mat accum = cv::Mat::zeros(s.h, s.w, CV_32FC3), wsum = cv::Mat::zeros(s.h, s.w, CV_32F);
    voteBDS(s.S, s.nnfST, s.nnfTS, r, wC, wH, accum, wsum);
    // Consistency term of Eq. 9: lambda * w_i(x) * (1/N) sum_k M_k(x_ik), over the views that see the point.
    float* pacc = accum.ptr<float>();
    float* pw = wsum.ptr<float>();
    const float* pM = s.M.ptr<float>();
    for (size_t idx = 0; idx < size_t(s.w) * s.h; ++idx) {
      if (!s.geo.valid(int(idx))) continue;
      const float* X = &s.geo.X[3 * idx];
      const float* N = &s.geo.N[3 * idx];
      float u, v, wi;
      if (!projectVisible(s.proj, s.geo, X, N, params_.vis, u, v, wi)) continue;
      float sum[3] = {pM[3 * idx], pM[3 * idx + 1], pM[3 * idx + 2]};
      int cnt = 1;
      for (int j : s.neighbors) {
        const ViewState& o = st_[j];
        float uj, vj, wj;
        if (!projectVisible(o.proj, o.geo, X, N, params_.vis, uj, vj, wj)) continue;
        float c[3];
        sampleBilinear(o.M, uj, vj, c);
        for (int k = 0; k < 3; ++k) sum[k] += c[k];
        ++cnt;
      }
      const float a = lambda * wi;
      for (int k = 0; k < 3; ++k) pacc[3 * idx + k] += a * sum[k] / cnt;
      pw[idx] += a;
    }
    float* pT = s.T.ptr<float>();
    for (size_t idx = 0; idx < size_t(s.w) * s.h; ++idx) {
      if (pw[idx] <= 0.f) continue;
      const float inv = 1.f / pw[idx];
      for (int k = 0; k < 3; ++k) pT[3 * idx + k] = pacc[3 * idx + k] * inv;
    }
  }
}

void PatchBasedOptimizer::reconstructStep() {
  const int n = int(st_.size());
  // M_i only depends on the (already updated) T_j, so all M_i can be computed in place in parallel.
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < n; ++i) {
    ViewState& s = st_[i];
    float* pM = s.M.ptr<float>();
    const float* pT = s.T.ptr<float>();
    for (size_t idx = 0; idx < size_t(s.w) * s.h; ++idx) {
      float c[3];
      if (s.geo.valid(int(idx)) && gatherWeighted(i, idx, true, c) > 0.f) {
        for (int k = 0; k < 3; ++k) pM[3 * idx + k] = c[k];
      } else {
        for (int k = 0; k < 3; ++k) pM[3 * idx + k] = pT[3 * idx + k];
      }
    }
  }
}

void PatchBasedOptimizer::run() {
  using clk = std::chrono::steady_clock;
  const int L = params_.scales;
  for (int level = 0; level < L; ++level) {
    const auto t0 = clk::now();
    level_ = level;
    setupLevel(level);
    if (level == 0) {
      if (params_.vis.distRef <= 0.f) {
        std::vector<float> d;
        for (const auto& s : st_)
          for (size_t idx = 0; idx < size_t(s.w) * s.h; ++idx)
            if (s.geo.valid(int(idx))) {
              const float* X = &s.geo.X[3 * idx];
              const float dx = s.proj.C[0] - X[0], dy = s.proj.C[1] - X[1], dz = s.proj.C[2] - X[2];
              d.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
            }
        if (d.empty()) throw std::runtime_error("the mesh is not visible in any view (check camera convention)");
        std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
        params_.vis.distRef = d[d.size() / 2];
        std::cout << "  distance reference for w = cos^2/d^2: " << params_.vis.distRef << " (median distance)\n";
      }
      selectNeighbors();
      double meanNb = 0;
      for (const auto& s : st_) meanNb += s.neighbors.size();
      std::cout << "  views per pixel set: " << meanNb / st_.size() << " neighbours on average\n";
    }
    const int iters = params_.optimize ? std::max(1, params_.itersCoarsest - params_.itersStep * level) : 0;
    if (backend_ && iters > 0) {
      runBackend(iters);
    } else {
      for (int it = 0; it < iters; ++it) {
        alignStep();
        reconstructStep();
      }
    }
    if (!params_.optimize) {
      for (auto& s : st_) s.T = s.S.clone();
    }
    const double secs = std::chrono::duration<double>(clk::now() - t0).count();
    double diff = 0, cnt = 0;
    for (const auto& s : st_) {
      cv::Mat d;
      cv::absdiff(s.T, s.S, d);
      diff += cv::sum(d)[0] + cv::sum(d)[1] + cv::sum(d)[2];
      cnt += 3.0 * s.w * s.h;
    }
    std::cout << "  level " << level + 1 << "/" << L << "  size " << st_[0].w << "x" << st_[0].h << "  iterations "
              << iters << "  mean|T-S| " << diff / cnt * 255.0 << "/255  " << secs << " s" << std::endl;
  }
  if (!params_.debugDir.empty()) writeDebug();
}

void PatchBasedOptimizer::writeDebug() const {
  fs::create_directories(fs::u8path(params_.debugDir));
  for (size_t i = 0; i < st_.size(); ++i) {
    const ViewState& s = st_[i];
    // Plain blending of the source images into view i (what you get without PBO), for comparison.
    cv::Mat blend = s.S.clone();
    float* pb = blend.ptr<float>();
    auto save = [&](const std::string& tag, const cv::Mat& m) {
      cv::Mat u8;
      m.convertTo(u8, CV_8UC3, 255.0);
      cv::imwrite((fs::u8path(params_.debugDir) / fs::u8path(views_[i].name + "_" + tag + ".png")).u8string(), u8);
    };
    for (size_t idx = 0; idx < size_t(s.w) * s.h; ++idx) {
      if (!s.geo.valid(int(idx))) continue;
      const float* X = &s.geo.X[3 * idx];
      const float* N = &s.geo.N[3 * idx];
      float acc[3] = {0, 0, 0}, ws = 0;
      std::vector<int> js = s.neighbors;
      js.push_back(int(i));
      for (int j : js) {
        float u, v, w;
        if (!projectVisible(st_[j].proj, st_[j].geo, X, N, params_.vis, u, v, w)) continue;
        float c[3];
        sampleBilinear(st_[j].S, u, v, c);
        for (int k = 0; k < 3; ++k) acc[k] += w * c[k];
        ws += w;
      }
      if (ws > 0)
        for (int k = 0; k < 3; ++k) pb[3 * idx + k] = acc[k] / ws;
    }
    save("S", s.S);
    save("T", s.T);
    save("M", s.M);
    save("blendS", blend);
  }
}
