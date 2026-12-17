#pragma once
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "camera.h"
#include "mesh_io.h"
#include "patchmatch.h"
#include "pbo_backend.h"
#include "raycast.h"

// How a 3D point seen in one view is tested for visibility in another view.
//  None     : only "in front of the camera and inside the image"
//  Backface : + reject views that see the back side of the surface
//  Depth    : + depth test against the other view's depth map (z-buffer), the default
enum class Occlusion { None, Backface, Depth };

// Where the iterations of the optimisation run. Auto = Cuda if available, otherwise Cpu.
// CudaEmulate runs the GPU algorithm on the CPU (for checking it without a GPU; slower than Cpu).
enum class Device { Auto, Cpu, Cuda, CudaEmulate };

struct VisParams {
  Occlusion occlusion = Occlusion::Depth;
  float depthTolerance = 0.02f;  // relative: |z - depth| <= tol * z
  float distRef = 1.f;           // distance normalisation for w = cos^2 / (d / distRef)^2
};

// Projects X (with normal N oriented to the side of interest) into view (proj, geo) and tests visibility.
// On success returns continuous pixel coords (u, v) usable for bilinear sampling and the weight w = cos^2/d^2.
bool projectVisible(const Projector& proj, const GeoMap& geo, const float* X, const float* N, const VisParams& vp,
                    float& u, float& v, float& weight);

// Bilinear sample of a CV_32FC3 image at continuous pixel coords (pixel centres at +0.5). Caller guarantees range.
inline void sampleBilinear(const cv::Mat& img, float u, float v, float out[3]) {
  const float px = u - 0.5f, py = v - 0.5f;
  int x0 = int(px), y0 = int(py);
  if (x0 >= img.cols - 1) x0 = img.cols - 2;
  if (y0 >= img.rows - 1) y0 = img.rows - 2;
  if (x0 < 0) x0 = 0;
  if (y0 < 0) y0 = 0;
  const float fx = px - x0, fy = py - y0;
  const float* r0 = img.ptr<float>(y0) + 3 * x0;
  const float* r1 = img.ptr<float>(y0 + 1) + 3 * x0;
  for (int c = 0; c < 3; ++c)
    out[c] = (1 - fy) * ((1 - fx) * r0[c] + fx * r0[3 + c]) + fy * ((1 - fx) * r1[c] + fx * r1[3 + c]);
}

struct PboParams {
  int scales = 10;           // number of pyramid levels
  int coarsestSize = 64;     // short side of the coarsest level (px)
  int itersCoarsest = 50;    // iterations at the coarsest level
  int itersStep = 5;         // fewer iterations per finer level
  int patchSize = 7;
  float alpha = 2.f;         // coherence weight
  float lambda = 3.0f;       // consistency weight (paper: 0.1; 3 suits the distance-normalised w, see README)
  float searchWindow = 0.1f; // PatchMatch window side = searchWindow * sqrt(w*h)
  int pmIterations = 1;      // PatchMatch sweeps per alignment step
  int neighbors = 0;         // 0 = use all views in E_C, otherwise the K views with most overlap
  Device device = Device::Auto;
  int gpuPmPasses = 4;       // GPU PatchMatch: jump-flooding passes per call (steps 8, 4, 2, 1)
  bool optimize = true;      // false = skip PBO (T = S): plain weighted blending baseline
  uint64_t seed = 1;
  std::string debugDir;      // write S / T / M / blend images of the finest level if not empty
  VisParams vis;             // distRef <= 0 -> automatic (median camera-surface distance)
};

struct ViewState {
  int w = 0, h = 0;
  cv::Mat S, T, M;  // CV_32FC3
  GeoMap geo;
  Projector proj;
  NNF nnfST, nnfTS;
  std::vector<int> neighbors;  // other views used for consistency
  Rng rng;
};

class PatchBasedOptimizer {
 public:
  PatchBasedOptimizer(const std::vector<View>& views, const RayCaster& rc, const PboParams& params);
  void run();
  const std::vector<ViewState>& states() const { return st_; }
  const VisParams& visParams() const { return params_.vis; }
  std::string deviceName() const;

 private:
  void setupLevel(int level);
  void selectNeighbors();
  void alignStep();        // update all T_i (Eq. 9)
  void reconstructStep();  // update all M_i (Eq. 10)
  void runBackend(int iterations);  // alignStep + reconstructStep on backend_, `iterations` times
  void writeDebug() const;
  // Weighted average of `imgs` of the given views at the surface point seen by pixel idx of view i.
  // Returns sum of weights; out = weighted mean.
  float gatherWeighted(int i, size_t idx, bool useT, float out[3]) const;

  const std::vector<View>& views_;
  const RayCaster& rc_;
  PboParams params_;
  std::vector<ViewState> st_;
  std::vector<cv::Size> fullSize_;
  int level_ = -1;
  std::unique_ptr<LevelBackend> backend_;  // null = CPU path
};
