#pragma once
#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

// Nearest-neighbour field from patches of image A to patches of image B (same size).
// Patches are (2r+1)^2, only patches fully inside the image are used:
// entry (x, y) is defined for r <= x < w-r, r <= y < h-r.
struct NNF {
  int w = 0, h = 0;
  std::vector<int32_t> bx, by;  // match centre in B
  std::vector<float> d;         // SSD
  bool empty() const { return w == 0; }
};

struct PatchMatchParams {
  int radius = 3;        // patch radius (7x7 -> 3)
  int window = 0;        // search window half size around the same position (pixels); <= 0 = unconstrained
  int iterations = 1;    // propagation + random search sweeps per call
};

// Simple deterministic RNG (xorshift) so results are reproducible and thread-safe per view.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed = 88172645463325252ull) : s(seed ? seed : 1) {}
  inline uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return uint32_t(s >> 32);
  }
  inline int range(int lo, int hi) { return lo + int(next() % uint32_t(hi - lo + 1)); }  // inclusive
};

// Random initialisation inside the search window.
void nnfRandomInit(NNF& nnf, int w, int h, const PatchMatchParams& p, Rng& rng);
// Upsample an NNF from a coarser level (coordinates scaled), clamped to the window.
void nnfUpsample(const NNF& coarse, NNF& fine, int w, int h, const PatchMatchParams& p, Rng& rng);
// Improves nnf (A -> B) with PatchMatch. A and B are CV_32FC3, same size. Distances are recomputed first
// because B usually changed since the last call.
void patchMatch(const cv::Mat& A, const cv::Mat& B, NNF& nnf, const PatchMatchParams& p, Rng& rng, int sweepOffset);

// Bidirectional-similarity voting (Simakov et al. 2008) into accumulators of the target T:
//   completeness: nnfST (S -> T): every source patch votes its colours into the matched T patch, weight wC
//   coherence:    nnfTS (T -> S): every target patch takes colours from its matched S patch, weight wH
// accum is CV_32FC3, wsum CV_32F, both T-sized and accumulated into.
void voteBDS(const cv::Mat& S, const NNF& nnfST, const NNF& nnfTS, int radius, float wC, float wH, cv::Mat& accum,
             cv::Mat& wsum);
