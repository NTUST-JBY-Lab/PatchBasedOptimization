#include "patchmatch.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

// SSD between the patch of A centred at (ax, ay) and that of B centred at (bx, by), early exit above `best`.
inline float patchDist(const float* A, const float* B, int w, int r, int ax, int ay, int bx, int by, float best) {
  const int rowLen = (2 * r + 1) * 3;
  float s = 0.f;
  for (int dy = -r; dy <= r; ++dy) {
    const float* pa = A + (size_t(ay + dy) * w + (ax - r)) * 3;
    const float* pb = B + (size_t(by + dy) * w + (bx - r)) * 3;
    for (int k = 0; k < rowLen; ++k) {
      const float d = pa[k] - pb[k];
      s += d * d;
    }
    if (s >= best) return s;
  }
  return s;
}

struct Bounds {
  int xmin, xmax, ymin, ymax;  // valid patch-centre range
};

inline Bounds bounds(int w, int h, int r) { return {r, w - r - 1, r, h - r - 1}; }

// Clamp a candidate to the image and to the search window around (px, py).
inline void clampCand(int& x, int& y, int px, int py, const Bounds& b, int win) {
  int xmin = b.xmin, xmax = b.xmax, ymin = b.ymin, ymax = b.ymax;
  if (win > 0) {
    xmin = std::max(xmin, px - win);
    xmax = std::min(xmax, px + win);
    ymin = std::max(ymin, py - win);
    ymax = std::min(ymax, py + win);
  }
  x = std::clamp(x, xmin, xmax);
  y = std::clamp(y, ymin, ymax);
}

inline bool inWindow(int x, int y, int px, int py, const Bounds& b, int win) {
  if (x < b.xmin || x > b.xmax || y < b.ymin || y > b.ymax) return false;
  if (win > 0 && (std::abs(x - px) > win || std::abs(y - py) > win)) return false;
  return true;
}

}  // namespace

void nnfRandomInit(NNF& nnf, int w, int h, const PatchMatchParams& p, Rng& rng) {
  nnf.w = w;
  nnf.h = h;
  nnf.bx.assign(size_t(w) * h, 0);
  nnf.by.assign(size_t(w) * h, 0);
  nnf.d.assign(size_t(w) * h, std::numeric_limits<float>::max());
  const Bounds b = bounds(w, h, p.radius);
  for (int y = b.ymin; y <= b.ymax; ++y)
    for (int x = b.xmin; x <= b.xmax; ++x) {
      int cx, cy;
      if (p.window > 0) {
        cx = x + rng.range(-p.window, p.window);
        cy = y + rng.range(-p.window, p.window);
      } else {
        cx = rng.range(b.xmin, b.xmax);
        cy = rng.range(b.ymin, b.ymax);
      }
      clampCand(cx, cy, x, y, b, p.window);
      nnf.bx[size_t(y) * w + x] = cx;
      nnf.by[size_t(y) * w + x] = cy;
    }
}

void nnfUpsample(const NNF& coarse, NNF& fine, int w, int h, const PatchMatchParams& p, Rng& rng) {
  if (coarse.empty()) {
    nnfRandomInit(fine, w, h, p, rng);
    return;
  }
  fine.w = w;
  fine.h = h;
  fine.bx.assign(size_t(w) * h, 0);
  fine.by.assign(size_t(w) * h, 0);
  fine.d.assign(size_t(w) * h, std::numeric_limits<float>::max());
  const double sx = double(coarse.w) / w, sy = double(coarse.h) / h;
  const Bounds b = bounds(w, h, p.radius);
  const Bounds cb = bounds(coarse.w, coarse.h, p.radius);
  for (int y = b.ymin; y <= b.ymax; ++y)
    for (int x = b.xmin; x <= b.xmax; ++x) {
      // Position in the coarse grid (pixel-centre aligned), clamped to coarse valid range.
      const int cxp = std::clamp(int(std::floor((x + 0.5) * sx)), cb.xmin, cb.xmax);
      const int cyp = std::clamp(int(std::floor((y + 0.5) * sy)), cb.ymin, cb.ymax);
      const size_t ci = size_t(cyp) * coarse.w + cxp;
      // Keep the offset (in fine pixels).
      const double offx = (coarse.bx[ci] - cxp) / sx, offy = (coarse.by[ci] - cyp) / sy;
      int nx = int(std::lround(x + offx)), ny = int(std::lround(y + offy));
      clampCand(nx, ny, x, y, b, p.window);
      fine.bx[size_t(y) * w + x] = nx;
      fine.by[size_t(y) * w + x] = ny;
    }
}

void patchMatch(const cv::Mat& A, const cv::Mat& B, NNF& nnf, const PatchMatchParams& p, Rng& rng, int sweepOffset) {
  CV_Assert(A.type() == CV_32FC3 && B.type() == CV_32FC3 && A.size() == B.size() && A.isContinuous() &&
            B.isContinuous());
  const int w = A.cols, h = A.rows, r = p.radius, win = p.window;
  if (nnf.w != w || nnf.h != h) nnfRandomInit(nnf, w, h, p, rng);
  const float* pa = A.ptr<float>();
  const float* pb = B.ptr<float>();
  const Bounds b = bounds(w, h, r);
  if (b.xmax < b.xmin || b.ymax < b.ymin) return;

  // Re-evaluate current matches (B changed).
  for (int y = b.ymin; y <= b.ymax; ++y)
    for (int x = b.xmin; x <= b.xmax; ++x) {
      const size_t i = size_t(y) * w + x;
      nnf.d[i] = patchDist(pa, pb, w, r, x, y, nnf.bx[i], nnf.by[i], std::numeric_limits<float>::max());
    }

  const int maxRadius = win > 0 ? win : std::max(w, h);
  for (int it = 0; it < p.iterations; ++it) {
    const bool forward = ((it + sweepOffset) % 2) == 0;
    const int dir = forward ? 1 : -1;
    const int ys = forward ? b.ymin : b.ymax, ye = forward ? b.ymax + 1 : b.ymin - 1;
    const int xs = forward ? b.xmin : b.xmax, xe = forward ? b.xmax + 1 : b.xmin - 1;
    for (int y = ys; y != ye; y += dir) {
      for (int x = xs; x != xe; x += dir) {
        const size_t i = size_t(y) * w + x;
        int bestx = nnf.bx[i], besty = nnf.by[i];
        float bestd = nnf.d[i];
        auto tryCand = [&](int cx, int cy) {
          if (!inWindow(cx, cy, x, y, b, win)) return;
          if (cx == bestx && cy == besty) return;
          const float d = patchDist(pa, pb, w, r, x, y, cx, cy, bestd);
          if (d < bestd) {
            bestd = d;
            bestx = cx;
            besty = cy;
          }
        };
        // Propagation from the previously visited neighbours.
        const int nx = x - dir, ny = y - dir;
        if (nx >= b.xmin && nx <= b.xmax) {
          const size_t j = size_t(y) * w + nx;
          tryCand(nnf.bx[j] + dir, nnf.by[j]);
        }
        if (ny >= b.ymin && ny <= b.ymax) {
          const size_t j = size_t(ny) * w + x;
          tryCand(nnf.bx[j], nnf.by[j] + dir);
        }
        // Random search with exponentially shrinking radius around the current best.
        for (int rad = maxRadius; rad >= 1; rad /= 2) {
          int cx = bestx + rng.range(-rad, rad);
          int cy = besty + rng.range(-rad, rad);
          clampCand(cx, cy, x, y, b, win);
          tryCand(cx, cy);
        }
        nnf.bx[i] = bestx;
        nnf.by[i] = besty;
        nnf.d[i] = bestd;
      }
    }
  }
}

void voteBDS(const cv::Mat& S, const NNF& nnfST, const NNF& nnfTS, int r, float wC, float wH, cv::Mat& accum,
             cv::Mat& wsum) {
  const int w = S.cols, h = S.rows;
  const float* ps = S.ptr<float>();
  float* pacc = accum.ptr<float>();
  float* pw = wsum.ptr<float>();
  const Bounds b = bounds(w, h, r);
  // Completeness: source patch at p -> target patch at q = nnfST(p): T(q+o) <- S(p+o).
  if (wC > 0.f && !nnfST.empty()) {
    for (int y = b.ymin; y <= b.ymax; ++y)
      for (int x = b.xmin; x <= b.xmax; ++x) {
        const size_t i = size_t(y) * w + x;
        const int qx = nnfST.bx[i], qy = nnfST.by[i];
        for (int dy = -r; dy <= r; ++dy) {
          const float* src = ps + (size_t(y + dy) * w + (x - r)) * 3;
          float* dst = pacc + (size_t(qy + dy) * w + (qx - r)) * 3;
          float* dw = pw + size_t(qy + dy) * w + (qx - r);
          for (int dx = 0; dx <= 2 * r; ++dx) {
            dst[3 * dx] += wC * src[3 * dx];
            dst[3 * dx + 1] += wC * src[3 * dx + 1];
            dst[3 * dx + 2] += wC * src[3 * dx + 2];
            dw[dx] += wC;
          }
        }
      }
  }
  // Coherence: target patch at q -> source patch at p = nnfTS(q): T(q+o) <- S(p+o).
  if (wH > 0.f && !nnfTS.empty()) {
    for (int y = b.ymin; y <= b.ymax; ++y)
      for (int x = b.xmin; x <= b.xmax; ++x) {
        const size_t i = size_t(y) * w + x;
        const int px = nnfTS.bx[i], py = nnfTS.by[i];
        for (int dy = -r; dy <= r; ++dy) {
          const float* src = ps + (size_t(py + dy) * w + (px - r)) * 3;
          float* dst = pacc + (size_t(y + dy) * w + (x - r)) * 3;
          float* dw = pw + size_t(y + dy) * w + (x - r);
          for (int dx = 0; dx <= 2 * r; ++dx) {
            dst[3 * dx] += wH * src[3 * dx];
            dst[3 * dx + 1] += wH * src[3 * dx + 1];
            dst[3 * dx + 2] += wH * src[3 * dx + 2];
            dw[dx] += wH;
          }
        }
      }
  }
}
