#pragma once
// Per-pixel building blocks of the GPU version of the optimisation (Eq. 9 / Eq. 10).
// Plain C++ with no OpenCV / Eigen so that the same code is compiled by nvcc (CUDA kernels, pbo_cuda.cu)
// and by the host compiler (--device cuda-emulate, pbo_backend_emu.cpp, which runs exactly the same
// algorithm on the CPU so it can be checked without a GPU).
//
// Differences from the CPU path (patchmatch.cpp / pbo.cpp):
//  * PatchMatch is done in parallel "jump flooding" passes (every pixel reads the previous field and writes a new
//    one; propagation from the 4 neighbours at distance 2^k, k = passes-1 .. 0, plus the usual random search)
//    instead of sequential scanline sweeps.
//  * Completeness votes are scattered with atomic adds, coherence votes are gathered per pixel. Same sums,
//    different floating-point order.
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>

#ifdef __CUDACC__
#define PBO_HD __host__ __device__ __forceinline__
#else
#define PBO_HD inline
#endif

namespace pbok {

struct Proj {
  float P[12];  // K [R | t]
  float C[3];   // camera centre
  int w, h;
};

struct Vis {
  int occlusion;  // 0 = none, 1 = backface, 2 = depth
  float depthTol;
  float distRef;
};

// One view at the current pyramid level. Pointers are device pointers (CUDA) or host pointers (emulation).
struct ViewDev {
  int w, h;
  const float* S;  // 3 floats per pixel
  float* T;
  float* M;
  const float* X;      // surface point per pixel
  const float* N;      // normal per pixel
  const float* depth;  // camera z (0 = miss, -1 = masked)
  const int32_t* prim; // triangle id (-1 = no surface / masked)
  Proj proj;
  const int32_t* nb;   // neighbour view indices
  int nbCount;
};

struct Nnf {
  int32_t* bx;
  int32_t* by;
  float* d;
};

struct PmCfg {
  int w, h, r, win;  // image size, patch radius, search window half size (<= 0: unconstrained)
};

PBO_HD int imin(int a, int b) { return a < b ? a : b; }
PBO_HD int imax(int a, int b) { return a > b ? a : b; }
PBO_HD int iclamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

PBO_HD bool project(const Proj& p, const float* X, float& u, float& v, float& z) {
  z = p.P[8] * X[0] + p.P[9] * X[1] + p.P[10] * X[2] + p.P[11];
  if (z <= 1e-8f) return false;
  const float iz = 1.0f / z;
  u = (p.P[0] * X[0] + p.P[1] * X[1] + p.P[2] * X[2] + p.P[3]) * iz;
  v = (p.P[4] * X[0] + p.P[5] * X[1] + p.P[6] * X[2] + p.P[7]) * iz;
  return true;
}

// Same test as projectVisible() in pbo.cpp.
PBO_HD bool projectVisible(const ViewDev& o, const float* X, const float* N, const Vis& vp, float& u, float& v,
                           float& weight) {
  float z;
  if (!project(o.proj, X, u, v, z)) return false;
  if (u < 0.5f || v < 0.5f || u > o.proj.w - 0.5f || v > o.proj.h - 0.5f) return false;
  if (vp.occlusion != 2) {
    const int ix = imin(o.w - 1, int(u)), iy = imin(o.h - 1, int(v));
    if (o.depth[(size_t)iy * o.w + ix] < 0.f) return false;
  }
  const float dx = o.proj.C[0] - X[0], dy = o.proj.C[1] - X[1], dz = o.proj.C[2] - X[2];
  const float d2 = dx * dx + dy * dy + dz * dz;
  const float cosd = N[0] * dx + N[1] * dy + N[2] * dz;
  if (vp.occlusion != 0 && cosd <= 0.f) return false;
  if (vp.occlusion == 2) {
    const int x0 = int(floorf(u - 0.5f)), y0 = int(floorf(v - 0.5f));
    bool ok = false;
    for (int yy = y0; yy <= y0 + 1 && !ok; ++yy)
      for (int xx = x0; xx <= x0 + 1 && !ok; ++xx) {
        if (xx < 0 || yy < 0 || xx >= o.w || yy >= o.h) continue;
        const size_t k = (size_t)yy * o.w + xx;
        if (o.prim[k] < 0) continue;
        if (fabsf(o.depth[k] - z) <= vp.depthTol * z) ok = true;
      }
    if (!ok) return false;
  }
  const float cos2 = (cosd * cosd) / d2;
  weight = cos2 * (vp.distRef * vp.distRef) / d2;
  return weight > 0.f;
}

PBO_HD void sampleBilinear(const float* img, int w, int h, float u, float v, float out[3]) {
  const float px = u - 0.5f, py = v - 0.5f;
  int x0 = int(px), y0 = int(py);
  if (x0 >= w - 1) x0 = w - 2;
  if (y0 >= h - 1) y0 = h - 2;
  if (x0 < 0) x0 = 0;
  if (y0 < 0) y0 = 0;
  const float fx = px - x0, fy = py - y0;
  const float* r0 = img + ((size_t)y0 * w + x0) * 3;
  const float* r1 = img + ((size_t)(y0 + 1) * w + x0) * 3;
  for (int c = 0; c < 3; ++c)
    out[c] = (1 - fy) * ((1 - fx) * r0[c] + fx * r0[3 + c]) + fy * ((1 - fx) * r1[c] + fx * r1[3 + c]);
}

// ---- random numbers: stateless hash, so every pixel / pass gets its own stream ----
PBO_HD uint32_t hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}
PBO_HD uint32_t rnd(uint32_t seed, uint32_t a, uint32_t b) { return hash32(seed ^ hash32(a * 0x9E3779B9U + hash32(b))); }
PBO_HD int rndRange(uint32_t r, int lo, int hi) { return lo + int(r % uint32_t(hi - lo + 1)); }

// ---- PatchMatch ----
PBO_HD float patchDist(const float* A, const float* B, int w, int r, int ax, int ay, int bx, int by, float best) {
  const int rowLen = (2 * r + 1) * 3;
  float s = 0.f;
  for (int dy = -r; dy <= r; ++dy) {
    const float* pa = A + ((size_t)(ay + dy) * w + (ax - r)) * 3;
    const float* pb = B + ((size_t)(by + dy) * w + (bx - r)) * 3;
    for (int k = 0; k < rowLen; ++k) {
      const float d = pa[k] - pb[k];
      s += d * d;
    }
    if (s >= best) return s;
  }
  return s;
}

PBO_HD bool centreInside(const PmCfg& c, int x, int y) {
  return x >= c.r && x <= c.w - c.r - 1 && y >= c.r && y <= c.h - c.r - 1;
}

PBO_HD bool inWindow(const PmCfg& c, int cx, int cy, int px, int py) {
  if (!centreInside(c, cx, cy)) return false;
  if (c.win > 0 && (abs(cx - px) > c.win || abs(cy - py) > c.win)) return false;
  return true;
}

PBO_HD void clampCand(const PmCfg& c, int& x, int& y, int px, int py) {
  int xmin = c.r, xmax = c.w - c.r - 1, ymin = c.r, ymax = c.h - c.r - 1;
  if (c.win > 0) {
    xmin = imax(xmin, px - c.win);
    xmax = imin(xmax, px + c.win);
    ymin = imax(ymin, py - c.win);
    ymax = imin(ymax, py + c.win);
  }
  x = iclamp(x, xmin, xmax);
  y = iclamp(y, ymin, ymax);
}

// Recompute the distance of the current match (B changed since the last call).
PBO_HD void pmEval(const float* A, const float* B, Nnf n, const PmCfg& c, int x, int y) {
  if (!centreInside(c, x, y)) return;
  const size_t i = (size_t)y * c.w + x;
  n.d[i] = patchDist(A, B, c.w, c.r, x, y, n.bx[i], n.by[i], FLT_MAX);
}

// One parallel pass: reads `in`, writes `out` (never the same buffer).
PBO_HD void pmPass(const float* A, const float* B, Nnf in, Nnf out, const PmCfg& c, int step, uint32_t seed, int x,
                   int y) {
  if (!centreInside(c, x, y)) return;
  const size_t i = (size_t)y * c.w + x;
  int bestx = in.bx[i], besty = in.by[i];
  float bestd = in.d[i];
  const int ox[4] = {-1, 1, 0, 0}, oy[4] = {0, 0, -1, 1};
  for (int k = 0; k < 4; ++k) {
    const int nx = x + ox[k] * step, ny = y + oy[k] * step;
    if (!centreInside(c, nx, ny)) continue;
    const size_t j = (size_t)ny * c.w + nx;
    const int cx = in.bx[j] - ox[k] * step, cy = in.by[j] - oy[k] * step;
    if (!inWindow(c, cx, cy, x, y) || (cx == bestx && cy == besty)) continue;
    const float d = patchDist(A, B, c.w, c.r, x, y, cx, cy, bestd);
    if (d < bestd) {
      bestd = d;
      bestx = cx;
      besty = cy;
    }
  }
  const int maxRadius = c.win > 0 ? c.win : imax(c.w, c.h);
  uint32_t k = 0;
  for (int rad = maxRadius; rad >= 1; rad /= 2, ++k) {
    int cx = bestx + rndRange(rnd(seed, uint32_t(i), 2 * k), -rad, rad);
    int cy = besty + rndRange(rnd(seed, uint32_t(i), 2 * k + 1), -rad, rad);
    clampCand(c, cx, cy, x, y);
    if (!inWindow(c, cx, cy, x, y) || (cx == bestx && cy == besty)) continue;
    const float d = patchDist(A, B, c.w, c.r, x, y, cx, cy, bestd);
    if (d < bestd) {
      bestd = d;
      bestx = cx;
      besty = cy;
    }
  }
  out.bx[i] = bestx;
  out.by[i] = besty;
  out.d[i] = bestd;
}

// ---- bidirectional-similarity voting ----
PBO_HD void addF(float* p, float v) {
#ifdef __CUDA_ARCH__
  atomicAdd(p, v);
#else
  *p += v;  // emulation: one thread per view, no races
#endif
}

// Completeness: source patch centred at (x, y) votes S into the matched target patch (scatter).
PBO_HD void voteCompleteness(const float* S, Nnf st, const PmCfg& c, float wC, float* acc, float* ws, int x, int y) {
  if (!centreInside(c, x, y)) return;
  const size_t i = (size_t)y * c.w + x;
  const int qx = st.bx[i], qy = st.by[i], r = c.r;
  for (int dy = -r; dy <= r; ++dy)
    for (int dx = -r; dx <= r; ++dx) {
      const float* src = S + ((size_t)(y + dy) * c.w + (x + dx)) * 3;
      const size_t t = (size_t)(qy + dy) * c.w + (qx + dx);
      addF(acc + 3 * t, wC * src[0]);
      addF(acc + 3 * t + 1, wC * src[1]);
      addF(acc + 3 * t + 2, wC * src[2]);
      addF(ws + t, wC);
    }
}

// Coherence: pixel (x, y) of T collects S from the matches of all target patches that cover it (gather).
// Must not run concurrently with voteCompleteness on the same buffers.
PBO_HD void voteCoherence(const float* S, Nnf ts, const PmCfg& c, float wH, float* acc, float* ws, int x, int y) {
  if (x >= c.w || y >= c.h) return;
  const int r = c.r;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, sw = 0.f;
  for (int oy = -r; oy <= r; ++oy)
    for (int ox = -r; ox <= r; ++ox) {
      const int qx = x - ox, qy = y - oy;  // centre of a target patch covering (x, y)
      if (!centreInside(c, qx, qy)) continue;
      const size_t q = (size_t)qy * c.w + qx;
      const float* src = S + ((size_t)(ts.by[q] + oy) * c.w + (ts.bx[q] + ox)) * 3;
      s0 += src[0];
      s1 += src[1];
      s2 += src[2];
      sw += 1.f;
    }
  const size_t t = (size_t)y * c.w + x;
  acc[3 * t] += wH * s0;
  acc[3 * t + 1] += wH * s1;
  acc[3 * t + 2] += wH * s2;
  ws[t] += wH * sw;
}

// Consistency term of Eq. 9 and the division: writes T_i.
PBO_HD void finalizeT(const ViewDev* views, int i, const Vis& vis, float lambda, const float* acc, const float* ws,
                      int x, int y) {
  const ViewDev& s = views[i];
  if (x >= s.w || y >= s.h) return;
  const size_t idx = (size_t)y * s.w + x;
  float a0 = acc[3 * idx], a1 = acc[3 * idx + 1], a2 = acc[3 * idx + 2], wsum = ws[idx];
  if (s.prim[idx] >= 0) {
    const float* X = s.X + 3 * idx;
    const float* N = s.N + 3 * idx;
    float u, v, wi;
    if (projectVisible(s, X, N, vis, u, v, wi)) {
      float sum[3] = {s.M[3 * idx], s.M[3 * idx + 1], s.M[3 * idx + 2]};
      int cnt = 1;
      for (int n = 0; n < s.nbCount; ++n) {
        const ViewDev& o = views[s.nb[n]];
        float uj, vj, wj;
        if (!projectVisible(o, X, N, vis, uj, vj, wj)) continue;
        float c[3];
        sampleBilinear(o.M, o.w, o.h, uj, vj, c);
        sum[0] += c[0];
        sum[1] += c[1];
        sum[2] += c[2];
        ++cnt;
      }
      const float a = lambda * wi;
      a0 += a * sum[0] / cnt;
      a1 += a * sum[1] / cnt;
      a2 += a * sum[2] / cnt;
      wsum += a;
    }
  }
  if (wsum <= 0.f) return;
  const float inv = 1.f / wsum;
  s.T[3 * idx] = a0 * inv;
  s.T[3 * idx + 1] = a1 * inv;
  s.T[3 * idx + 2] = a2 * inv;
}

// Eq. 10: M_i = weighted average of the T_j that see the surface point of pixel (x, y). Writes M_i.
PBO_HD void reconstructM(const ViewDev* views, int i, const Vis& vis, int x, int y) {
  const ViewDev& s = views[i];
  if (x >= s.w || y >= s.h) return;
  const size_t idx = (size_t)y * s.w + x;
  float acc[3] = {0.f, 0.f, 0.f}, wsum = 0.f;
  if (s.prim[idx] >= 0) {
    const float* X = s.X + 3 * idx;
    const float* N = s.N + 3 * idx;
    float u, v, w;
    if (projectVisible(s, X, N, vis, u, v, w)) {
      for (int k = 0; k < 3; ++k) acc[k] += w * s.T[3 * idx + k];
      wsum += w;
    }
    for (int n = 0; n < s.nbCount; ++n) {
      const ViewDev& o = views[s.nb[n]];
      if (!projectVisible(o, X, N, vis, u, v, w)) continue;
      float c[3];
      sampleBilinear(o.T, o.w, o.h, u, v, c);
      for (int k = 0; k < 3; ++k) acc[k] += w * c[k];
      wsum += w;
    }
  }
  if (wsum > 0.f) {
    for (int k = 0; k < 3; ++k) s.M[3 * idx + k] = acc[k] / wsum;
  } else {
    for (int k = 0; k < 3; ++k) s.M[3 * idx + k] = s.T[3 * idx + k];
  }
}

}  // namespace pbok
