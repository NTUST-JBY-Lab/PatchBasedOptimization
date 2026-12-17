#pragma once
#include <cstdint>
#include <vector>

#include <embree4/rtcore.h>

#include "camera.h"
#include "mesh_io.h"

// Per-pixel geometry of one view at one resolution (G_i in the paper).
struct GeoMap {
  int w = 0, h = 0;
  std::vector<float> X;        // 3 floats per pixel: world position
  std::vector<float> N;        // 3 floats per pixel: interpolated normal, flipped to face this camera
  std::vector<float> depth;    // camera z (0 = no hit, -1 = pixel masked out in the photo)
  std::vector<int32_t> prim;   // triangle id (-1 = no hit, or the image pixel is invalid)
  inline bool valid(int idx) const { return prim[idx] >= 0; }
};

class RayCaster {
 public:
  explicit RayCaster(const Mesh& mesh);
  ~RayCaster();
  RayCaster(const RayCaster&) = delete;
  RayCaster& operator=(const RayCaster&) = delete;

  // Casts one ray through every pixel centre of view v at resolution w x h.
  GeoMap render(const View& v, int w, int h) const;
  // First hit along a ray. Returns false if nothing was hit.
  bool intersect(const float org[3], const float dir[3], float tnear, float& t, int& prim, float& bu, float& bv) const;

 private:
  const Mesh& mesh_;
  RTCDevice device_ = nullptr;
  RTCScene scene_ = nullptr;
};
