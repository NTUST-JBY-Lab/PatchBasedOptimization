#include "raycast.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

RayCaster::RayCaster(const Mesh& mesh) : mesh_(mesh) {
  device_ = rtcNewDevice(nullptr);
  if (!device_) throw std::runtime_error("cannot create Embree device");
  scene_ = rtcNewScene(device_);
  RTCGeometry geom = rtcNewGeometry(device_, RTC_GEOMETRY_TYPE_TRIANGLE);
  float* vb = static_cast<float*>(
      rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 3 * sizeof(float), mesh.vertices.size()));
  for (size_t i = 0; i < mesh.vertices.size(); ++i) std::memcpy(vb + 3 * i, mesh.vertices[i].data(), 3 * sizeof(float));
  unsigned* ib = static_cast<unsigned*>(
      rtcSetNewGeometryBuffer(geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 3 * sizeof(unsigned), mesh.faces.size()));
  for (size_t i = 0; i < mesh.faces.size(); ++i) {
    ib[3 * i] = mesh.faces[i][0];
    ib[3 * i + 1] = mesh.faces[i][1];
    ib[3 * i + 2] = mesh.faces[i][2];
  }
  rtcCommitGeometry(geom);
  rtcAttachGeometry(scene_, geom);
  rtcReleaseGeometry(geom);
  rtcSetSceneBuildQuality(scene_, RTC_BUILD_QUALITY_HIGH);
  rtcCommitScene(scene_);
}

RayCaster::~RayCaster() {
  if (scene_) rtcReleaseScene(scene_);
  if (device_) rtcReleaseDevice(device_);
}

bool RayCaster::intersect(const float org[3], const float dir[3], float tnear, float& t, int& prim, float& bu,
                          float& bv) const {
  RTCRayHit rh;
  rh.ray.org_x = org[0];
  rh.ray.org_y = org[1];
  rh.ray.org_z = org[2];
  rh.ray.dir_x = dir[0];
  rh.ray.dir_y = dir[1];
  rh.ray.dir_z = dir[2];
  rh.ray.tnear = tnear;
  rh.ray.tfar = std::numeric_limits<float>::infinity();
  rh.ray.mask = 0xFFFFFFFFu;
  rh.ray.flags = 0;
  rh.ray.time = 0;
  rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
  rh.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
  rtcIntersect1(scene_, &rh);
  if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID) return false;
  t = rh.ray.tfar;
  prim = int(rh.hit.primID);
  bu = rh.hit.u;
  bv = rh.hit.v;
  return true;
}

GeoMap RayCaster::render(const View& v, int w, int h) const {
  GeoMap g;
  g.w = w;
  g.h = h;
  const size_t n = size_t(w) * h;
  g.X.assign(3 * n, 0.f);
  g.N.assign(3 * n, 0.f);
  g.depth.assign(n, 0.f);
  g.prim.assign(n, -1);
  const Intrinsics K = v.intrinsics(w, h);
  const Eigen::Vector3d C = v.center();
  const float org[3] = {float(C.x()), float(C.y()), float(C.z())};
#pragma omp parallel for schedule(dynamic, 4)
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      // Direction with camera z = 1, so the ray parameter t equals the camera depth.
      const Eigen::Vector3d d = v.rayDir(K, x + 0.5, y + 0.5);
      const float dir[3] = {float(d.x()), float(d.y()), float(d.z())};
      float t, bu, bv;
      int prim;
      if (!intersect(org, dir, 0.f, t, prim, bu, bv)) continue;
      const size_t idx = size_t(y) * w + x;
      float* X = &g.X[3 * idx];
      for (int c = 0; c < 3; ++c) X[c] = org[c] + t * dir[c];
      const auto& F = mesh_.faces[prim];
      const auto& n0 = mesh_.vertexNormals[F[0]];
      const auto& n1 = mesh_.vertexNormals[F[1]];
      const auto& n2 = mesh_.vertexNormals[F[2]];
      float N[3];
      for (int c = 0; c < 3; ++c) N[c] = (1.f - bu - bv) * n0[c] + bu * n1[c] + bv * n2[c];
      float len = std::sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
      const auto& fn = mesh_.faceNormals[prim];
      if (len < 1e-6f) {
        N[0] = fn[0];
        N[1] = fn[1];
        N[2] = fn[2];
        len = 1.f;
      }
      // Orientation-agnostic: the side of the surface this camera sees is decided by the face normal.
      const float toCam[3] = {org[0] - X[0], org[1] - X[1], org[2] - X[2]};
      const float side = (fn[0] * toCam[0] + fn[1] * toCam[1] + fn[2] * toCam[2]) >= 0.f ? 1.f : -1.f;
      for (int c = 0; c < 3; ++c) g.N[3 * idx + c] = side * N[c] / len;
      g.depth[idx] = t;
      g.prim[idx] = prim;
    }
  }
  return g;
}
