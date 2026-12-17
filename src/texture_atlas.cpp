#include "texture_atlas.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "xatlas.h"

namespace fs = std::filesystem;

double orientMeshToCameras(Mesh& mesh, const std::vector<View>& views, const RayCaster& rc) {
  size_t facing = 0, total = 0;
  for (const auto& v : views) {
    const int w = 96, h = std::max(8, int(std::lround(96.0 * v.image.rows / v.image.cols)));
    GeoMap g = rc.render(v, w, h);
    const Eigen::Vector3d C = v.center();
    for (size_t idx = 0; idx < size_t(w) * h; ++idx) {
      if (g.prim[idx] < 0) continue;
      const auto& fn = mesh.faceNormals[g.prim[idx]];
      const float* X = &g.X[3 * idx];
      const double d = fn[0] * (C.x() - X[0]) + fn[1] * (C.y() - X[1]) + fn[2] * (C.z() - X[2]);
      facing += d > 0 ? 1 : 0;
      ++total;
    }
  }
  const double frac = total ? double(facing) / total : 1.0;
  if (frac < 0.5) mesh.flipOrientation();
  return frac;
}

namespace {

// Weighted colour of a surface point over all sources. Returns false if no view sees it.
bool shadePoint(const std::vector<BakeSource>& src, const float X[3], const float N[3], const VisParams& vp,
                float out[3]) {
  float acc[3] = {0, 0, 0}, ws = 0;
  for (const auto& s : src) {
    float u, v, w;
    if (!projectVisible(s.proj, *s.geo, X, N, vp, u, v, w)) continue;
    float c[3];
    sampleBilinear(*s.image, u, v, c);
    for (int k = 0; k < 3; ++k) acc[k] += w * c[k];
    ws += w;
  }
  if (ws <= 0) return false;
  for (int k = 0; k < 3; ++k) out[k] = acc[k] / ws;
  return true;
}

// Push-pull hole filling: fills every texel with mask == 0 from its surroundings.
void pushPullFill(cv::Mat& img /*CV_32FC3*/, const cv::Mat& mask /*CV_32F 0/1*/) {
  cv::Mat m3;
  cv::merge(std::vector<cv::Mat>{mask, mask, mask}, m3);
  std::vector<cv::Mat> colors{img.mul(m3)}, weights{mask.clone()};
  while (colors.back().cols > 1 || colors.back().rows > 1) {
    cv::Mat c, w;
    const cv::Size sz((colors.back().cols + 1) / 2, (colors.back().rows + 1) / 2);
    cv::resize(colors.back(), c, sz, 0, 0, cv::INTER_AREA);
    cv::resize(weights.back(), w, sz, 0, 0, cv::INTER_AREA);
    colors.push_back(c);
    weights.push_back(w);
  }
  // Pull back up: at each level, holes take the normalised colour of the coarser level.
  cv::Mat filled;  // normalised colours at current level
  for (int l = int(colors.size()) - 1; l >= 0; --l) {
    cv::Mat c = colors[l], w = weights[l];
    cv::Mat norm(c.size(), CV_32FC3);
    for (int y = 0; y < c.rows; ++y)
      for (int x = 0; x < c.cols; ++x) {
        const float ww = w.at<float>(y, x);
        cv::Vec3f v = c.at<cv::Vec3f>(y, x);
        if (ww > 1e-6f) v /= ww;
        else v = cv::Vec3f(0.5f, 0.5f, 0.5f);
        norm.at<cv::Vec3f>(y, x) = v;
      }
    if (!filled.empty()) {
      cv::Mat up;
      cv::resize(filled, up, c.size(), 0, 0, cv::INTER_LINEAR);
      for (int y = 0; y < c.rows; ++y)
        for (int x = 0; x < c.cols; ++x) {
          const float ww = std::min(1.f, w.at<float>(y, x));
          norm.at<cv::Vec3f>(y, x) = ww * norm.at<cv::Vec3f>(y, x) + (1 - ww) * up.at<cv::Vec3f>(y, x);
        }
    }
    filled = norm;
  }
  // Keep original texels where known.
  for (int y = 0; y < img.rows; ++y)
    for (int x = 0; x < img.cols; ++x)
      if (mask.at<float>(y, x) <= 0.f) img.at<cv::Vec3f>(y, x) = filled.at<cv::Vec3f>(y, x);
}

}  // namespace

void bakeTexturedMesh(const Mesh& mesh, const std::vector<BakeSource>& sources, const BakeParams& params,
                      const std::string& outPrefix) {
  using clk = std::chrono::steady_clock;
  auto t0 = clk::now();
  const fs::path prefix = fs::u8path(outPrefix);
  if (prefix.has_parent_path()) fs::create_directories(prefix.parent_path());
  const std::string base = prefix.filename().u8string();

  // ---- UV atlas (xatlas) ----
  xatlas::Atlas* atlas = xatlas::Create();
  xatlas::MeshDecl md;
  md.vertexPositionData = mesh.vertices.data();
  md.vertexCount = uint32_t(mesh.vertices.size());
  md.vertexPositionStride = sizeof(float) * 3;
  md.indexData = mesh.faces.data();
  md.indexCount = uint32_t(mesh.faces.size() * 3);
  md.indexFormat = xatlas::IndexFormat::UInt32;
  const xatlas::AddMeshError err = xatlas::AddMesh(atlas, md);
  if (err != xatlas::AddMeshError::Success) {
    xatlas::Destroy(atlas);
    throw std::runtime_error(std::string("xatlas AddMesh failed: ") + xatlas::StringForEnum(err));
  }
  xatlas::ChartOptions co;
  xatlas::PackOptions po;
  po.resolution = uint32_t(params.textureSize);
  po.padding = uint32_t(params.padding);
  po.bilinear = true;
  xatlas::Generate(atlas, co, po);
  const int W = int(atlas->width), H = int(atlas->height), nAtlas = int(atlas->atlasCount);
  const xatlas::Mesh& am = atlas->meshes[0];
  std::cout << "  UV atlas: " << atlas->chartCount << " charts, " << nAtlas << " texture(s) of " << W << "x" << H
            << " (" << std::chrono::duration<double>(clk::now() - t0).count() << " s)" << std::endl;
  t0 = clk::now();

  // ---- rasterise triangles in texture space: texel -> (face, barycentrics) ----
  const size_t texels = size_t(W) * H;
  std::vector<std::vector<int32_t>> texFace(nAtlas, std::vector<int32_t>(texels, -1));
  std::vector<std::vector<float>> texBary(nAtlas, std::vector<float>(2 * texels, 0.f));
  const uint32_t nTri = am.indexCount / 3;
  for (uint32_t t = 0; t < nTri; ++t) {
    const xatlas::Vertex& a = am.vertexArray[am.indexArray[3 * t]];
    const xatlas::Vertex& b = am.vertexArray[am.indexArray[3 * t + 1]];
    const xatlas::Vertex& c = am.vertexArray[am.indexArray[3 * t + 2]];
    if (a.atlasIndex < 0) continue;
    const int ai = a.atlasIndex;
    const float x0 = a.uv[0], y0 = a.uv[1], x1 = b.uv[0], y1 = b.uv[1], x2 = c.uv[0], y2 = c.uv[1];
    const float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if (std::abs(area) < 1e-12f) continue;
    const int minx = std::max(0, int(std::floor(std::min({x0, x1, x2}) - 1)));
    const int maxx = std::min(W - 1, int(std::ceil(std::max({x0, x1, x2}) + 1)));
    const int miny = std::max(0, int(std::floor(std::min({y0, y1, y2}) - 1)));
    const int maxy = std::min(H - 1, int(std::ceil(std::max({y0, y1, y2}) + 1)));
    // xatlas face index t corresponds to input face t (same order).
    for (int y = miny; y <= maxy; ++y)
      for (int x = minx; x <= maxx; ++x) {
        const float px = x + 0.5f, py = y + 0.5f;
        const float l1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / area;
        const float l2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / area;
        const float l0 = 1.f - l1 - l2;
        const float eps = -1e-4f;
        if (l0 < eps || l1 < eps || l2 < eps) continue;
        const size_t k = size_t(y) * W + x;
        texFace[ai][k] = int32_t(t);
        texBary[ai][2 * k] = l1;
        texBary[ai][2 * k + 1] = l2;
      }
  }

  // ---- shade texels ----
  size_t covered = 0, unseen = 0;
  for (int ai = 0; ai < nAtlas; ++ai) {
    cv::Mat tex(H, W, CV_32FC3, cv::Scalar::all(0)), mask(H, W, CV_32F, cv::Scalar(0));
    size_t cov = 0, uns = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : cov, uns)
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const size_t k = size_t(y) * W + x;
        const int t = texFace[ai][k];
        if (t < 0) continue;
        ++cov;
        // Vertices of the original face (xref) so we use the original positions and normals.
        const uint32_t ia = am.vertexArray[am.indexArray[3 * t]].xref;
        const uint32_t ib = am.vertexArray[am.indexArray[3 * t + 1]].xref;
        const uint32_t ic = am.vertexArray[am.indexArray[3 * t + 2]].xref;
        const float l1 = texBary[ai][2 * k], l2 = texBary[ai][2 * k + 1], l0 = 1.f - l1 - l2;
        float X[3], N[3];
        for (int d = 0; d < 3; ++d) {
          X[d] = l0 * mesh.vertices[ia][d] + l1 * mesh.vertices[ib][d] + l2 * mesh.vertices[ic][d];
          N[d] = l0 * mesh.vertexNormals[ia][d] + l1 * mesh.vertexNormals[ib][d] + l2 * mesh.vertexNormals[ic][d];
        }
        const float len = std::sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
        if (len > 1e-6f)
          for (float& v : N) v /= len;
        float c[3];
        if (shadePoint(sources, X, N, params.vis, c)) {
          tex.at<cv::Vec3f>(y, x) = cv::Vec3f(c[0], c[1], c[2]);
          mask.at<float>(y, x) = 1.f;
        } else {
          ++uns;
        }
      }
    }
    covered += cov;
    unseen += uns;
    pushPullFill(tex, mask);
    cv::Mat u8;
    tex.convertTo(u8, CV_8UC3, 255.0);
    char name[64];
    std::snprintf(name, sizeof(name), "_material%04d_map_Kd.png", ai);
    const fs::path texPath = prefix.parent_path() / fs::u8path(base + name);
    if (!cv::imwrite(texPath.u8string(), u8)) throw std::runtime_error("cannot write " + texPath.u8string());
  }
  std::cout << "  baked " << covered << " texels, " << unseen << " not seen by any view ("
            << std::chrono::duration<double>(clk::now() - t0).count() << " s)" << std::endl;

  // ---- OBJ + MTL ----
  {
    std::ofstream mtl(prefix.parent_path() / fs::u8path(base + ".mtl"));
    for (int ai = 0; ai < nAtlas; ++ai) {
      char mname[32], tname[64];
      std::snprintf(mname, sizeof(mname), "material%04d", ai);
      std::snprintf(tname, sizeof(tname), "_material%04d_map_Kd.png", ai);
      mtl << "newmtl " << mname << "\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.0 0.0 0.0\nd 1.0\nillum 1\nmap_Kd " << base
          << tname << "\n\n";
    }
  }
  {
    std::ofstream obj(prefix.parent_path() / fs::u8path(base + ".obj"));
    obj << "# textured with Patch-Based Optimization (Bi et al. 2017)\nmtllib " << base << ".mtl\n";
    char buf[128];
    for (const auto& v : mesh.vertices) {
      std::snprintf(buf, sizeof(buf), "v %.7g %.7g %.7g\n", v[0], v[1], v[2]);
      obj << buf;
    }
    for (uint32_t i = 0; i < am.vertexCount; ++i) {
      const auto& v = am.vertexArray[i];
      std::snprintf(buf, sizeof(buf), "vt %.7g %.7g\n", v.uv[0] / W, 1.0 - v.uv[1] / H);
      obj << buf;
    }
    for (const auto& n : mesh.vertexNormals) {
      std::snprintf(buf, sizeof(buf), "vn %.5g %.5g %.5g\n", n[0], n[1], n[2]);
      obj << buf;
    }
    for (int ai = -1; ai < nAtlas; ++ai) {
      bool header = false;
      for (uint32_t t = 0; t < nTri; ++t) {
        const uint32_t i0 = am.indexArray[3 * t], i1 = am.indexArray[3 * t + 1], i2 = am.indexArray[3 * t + 2];
        if (am.vertexArray[i0].atlasIndex != ai) continue;
        if (!header) {
          if (ai >= 0) {
            std::snprintf(buf, sizeof(buf), "usemtl material%04d\n", ai);
            obj << buf;
          }
          header = true;
        }
        const uint32_t v0 = am.vertexArray[i0].xref + 1, v1 = am.vertexArray[i1].xref + 1,
                       v2 = am.vertexArray[i2].xref + 1;
        std::snprintf(buf, sizeof(buf), "f %u/%u/%u %u/%u/%u %u/%u/%u\n", v0, i0 + 1, v0, v1, i1 + 1, v1, v2, i2 + 1,
                      v2);
        obj << buf;
      }
    }
  }

  // ---- optional per-vertex colours (the paper's own output format) ----
  if (params.vertexColors) {
    std::vector<std::array<float, 3>> colors(mesh.vertices.size(), {0.5f, 0.5f, 0.5f});
#pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < int(mesh.vertices.size()); ++i) {
      float c[3];
      if (shadePoint(sources, mesh.vertices[i].data(), mesh.vertexNormals[i].data(), params.vis, c))
        colors[i] = {c[2], c[1], c[0]};  // BGR -> RGB
    }
    writeColoredPly((prefix.parent_path() / fs::u8path(base + "_vertex_colors.ply")).u8string(), mesh, colors);
  }
  xatlas::Destroy(atlas);
}
