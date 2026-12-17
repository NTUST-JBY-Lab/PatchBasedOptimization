#include "mesh_io.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "happly.h"
#include "tiny_obj_loader.h"

namespace fs = std::filesystem;

static std::array<float, 3> sub(const std::array<float, 3>& a, const std::array<float, 3>& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
static std::array<float, 3> cross(const std::array<float, 3>& a, const std::array<float, 3>& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
static void normalize(std::array<float, 3>& a) {
  const float n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  if (n > 0) {
    a[0] /= n;
    a[1] /= n;
    a[2] /= n;
  }
}

void Mesh::computeNormals() {
  faceNormals.assign(faces.size(), {0, 0, 0});
  vertexNormals.assign(vertices.size(), {0, 0, 0});
  for (size_t f = 0; f < faces.size(); ++f) {
    const auto& F = faces[f];
    auto n = cross(sub(vertices[F[1]], vertices[F[0]]), sub(vertices[F[2]], vertices[F[0]]));  // |n| = 2*area
    for (int k = 0; k < 3; ++k)
      for (int c = 0; c < 3; ++c) vertexNormals[F[k]][c] += n[c];
    normalize(n);
    faceNormals[f] = n;
  }
  for (auto& n : vertexNormals) normalize(n);
}

void Mesh::flipOrientation() {
  for (auto& n : faceNormals)
    for (float& c : n) c = -c;
  for (auto& n : vertexNormals)
    for (float& c : n) c = -c;
}

static std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

static void addPolygon(Mesh& m, const std::vector<uint32_t>& poly) {
  for (size_t k = 1; k + 1 < poly.size(); ++k) {
    std::array<uint32_t, 3> f = {poly[0], poly[k], poly[k + 1]};
    if (f[0] == f[1] || f[1] == f[2] || f[0] == f[2]) continue;
    m.faces.push_back(f);
  }
}

Mesh loadMesh(const std::string& path) {
  Mesh m;
  const std::string ext = lower(fs::u8path(path).extension().u8string());
  if (ext == ".ply") {
    happly::PLYData ply(path);
    auto pos = ply.getVertexPositions();
    m.vertices.reserve(pos.size());
    for (const auto& p : pos) m.vertices.push_back({float(p[0]), float(p[1]), float(p[2])});
    auto faces = ply.getFaceIndices<size_t>();
    for (const auto& f : faces) {
      std::vector<uint32_t> poly(f.begin(), f.end());
      addPolygon(m, poly);
    }
  } else if (ext == ".obj") {
    tinyobj::ObjReaderConfig cfg;
    cfg.triangulate = false;  // we fan-triangulate ourselves
    cfg.vertex_color = false;
    cfg.mtl_search_path = "";  // materials are not needed
    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(path, cfg)) throw std::runtime_error("cannot read OBJ " + path + ": " + reader.Error());
    const auto& attrib = reader.GetAttrib();
    const size_t nv = attrib.vertices.size() / 3;
    m.vertices.resize(nv);
    for (size_t i = 0; i < nv; ++i)
      m.vertices[i] = {attrib.vertices[3 * i], attrib.vertices[3 * i + 1], attrib.vertices[3 * i + 2]};
    for (const auto& shape : reader.GetShapes()) {
      size_t off = 0;
      for (size_t f = 0; f < shape.mesh.num_face_vertices.size(); ++f) {
        const size_t n = shape.mesh.num_face_vertices[f];
        std::vector<uint32_t> poly(n);
        for (size_t k = 0; k < n; ++k) poly[k] = uint32_t(shape.mesh.indices[off + k].vertex_index);
        addPolygon(m, poly);
        off += n;
      }
    }
  } else {
    throw std::runtime_error("unsupported mesh format (use .ply or .obj): " + path);
  }
  for (const auto& f : m.faces)
    for (uint32_t idx : f)
      if (idx >= m.vertices.size()) throw std::runtime_error("face index out of range in " + path);
  if (m.faces.empty()) throw std::runtime_error("mesh has no faces: " + path);
  m.computeNormals();
  return m;
}

void writeColoredPly(const std::string& path, const Mesh& mesh, const std::vector<std::array<float, 3>>& colors) {
  happly::PLYData ply;
  std::vector<std::array<double, 3>> pos(mesh.vertices.size());
  for (size_t i = 0; i < pos.size(); ++i) pos[i] = {mesh.vertices[i][0], mesh.vertices[i][1], mesh.vertices[i][2]};
  ply.addVertexPositions(pos);
  std::vector<std::array<double, 3>> col(colors.size());
  for (size_t i = 0; i < col.size(); ++i)
    col[i] = {std::clamp(colors[i][0], 0.f, 1.f), std::clamp(colors[i][1], 0.f, 1.f), std::clamp(colors[i][2], 0.f, 1.f)};
  ply.addVertexColors(col);
  std::vector<std::vector<size_t>> faces(mesh.faces.size());
  for (size_t f = 0; f < faces.size(); ++f) faces[f] = {mesh.faces[f][0], mesh.faces[f][1], mesh.faces[f][2]};
  ply.addFaceIndices(faces);
  ply.write(path, happly::DataFormat::Binary);
}
