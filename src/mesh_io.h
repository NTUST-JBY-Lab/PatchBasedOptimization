#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct Mesh {
  std::vector<std::array<float, 3>> vertices;
  std::vector<std::array<uint32_t, 3>> faces;
  std::vector<std::array<float, 3>> faceNormals;    // unit, from winding (v1-v0)x(v2-v0)
  std::vector<std::array<float, 3>> vertexNormals;  // unit, area weighted

  void computeNormals();
  void flipOrientation();  // flips all normals (not the winding)
};

// Loads .ply (ascii / binary, via happly) or .obj (via tinyobjloader). Polygons are fan-triangulated.
Mesh loadMesh(const std::string& path);

// Writes a PLY with per-vertex colours (r,g,b in [0,1]).
void writeColoredPly(const std::string& path, const Mesh& mesh, const std::vector<std::array<float, 3>>& colors);
