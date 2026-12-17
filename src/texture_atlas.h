#pragma once
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "camera.h"
#include "mesh_io.h"
#include "pbo.h"

struct BakeSource {
  const cv::Mat* image;  // CV_32FC3 (the aligned target T_i, or S_i for the baseline)
  const GeoMap* geo;     // depth map at the same resolution (for the depth test)
  Projector proj;
};

struct BakeParams {
  int textureSize = 4096;  // atlas resolution (one or more atlases of this size)
  int padding = 2;         // texels between charts
  bool vertexColors = false;
  VisParams vis;
};

// Builds a UV atlas with xatlas, fills every texel with the weighted average (w = cos^2/d^2) of all views that
// see the surface point, and writes <prefix>.obj, <prefix>.mtl, <prefix>_materialXXXX_map_Kd.png
// (and <prefix>_vertex_colors.ply if requested). The mesh normals must be oriented outwards (towards the cameras).
void bakeTexturedMesh(const Mesh& mesh, const std::vector<BakeSource>& sources, const BakeParams& params,
                      const std::string& outPrefix);

// Flips the mesh normals if most of the visible surface faces away from the cameras.
// Returns the fraction of sampled hits that faced the camera before flipping.
double orientMeshToCameras(Mesh& mesh, const std::vector<View>& views, const RayCaster& rc);
