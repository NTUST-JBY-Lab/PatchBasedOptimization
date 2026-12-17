// pbo_texture: texture a mesh from calibrated photos with
// "Patch-Based Optimization for Image-Based Texture Mapping" (Bi, Kalantari, Ramamoorthi, SIGGRAPH 2017).
//
//   pbo_texture <scene folder> <in mesh> <out prefix> [options]
//
// <scene folder>: <stem>.cam + <stem>.<image ext> pairs (MVS-Texturing convention)
// <in mesh>     : .ply or .obj
// <out prefix>  : writes <prefix>.obj, <prefix>.mtl and <prefix>_material0000_map_Kd.png (...)
#include <chrono>
#include <iostream>
#include <map>
#include <string>

#include <CLI/CLI.hpp>
#include <opencv2/core.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "camera.h"
#include "mesh_io.h"
#include "pbo.h"
#include "raycast.h"
#include "texture_atlas.h"

int main(int argc, char** argv) {
  CLI::App app{"Patch-based optimization texture mapping (Bi et al. 2017)"};
  std::string sceneDir, meshPath, outPrefix;
  app.add_option("scene", sceneDir, "Folder with <name>.cam + <name>.<image> pairs")->required();
  app.add_option("mesh", meshPath, "Input mesh (.ply or .obj)")->required();
  app.add_option("out_prefix", outPrefix, "Output prefix (writes <prefix>.obj/.mtl and textures)")->required();

  PboParams p;
  BakeParams bp;
  std::string occlusion = "depth";
  int maxImageSize = 0, threads = 0;
  bool baseline = false, keepBlack = false;
  float distRef = 0.f;
  const std::map<std::string, Occlusion> occMap{
      {"depth", Occlusion::Depth}, {"backface", Occlusion::Backface}, {"none", Occlusion::None}};

  app.add_option("--occlusion", occlusion,
                 "Occlusion handling when a surface point is reprojected into other views: "
                 "depth = back-face + z-buffer test (default), backface = only back-face culling, none = no test")
      ->check(CLI::IsMember({"depth", "backface", "none"}));
  app.add_option("--depth-tolerance", p.vis.depthTolerance, "Relative depth tolerance of the z-buffer test")
      ->capture_default_str();
  app.add_option("--max-image-size", maxImageSize, "Downscale images so that max(w,h) <= this (0 = keep)")
      ->capture_default_str();
  app.add_option("--scales", p.scales, "Pyramid levels")->capture_default_str();
  app.add_option("--coarsest", p.coarsestSize, "Short side of the coarsest level in pixels")->capture_default_str();
  app.add_option("--iters", p.itersCoarsest, "Iterations at the coarsest level")->capture_default_str();
  app.add_option("--iters-step", p.itersStep, "Fewer iterations per finer level")->capture_default_str();
  app.add_option("--patch-size", p.patchSize, "Patch width (odd)")->capture_default_str();
  app.add_option("--alpha", p.alpha, "Weight of the coherence (S->T) term")->capture_default_str();
  app.add_option("--lambda", p.lambda, "Weight of the photometric consistency term")->capture_default_str();
  app.add_option("--search-window", p.searchWindow, "PatchMatch window side as a fraction of sqrt(w*h)")
      ->capture_default_str();
  app.add_option("--pm-iters", p.pmIterations, "PatchMatch sweeps per iteration (--device cpu)")->capture_default_str();
  std::string device = "auto";
  app.add_option("--device", device,
                 "Where the optimisation runs: auto = CUDA GPU if available, else CPU; cpu; cuda; "
                 "cuda-emulate = the GPU algorithm on the CPU (for testing)")
      ->check(CLI::IsMember({"auto", "cpu", "cuda", "cuda-emulate"}))
      ->capture_default_str();
  app.add_option("--gpu-pm-passes", p.gpuPmPasses,
                 "GPU PatchMatch: parallel propagation passes per iteration (steps 2^(n-1) ... 1)")
      ->capture_default_str();
  app.add_option("--neighbors", p.neighbors,
                 "Use only the K views with most overlap for consistency (0 = all views)")->capture_default_str();
  app.add_option("--weight-distance-ref", distRef,
                 "Distance unit for w = cos^2/d^2 (0 = median camera-surface distance)")->capture_default_str();
  app.add_option("--texture-size", bp.textureSize, "Texture atlas resolution")->capture_default_str();
  app.add_flag("--baseline", baseline, "Skip the optimisation (plain weighted blending of the photos)");
  app.add_flag("--keep-black-border", keepBlack,
               "Use pure-black border regions of the photos as colour (by default they are treated as padding)");
  app.add_flag("--vertex-colors", bp.vertexColors, "Also write <prefix>_vertex_colors.ply");
  app.add_option("--debug-dir", p.debugDir, "Write per-view S/T/M images of the finest level here");
  app.add_option("--threads", threads, "OpenMP threads (0 = all)");
  app.add_option("--seed", p.seed, "Random seed")->capture_default_str();
  CLI11_PARSE(app, argc, argv);

  if (p.patchSize < 3 || p.patchSize % 2 == 0) {
    std::cerr << "--patch-size must be odd and >= 3\n";
    return 2;
  }
#ifdef _OPENMP
  if (threads > 0) omp_set_num_threads(threads);
#endif
  cv::setNumThreads(1);  // we parallelise ourselves
  p.vis.occlusion = occMap.at(occlusion);
  p.vis.distRef = distRef;
  p.optimize = !baseline;
  p.device = device == "cpu" ? Device::Cpu
             : device == "cuda" ? Device::Cuda
             : device == "cuda-emulate" ? Device::CudaEmulate
                                        : Device::Auto;

  using clk = std::chrono::steady_clock;
  const auto tStart = clk::now();
  auto lap = [&](const char* what, clk::time_point& t) {
    const auto now = clk::now();
    std::cout << what << ": " << std::chrono::duration<double>(now - t).count() << " s" << std::endl;
    t = now;
  };
  try {
    auto t = clk::now();
    std::cout << "Loading scene " << sceneDir << std::endl;
    std::vector<View> views = loadScene(sceneDir, maxImageSize, !keepBlack);
    std::cout << "  " << views.size() << " views" << std::endl;
    Mesh mesh = loadMesh(meshPath);
    std::cout << "  mesh: " << mesh.vertices.size() << " vertices, " << mesh.faces.size() << " triangles" << std::endl;
    lap("load", t);

    RayCaster rc(mesh);
    const double facing = orientMeshToCameras(mesh, views, rc);
    std::cout << "  " << int(facing * 100 + 0.5) << "% of visible faces point to the camera"
              << (facing < 0.5 ? " -> normals flipped" : "") << std::endl;
    lap("ray tracer setup", t);

    std::cout << (baseline ? "Baseline (no optimisation)" : "Patch-based optimisation") << ", occlusion = "
              << occlusion << std::endl;
    PatchBasedOptimizer opt(views, rc, p);
    if (!baseline) std::cout << "  device: " << opt.deviceName() << std::endl;
    opt.run();
    lap("optimisation", t);

    std::cout << "Baking texture" << std::endl;
    bp.vis = opt.visParams();
    std::vector<BakeSource> sources;
    for (const auto& s : opt.states()) sources.push_back({&s.T, &s.geo, s.proj});
    bakeTexturedMesh(mesh, sources, bp, outPrefix);
    lap("texture", t);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  }
  std::cout << "total: " << std::chrono::duration<double>(clk::now() - tStart).count() << " s" << std::endl;
  return 0;
}
