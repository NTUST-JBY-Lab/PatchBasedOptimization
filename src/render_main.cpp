// pbo_render: renders a textured OBJ from the cameras of a scene folder and compares it with the photos.
//
//   pbo_render <textured.obj> <scene folder> <out dir> [--max-image-size N] [--views a,b,...]
//
// For every view it writes <out dir>/<name>_render.png (the textured mesh seen from that camera) and
// <out dir>/<name>_compare.png (photo | render | |difference| x4), and prints the PSNR over the pixels
// covered by the mesh (and valid in the photo). Used to evaluate texture quality, e.g. after perturbing the cameras.
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <set>
#include <string>

#include <CLI/CLI.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <tiny_obj_loader.h>

#include "camera.h"
#include "mesh_io.h"
#include "pbo.h"
#include "raycast.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  CLI::App app{"Render a textured OBJ from the scene's cameras and report PSNR against the photos"};
  std::string objPath, sceneDir, outDir;
  int maxImageSize = 0;
  std::vector<std::string> only;
  app.add_option("obj", objPath, "Textured OBJ (e.g. written by pbo_texture)")->required();
  app.add_option("scene", sceneDir, "Scene folder with .cam + image pairs")->required();
  app.add_option("out_dir", outDir, "Output folder")->required();
  app.add_option("--max-image-size", maxImageSize, "Downscale so that max(w,h) <= this (0 = keep)");
  app.add_option("--views", only, "Only these view names")->delimiter(',');
  CLI11_PARSE(app, argc, argv);
  cv::setNumThreads(1);

  try {
    tinyobj::ObjReaderConfig cfg;
    cfg.triangulate = true;
    cfg.mtl_search_path = fs::u8path(objPath).parent_path().u8string();
    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(objPath, cfg)) throw std::runtime_error("cannot read " + objPath + ": " + reader.Error());
    const auto& attrib = reader.GetAttrib();
    const auto& shapes = reader.GetShapes();
    const auto& materials = reader.GetMaterials();

    std::vector<cv::Mat> textures(materials.size());
    for (size_t m = 0; m < materials.size(); ++m) {
      if (materials[m].diffuse_texname.empty()) continue;
      const fs::path tp = fs::u8path(objPath).parent_path() / fs::u8path(materials[m].diffuse_texname);
      cv::Mat img = cv::imread(tp.u8string(), cv::IMREAD_COLOR);
      if (img.empty()) throw std::runtime_error("cannot read texture " + tp.u8string());
      img.convertTo(textures[m], CV_32FC3, 1.0 / 255.0);
    }

    Mesh mesh;
    for (size_t i = 0; i + 2 < attrib.vertices.size(); i += 3)
      mesh.vertices.push_back({attrib.vertices[i], attrib.vertices[i + 1], attrib.vertices[i + 2]});
    std::vector<std::array<int, 3>> faceTc;
    std::vector<int> faceMat;
    for (const auto& sh : shapes) {
      for (size_t f = 0; f < sh.mesh.num_face_vertices.size(); ++f) {
        const auto& a = sh.mesh.indices[3 * f];
        const auto& b = sh.mesh.indices[3 * f + 1];
        const auto& c = sh.mesh.indices[3 * f + 2];
        mesh.faces.push_back({uint32_t(a.vertex_index), uint32_t(b.vertex_index), uint32_t(c.vertex_index)});
        faceTc.push_back({a.texcoord_index, b.texcoord_index, c.texcoord_index});
        faceMat.push_back(sh.mesh.material_ids.empty() ? -1 : sh.mesh.material_ids[f]);
      }
    }
    mesh.computeNormals();
    std::cout << "mesh: " << mesh.vertices.size() << " vertices, " << mesh.faces.size() << " triangles, "
              << textures.size() << " texture(s)" << std::endl;
    RayCaster rc(mesh);

    std::vector<View> views = loadScene(sceneDir, maxImageSize);
    const std::set<std::string> want(only.begin(), only.end());
    fs::create_directories(fs::u8path(outDir));
    double sumPsnr = 0, sumSe = 0, sumN = 0;
    int nViews = 0;
    std::cout << std::fixed << std::setprecision(2);
    for (const auto& v : views) {
      if (!want.empty() && !want.count(v.name)) continue;
      const int w = v.image.cols, h = v.image.rows;
      const Intrinsics K = v.intrinsics(w, h);
      const Eigen::Vector3d C = v.center();
      const float org[3] = {float(C.x()), float(C.y()), float(C.z())};
      cv::Mat render(h, w, CV_32FC3, cv::Scalar::all(0));
      cv::Mat mask(h, w, CV_8U, cv::Scalar(0));
#pragma omp parallel for schedule(dynamic, 8)
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const Eigen::Vector3d d = v.rayDir(K, x + 0.5, y + 0.5);
          const float dir[3] = {float(d.x()), float(d.y()), float(d.z())};
          float t, bu, bv;
          int prim;
          if (!rc.intersect(org, dir, 0.f, t, prim, bu, bv)) continue;
          const int m = faceMat[prim];
          const auto& tc = faceTc[prim];
          if (m < 0 || m >= int(textures.size()) || textures[m].empty() || tc[0] < 0) continue;
          const float b0 = 1.f - bu - bv;
          const float tu = b0 * attrib.texcoords[2 * tc[0]] + bu * attrib.texcoords[2 * tc[1]] +
                           bv * attrib.texcoords[2 * tc[2]];
          const float tv = b0 * attrib.texcoords[2 * tc[0] + 1] + bu * attrib.texcoords[2 * tc[1] + 1] +
                           bv * attrib.texcoords[2 * tc[2] + 1];
          const cv::Mat& tex = textures[m];
          float px = std::min(std::max(tu * tex.cols, 0.5f), tex.cols - 0.5f);
          float py = std::min(std::max((1.f - tv) * tex.rows, 0.5f), tex.rows - 0.5f);
          float c[3];
          sampleBilinear(tex, px, py, c);
          render.at<cv::Vec3f>(y, x) = cv::Vec3f(c[0], c[1], c[2]);
          mask.at<uint8_t>(y, x) = 255;
        }
      }
      // PSNR over covered pixels, in 8-bit units.
      cv::Mat photo = v.image;
      double se = 0;
      size_t n = 0;
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          if (!mask.at<uint8_t>(y, x) || !v.mask.at<uint8_t>(y, x)) continue;
          const cv::Vec3f a = render.at<cv::Vec3f>(y, x), b = photo.at<cv::Vec3f>(y, x);
          for (int k = 0; k < 3; ++k) {
            const double e = 255.0 * (std::min(1.f, std::max(0.f, b[k])) - a[k]);
            se += e * e;
          }
          n += 3;
        }
      const double mse = n ? se / n : 0;
      const double psnr = mse > 0 ? 10 * std::log10(255.0 * 255.0 / mse) : 99;
      std::cout << v.name << "  PSNR " << psnr << " dB over " << n / 3 << " px" << std::endl;
      sumPsnr += psnr;
      sumSe += se;
      sumN += n;
      ++nViews;

      cv::Mat r8, p8, d8, diff;
      render.convertTo(r8, CV_8UC3, 255.0);
      photo.convertTo(p8, CV_8UC3, 255.0);
      cv::absdiff(p8, r8, diff);
      diff.convertTo(d8, CV_8UC3, 4.0);
      d8.setTo(cv::Scalar::all(0), ~(mask & v.mask));
      cv::imwrite((fs::u8path(outDir) / fs::u8path(v.name + "_render.png")).u8string(), r8);
      cv::Mat cmp;
      cv::hconcat(std::vector<cv::Mat>{p8, r8, d8}, cmp);
      cv::imwrite((fs::u8path(outDir) / fs::u8path(v.name + "_compare.jpg")).u8string(), cmp);
    }
    if (nViews) {
      const double mse = sumN ? sumSe / sumN : 0;
      std::cout << "mean PSNR " << sumPsnr / nViews << " dB over " << nViews << " views; pooled PSNR "
                << (mse > 0 ? 10 * std::log10(255.0 * 255.0 / mse) : 99) << " dB" << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
