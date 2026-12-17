#include "camera.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

// Same rules as MVE's CameraInfo::fill_calibration (used by MVS-Texturing).
Intrinsics View::intrinsics(int w, int h) const {
  Intrinsics K;
  const double dimAspect = double(w) / double(h);
  const double imageAspect = dimAspect * paspect;
  if (imageAspect < 1.0) {  // portrait
    K.fx = f * h / paspect;
    K.fy = f * h;
  } else {                  // landscape
    K.fx = f * w;
    K.fy = K.fx * paspect;
  }
  K.cx = ppx * w;
  K.cy = ppy * h;
  return K;
}

Projector View::projector(int w, int h) const {
  const Intrinsics K = intrinsics(w, h);
  Eigen::Matrix<double, 3, 4> Rt;
  Rt.block<3, 3>(0, 0) = R;
  Rt.col(3) = t;
  Eigen::Matrix3d Km;
  Km << K.fx, 0, K.cx, 0, K.fy, K.cy, 0, 0, 1;
  Eigen::Matrix<double, 3, 4> P = Km * Rt;
  Projector p;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 4; ++c) p.P[r * 4 + c] = float(P(r, c));
  const Eigen::Vector3d C = center();
  p.C[0] = float(C.x());
  p.C[1] = float(C.y());
  p.C[2] = float(C.z());
  p.w = w;
  p.h = h;
  return p;
}

Eigen::Vector3d View::rayDir(const Intrinsics& K, double u, double v) const {
  Eigen::Vector3d dcam((u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0);
  return R.transpose() * dcam;
}

void readCamFile(const std::string& path, View& v) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<double> vals;
  double x;
  while (in >> x) vals.push_back(x);
  if (vals.size() < 13) throw std::runtime_error("malformed .cam file (need >= 13 numbers): " + path);
  v.t = Eigen::Vector3d(vals[0], vals[1], vals[2]);
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) v.R(r, c) = vals[3 + r * 3 + c];
  v.f = vals[12];
  v.d0 = vals.size() > 13 ? vals[13] : 0.0;
  v.d1 = vals.size() > 14 ? vals[14] : 0.0;
  v.paspect = vals.size() > 15 ? vals[15] : 1.0;
  v.ppx = vals.size() > 16 ? vals[16] : 0.5;
  v.ppy = vals.size() > 17 ? vals[17] : 0.5;
  if (v.f <= 0) throw std::runtime_error("non-positive focal length in " + path);
  // Re-orthonormalise R (text files often lose precision).
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(v.R, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d Ro = svd.matrixU() * svd.matrixV().transpose();
  if (Ro.determinant() < 0) throw std::runtime_error("rotation has negative determinant in " + path);
  v.R = Ro;
}

void writeCamFile(const std::string& path, const View& v) {
  std::ofstream out(path);
  out << std::setprecision(17);
  out << v.t.x() << " " << v.t.y() << " " << v.t.z();
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) out << " " << v.R(r, c);
  out << "\n" << v.f << " " << v.d0 << " " << v.d1 << " " << v.paspect << " " << v.ppx << " " << v.ppy << "\n";
}

cv::Mat undistortImage(const cv::Mat& img, const View& v) {
  if (v.d0 == 0.0 && v.d1 == 0.0) return img;
  const int w = img.cols, h = img.rows;
  // Distortion coefficients act on coordinates normalised by the focal length in pixels.
  const double fpx = v.f * std::max(w, h);
  const double cx = v.ppx * w, cy = v.ppy * h;
  const bool vsfm = (v.d0 != 0.0 && v.d1 == 0.0);
  cv::Mat mapx(h, w, CV_32F), mapy(h, w, CV_32F);
  for (int y = 0; y < h; ++y) {
    float* mx = mapx.ptr<float>(y);
    float* my = mapy.ptr<float>(y);
    for (int x = 0; x < w; ++x) {
      const double xu = (x + 0.5 - cx) / fpx, yu = (y + 0.5 - cy) / fpx;
      const double ru2 = xu * xu + yu * yu;
      double s;  // distorted = s * undistorted
      if (vsfm) {
        // VisualSFM: undistorted = distorted * (1 + k * r_d^2). Solve s from 1 = s + k r_u^2 s^3 (Newton).
        const double kr = v.d0 * ru2;
        s = 1.0;
        for (int it = 0; it < 20; ++it) {
          const double g = s + kr * s * s * s - 1.0;
          const double dg = 1.0 + 3.0 * kr * s * s;
          if (std::abs(dg) < 1e-12) break;
          const double ds = g / dg;
          s -= ds;
          if (std::abs(ds) < 1e-12) break;
        }
      } else {
        // Bundler: distorted = undistorted * (1 + k1 r^2 + k2 r^4).
        s = 1.0 + v.d0 * ru2 + v.d1 * ru2 * ru2;
      }
      mx[x] = float(cx + xu * s * fpx - 0.5);
      my[x] = float(cy + yu * s * fpx - 0.5);
    }
  }
  cv::Mat out;
  cv::remap(img, out, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar::all(0));
  return out;
}

static std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

std::vector<View> loadScene(const std::string& folder, int maxImageSize, bool maskBlackBorder) {
  if (!fs::is_directory(folder)) throw std::runtime_error("scene folder not found: " + folder);
  static const char* exts[] = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".exr", ".webp"};
  std::map<std::string, std::string> images, cams;  // stem -> path (sorted by stem)
  for (const auto& e : fs::directory_iterator(fs::u8path(folder))) {
    if (!e.is_regular_file()) continue;
    const fs::path p = e.path();
    const std::string ext = lower(p.extension().u8string());
    const std::string stem = p.stem().u8string();
    if (ext == ".cam") cams[stem] = p.u8string();
    else if (std::find(std::begin(exts), std::end(exts), ext) != std::end(exts)) images[stem] = p.u8string();
  }
  std::vector<View> views;
  for (const auto& kv : cams) {
    auto it = images.find(kv.first);
    if (it == images.end()) {
      std::cerr << "warning: no image for " << kv.second << ", skipped\n";
      continue;
    }
    View v;
    v.name = kv.first;
    v.camPath = kv.second;
    v.imagePath = it->second;
    readCamFile(v.camPath, v);
    views.push_back(std::move(v));
  }
  if (views.empty()) throw std::runtime_error("no (image, .cam) pairs found in " + folder);

  // Load images (parallel; independent).
  std::vector<std::string> errors(views.size());
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < int(views.size()); ++i) {
    View& v = views[i];
    cv::Mat raw = cv::imread(v.imagePath, cv::IMREAD_UNCHANGED | cv::IMREAD_IGNORE_ORIENTATION);
    if (raw.empty()) {
      errors[i] = "cannot read image " + v.imagePath;
      continue;
    }
    double scale = 1.0;
    if (raw.depth() == CV_16U) scale = 1.0 / 65535.0;
    else if (raw.depth() == CV_8U) scale = 1.0 / 255.0;
    cv::Mat img, mask(raw.size(), CV_8U, cv::Scalar(255));
    if (raw.channels() == 4) {
      std::vector<cv::Mat> ch;
      cv::split(raw, ch);
      mask.setTo(0, ch[3] == 0);
      cv::cvtColor(raw, raw, cv::COLOR_BGRA2BGR);
    } else if (raw.channels() == 1) {
      cv::cvtColor(raw, raw, cv::COLOR_GRAY2BGR);
    }
    raw.convertTo(img, CV_32FC3, scale);
    if (maskBlackBorder) {
      // Pure-black connected regions that touch the image border are padding, not scene content.
      cv::Mat black;
      cv::inRange(img, cv::Scalar::all(0), cv::Scalar::all(0), black);
      cv::Mat labels;
      const int n = cv::connectedComponents(black, labels, 4, CV_32S);
      std::vector<uint8_t> touches(n, 0);
      for (int x = 0; x < img.cols; ++x) {
        touches[labels.at<int>(0, x)] = 1;
        touches[labels.at<int>(img.rows - 1, x)] = 1;
      }
      for (int y = 0; y < img.rows; ++y) {
        touches[labels.at<int>(y, 0)] = 1;
        touches[labels.at<int>(y, img.cols - 1)] = 1;
      }
      for (int y = 0; y < img.rows; ++y)
        for (int x = 0; x < img.cols; ++x) {
          const int l = labels.at<int>(y, x);
          if (l > 0 && touches[l]) mask.at<uint8_t>(y, x) = 0;
        }
    }
    if (v.d0 != 0.0 || v.d1 != 0.0) {
      img = undistortImage(img, v);
      cv::Mat mf, mu;
      mask.convertTo(mf, CV_32FC3);
      cv::Mat m3;
      cv::merge(std::vector<cv::Mat>{mf, mf, mf}, m3);
      mu = undistortImage(m3, v);
      cv::Mat c0;
      cv::extractChannel(mu, c0, 0);
      mask = c0 >= 254.f;
    }
    // Drop a thin rim around invalid regions (resampling there mixes in the padding colour).
    if (cv::countNonZero(mask) < mask.total()) cv::erode(mask, mask, cv::Mat(), cv::Point(-1, -1), 2);
    if (maxImageSize > 0 && std::max(img.cols, img.rows) > maxImageSize) {
      const double s = double(maxImageSize) / std::max(img.cols, img.rows);
      const cv::Size sz(std::max(1, int(std::lround(img.cols * s))), std::max(1, int(std::lround(img.rows * s))));
      cv::Mat small, msmall;
      cv::resize(img, small, sz, 0, 0, cv::INTER_AREA);
      cv::resize(mask, msmall, sz, 0, 0, cv::INTER_AREA);
      img = small;
      mask = msmall >= 255;
    }
    v.image = img;
    v.mask = mask;
  }
  for (const auto& e : errors)
    if (!e.empty()) throw std::runtime_error(e);
  return views;
}
