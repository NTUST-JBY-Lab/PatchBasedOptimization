#pragma once
#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

// One input view: .cam parameters + the (undistorted) full-resolution image.
//
// .cam format (MVS-Texturing / MVE convention):
//   line 1: tx ty tz R00 R01 R02 R10 R11 R12 R20 R21 R22   (world -> camera: x_cam = R * X + t)
//   line 2: f d0 d1 paspect ppx ppy
// Camera looks along +z, image x to the right, y downwards.
// f is normalised by the larger image dimension, (ppx, ppy) by image width / height.
// Pixel coordinates are continuous with the image's top-left corner at (0,0);
// the centre of pixel (ix, iy) is (ix + 0.5, iy + 0.5).
struct Intrinsics {
  double fx, fy, cx, cy;
};

// Fast 3x4 float projection for one view at one resolution.
struct Projector {
  float P[12];   // K [R | t]; row 2 gives camera depth z
  float C[3];    // camera centre (world)
  int w = 0, h = 0;
  // Returns false if behind the camera. (u, v) are continuous pixel coordinates.
  inline bool project(const float* X, float& u, float& v, float& z) const {
    z = P[8] * X[0] + P[9] * X[1] + P[10] * X[2] + P[11];
    if (z <= 1e-8f) return false;
    const float iz = 1.0f / z;
    u = (P[0] * X[0] + P[1] * X[1] + P[2] * X[2] + P[3]) * iz;
    v = (P[4] * X[0] + P[5] * X[1] + P[6] * X[2] + P[7]) * iz;
    return true;
  }
};

struct View {
  std::string name;       // file stem, e.g. "1.png"
  std::string camPath, imagePath;
  Eigen::Matrix3d R;
  Eigen::Vector3d t;
  double f = 1, d0 = 0, d1 = 0, paspect = 1, ppx = 0.5, ppy = 0.5;
  cv::Mat image;          // CV_32FC3, BGR in [0,1], undistorted, possibly downscaled (max size)
  cv::Mat mask;           // CV_8U, 255 = valid pixel (alpha > 0, not in a black border, inside after undistortion)

  Eigen::Vector3d center() const { return -R.transpose() * t; }
  Intrinsics intrinsics(int w, int h) const;
  Projector projector(int w, int h) const;
  // Ray through continuous pixel position (u, v): origin = centre, returns direction with z_cam = 1.
  Eigen::Vector3d rayDir(const Intrinsics& K, double u, double v) const;
};

// Reads all <stem>.cam files in a folder and pairs each with an image <stem>.<ext>.
// Images are loaded, undistorted if d0/d1 != 0, and downscaled so that max(w,h) <= maxImageSize (0 = no limit).
// Pixels with alpha == 0, and (if maskBlackBorder) pure-black regions touching the image border
// (padding left by undistortion / cropping), are marked invalid in View::mask and never used.
std::vector<View> loadScene(const std::string& folder, int maxImageSize, bool maskBlackBorder = true);

// Parse a .cam file into a View (image not loaded). Throws on error.
void readCamFile(const std::string& path, View& v);
void writeCamFile(const std::string& path, const View& v);

// Undistort according to the MVS-Texturing rules:
//  only d0 != 0 -> VisualSFM radial model, otherwise Bundler model (d0, d1).
cv::Mat undistortImage(const cv::Mat& img, const View& v);
