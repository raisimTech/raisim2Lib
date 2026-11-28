//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#include <iostream>
#include <string>
#include <vector>

#include "VideoRecorder.hpp"

namespace {

int failures = 0;

void expect(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAILED: " << what << std::endl;
    ++failures;
  }
}

constexpr int kWidth = 1280, kHeight = 720, kDepthWidth = 64, kDepthHeight = 48;
constexpr float kFar = 2.f;

struct Frame {
  std::vector<unsigned char> rgba = std::vector<unsigned char>(size_t(kWidth) * kHeight * 4u, 100);
  const unsigned char* at(int x, int y) const { return rgba.data() + (size_t(y) * kWidth + size_t(x)) * 4u; }
  bool gray(int x, int y, int value) const {
    const unsigned char* p = at(x, y);
    return p[0] == value && p[1] == value && p[2] == value && p[3] == 255;
  }
  bool untouched(int x, int y) const {
    const unsigned char* p = at(x, y);
    return p[0] == 100 && p[1] == 100 && p[2] == 100 && p[3] == 100;
  }
};

void insetPlacementAndShades() {
  // Top row near, the left half of the other rows at the far plane, the right half missing.
  std::vector<float> depth(size_t(kDepthWidth) * kDepthHeight, 0.f);
  for (int x = 0; x < kDepthWidth; ++x) depth[size_t(x)] = 0.5f;
  for (int y = 1; y < kDepthHeight; ++y)
    for (int x = 0; x < kDepthWidth / 2; ++x) depth[size_t(y) * kDepthWidth + size_t(x)] = 3.f;
  Frame frame;
  raisim::drawDepthInset(frame.rgba.data(), kWidth, kHeight, depth.data(), kDepthWidth, kDepthHeight, kFar);

  // A quarter of the frame wide (320 px), 240 px high, 16 px from the top and right edges.
  const int left = kWidth - 16 - 320, top = 16, right = kWidth - 16 - 1, bottom = top + 240 - 1;
  expect(frame.gray(left - 1, top - 1, 255) && frame.gray(right + 2, bottom + 2, 255), "white border");
  expect(frame.untouched(left - 3, top) && frame.untouched(right + 3, top) && frame.untouched(left, top - 3) &&
         frame.untouched(left, bottom + 3) && frame.untouched(0, 0) && frame.untouched(kWidth - 1, kHeight - 1),
         "pixels outside the inset and its border are untouched");
  expect(frame.gray(left, top, 191) && frame.gray(right, top + 4, 191), "the top row (0.5 m of 2 m) is 3/4 bright");
  expect(frame.gray(left, top + 5, 0) && frame.gray(left + 159, bottom, 0), "beyond the far plane is black");
  expect(frame.gray(left + 160, top + 5, 0) && frame.gray(right, bottom, 0), "missing depth is black");
}

void nearIsBright() {
  std::vector<float> depth(size_t(kDepthWidth) * kDepthHeight, 0.02f);
  Frame frame;
  raisim::drawDepthInset(frame.rgba.data(), kWidth, kHeight, depth.data(), kDepthWidth, kDepthHeight, kFar);
  expect(frame.gray(kWidth - 16 - 320, 16, 252), "a depth of 1% of the far plane is almost white");
}

void tallCameraFitsHalfTheFrame() {
  std::vector<float> depth(size_t(48) * 160, 1.f);
  Frame frame;
  raisim::drawDepthInset(frame.rgba.data(), kWidth, kHeight, depth.data(), 48, 160, kFar);
  // At most 360 px high, hence 108 px wide.
  const int left = kWidth - 16 - 108;
  expect(frame.gray(left, 16, 128) && frame.gray(kWidth - 17, 16 + 359, 128) && frame.gray(left - 1, 16, 255) &&
         frame.untouched(left - 3, 16) && frame.gray(left, 16 + 361, 255) && frame.untouched(left, 16 + 362),
         "a camera taller than the frame allows is shrunk to half the frame height");
}

void degenerateInputsAreIgnored() {
  std::vector<float> depth(size_t(kDepthWidth) * kDepthHeight, 1.f);
  Frame frame;
  raisim::drawDepthInset(frame.rgba.data(), kWidth, kHeight, depth.data(), 0, kDepthHeight, kFar);
  raisim::drawDepthInset(frame.rgba.data(), kWidth, kHeight, depth.data(), kDepthWidth, 0, kFar);
  raisim::drawDepthInset(frame.rgba.data(), kWidth, kHeight, depth.data(), kDepthWidth, kDepthHeight, 0.f);
  expect(frame.untouched(kWidth - 16 - 320, 16) && frame.untouched(kWidth - 17, 16),
         "an empty camera or a far plane at 0 draws nothing");
}

void tooSmallFrameIsLeftAlone() {
  std::vector<unsigned char> rgba(size_t(40) * 20 * 4u, 7);
  std::vector<float> depth(size_t(kDepthWidth) * kDepthHeight, 1.f);
  raisim::drawDepthInset(rgba.data(), 40, 20, depth.data(), kDepthWidth, kDepthHeight, kFar);
  bool untouched = true;
  for (const unsigned char value : rgba) untouched &= value == 7;
  expect(untouched, "a frame too small for the inset is left alone");
}

}  // namespace

int main() {
  insetPlacementAndShades();
  nearIsBright();
  tallCameraFitsHalfTheFrame();
  degenerateInputsAreIgnored();
  tooSmallFrameIsLeftAlone();
  if (failures == 0) std::cout << "video_test passed" << std::endl;
  return failures == 0 ? 0 : 1;
}
