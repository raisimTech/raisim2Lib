//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#ifndef SRC_RAISIMGYM_VIDEORECORDER_HPP
#define SRC_RAISIMGYM_VIDEORECORDER_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>

namespace raisim {

class World;
class DepthCamera;

/// Whether an OpenGL 3.3 context can be created, checked without rayrai's fatal errors. Falls
/// back to SDL's offscreen video driver when there is no display.
bool openGlAvailable(std::string& status);

/// Shell command that pipes raw RGBA frames from stdin into an H.264 MP4 at `path`. For cmd.exe
/// (`windowsShell`) the whole command is quoted once more, because cmd strips the first and the
/// last quote of a command line that holds more than two. Returns an empty string for a path that
/// a shell cannot quote (a double quote under cmd.exe).
inline std::string ffmpegPipeCommand(const std::string& ffmpeg, const std::string& path, int width,
                                     int height, int framesPerSecond, bool windowsShell) {
  const auto quoted = [windowsShell](const std::string& text) {
    if (windowsShell) return "\"" + text + "\"";
    std::string result = "'";
    for (char c : text) result += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return result + "'";
  };
  if (windowsShell &&
      (ffmpeg.find('"') != std::string::npos || path.find('"') != std::string::npos))
    return {};
  const std::string command = quoted(ffmpeg) + " -loglevel error -y -f rawvideo -pix_fmt rgba -s " +
      std::to_string(width) + "x" + std::to_string(height) + " -r " +
      std::to_string(framesPerSecond) +
      " -i - -an -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -movflags +faststart " +
      quoted(path);
  return windowsShell ? "\"" + command + "\"" : command;
}

/// Draws a depth image into the top-right corner of an RGBA frame whose rows start at the top: a
/// quarter of the frame wide (at most half of it high), inside a white border, near bright and
/// `far` or missing (0) black. `depth` holds depthWidth * depthHeight depths in meters, rows from
/// the top.
inline void drawDepthInset(unsigned char* rgba, int width, int height, const float* depth, int depthWidth,
                           int depthHeight, float far) {
  constexpr int kMargin = 16, kBorder = 2;
  if (depthWidth < 1 || depthHeight < 1 || !(far > 0.f)) return;
  int insetWidth = width / 4, insetHeight = insetWidth * depthHeight / depthWidth;
  if (insetHeight > height / 2) {
    insetHeight = height / 2;
    insetWidth = insetHeight * depthWidth / depthHeight;
  }
  const int left = width - kMargin - insetWidth, top = kMargin;
  if (insetWidth < 1 || insetHeight < 1 || left < kBorder || top + insetHeight + kBorder > height) return;
  for (int y = -kBorder; y < insetHeight + kBorder; ++y)
    for (int x = -kBorder; x < insetWidth + kBorder; ++x) {
      unsigned char value = 255;
      if (x >= 0 && y >= 0 && x < insetWidth && y < insetHeight) {
        const float d = depth[size_t(y * depthHeight / insetHeight) * size_t(depthWidth) +
                              size_t(x * depthWidth / insetWidth)];
        const float distance = d > 0.f ? std::min(d / far, 1.f) : 1.f;
        value = static_cast<unsigned char>(std::lround(255.f * (1.f - distance)));
      }
      unsigned char* pixel = rgba + (size_t(top + y) * size_t(width) + size_t(left + x)) * 4u;
      pixel[0] = pixel[1] = pixel[2] = value;
      pixel[3] = 255;
    }
}

/// Schedules video frames on the simulated clock: one frame per 1/framesPerSecond s. A control
/// step that spans several frame periods gets the same image repeated, and a clock that goes back
/// (a reset) restarts the schedule at the new time.
class VideoFramePacer {
 public:
  explicit VideoFramePacer(double framesPerSecond) : period_(1. / framesPerSecond) {}
  void restart(double time) { next_ = last_ = time; }
  /// Number of frames due at `time`. The schedule moves on only in advance().
  [[nodiscard]] std::size_t framesDue(double time) const {
    double next = time < last_ ? time : next_;
    std::size_t frames = 0;
    for (; next <= time + 1e-9; next += period_) ++frames;
    return frames;
  }
  /// Moves the schedule past the frames due at `time`, once they are written.
  void advance(double time) {
    if (time < last_) next_ = time;
    last_ = time;
    while (next_ <= time + 1e-9) next_ += period_;
  }

 private:
  double period_, next_ = 0., last_ = 0.;
};

/// Records a World into an MP4 file with an in-process rayrai renderer and ffmpeg.
///
/// The renderer draws into a hidden window's OpenGL context, so no viewer has to be connected.
/// The camera follows the first articulated system in the world. One frame is written per 1/30 s
/// of simulated time, so the video plays back in real time however fast the simulation runs. Given
/// a depth camera, every frame shows its image in the top-right corner (drawDepthInset()).
///
/// Call every method from the thread that first started a recording. The recorder makes its own
/// OpenGL context current while it renders and then restores the SDL window and context that were
/// current before.
class VideoRecorder {
 public:
  VideoRecorder();
  ~VideoRecorder();
  VideoRecorder(const VideoRecorder&) = delete;
  VideoRecorder& operator=(const VideoRecorder&) = delete;

  /// Start recording `world` into `path`, with the image of `depthCamera`, one of the world's
  /// sensors, in the top-right corner if it is given. Returns false, with the reason in status(),
  /// when no OpenGL context can be created, ffmpeg is not on PATH or the path cannot be passed to
  /// the shell (a double quote on Windows). The world must outlive the recorder.
  bool start(World& world, const std::string& path, DepthCamera* depthCamera = nullptr);
  /// Write the frames that are due at the world's current time. Cheap when not recording.
  void capture();
  /// Finish the file. Returns false, with the reason in status(), if nothing usable was written.
  bool stop();

  [[nodiscard]] bool isRecording() const;
  /// What happened to the last recording, or why it could not start.
  [[nodiscard]] const std::string& status() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}

#endif //SRC_RAISIMGYM_VIDEORECORDER_HPP
