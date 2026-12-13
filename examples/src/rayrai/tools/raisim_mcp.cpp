// raisim_mcp: a Model Context Protocol server over stdio that lets an AI agent build, step,
// inspect and render a RaiSim World.
//
//   raisim_mcp [--world WORLD.xml] [--viewer-port PORT] [--no-render] [--activation KEY]
//
// Register it with an MCP client, for example
//   claude mcp add raisim -- /path/to/raisim_mcp --viewer-port 8080
// --world loads a world XML file, --viewer-port streams the World to rayrai_tcp_viewer while the
// agent works, and --no-render leaves out the rendering tools (they need OpenGL).
#include <SDL.h>

#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <streambuf>
#include <string>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#include "raisim/RaisimServer.hpp"
#include "raisim/World.hpp"
#include "raisim/mcp/McpServer.hpp"
#include "raisim/mcp/WorldTools.hpp"
#include "raisim/raisim_message_logger.hpp"
#include "rayrai/McpRenderTools.hpp"
#include "rayrai/RayraiWindow.hpp"

namespace {

class DescriptorBuffer final : public std::streambuf {
 public:
  explicit DescriptorBuffer(int descriptor) : descriptor_(descriptor) {}

 protected:
  int_type overflow(int_type c) override {
    if (c == traits_type::eof()) return traits_type::not_eof(c);
    const char byte = traits_type::to_char_type(c);
    return write(&byte, 1) ? c : traits_type::eof();
  }
  std::streamsize xsputn(const char* data, std::streamsize size) override {
    return write(data, size) ? size : 0;
  }

 private:
  bool write(const char* data, std::streamsize size) {
    while (size > 0) {
#if defined(_WIN32)
      const int written = ::_write(descriptor_, data, unsigned(size));
#else
      const auto written = ::write(descriptor_, data, size_t(size));
#endif
      if (written <= 0) return false;
      data += written;
      size -= written;
    }
    return true;
  }
  int descriptor_;
};

int moveProtocolOutputAside() {
#if defined(_WIN32)
  _setmode(_fileno(stdin), _O_BINARY);
  const int protocol = _dup(_fileno(stdout));
  _dup2(_fileno(stderr), _fileno(stdout));
  _setmode(protocol, _O_BINARY);
#else
  const int protocol = ::dup(STDOUT_FILENO);
  ::dup2(STDERR_FILENO, STDOUT_FILENO);
#endif
  return protocol;
}

void usage() {
  std::cerr << "usage: raisim_mcp [--world WORLD.xml] [--viewer-port PORT] [--no-render] [--activation KEY]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string worldFile, activation;
  int viewerPort = 0;
  bool render = true;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    const bool hasValue = i + 1 < argc;
    if (argument == "--world" && hasValue) {
      worldFile = argv[++i];
    } else if (argument == "--viewer-port" && hasValue) {
      viewerPort = std::atoi(argv[++i]);
    } else if (argument == "--activation" && hasValue) {
      activation = argv[++i];
    } else if (argument == "--no-render") {
      render = false;
    } else {
      usage();
      return 2;
    }
  }

  const int protocol = moveProtocolOutputAside();
  if (protocol < 0) {
    std::cerr << "raisim_mcp: cannot duplicate stdout\n";
    return 1;
  }
  DescriptorBuffer protocolBuffer(protocol);
  std::ostream protocolOutput(&protocolBuffer);

  if (!activation.empty()) raisim::World::setActivationKey(activation);
  std::unique_ptr<raisim::World> world;
  try {
    raisim::ScopedRaiSimFatalCallback fatal([] { throw std::runtime_error("RaiSim could not load the world"); });
    world = worldFile.empty() ? std::make_unique<raisim::World>() : std::make_unique<raisim::World>(worldFile);
  } catch (const std::exception& error) {
    std::cerr << "raisim_mcp: " << error.what() << "\n";
    return 1;
  }

  raisim::mcp::McpServer server("raisim");
  server.setInstructions(
      "Tools for a RaiSim physics World. Lengths are in meters, angles in radians (render_image "
      "takes degrees), quaternions are (w, x, y, z) and vectors are in the world frame with +z up. "
      "Start with get_world and list_objects; add a ground with add_object before dropping bodies. "
      "step advances time; nothing moves between calls. Use render_image to look at the scene "
      "(its angles are in degrees). IMU and magnetometer readings are in the sensor frame, GNSS "
      "latitude and longitude in degrees and its velocity in east-north-up.");
  raisim::mcp::addWorldTools(server, *world);

  SDL_Window* window = nullptr;
  SDL_GLContext context = nullptr;
  std::unique_ptr<raisin::RayraiWindow> viewer;
  if (render) {
    try {
      raisim::ScopedRaiSimFatalCallback fatal([] { throw std::runtime_error("no OpenGL context"); });
      raisin::RayraiWindow::createOffscreenGlContext(window, context, "raisim_mcp");
      viewer = std::make_unique<raisin::RayraiWindow>(*world, 960, 540);
      if (worldFile.empty()) {
        viewer->setRenderQualityPreset(raisin::RayraiWindow::RenderQualityPreset::High);
        viewer->generateWeatherSkyEnvironment(128, 32, true);
      }
      raisin::addMcpRenderTools(server, *viewer, *world);
    } catch (const std::exception& error) {
      std::cerr << "raisim_mcp: rendering is off (" << error.what() << ")\n";
    }
  }

  std::unique_ptr<raisim::RaisimServer> stream;
  if (viewerPort > 0) {
    stream = std::make_unique<raisim::RaisimServer>(world.get());
    stream->launchServer(viewerPort);
    server.setToolCallWrapper([&stream](const std::function<void()>& call) {
      stream->lockVisualizationServerMutex();
      try {
        call();
      } catch (...) {
        stream->unlockVisualizationServerMutex();
        throw;
      }
      stream->unlockVisualizationServerMutex();
    });
  }

  server.serveStdio(std::cin, protocolOutput);

  if (stream) stream->killServer();
  viewer.reset();
  if (context) SDL_GL_DeleteContext(context);
  if (window) SDL_DestroyWindow(window);
  return 0;
}
