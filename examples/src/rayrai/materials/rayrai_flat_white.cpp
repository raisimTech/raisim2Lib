// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
#include "glass_geometry.hpp"
#include "path_tracing_example.hpp"
#include "rayrai/Visuals.hpp"
#include "rayrai/example_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace raisin;
using glass_example::Geometry;
using Vec = glm::vec3;
using UV = glm::vec2;
constexpr float tau = 6.28318530718f;

float square(float x) { return x * x; }

float randomAt(int x, int y) {
  std::uint32_t h = std::uint32_t(x) * 0x9e3779b9u + std::uint32_t(y) * 0x85ebca6bu;
  h = (h ^ (h >> 16)) * 0x7feb352du;
  h = (h ^ (h >> 15)) * 0x846ca68bu;
  return float((h ^ (h >> 16)) >> 8) / 16777216.f;
}

float noise(float x, float y) {
  const int i = int(std::floor(x)), j = int(std::floor(y));
  const float a = glm::smoothstep(0.f, 1.f, x - i), b = glm::smoothstep(0.f, 1.f, y - j);
  return glm::mix(glm::mix(randomAt(i, j), randomAt(i + 1, j), a),
                  glm::mix(randomAt(i, j + 1), randomAt(i + 1, j + 1), a), b) -
         .5f;
}

template <typename Point>
Geometry surface(int nx, int ny, Point point) {
  Geometry g;
  g.vertices.reserve((nx + 1) * (ny + 1));
  g.indices.reserve(6 * nx * ny);
  for (int j = 0; j <= ny; ++j)
    for (int i = 0; i <= nx; ++i) {
      const float u = float(i) / nx, v = float(j) / ny;
      const float du = .1f / nx, dv = .1f / ny;
      Vertex p;
      p.Position = point(u, v);
      p.TexCoords = {u, v};
      const Vec a = point(u + du, v) - point(u - du, v);
      const Vec b = point(u, std::min(v + dv, 1.f)) - point(u, std::max(v - dv, 0.f));
      const auto n = glm::cross(a, b);
      p.Normal = glm::dot(n, n) > 0 ? glm::normalize(n) : Vec(0, 0, 1);
      if (i && j) {
        const auto d = static_cast<unsigned>(g.vertices.size()), c = d - 1, b0 = d - nx - 1, a0 = b0 - 1;
        g.indices.insert(g.indices.end(), {a0, b0, d, a0, d, c});
      }
      g.vertices.push_back(p);
    }
  return g;
}

UV curve(const std::vector<UV>& points, float v) {
  const int last = int(points.size()) - 1;
  float t = glm::clamp(v, 0.f, 1.f) * last;
  int i = std::min(int(t), last - 1);
  t -= i;
  auto a = points[std::max(0, i - 1)], b = points[i], c = points[i + 1], d = points[std::min(last, i + 2)];
  return b + .5f * t * ((c - a) + t * ((2.f * a - 5.f * b + 4.f * c - d) + t * (3.f * (b - c) + d - a)));
}

Geometry pot(const std::vector<UV>& profile, float flute = 0) {
  return surface(flute > 0 ? 512 : 192, 4 * int(profile.size() - 1), [&](float u, float v) {
    auto rz = curve(profile, v);
    float r = rz.x, z = rz.y;
    r += flute * glm::smoothstep(.06f, .17f, z) * (1.f - glm::smoothstep(1.44f, 1.56f, z)) *
         (1.f - glm::smoothstep(.45f, .55f, v)) * std::cos(32 * tau * glm::fract(u));
    return Vec(r * std::cos(tau * glm::fract(u)), r * std::sin(tau * glm::fract(u)), z);
  });
}

Vec walnut(float u, float v) {
  float x = u * 12, y = v * 10;
  const float row = std::floor(y / 1.45f);
  x += row * 4;
  float edge = std::abs(glm::fract(y / 1.45f) - .5f) * 2;
  y += .21f * noise(.45f * x, .87f * y) + .06f * noise(.88f * x, 3 * y) + .008f * noise(3 * x, 19 * y);
  float grain = .23f * noise(.5f * x, 9 * y) + .23f * noise(1.3f * x, 48 * y) + .31f * noise(4 * x, 170 * y) +
                .22f * noise(42 * x, 190 * y) + .26f * noise(.39f * x, 1.4f * y);
  float ring = glm::fract(16 * y + .8f * noise(.26f * x, 6 * y));
  grain -= .15f * std::exp(-square((ring - .78f) * 9));
  return Vec(.52f, .265f, .114f) * (.88f + grain + .16f * randomAt(int(row), 1)) *
         (1.f - .82f * glm::smoothstep(.989f, 1.f, edge));
}

Vec foam(float u, float v) {
  float x = 2 * u - 1, y = 2 * v - 1;
  const float r = std::sqrt(x * x + y * y);
  const float swirl = noise(3 * x, 3 * y) + .38f * noise(10 * x, 10 * y) + .12f * noise(29 * x, 29 * y);
  const float grain = noise(570 * x, 570 * y);
  const float edge = glm::smoothstep(.87f, .98f, r + .03f * swirl);
  Vec crema = glm::mix(Vec(.51f, .193f, .048f), Vec(.23f, .064f, .012f), edge);
  crema *=
      .92f + .32f * swirl + .22f * noise(56 * x, 56 * y) + .22f * grain + .1f * std::sin(56 * r + 9 * swirl);
  float a = std::abs(.955f * x - .296f * y + .041f * swirl + .01f * noise(x * 20, y * 20)),
        b = .955f * y + .296f * x + .034f * swirl + .027f * std::sin(12 * a + 3 * y);
  float milk = 0;
  for (int i = 0; i < 7; ++i) {
    float s = i / 6.f;
    float w = .82f - .49f * s;
    float h = (b + .68f - .83f * s) / w;
    float t = a / w;
    float arc = .61f * std::sqrt(t) + .44f * t * t * t + .075f * std::sin(6 * t + 4 * s);
    float d = std::abs(h - arc) - (.042f + .058f * s) * std::sqrt(std::max(0.f, 1.f - t * t));
    milk = std::max(milk, (1.f - glm::smoothstep(-.018f, .039f, d)) * (1.f - glm::smoothstep(.69f, .94f, t)));
  }
  float heart = square((a - .129f) / .182f) + square((b - .416f + .227f * std::exp(-9 * a)) / .224f);
  milk = std::max(milk, 1.f - glm::smoothstep(.87f, 1.12f, heart + .084f * swirl));
  milk = std::max(milk, (1.f - glm::smoothstep(.008f, .025f, a)) * glm::smoothstep(-.8f, -.63f, b) *
                            (1.f - glm::smoothstep(.3f, .38f, b)));
  const float pores = glm::smoothstep(.25f, .47f, noise(x * 116, y * 116)) * (.37f + .58f * edge);
  return glm::mix(crema, Vec(.98f, .88f, .72f) * (.94f + .08f * grain),
                  milk * (.89f + .14f * swirl + .06f * grain)) *
         (1.f - pores);
}

struct Cafe {
  RayraiWindow& viewer;
  path_example::Textures& textures;

  static Material paint(Vec c, float metal, float roughness) {
    return Material::pbr("finish", {c, 1}, metal, roughness);
  }

  template <typename Visual>
  static void place(const Visual& v, Vec p, const Material& m) {
    v->setPosition(p.x, p.y, p.z);
    v->setMaterialOverride(m);
    v->setDetectable(true);
  }

  void box(const std::string& name, Vec p, Vec size, const Material& m) {
    place(viewer.addVisualBox(name, size.x, size.y, size.z, glm::vec4(1)), p, m);
  }

  void mesh(const std::string& name, Vec p, const Geometry& g, const Material& m) {
    place(viewer.addVisualCustomMesh(name, g.meshes(), glm::vec4(1)), p, m);
  }

  void onTable(const std::string& name, Vec p, const Geometry& g, const Material& m) {
    const auto bottom =
        std::min_element(g.vertices.begin(), g.vertices.end(),
                         [](const Vertex& a, const Vertex& b) { return a.Position.z < b.Position.z; });
    p.z = -bottom->Position.z;
    mesh(name, p, g, m);
  }

  void table() {
    auto wood = paint({.46f, .41f, .38f}, 0, .535f);
    wood.albedoMap = textures.make(2048, 1536, walnut);
    wood.normalMap = textures.make(1536, 1536, [](float u, float v) {
      float y = v + .006f * noise(u * 5, v * 12);
      return Vec(.5f + .024f * noise(u * 970, y * 912),
                 .5f + .105f * noise(u * 67, y * 815) + .037f * noise(u * 2, y * 302), 1);
    });
    mesh("Walnut", Vec(0),
         surface(
             16, 16,
             [](float u, float v) { return Vec((u - .5f) * 12, (v - .3f) * 12 + .23f * (u - .5f) * 12, 0); }),
         wood);
  }

  void flatWhite() {
    const Vec center(-.54f, -.12f, 0);
    auto blue = paint({.044f, .206f, .225f}, 0, .21f);
    blue.albedoMap = textures.make(1024, 512, [](float u, float v) {
      const float speckle = glm::smoothstep(.34f, .48f, noise(280 * u, 132 * v));
      return Vec(.78f + .23f * noise(12 * u, 7 * v) + .22f * noise(62 * u, 22 * v) +
                 .19f * noise(380 * u, 230 * v) - .68f * speckle);
    });
    auto ivory = paint({.82f, .755f, .635f}, 0, .19f);
    onTable("Saucer", center,
            pot({{0, .04f},
                 {.46f, .035f},
                 {.5f, .005f},
                 {.56f, .005f},
                 {.6f, .035f},
                 {.83f, .057f},
                 {1.08f, .098f},
                 {1.26f, .168f},
                 {1.33f, .213f},
                 {1.33f, .239f},
                 {1.31f, .25f},
                 {1.24f, .231f},
                 {1.06f, .167f},
                 {.79f, .12f},
                 {.57f, .108f},
                 {.51f, .101f},
                 {.48f, .085f},
                 {.42f, .08f},
                 {0, .08f}}),
            blue);
    mesh("Cup", center,
         pot({{0, .115f},
              {.29f, .112f},
              {.32f, .082f},
              {.38f, .082f},
              {.4f, .12f},
              {.51f, .18f},
              {.627f, .294f},
              {.708f, .429f},
              {.77f, .598f},
              {.807f, .796f},
              {.821f, .963f},
              {.824f, 1.04f}}),
         blue);
    mesh("Porcelain", center,
         pot({{.824f, 1.04f},
              {.824f, 1.06f},
              {.817f, 1.075f},
              {.801f, 1.083f},
              {.785f, 1.08f},
              {.773f, 1.066f},
              {.77f, 1.04f},
              {.763f, .95f},
              {.737f, .74f},
              {.68f, .532f},
              {.576f, .354f},
              {.414f, .243f},
              {.27f, .222f},
              {0, .22f}}),
         ivory);
    const std::vector<UV> handle{{.76f, .837f}, {.96f, .91f},   {1.133f, .897f}, {1.215f, .79f},
                                 {1.2f, .641f}, {1.07f, .495f}, {.88f, .385f},   {.657f, .325f}};
    mesh("Handle", center,
         surface(40, 96,
                 [&](float u, float v) {
                   UV p = curve(handle, v);
                   UV t = glm::normalize(curve(handle, v + .001f) - curve(handle, v - .001f));
                   float width = .078f + .051f * std::pow(std::abs(2 * v - 1), 7.f);
                   p += UV(-t.y, t.x) * width * std::cos(tau * glm::fract(u));
                   return Vec(p.x, -.106f * std::sin(tau * glm::fract(u)), p.y);
                 }),
         blue);
    auto coffee = paint(Vec(.84f, .735f, .605f), 0, .49f);
    coffee.albedoMap = textures.make(1024, 1024, foam);
    auto latte = surface(192, 32, [](float u, float v) {
      const float r = .768f * (1.f - v);
      return Vec(r * std::cos(tau * glm::fract(u)), r * std::sin(tau * glm::fract(u)),
                 1.002f + .017f * std::exp(-v * 70));
    });
    for (auto& p : latte.vertices) p.TexCoords = UV(.5f) + .646f * UV(p.Position);
    mesh("Flat white", center, latte, coffee);
  }

  void beans() {
    auto roast = paint({.122f, .041f, .016f}, 0, .38f);
    roast.albedoMap = textures.make(192, 192, [](float u, float v) {
      return Vec(.61f + .58f * noise(19 * u, 17 * v) + .46f * noise(77 * u, 71 * v));
    });
    auto bean = [&](int id, float x, float y, float angle, float scale) {
      auto shape = surface(88, 56, [&](float u, float v) {
        float t = tau * (v - .5f) * .5f, a = tau * glm::fract(u);
        float l = std::sin(t);
        float groove = std::exp(-square((std::sin(a) + .121f * std::sin(4 * l + id)) / .139f));
        float h = std::cos(a);
        float rough = noise(3.f * std::sin(a) + id, 21.f * v + 3.f * std::cos(a));
        float radius = (v == 0 || v == 1) ? 0.f : std::cos(t) * (.99f + .025f * rough + .076f * l);
        Vec p(.118f * l, -.081f * std::sin(a) * radius,
              .065f + .064f * radius * (h > 0 ? (.77f - .61f * groove) * std::sqrt(h) : h));
        return scale * Vec(std::cos(angle) * p.x - std::sin(angle) * p.y,
                           std::sin(angle) * p.x + std::cos(angle) * p.y, p.z);
      });
      onTable("Bean " + std::to_string(id), {x, y, 0}, shape, roast);
    };
    bean(1, -1.59f, -1.42f, 1.05f, 1.f);
    bean(2, -1.81f, -1.31f, .45f, .92f);
    bean(3, -1.32f, -1.55f, -.72f, 1.1f);
    bean(4, -1.86f, -.94f, 2.2f, .99f);
    bean(5, -2.13f, -.97f, 2.9f, .9f);
    bean(6, -1.92f, -1.465f, 1.63f, 1.07f);
  }

  void tumbler() {
    auto glass = Material::glass("Honey", 1, {.91f, .56f, .19f}, .23f, .017f, 1.51f);
    onTable(
        "Fluted tumbler", {1.335f, 1.34f, 0},
        pot({{0, .035f},      {.405f, .032f}, {.464f, .002f},  {.51f, .006f},  {.53f, .048f},  {.536f, .12f},
             {.544f, .32f},   {.57f, 1.02f},  {.589f, 1.42f},  {.595f, 1.54f}, {.595f, 1.57f}, {.59f, 1.58f},
             {.581f, 1.584f}, {.568f, 1.58f}, {.561f, 1.567f}, {.56f, 1.52f},  {.539f, 1.f},   {.504f, .25f},
             {.483f, .183f},  {.42f, .15f},   {.32f, .143f},   {0, .143f}},
            .017f),
        glass);
  }

  void placeSetting() {
    auto linen = paint({.8f, .724f, .586f}, 0, .94f);
    linen.albedoMap = textures.make(1024, 1024, [](float u, float v) {
      float thread =
          .085f * std::cos(245 * tau * u) + .09f * std::sin(352 * tau * v) + .35f * noise(812 * u, 998 * v);
      float t = std::min(u, 1.f - u);
      bool stripe = std::abs(t - .103f) < .016f || std::abs(t - .064f) < .005f || std::abs(t - .142f) < .005f;
      return (stripe ? Vec(.085f, .21f, .25f) : Vec(.79f)) * (1.f + thread);
    });
    auto cloth = [](float u, float v) {
      float z = .075f + .021f * std::sin(14 * u + 5 * v) + .013f * std::sin(28 * u - 7 * v) +
                .007f * std::sin(42 * u + 3 * v) + .014f * std::cos(13 * v + 3 * u) +
                .011f * std::sin(14 * u + 19 * v);
      float d = std::min(std::min(u, 1 - u), std::min(v, 1 - v));
      z += .013f * std::exp(-square((d - .021f) * 120));
      return Vec(1.04f + 1.85f * u + .655f * (v - .5f) + .017f * std::cos(14 * v),
                 -2.44f + 2.97f * v - .55f * u + .025f * std::sin(16 * u), z);
    };
    mesh("Linen", Vec(0), surface(128, 144, cloth), linen);
    for (int side = 0; side < 2; ++side) {
      mesh("Fold " + std::to_string(side), Vec(0),
           surface(16, 144,
                   [&](float u, float v) {
                     Vec p = cloth(float(side), v);
                     float a = u * tau * .5f;
                     return Vec(p.x + .023f * (2 * side - 1) * std::sin(a), p.y,
                                p.z * (.5f + .5f * std::cos(a)));
                   }),
           linen);
    }
    auto gold = paint({.94f, .637f, .303f}, 1, .185f);
    const Vec spoon(1.73f, -.25f, .117f);
    auto spoonPoint = [](float x, float y, float z) {
      return Vec(.921f * x + .39f * y, -.39f * x + .921f * y, z);
    };
    mesh("Bowl", spoon,
         surface(128, 36,
                 [&](float u, float v) {
                   float r = v == 1 ? 0.f : std::sin(v * tau * .5f);
                   float y = -.367f * r * std::sin(glm::fract(u) * tau);
                   return spoonPoint(.244f * r * std::cos(glm::fract(u) * tau) * (1.f - .41f * y), y,
                                     .14f * r * r + .01f * std::cos(v * tau * .5f) + .014f);
                 }),
         gold);
    mesh("Stem", spoon,
         surface(24, 100,
                 [&](float u, float v) {
                   float taper = std::sqrt(std::min(1.f, 18 * (1 - v)));
                   float width = (.042f + .05f * std::pow(v, 3.f) + .042f * std::exp(-v * 23)) * taper;
                   return spoonPoint(width * std::cos(tau * glm::fract(u)), -.331f - 1.24f * v,
                                     .131f + .035f * std::sin(4.5f * v) - .114f * v +
                                         .017f * taper * std::sin(tau * glm::fract(u)));
                 }),
         gold);
  }

  void greenery() {
    auto leaf = paint({.105f, .204f, .047f}, 0, .48f);
    leaf.albedoMap = textures.make(256, 512, [](float u, float v) {
      float d = std::abs(u - .5f);
      float vein = std::exp(-square(30 * d)) + .37f * std::exp(-square(8 * (glm::fract(12 * v - 4 * d) - .5f)));
      return Vec(.6f + .16f * noise(9 * u, 12 * v) + .15f * noise(130 * u, 190 * v) + .26f * vein - .49f * d);
    });
    onTable("Planter", {-4.15f, 1.72f, 0},
            pot({{0, 0},
                 {.31f, 0},
                 {.335f, .035f},
                 {.39f, .52f},
                 {.39f, .555f},
                 {.37f, .57f},
                 {.349f, .555f},
                 {.34f, .48f},
                 {0, .48f}}),
            paint({.46f, .225f, .092f}, 0, .75f));
    mesh("Soil", {-4.15f, 1.72f, .475f}, glass_example::lathe({{0, 0}, {.341f, 0}, {.341f, .025f}, {0, .025f}}),
         paint({.062f, .035f, .019f}, 0, .93f));
    auto branch = [](float v) {
      return Vec(-4.15f + 2.66f * v, 1.72f + 1.66f * v - .26f * std::sin(v * 3),
                 .46f - .15f * v + .25f * (1 - v) * (1.f - std::exp(-10 * v)));
    };
    mesh("Twig", Vec(0),
         surface(12, 60,
                 [&](float u, float v) {
                   return branch(v) + (.028f - .02f * v) *
                                          Vec(0, std::cos(tau * glm::fract(u)), std::sin(tau * glm::fract(u)));
                 }),
         paint({.132f, .097f, .031f}, 0, .66f));
    for (int i = 0; i < 13; ++i) {
      auto root = branch(.11f + .074f * i);
      float a = (i % 2 ? 1.684f : -.61f) + 1.21f * noise(i, 3) + .35f * (i / 12.f);
      float length = .63f + .5f * randomAt(i, 5);
      float tilt = .38f * noise(i, 6) - .058f;
      mesh("Leaf " + std::to_string(i), root,
           surface(20, 48,
                   [&](float u, float v) {
                     float t = 2 * u - 1;
                     float breadth = std::pow(std::max(0.f, std::sin(v * tau * .5f)), .67f);
                     float w = .17f * t * breadth + .048f * std::sin(6 * v);
                     float z = .065f * std::sin(4.3f * v) + .055f * std::abs(t) * breadth + v * tilt +
                               .088f * t * std::sin(5 * v + i) * breadth;
                     return length *
                            Vec(v * std::cos(a) + w * std::sin(a), v * std::sin(a) - w * std::cos(a), z);
                   }),
           leaf);
    }
  }

  void window() {
    const auto softbox = [&](std::string name, Vec p, Vec size, Vec emission) {
      auto m = paint(Vec(0), 0, 1);
      m.emissiveFactor = emission;
      box(name, p, size, m);
    };
    softbox("Window", {-5, -.81f, 2.7f}, {.04f, 3.85f, 5.3f}, {4.9f, 5.3f, 6.45f});
    softbox("Skylight", {2.9f, 7.7f, 2.2f}, {3, .04f, 4.3f}, {2.3f, 2.72f, 3.1f});
    softbox("Bounce", {3.7f, -2.1f, 2.2f}, {.04f, 3, 4}, {.83f, .78f, .71f});
    const auto frame = paint({.06f, .04f, .025f}, 0, .64f);
    for (int i = -2; i <= 2; ++i)
      box("Mullion " + std::to_string(i), {-4.75f, 1.97f + 2.4f * i, 2.9f}, {.12f, .19f, 6}, frame);
    box("Transom", {-4.75f, 2.5f, 3.24f}, {.12f, 10, .165f}, frame);
  }
};

void run(ExampleApp& app, const std::string& mode) {
  raisim::World world;
  path_example::Textures textures;
  RayraiWindow viewer(world, 1280, 800, RayraiWindow::ThreadingMode::SingleThread);
  auto q = RenderQualitySettings::preset(RenderQualityPreset::High);
  q.pathTracingEnabled = mode != "--raster";
  q.pathTracingSamples = app.capture.active() ? 16 : 2;
  q.pathTracingMaxSamples = 8192;
  q.pathTracingMaxBounces = 12;
  q.proceduralSkyBackgroundEnabled = q.addViewerFillLights = q.reflectiveGround = false;
  q.autoExposureEnabled = q.bloomEnabled = q.depthOfFieldEnabled = q.heightFogEnabled = false;
  q.fogDensity = 0;
  q.mainLightAmbient = {.14f, .16f, .21f};
  q.mainLightDiffuse = q.mainLightSpecular = Vec(0);

  q.pbrExposure = 1.f;
  viewer.setRenderQualitySettings(q);
  viewer.setLinearHdrRenderingEnabled(true);
  AdditionalLight sun;
  sun.type = LightType::POINT;
  sun.position = {-10.f, 6.1f, 8.6f};
  sun.diffuse = sun.specular = {2.75f, 2.12f, 1.52f};
  sun.linear = sun.quadratic = 0;
  sun.radius = .47f;
  viewer.addAdditionalLight(sun);

  Cafe cafe{viewer, textures};
  cafe.table();
  cafe.flatWhite();
  cafe.beans();
  cafe.tumbler();
  cafe.placeSetting();
  cafe.greenery();
  cafe.window();
  viewer.updateObjectLists();
  auto& camera = viewer.getCamera();
  camera.position = {0, -6.5f, 5.05f};
  camera.target = {0, .04f, .615f};
  camera.front = glm::normalize(camera.target - camera.position);
  camera.up = camera.worldUp = {0, 0, 1};
  camera.yaw = glm::degrees(std::atan2(camera.front.y, camera.front.x));
  camera.pitch = glm::degrees(std::asin(camera.front.z));
  camera.zoom = 26.4f;
  camera.nearPlane = camera.zNear = .05f;
  camera.farPlane = camera.zFar = 100;
  camera.setCameraFixedTarget(false);
  camera.setCameraFixedDistance(false);
  if (mode == "--benchmark") return path_example::benchmark(viewer, q, 16);
  while (!app.quit) {
    app.processEvents();
    app.beginFrame();
    app.renderViewer(viewer);
    ImGui::Begin("Window light");
    ImGui::Text("Accumulated %d paths per pixel", viewer.pathTracingSampleCount());
    bool changed = ImGui::Checkbox("Path tracing", &q.pathTracingEnabled);
    changed |= ImGui::SliderInt("Paths per frame", &q.pathTracingSamples, 1, 16);
    changed |= ImGui::SliderInt("Bounces", &q.pathTracingMaxBounces, 1, 24);
    changed |= ImGui::Checkbox("Denoise", &q.pathTracingDenoise);
    if (changed) viewer.setPathTracingSettings(q);
    ImGui::End();
    app.endFrame();
  }
}
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (argc > 2 || (!mode.empty() && mode != "--raster" && mode != "--benchmark")) {
    std::cerr << "Usage: rayrai_flat_white [--raster | --benchmark]\n";
    return 2;
  }
  ExampleApp app;
  if (!app.init("Rayrai | Flat white", 1280, 800, mode != "--benchmark")) return 1;
  SDL_GL_SetSwapInterval(0);
  try {
    run(app, mode);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    app.shutdown();
    return 1;
  }
  app.shutdown();
  return 0;
}
