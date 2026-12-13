//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#include <iostream>
#include <limits>
#include <random>
#include <set>

#include "VectorizedEnvironment.hpp"

namespace {

int failures = 0;

void expect(bool condition, const char* what) {
  if (condition) return;
  std::cerr << "FAILED: " << what << std::endl;
  failures++;
}

struct Draw {
  EigenRowMajorMat samples;
  EigenVec logProb;
};

Draw draw(raisim::NormalSampler& sampler, int agents, int dim) {
  EigenRowMajorMat mean = EigenRowMajorMat::Zero(agents, dim);
  EigenVec std = EigenVec::Ones(dim);
  Draw result{EigenRowMajorMat::Zero(agents, dim), EigenVec::Zero(agents)};
  sampler.sample(mean, std, result.samples, result.logProb);
  return result;
}

bool finite(const Draw& result) { return result.samples.allFinite() && result.logProb.allFinite(); }

}  // namespace

int main() {
  constexpr int kDim = 3;

  omp_set_num_threads(2);
  raisim::NormalSampler sampler(kDim);
  sampler.seed(7);
  expect(finite(draw(sampler, 16, kDim)), "a sampler made before any environment samples");

  omp_set_num_threads(8);
  const Draw wide = draw(sampler, 64, kDim);
  expect(finite(wide), "a sampler samples after the OpenMP team grows");
  std::set<float> firstNoise;
  for (int agent = 0; agent < 64; agent++) firstNoise.insert(wide.samples(agent, 0));
  expect(firstNoise.size() == 64, "threads that joined the team draw from distinct streams");

  omp_set_num_threads(1);
  sampler.seed(3);
  const Draw first = draw(sampler, 1, kDim);
  sampler.seed(3);
  const Draw again = draw(sampler, 1, kDim);
  expect(first.samples == again.samples, "reseeding repeats the noise");

  raisim::NormalSampler other(kDim);
  other.seed(3);
  expect(draw(other, 1, kDim).samples == first.samples, "two samplers with one seed draw the same noise");

  // Streams 1 to 7 of the largest seed wrap around 2^32: by reseeding, and by growing a new sampler.
  constexpr int kLargest = std::numeric_limits<int>::max();
  raisim::NormalSampler largest(kDim);
  largest.seed(kLargest);
  sampler.seed(kLargest);
  omp_set_num_threads(8);
  for (auto* seeded : {&largest, &sampler}) {
    const Draw result = draw(*seeded, 64, kDim);
    std::set<float> noise;
    for (int agent = 0; agent < 64; agent++) noise.insert(result.samples(agent, 0));
    expect(finite(result) && noise.size() == 64, "the largest seed gives distinct streams");
  }
  omp_set_num_threads(1);
  largest.seed(kLargest);
  std::mt19937 reference(static_cast<std::uint32_t>(kLargest));
  std::normal_distribution<float> normal(0.f, 1.f);
  expect(draw(largest, 1, kDim).samples(0, 0) == normal(reference), "stream 0 of the largest seed is seeded with it");

  if (failures != 0) return 1;
  std::cout << "normal_sampler_test passed" << std::endl;
  return 0;
}
