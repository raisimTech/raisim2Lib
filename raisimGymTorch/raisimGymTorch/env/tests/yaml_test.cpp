//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#include <iostream>
#include <string>

#include "Yaml.hpp"

namespace {

int failures = 0;

void expect(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAILED: " << what << std::endl;
    ++failures;
  }
}

bool parses(const std::string& text, Yaml::Node& root) {
  try {
    Yaml::Parse(root, text);
    return true;
  } catch (const Yaml::Exception&) {
    return false;
  }
}

void sequenceAtKeyIndentation() {
  for (const std::string text : {"terrain:\n  types:\n  - rough\n  - gaps\n  levels: 10\nseed: 1\n",
                                 "terrain:\n  types:\n    - rough\n    - gaps\n  levels: 10\nseed: 1\n",
                                 "terrain:\n  types:   # comment\n  - rough\n  - gaps\n  levels: 10\nseed: 1\n"}) {
    Yaml::Node root;
    expect(parses(text, root), "parses:\n" + text);
    const Yaml::Node& node = root;
    expect(node["terrain"]["types"].IsSequence() && node["terrain"]["types"].Size() == 2, "two entries:\n" + text);
    expect(node["terrain"]["types"][0].As<std::string>() == "rough", "first entry:\n" + text);
    expect(node["terrain"]["types"][1].As<std::string>() == "gaps", "second entry:\n" + text);
    expect(node["terrain"]["types"][2].IsNone(), "past the end is none:\n" + text);
    expect(node["terrain"]["levels"].As<int>() == 10, "the next key keeps its value:\n" + text);
    expect(node["seed"].As<int>() == 1, "the next top-level key keeps its value:\n" + text);
  }
}

void sequenceOfMapsAtKeyIndentation() {
  Yaml::Node root;
  expect(parses("bodies:\n- name: a\n  mass: 1\n- name: b\n  mass: 2\ngravity: -9.81\n", root),
         "sequence of maps parses");
  const Yaml::Node& node = root;
  expect(node["bodies"].Size() == 2 && node["bodies"][1]["name"].As<std::string>() == "b" &&
         node["bodies"][1]["mass"].As<int>() == 2 && node["gravity"].As<double>() == -9.81,
         "sequence of maps keeps its entries and the next key");
}

void nestedSequences() {
  Yaml::Node root;
  expect(parses("- key:\n  - a\n  - b\n  other: 1\n- last\n", root), "a sequence inside a sequence item parses");
  const Yaml::Node& node = root;
  expect(node.Size() == 2 && node[0]["key"].Size() == 2 && node[0]["key"][1].As<std::string>() == "b" &&
         node[0]["other"].As<int>() == 1 && node[1].As<std::string>() == "last",
         "a sequence inside a sequence item keeps its entries and its siblings");
}

void constIndexOfNonSequence() {
  Yaml::Node root;
  expect(parses("a: 1\n", root), "map parses");
  const Yaml::Node& node = root;
  expect(node["a"][0].IsNone() && node["a"].As<int>() == 1, "indexing a scalar gives none and keeps it");
}

void malformedDocumentsStillFail() {
  Yaml::Node root;
  expect(!parses("- a\nb: 1\n", root), "a root sequence followed by a map entry fails");
  expect(!parses("k:\n  - a\n  b: 1\n", root), "a map entry after an indented sequence fails");
}

}  // namespace

int main() {
  sequenceAtKeyIndentation();
  sequenceOfMapsAtKeyIndentation();
  nestedSequences();
  constIndexOfNonSequence();
  malformedDocumentsStillFail();
  if (failures == 0) std::cout << "yaml_test passed" << std::endl;
  return failures == 0 ? 0 : 1;
}
