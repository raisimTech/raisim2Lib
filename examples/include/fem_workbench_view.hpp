// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
#pragma once

#include <algorithm>
#include <cmath>

#include "rayrai/Camera.hpp"

namespace fem_workbench {
inline void updateMeshCameraClipping(raisin::Camera& camera) {
  const float distance =
      glm::distance(camera.position, camera.getTargetPosition());
  camera.nearPlane = camera.zNear = std::max(1.01e-6f, distance * .001f);
  camera.farPlane = camera.zFar = std::max(1e-4f, distance * 10.f);
}
inline bool orthographic(const raisin::Camera& camera) {
  return camera.getProjectionMode() ==
         raisin::Camera::ProjectionMode::ORTHOGRAPHIC;
}
inline float viewHeight(const raisin::Camera& camera, float distance) {
  return 2.f * distance * std::tan(.5f * glm::radians(camera.zoom));
}
inline void zoomMeshAt(raisin::Camera& camera, const glm::vec3& point,
                       float factor) {
  glm::vec3 offset = camera.target - point;
  if (orthographic(camera)) {
    const auto front = glm::normalize(camera.target - camera.position);
    offset -= glm::dot(offset, front) * front;
    const float before = camera.orthoScale;
    camera.orthoScale = std::max(
        viewHeight(camera, camera.minimumOrbitDistance()), before * factor);
    factor = camera.orthoScale / before;
  } else {
    const float before = glm::distance(camera.position, camera.target);
    camera.moveForward(std::log(factor) / std::log(1.2f));
    camera.update(false);
    factor = glm::distance(camera.position, camera.target) / before;
  }
  camera.target += (factor - 1.f) * offset;
  camera.update(false);
  updateMeshCameraClipping(camera);
}
inline void setOrbitDistance(raisin::Camera& camera, float distance) {
  camera.setCameraFixedDistance(false);
  camera.position = camera.target +
                    glm::normalize(camera.position - camera.target) * distance;
  camera.setCameraFixedDistance(true);
  camera.update(false);
}
inline void toggleProjection(raisin::Camera& camera, float extent) {
  using Mode = raisin::Camera::ProjectionMode;
  if (orthographic(camera)) {
    camera.setProjectionMode(Mode::PERSPECTIVE);
    setOrbitDistance(camera, camera.orthoScale / viewHeight(camera, 1.f));
  } else {
    const float distance = glm::distance(camera.position, camera.target);
    camera.orthoScale = viewHeight(camera, distance);
    camera.setProjectionMode(Mode::ORTHOGRAPHIC);
    if (distance < extent) setOrbitDistance(camera, 1.6f * extent);
  }
  updateMeshCameraClipping(camera);
}
inline void orbitMeshCamera(raisin::Camera& camera, float yaw, float pitch) {
  camera.yaw -= yaw;
  camera.pitch = std::clamp(camera.pitch + pitch, -89.f, 89.f);
  camera.update(false);
}
inline void frameMeshCamera(raisin::Camera& camera, const glm::vec3& low,
                            const glm::vec3& high) {
  camera.releaseTarget();
  const float extent = std::max(glm::length(high - low), 1e-9f);
  camera.setMinimumOrbitDistance(std::max(1e-6f, extent * .01f));
  const glm::vec3 offset = extent * glm::vec3(1.1f, -1.45f, .85f) /
                           std::min(1.f, std::max(camera.aspect, .1f));
  camera.target = low + .5f * (high - low);
  camera.position = camera.target + offset;
  const glm::vec3 direction = glm::normalize(camera.target - camera.position);
  camera.yaw = glm::degrees(std::atan2(direction.y, direction.x));
  camera.pitch = glm::degrees(std::asin(direction.z));
  camera.zoom = 45.f;
  camera.orthoScale = viewHeight(camera, glm::length(offset));
  camera.setCameraFixedTarget(true);
  camera.setCameraFixedDistance(true);
  camera.update(false);
  updateMeshCameraClipping(camera);
}
}  // namespace fem_workbench
