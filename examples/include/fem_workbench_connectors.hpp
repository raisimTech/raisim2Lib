// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
#pragma once

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

#include "fem_surface_projection.hpp"

namespace fem_workbench {
class ElasticConnections {
  using Row = std::vector<LinearElasticity::ConstraintTerm>;
  using Link = LinearElasticity::ElasticCoupling;
  using Field = std::vector<Vec<3>>;
  using V = Eigen::Vector3d;
  struct Component {
    size_t condition;
    V direction;
    bool rotation;
    Link link;
  };
  struct Contact {
    size_t condition;
    unsigned int node;
    V normal;
    double area, gap, stiffness, friction;
    std::array<Row, 3> relative;
    V delta = V::Zero();
    bool trial = true;

    V motion(const Field& u) const {
      V result;
      for (int i = 0; i < 3; ++i) result[i] = evaluate(relative[i], u);
      return result;
    }
    Row along(const V& axis) const {
      Row row;
      for (int i = 0; i < 3; ++i)
        if (axis[i] != 0.)
          for (auto term : relative[i]) {
            term.weight *= axis[i];
            row.push_back(term);
          }
      return row;
    }
    double compression(const V& d) const {
      return stiffness * std::max(0., -gap - normal.dot(d));
    }
    V frictionForce(const V& d) const {
      const V slip = d - normal * normal.dot(d);
      const double cap = friction * compression(d);
      if (slip.norm() * stiffness <= cap) return -stiffness * slip;
      return -cap * slip.normalized();
    }
    bool active() const { return trial || gap + normal.dot(delta) <= 0.; }
    void linearize(std::vector<Link>& links) const {
      if (!active()) return;
      links.push_back({along(normal), stiffness, -gap});
      if (!friction) return;
      const V slip = delta - normal * normal.dot(delta);
      const double cap = friction * compression(delta);
      if (stiffness * slip.norm() <= cap) {
        const V tangent = normal.unitOrthogonal();
        links.push_back({along(tangent), stiffness});
        links.push_back({along(normal.cross(tangent)), stiffness});
      } else {
        const V direction = slip.normalized();
        links.push_back({along(direction), 0., 0., -cap});
        if (cap > 0.)
          links.push_back({along(normal.cross(direction)), cap / slip.norm()});
      }
    }
    bool update(const Field& u) {
      const V next = motion(u);
      const bool closed = gap + normal.dot(next) <= 0.;
      bool changed = closed != active();
      if (closed && !changed && friction > 0.) {
        const V slip = delta - normal * normal.dot(delta);
        const double limit = friction * compression(delta);
        V predicted = -stiffness * (next - normal * normal.dot(next));
        if (stiffness * slip.norm() > limit) {
          const V side = normal.cross(slip.normalized());
          predicted = -limit * (slip.normalized() + side * (side.dot(next) / slip.norm()));
        }
        changed = (predicted - frictionForce(next)).norm() >
                  1e-8 * std::max(1., compression(next));
      }
      trial = false;
      delta = next;
      return changed;
    }
  };

  static double evaluate(const Row& row, const Field& u) {
    double q = 0.;
    for (const auto& t : row) q += t.weight * u.at(t.node)[t.axis];
    return q;
  }
  std::vector<Component> components_;
  std::vector<Contact> contacts_;

 public:
  void add(size_t index, const V& direction, bool rotation, Row terms, double k) {
    if (!std::isfinite(k) || k < 0.)
      throw std::invalid_argument("Connector stiffness must be finite and nonnegative");
    if (k > 0.) components_.push_back({index, direction, rotation, {std::move(terms), k}});
  }
  template <class Rotation>
  static Row projectedMotion(const LinearElasticity& solver, unsigned int node,
                             const SurfaceProjection::Result& p, unsigned int k,
                             const V& offset, double eps, Rotation rotation) {
    Row row;
    row.push_back({node, k, 1.});
    for (int j = 0; j < 3; ++j)
      if (p.weights[j] != 0.) row.push_back({p.face[j], k, -p.weights[j]});
    const V arm = offset.cross(V::Unit(k));
    if (arm.norm() > eps) {
      LinearElasticity::CouplingPatch target;
      target.nodes.assign(p.face.begin(), p.face.end());
      target.weights.assign(3, 1. / 3.);
      for (auto term : rotation(solver, target, Vec<3>{arm[0], arm[1], arm[2]})) {
        term.weight *= -1.;
        row.push_back(term);
      }
    }
    return row;
  }
  template <class Rotation>
  void addContact(const LinearElasticity& solver, const Condition& c, size_t index,
                  const std::vector<LinearElasticity::Material>& materials,
                  Rotation rotation) {
    const double mu = c.kind == Kind::Contact ? 0. : c.friction;
    if (c.faces.empty() || c.targetFaces.empty() || !(c.tolerance > 0.) ||
        !std::isfinite(c.tolerance) || !std::isfinite(mu) || mu < 0. ||
        !std::isfinite(c.penalty) || c.penalty < 0.)
      throw std::invalid_argument("Check contact faces, search distance, penalty and friction");
    const auto& x = solver.mesh().vertices;
    const auto& boundary = solver.boundaryFaces();
    const auto normal = [&](size_t face) -> V {
      const auto& v = boundary.at(face).vertices;
      return (x[v[1]].e() - x[v[0]].e()).cross(x[v[2]].e() - x[v[0]].e());
    };
    const auto modulus = [&](size_t f) {
      return materials.at(materials.size() == 1 ? 0 : boundary.at(f).element).youngsModulus;
    };
    struct Area {
      V normal = V::Zero();
      double area = 0., modulus = 0.;
    };
    std::map<unsigned int, Area> patch;
    for (const auto f : c.faces) {
      const V n = normal(f);
      for (const auto v : boundary.at(f).vertices) {
        auto& a = patch[v];
        a.normal += n;
        a.area += n.norm() / 6.;
        a.modulus += n.norm() / 6. * modulus(f);
      }
    }
    const SurfaceProjection surface(solver, c.targetFaces);
    const size_t start = contacts_.size();
    for (const auto& [node, a] : patch) {
      const V toward = -a.normal.normalized();
      const auto p = surface.project(x[node].e(), &toward);
      if (p.distance > c.tolerance * c.tolerance) continue;
      const size_t face = c.targetFaces.at(p.order);
      const V n = normal(face).normalized();
      V offset = x[node].e();
      for (int j = 0; j < 3; ++j) {
        if (node == p.face[j]) throw std::runtime_error("Contact surfaces must be distinct");
        offset -= p.weights[j] * x[p.face[j]].e();
      }
      const double gap = n.dot(offset);
      const double eps = 1e-10 * std::sqrt(a.area);
      if ((offset - gap * n).norm() > eps) continue;
      const double penalty = c.penalty > 0. ? c.penalty :
          50. * std::min(a.modulus / a.area, modulus(face)) / std::sqrt(a.area);
      Contact point{index, node, n, a.area, std::abs(gap) < eps ? 0. : gap,
                    penalty * a.area, mu, {}};
      for (unsigned int k = 0; k < 3; ++k)
        point.relative[k] = projectedMotion(solver, node, p, k, offset, eps, rotation);
      contacts_.push_back(std::move(point));
    }
    if (contacts_.size() == start)
      throw std::runtime_error("No opposing contact faces within the search distance");
  }
  void configure(LinearElasticity& solver, const Field* saved = nullptr) {
    std::vector<Link> links;
    for (const auto& c : components_) links.push_back(c.link);
    for (auto& p : contacts_) {
      if (saved) {
        p.delta = p.motion(*saved);
        p.trial = false;
      }
      p.linearize(links);
    }
    solver.setElasticCouplings(std::move(links));
  }
  void solve(LinearElasticity& solver) {
    for (int iteration = 0; iteration < 60; ++iteration) {
      solver.solve();
      bool changed = false;
      for (auto& p : contacts_) changed |= p.update(solver.displacements());
      if (!changed) return;
      configure(solver);
    }
    throw std::runtime_error("Contact did not converge. Check gaps, supports, friction and mesh.");
  }
  template <class Result>
  void recover(size_t index, const LinearElasticity& solver, Result& result) const {
    const auto& u = solver.displacements();
    for (const auto& c : components_) {
      if (c.condition != index) continue;
      const V value = -c.link.stiffness * evaluate(c.link.terms, u) * c.direction;
      (c.rotation ? result.moment : result.force) += value;
    }
    for (const auto& p : contacts_) {
      if (p.condition != index) continue;
      const V d = p.motion(u);
      const double force = p.compression(d);
      const V shear = p.frictionForce(d);
      const V f = force * p.normal + shear;
      result.force += f;
      result.moment += (solver.mesh().vertices[p.node].e() - result.center).cross(f);
      result.area += p.area;
      result.compression = std::min(result.compression, -force / p.area);
      result.shear = std::max(result.shear, shear.norm() / p.area);
      result.penetration = std::max(result.penetration, force / p.stiffness);
      if (force > 0.) ++result.closed;
      ++result.candidates;
    }
  }
};
}  // namespace fem_workbench
