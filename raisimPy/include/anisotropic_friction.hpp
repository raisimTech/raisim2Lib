#pragma once

#include "converter.hpp"

template<class T>
void bindContactMaterials(nanobind::class_<T>& cls) {
  namespace nb = nanobind;
  if constexpr (requires { &T::setContactTrackingEnabled; }) {
    cls.def("setContactTrackingEnabled", &T::setContactTrackingEnabled, nb::arg("enabled"),
            nb::arg("max_distance") = .02)
       .def("isContactTrackingEnabled", &T::isContactTrackingEnabled)
       .def("clearContactHistory", &T::clearContactHistory)
       .def("setContactAreaCompliance", &T::setContactAreaCompliance, nb::arg("index"),
            nb::arg("stiffness"), nb::arg("damping"), nb::arg("area"))
       .def("getContactHistory", [](const T& self, size_t index) -> nb::object {
         const auto h = self.getContactHistory(index);
         if (!h) return nb::none();
         nb::dict result;
         result["id"] = h->id;
         result["age"] = h->age;
         result["area"] = h->area;
         result["slip_distance"] = h->slipDistance;
         result["tangential_displacement"] = convert_vec_to_np(h->tangentialDisplacement);
         result["elastic_displacement"] = convert_vec_to_np(h->elasticDisplacement);
         return result;
       }, nb::arg("index"), "Return a copy of one rigid contact's history, or None for an untracked point.");
  }
  if constexpr (requires { &T::setMaterialPairAreaCompliance; }) {
    cls.def("setMaterialPairAreaCompliance", &T::setMaterialPairAreaCompliance,
            nb::arg("first"), nb::arg("second"), nb::arg("stiffness"), nb::arg("damping"), nb::arg("area"))
       .def("getMaterialPairContactArea", &T::getMaterialPairContactArea, nb::arg("first"), nb::arg("second"))
       .def("setMaterialPairTangentialCompliance", &T::setMaterialPairTangentialCompliance,
            nb::arg("first"), nb::arg("second"), nb::arg("stiffness"), nb::arg("damping"))
       .def("clearMaterialPairTangentialCompliance", &T::clearMaterialPairTangentialCompliance,
            nb::arg("first"), nb::arg("second"))
       .def("getMaterialPairTangentialCompliance", [](const T& self, const std::string& first,
                                                      const std::string& second) -> nb::object {
         const auto law = self.getMaterialPairTangentialCompliance(first, second);
         if (!law.stiffness) return nb::none();
         nb::dict result;
         result["stiffness"] = law.stiffness;
         result["damping"] = law.damping;
         return result;
       }, nb::arg("first"), nb::arg("second"));
  }
  if constexpr (requires { &T::getMaterialPairCompliance; }) {
    using Model = typename decltype(std::declval<const T&>().getMaterialPairCompliance("", ""))::Model;
    const auto parseModel = [](const std::string& model) {
      if (model == "linear") return Model::Linear;
      if (model == "hunt_crossley") return Model::HuntCrossley;
      throw std::invalid_argument("model must be linear or hunt_crossley");
    };
    if constexpr (requires { &T::setContactCompliance; }) {
      cls.def("setContactCompliance", [parseModel](T& self, size_t index, double stiffness, double damping,
                                                  const std::string& model) {
        self.setContactCompliance(index, stiffness, damping, parseModel(model));
      }, nb::arg("index"), nb::arg("stiffness"), nb::arg("damping"), nb::arg("model") = "linear",
         "Override one rigid contact between integrate1 and integrate2, for this step only.")
         .def("clearContactCompliance", &T::clearContactCompliance, nb::arg("index"),
              "Use hard contact at this point for this step only.");
    }
    cls.def("setMaterialPairCompliance", [parseModel](T& self, const std::string& first, const std::string& second,
                                                      double stiffness, double damping, const std::string& model) {
      self.setMaterialPairCompliance(first, second, stiffness, damping, parseModel(model));
    }, nb::arg("first"), nb::arg("second"), nb::arg("stiffness"), nb::arg("damping"), nb::arg("model") = "linear",
       "Apply a spring and damper at each rigid contact point.")
       .def("clearMaterialPairCompliance", &T::clearMaterialPairCompliance, nb::arg("first"), nb::arg("second"))
       .def("getMaterialPairCompliance", [](const T& self, const std::string& first,
                                           const std::string& second) -> nb::object {
         const auto law = self.getMaterialPairCompliance(first, second);
         if (law.stiffness == 0.) return nb::none();
         nb::dict result;
         if constexpr (requires { &T::getMaterialPairContactArea; }) {
           const double area = self.getMaterialPairContactArea(first, second);
           if (area > 0.) result["area"] = area;
         }
         result["model"] = law.model == Model::Linear ? "linear" : "hunt_crossley";
         result["stiffness"] = law.stiffness;
         result["damping"] = law.damping;
         return result;
       }, nb::arg("first"), nb::arg("second"), "Return per-point contact properties or None for hard contact.");
  }
  if constexpr (requires { &T::getAnisotropicFriction; }) {
    cls.def("setAnisotropicFriction", [](T& self, const std::string& first, const std::string& second,
                                         const NDArray& axis, double along, double across,
                                         std::optional<double> staticAlong, std::optional<double> staticAcross,
                                         double transitionSpeed) {
      self.setAnisotropicFriction(first, second, convert_np_to_vec<3>(axis), along, across,
                                  staticAlong.value_or(along), staticAcross.value_or(across), transitionSpeed);
    }, nb::arg("first"), nb::arg("second"), nb::arg("local_axis"), nb::arg("along"), nb::arg("across"),
       nb::arg("static_along") = nb::none(), nb::arg("static_across") = nb::none(),
       nb::arg("transition_speed") = 1e-3,
       "Set sliding friction along and across a local axis on the first material's body or link.")
       .def("getAnisotropicFriction", [](const T& self, const std::string& first,
                                         const std::string& second) -> nb::object {
         const auto* pair = self.getAnisotropicFriction(first, second);
         if (!pair) return nb::none();
         nb::dict result;
         result["axis_material"] = pair->axisMaterial;
         result["other_material"] = pair->otherMaterial;
         result["local_axis"] = convert_vec_to_np(pair->localAxis);
         result["across"] = pair->across;
         result["static_across"] = pair->staticAcross;
         return result;
       }, nb::arg("first"), nb::arg("second"), "Return directional properties or None for isotropic friction.");
  }
}
