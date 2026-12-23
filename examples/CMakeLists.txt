cmake_minimum_required(VERSION 3.10)
project(raisim_examples LANGUAGES CXX)

#==
# Dependencies
#==

if(RAISIM_PREFIX)
    list(APPEND CMAKE_PREFIX_PATH "${RAISIM_PREFIX}")
endif()
if(RAYRAI_PREFIX)
    list(APPEND CMAKE_PREFIX_PATH "${RAYRAI_PREFIX}")
endif()

find_package(raisim CONFIG REQUIRED)
find_package(Eigen3 REQUIRED HINTS ${Eigen3_HINT})
find_package(rayrai CONFIG REQUIRED)

if(TARGET glm::glm AND NOT TARGET glm)
    add_library(glm ALIAS glm::glm)
endif()

if(WIN32)
    # Keep example executables inside the build tree (not under the prebuilt package folders).
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/bin")
    file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/../rsc" DESTINATION "${CMAKE_BINARY_DIR}/bin")

    function(copy_runtime_dlls_from _source_dir)
        if(EXISTS "${_source_dir}")
            file(GLOB _runtime_dlls "${_source_dir}/*.dll")
            if(_runtime_dlls)
                file(COPY ${_runtime_dlls} DESTINATION "${CMAKE_BINARY_DIR}/bin")
            endif()
            if(EXISTS "${_source_dir}/openusd")
                file(COPY "${_source_dir}/openusd" DESTINATION "${CMAKE_BINARY_DIR}/bin")

                # OpenUSD plugInfo paths resolve plugin DLLs relative to this subtree.
                file(GLOB _openusd_runtime_dlls "${_source_dir}/usd_*.dll")
                if(_openusd_runtime_dlls)
                    file(COPY ${_openusd_runtime_dlls} DESTINATION "${CMAKE_BINARY_DIR}/bin/openusd")
                endif()
            endif()
        endif()
    endfunction()

    # Make examples runnable without sourcing env scripts by copying runtime DLLs next to executables.
    if(DEFINED RAISIM_PREFIX)
        copy_runtime_dlls_from("${RAISIM_PREFIX}")
        copy_runtime_dlls_from("${RAISIM_PREFIX}/bin")
        copy_runtime_dlls_from("${RAISIM_PREFIX}/lib")
    endif()
    if(DEFINED RAYRAI_PREFIX AND NOT RAYRAI_PREFIX STREQUAL "")
        copy_runtime_dlls_from("${RAYRAI_PREFIX}")
        copy_runtime_dlls_from("${RAYRAI_PREFIX}/bin")
        copy_runtime_dlls_from("${RAYRAI_PREFIX}/lib")
    endif()

    set(_vcpkg_root "$ENV{VCPKG_ROOT}")
    if(_vcpkg_root STREQUAL "" AND EXISTS "C:/vcpkg")
        set(_vcpkg_root "C:/vcpkg")
    endif()
    if(NOT _vcpkg_root STREQUAL "")
        copy_runtime_dlls_from("${_vcpkg_root}/installed/x64-windows/bin")
        copy_runtime_dlls_from("${_vcpkg_root}/installed/x64-windows/debug/bin")
    endif()
else()
    file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/../rsc" DESTINATION ${CMAKE_BINARY_DIR}/examples)
endif()

include_directories ( ${EIGEN3_INCLUDE_DIRS} )

#==
# Build Targets
#==

function(create_executable app_name file_name)
    add_executable(${app_name} ${file_name})
    set_target_properties(${app_name} PROPERTIES MACOSX_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/../raisim/mac/lib")
    if(WIN32)
        target_link_libraries(${app_name} PUBLIC raisim::raisim Ws2_32 Winmm)
        target_compile_definitions(${app_name} PRIVATE EIGEN_HAS_STD_RESULT_OF=0)
        target_compile_options(${app_name} PRIVATE "/MP")
    else()
        target_link_libraries(${app_name} PUBLIC raisim::raisim pthread)
        target_compile_options(${app_name} PRIVATE "$<$<CONFIG:RELEASE>:-O3>")
        target_compile_options(${app_name} PRIVATE "$<$<CONFIG:DEBUG>:-O0>")
        if(EXAMPLES_RPATH)
            set_target_properties(${app_name} PROPERTIES
                BUILD_RPATH "${EXAMPLES_RPATH}"
            )
        endif()
    endif()

    if(MSVC)
        # Template-heavy examples can exceed the default COFF section limit.
        target_compile_options(${app_name} PRIVATE /bigobj)
    endif()

    if(APPLE)
        execute_process(COMMAND sysctl -q hw.optional.arm64
                OUTPUT_VARIABLE _sysctl_stdout
                ERROR_VARIABLE _sysctl_stderr
                RESULT_VARIABLE _sysctl_result
                )
        if(_sysctl_result EQUAL 0 AND _sysctl_stdout MATCHES "hw.optional.arm64: 1")
            target_compile_options(${app_name} PRIVATE -mcpu=apple-m1)
        endif()
    endif()

    target_include_directories(${app_name} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    register_server_example(${app_name} ${file_name})
endfunction()

# Viewers list the RaisimServer examples next to them from raisim_server_examples.tsv.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ServerExamples.cmake")
function(register_server_example app_name file_name)
    raisim_server_example_facts("${CMAKE_CURRENT_SOURCE_DIR}" ${app_name} ${file_name} _server _category _title _signature)
    if(_server)
        get_property(_entries GLOBAL PROPERTY RAISIM_SERVER_EXAMPLES)
        set_property(GLOBAL PROPERTY RAISIM_SERVER_EXAMPLES "${_entries}${app_name}\t${_category}\t${_title}\n")
    endif()
endfunction()

function(create_rayrai_executable app_name file_name)
    create_executable(${app_name} ${file_name})
    target_link_libraries(${app_name} PRIVATE rayrai)
endfunction()

# server examples
# Basics and object lifecycle.
create_executable(primitive_grid src/server/basics/primitive_grid.cpp)
create_executable(mesh_stack src/server/basics/mesh_stack.cpp)
create_executable(compound_object src/server/basics/compound_object.cpp)
create_executable(dynamic_object_addition src/server/basics/dynamic_object_addition.cpp)
create_executable(ycb_objects src/server/basics/ycb_objects.cpp)
create_executable(model_asset_pipeline src/server/assets/model_asset_pipeline.cpp)

# Materials and terrain.
create_executable(material_restitution src/server/materials/material_restitution.cpp)
create_executable(material_static_friction src/server/materials/material_static_friction.cpp)
create_executable(procedural_heightmap src/server/terrain/procedural_heightmap.cpp)
create_executable(heightmap_from_png src/server/terrain/heightmap_from_png.cpp)
create_executable(dynamic_heightmap src/server/terrain/dynamic_heightmap.cpp)
create_executable(heightmap_mesh_drop src/server/terrain/heightmap_mesh_drop.cpp)
create_executable(blocky_heightmap_drop src/server/terrain/blocky_heightmap_drop.cpp)
create_executable(voxel_map_ray_casting src/server/terrain/voxel_map_ray_casting.cpp)
create_executable(voxel_map_collision src/server/terrain/voxel_map_collision.cpp)

# Sensors.
create_executable(ray_casting src/server/sensors/ray_casting.cpp)
create_executable(large_scale_ray_test src/server/sensors/large_scale_ray_test.cpp)
create_executable(ray_scan_lidar src/server/sensors/ray_scan_lidar.cpp)
create_executable(sensor_suite src/server/sensor_suite.cpp)
create_executable(force_tactile_sensors src/server/sensors/force_tactile_sensors.cpp)
target_compile_features(force_tactile_sensors PRIVATE cxx_std_20)
create_executable(imu_sensor_model src/server/sensors/imu_sensor_model.cpp)
target_compile_features(imu_sensor_model PRIVATE cxx_std_20)
create_executable(drone_navigation_sensors src/server/sensors/drone_navigation_sensors.cpp)
target_compile_features(drone_navigation_sensors PRIVATE cxx_std_20)

# Robots and control.
create_executable(wheeled_robot_force_control src/server/robots/wheeled_robot_force_control.cpp)
create_executable(templated_tracked_robot src/server/robots/templated_tracked_robot.cpp)
create_executable(minitaur_pd src/server/robots/minitaur_pd.cpp)
create_executable(robotiq_gripper_mimic src/server/robots/robotiq_gripper_mimic.cpp)
create_executable(magnetic_wall_climbing src/server/robots/magnetic_wall_climbing.cpp)
create_executable(suction_cup_picking src/server/robots/suction_cup_picking.cpp)
create_executable(strandbeest_closed_loops src/server/robots/strandbeest_closed_loops.cpp)
create_executable(inverse_dynamics src/server/robots/inverse_dynamics.cpp)
create_executable(shadow_hand_usd_cube src/server/robots/shadow_hand_usd_cube.cpp)
create_executable(nvidia_usd_robots src/server/robots/nvidia_usd_robots.cpp)
create_executable(actuator_command_delay src/server/robots/actuator_command_delay.cpp)
set_target_properties(robotiq_gripper_mimic shadow_hand_usd_cube nvidia_usd_robots PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON)

# Dynamics and constraints.
create_executable(length_constraints_newtons_cradle src/server/dynamics/length_constraints_newtons_cradle.cpp)
create_executable(spring_damper_joints src/server/dynamics/spring_damper_joints.cpp)
create_executable(kinematic_platform src/server/dynamics/kinematic_platform.cpp)
create_executable(dzhanibekov_effect src/server/dynamics/dzhanibekov_effect.cpp)
create_executable(tendon_elastic src/server/dynamics/tendon_elastic.cpp)
create_executable(tendon_pulleys src/server/dynamics/tendon_pulleys.cpp)
create_executable(tendon_coupling src/server/dynamics/tendon_coupling.cpp)
create_executable(drone_flight src/server/dynamics/drone_flight.cpp)
create_executable(rocket_hop src/server/dynamics/rocket_hop.cpp)
set_target_properties(tendon_elastic tendon_pulleys tendon_coupling PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON)

# Visualization.
create_executable(visual_objects_showcase src/server/visualization/visual_objects_showcase.cpp)
create_executable(synchronous_server_update src/server/synchronous_server_update.cpp)
create_executable(sim_control_demo src/server/sim_control_demo.cpp)
# Serving a .rscene scene, with its files shared to remote viewers, is new in v2.8.0.
get_target_property(_raisim_include_dirs raisim::raisim INTERFACE_INCLUDE_DIRECTORIES)
set(_raisim_shares_scene_files OFF)
foreach(_raisim_include_dir IN LISTS _raisim_include_dirs)
    if(EXISTS "${_raisim_include_dir}/raisim/server/SceneFileServer.hpp")
        set(_raisim_shares_scene_files ON)
    endif()
endforeach()
if(_raisim_shares_scene_files)
    create_executable(rscene_server src/server/visualization/rscene_server.cpp)
else()
    message(STATUS "Skipping rscene_server: the installed raisim cannot share .rscene files "
                   "with the TCP viewer (raisim/server/SceneFileServer.hpp, new in v2.8.0)")
endif()

# Performance and deformables.
create_executable(island_sleep_benchmark src/server/performance/island_sleep_benchmark.cpp)
create_executable(deformable_objects src/server/deformable/deformable_objects.cpp)
create_executable(robotiq_cloth_fold src/server/deformable/robotiq_cloth_fold.cpp)
set_target_properties(robotiq_cloth_fold PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON)
create_executable(heavy_objects_on_cloth src/server/deformable/heavy_objects_on_cloth.cpp)
create_executable(cloth_on_slope src/server/deformable/cloth_on_slope.cpp)
create_executable(tablecloth_pull src/server/deformable/tablecloth_pull.cpp)

# Fluids.
create_executable(fluid_pool src/server/fluid/fluid_pool.cpp)
create_executable(underwater_rov src/server/fluid/underwater_rov.cpp)
create_executable(fluid_stream src/server/fluid/fluid_stream.cpp)
create_executable(fluid_stream_anymal src/server/fluid/fluid_stream_anymal.cpp)

# benchmark examples
create_executable(articulated_system_benchmark src/benchmark/articulated_system_benchmark.cpp)
create_executable(anymal_standing_benchmark src/benchmark/anymal_standing_benchmark.cpp)
create_executable(granular_media src/benchmark/granular_media.cpp)

# xml reader
create_executable(xml_world_loader src/xml/xml_world_loader.cpp)
create_executable(xml_templated_world src/xml/xml_templated_world.cpp)
create_executable(mjcf_gymnasium_hopper src/server/mjcf/mjcf_gymnasium_hopper.cpp)
create_executable(mjcf_gymnasium_walker2d src/server/mjcf/mjcf_gymnasium_walker2d.cpp)
create_executable(mjcf_gymnasium_humanoid src/server/mjcf/mjcf_gymnasium_humanoid.cpp)

# Packaged robot scenes.
create_executable(kinova_arm src/worlds/kinova_arm.cpp)
create_executable(runtime_joints src/worlds/runtime_joints.cpp)
target_compile_features(runtime_joints PRIVATE cxx_std_20)
create_executable(articulated_join src/worlds/articulated_join.cpp)
target_compile_features(articulated_join PRIVATE cxx_std_20)

# rayrai examples
# Entry points.
create_rayrai_executable(rayrai_basic_scene src/rayrai/getting_started/rayrai_basic_scene.cpp)
create_rayrai_executable(rayrai_complete_showcase src/rayrai/getting_started/rayrai_complete_showcase.cpp)

# Devices.
foreach(_dir IN LISTS _raisim_include_dirs)
    if(EXISTS "${_dir}/raisim/devices/Light.hpp")
        create_rayrai_executable(rayrai_mounted_lights src/rayrai/sensors/rayrai_mounted_lights.cpp)
        target_compile_features(rayrai_mounted_lights PRIVATE cxx_std_20)
        break()
    endif()
endforeach()

# Sensors.
create_rayrai_executable(rayrai_rgb_camera src/rayrai/sensors/rayrai_rgb_camera.cpp)
create_rayrai_executable(rayrai_depth_camera src/rayrai/sensors/rayrai_depth_camera.cpp)

create_rayrai_executable(rayrai_segmentation_camera src/rayrai/sensors/rayrai_segmentation_camera.cpp)
target_compile_features(rayrai_segmentation_camera PRIVATE cxx_std_20)
create_rayrai_executable(rayrai_thermal_camera src/rayrai/sensors/rayrai_thermal_camera.cpp)
target_compile_features(rayrai_thermal_camera PRIVATE cxx_std_20)
create_rayrai_executable(rayrai_event_camera src/rayrai/sensors/rayrai_event_camera.cpp)
target_compile_features(rayrai_event_camera PRIVATE cxx_std_20)
create_rayrai_executable(rayrai_sensor_noise src/rayrai/sensors/rayrai_sensor_noise.cpp)
target_compile_features(rayrai_sensor_noise PRIVATE cxx_std_20)
create_rayrai_executable(rayrai_lens_distortion src/rayrai/sensors/rayrai_lens_distortion.cpp)
create_rayrai_executable(rayrai_active_stereo_depth src/rayrai/sensors/rayrai_active_stereo_depth.cpp)
create_rayrai_executable(rayrai_rolling_shutter src/rayrai/sensors/rayrai_rolling_shutter.cpp)
create_rayrai_executable(rayrai_ground_truth src/rayrai/sensors/rayrai_ground_truth.cpp)
# SensorBatchRenderer needs desktop OpenGL, so this one renders offscreen and writes a PNG.
create_rayrai_executable(rayrai_domain_randomization src/rayrai/sensors/rayrai_domain_randomization.cpp)
set_target_properties(rayrai_lens_distortion rayrai_active_stereo_depth rayrai_rolling_shutter
    rayrai_ground_truth rayrai_domain_randomization PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON)

create_rayrai_executable(rayrai_deformable_terrain src/rayrai/physics/rayrai_deformable_terrain.cpp)

function(create_fem_workbench_example)
    get_target_property(_fem_include_dirs raisim::raisim INTERFACE_INCLUDE_DIRECTORIES)
    set(_has_fem OFF)
    foreach(_include_dir IN LISTS _fem_include_dirs)
        if(EXISTS "${_include_dir}/raisim/fem/LinearElasticity.hpp")
            set(_has_fem ON)
        endif()
    endforeach()
    if(_has_fem)
        create_rayrai_executable(rayrai_fem_workbench src/rayrai/fem/rayrai_fem_workbench.cpp)
        target_compile_features(rayrai_fem_workbench PRIVATE cxx_std_20)
        if(NOT EMSCRIPTEN)
            set(RAISIM_FEM_MESHER_EXECUTABLE "" CACHE FILEPATH "Use an existing native RaiSim FEM mesher")
            if(NOT TARGET raisim::fem_mesher AND RAISIM_FEM_MESHER_EXECUTABLE)
                if(NOT EXISTS "${RAISIM_FEM_MESHER_EXECUTABLE}")
                    message(FATAL_ERROR "RAISIM_FEM_MESHER_EXECUTABLE does not exist")
                endif()
                add_executable(raisim::fem_mesher IMPORTED GLOBAL)
                set_target_properties(raisim::fem_mesher PROPERTIES
                    IMPORTED_LOCATION "${RAISIM_FEM_MESHER_EXECUTABLE}")
            endif()
            set(_mesher_source "${CMAKE_CURRENT_SOURCE_DIR}/../../raisim/cmake/RaisimFemMesher.cmake")
            if(NOT TARGET raisim::fem_mesher AND EXISTS "${_mesher_source}")
                enable_language(C)
                include("${_mesher_source}")
            endif()
            if(NOT TARGET raisim::fem_mesher)
                message(FATAL_ERROR "The FEM workbench requires a RaiSim SDK built with RAISIM_BUILD_FEM_MESHER=ON, or RAISIM_FEM_MESHER_EXECUTABLE")
            endif()
            add_custom_command(TARGET rayrai_fem_workbench POST_BUILD
                COMMAND "${CMAKE_COMMAND}"
                    "-DMESHER=$<TARGET_FILE:raisim::fem_mesher>"
                    "-DDESTINATION=$<TARGET_FILE_DIR:rayrai_fem_workbench>/fem-mesher"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/copy_fem_mesher_runtime.cmake" VERBATIM)
            set_property(TARGET rayrai_fem_workbench APPEND PROPERTY LINK_DEPENDS
                "$<TARGET_FILE:raisim::fem_mesher>"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/copy_fem_mesher_runtime.cmake")
            add_dependencies(rayrai_fem_workbench raisim::fem_mesher)
        endif()
        if(BUILD_TESTING)
            add_test(NAME rayrai_fem_workbench.model COMMAND rayrai_fem_workbench --self-test)
            set_tests_properties(rayrai_fem_workbench.model PROPERTIES LABELS "rayrai;fem" RUN_SERIAL TRUE)
        endif()
    else()
        message(STATUS "FEM workbench requires a RaiSim package with raisim/fem/LinearElasticity.hpp")
    endif()
endfunction()
create_fem_workbench_example()

create_rayrai_executable(rayrai_fluid_waves src/rayrai/physics/rayrai_fluid_waves.cpp)
create_rayrai_executable(rayrai_lidar_pointcloud src/rayrai/sensors/rayrai_lidar_pointcloud.cpp)
create_rayrai_executable(rayrai_aruco_marker src/rayrai/sensors/rayrai_aruco_marker.cpp)

# Robots.
create_rayrai_executable(rayrai_inverse_kinematics src/rayrai/robots/rayrai_inverse_kinematics.cpp)
set_target_properties(rayrai_inverse_kinematics PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON)

# Visual-only overlays and GPU visual primitives.
create_rayrai_executable(rayrai_custom_visuals src/rayrai/visuals/rayrai_custom_visuals.cpp)
create_rayrai_executable(rayrai_instancing_grid src/rayrai/visuals/rayrai_instancing_grid.cpp)
create_rayrai_executable(rayrai_pointcloud_animation src/rayrai/visuals/rayrai_pointcloud_animation.cpp)
create_rayrai_executable(rayrai_gaussian_splat_scene src/rayrai/visuals/rayrai_gaussian_splat_scene.cpp)
target_compile_features(rayrai_gaussian_splat_scene PRIVATE cxx_std_20)
create_rayrai_executable(rayrai_gaussian_splat_apartment src/rayrai/visuals/rayrai_gaussian_splat_apartment.cpp)
target_compile_features(rayrai_gaussian_splat_apartment PRIVATE cxx_std_20)

# Dynamics.
set(_raisim_has_contact_compliance OFF)
foreach(_dir IN LISTS _raisim_include_dirs)
    if(EXISTS "${_dir}/raisim/World.hpp")
        file(STRINGS "${_dir}/raisim/World.hpp" _contact_api REGEX "void setMaterialPairTangentialCompliance")
        if(_contact_api)
            set(_raisim_has_contact_compliance ON)
        endif()
    endif()
endforeach()
if(_raisim_has_contact_compliance)
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        include(CTest)
    endif()
    foreach(_demo IN ITEMS rayrai_contact_drop rayrai_contact_corners rayrai_contact_shear)
        create_rayrai_executable(${_demo} src/rayrai/dynamics/${_demo}.cpp)
        target_compile_features(${_demo} PRIVATE cxx_std_20)
        if(BUILD_TESTING)
            add_test(NAME ${_demo}.physics COMMAND ${_demo} --self-test)
            set_tests_properties(${_demo}.physics PROPERTIES LABELS "rayrai;contact" RUN_SERIAL TRUE)
        endif()
    endforeach()
else()
    message(STATUS "Skipping compliant contact examples because the installed RaiSim lacks contact compliance")
endif()

create_rayrai_executable(rayrai_rolling_spinning_friction src/rayrai/dynamics/rayrai_rolling_spinning_friction.cpp)
create_rayrai_executable(rayrai_motor_operating_region src/rayrai/dynamics/rayrai_motor_operating_region.cpp)
create_rayrai_executable(rayrai_tendons src/rayrai/dynamics/rayrai_tendons.cpp)
set_target_properties(rayrai_tendons PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON)

# Materials and assets.
create_rayrai_executable(rayrai_pbr_material_grid src/rayrai/materials/rayrai_pbr_material_grid.cpp)
create_rayrai_executable(rayrai_pbr_texture_maps src/rayrai/materials/rayrai_pbr_texture_maps.cpp)
create_rayrai_executable(rayrai_quality_lighting src/rayrai/materials/rayrai_quality_lighting.cpp)
create_rayrai_executable(rayrai_robot_portrait src/rayrai/robots/rayrai_robot_portrait.cpp)
create_rayrai_executable(rayrai_watch_macro src/rayrai/materials/rayrai_watch_macro.cpp)
create_rayrai_executable(rayrai_sunlit_arcade src/rayrai/worlds/rayrai_sunlit_arcade.cpp)
foreach(target IN ITEMS rayrai_robot_portrait rayrai_watch_macro rayrai_sunlit_arcade)
    target_compile_features(${target} PRIVATE cxx_std_20)
endforeach()
get_target_property(rayrai_has_vulkan rayrai RAYRAI_VULKAN_RAY_QUERY)
if(rayrai_has_vulkan)
    create_rayrai_executable(rayrai_path_tracing src/rayrai/materials/rayrai_path_tracing.cpp)
    create_rayrai_executable(rayrai_flat_white src/rayrai/materials/rayrai_flat_white.cpp)
    target_compile_features(rayrai_flat_white PRIVATE cxx_std_20)
endif()
create_rayrai_executable(rayrai_nested_glass src/rayrai/materials/rayrai_nested_glass.cpp)
create_rayrai_executable(rayrai_coacd_mesh_approximation src/rayrai/assets/rayrai_coacd_mesh_approximation.cpp)
create_rayrai_executable(rayrai_visual_asset_support src/rayrai/assets/rayrai_visual_asset_support.cpp)
create_rayrai_executable(rayrai_blue_wall_scene src/rayrai/assets/rayrai_blue_wall_scene.cpp)

# Runtime scene editing and collision detection.
create_rayrai_executable(rayrai_runtime_scene_editing src/rayrai/runtime/rayrai_runtime_scene_editing.cpp)
create_rayrai_executable(rayrai_mcp_server src/rayrai/runtime/rayrai_mcp_server.cpp)
create_rayrai_executable(rayrai_swept_ccd src/rayrai/collision/rayrai_swept_ccd.cpp)

# Tools.
create_rayrai_executable(rayrai_tcp_viewer src/rayrai/tools/rayrai_tcp_viewer.cpp)
create_rayrai_executable(raisim_mcp src/rayrai/tools/raisim_mcp.cpp)

# Optional desktop integration: install a launcher for the viewer into
# ~/.local/share/applications and pin it to the GNOME / Ubuntu dock after each
# Release build. Off by default because a build should not normally rearrange
# the user's desktop; the flag is cached, so configuring once with
# -DRAISIM_EXAMPLE_DESKTOP_LAUNCHER=ON keeps it enabled for that build tree.
# The script skips itself on non-Linux hosts, on non-Release configurations and
# on machines with no graphical session, and never fails the build.
option(RAISIM_EXAMPLE_DESKTOP_LAUNCHER
    "Install and pin a desktop launcher for rayrai_tcp_viewer (Linux, Release builds)" OFF)

if(RAISIM_EXAMPLE_DESKTOP_LAUNCHER AND UNIX AND NOT APPLE)
    set(_viewer_launcher_script
        "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/install_rayrai_viewer_launcher.sh")
    if(EXISTS "${_viewer_launcher_script}")
        add_custom_command(TARGET rayrai_tcp_viewer POST_BUILD
            COMMAND "${_viewer_launcher_script}"
                    --viewer "$<TARGET_FILE:rayrai_tcp_viewer>"
                    --repo "${CMAKE_CURRENT_SOURCE_DIR}/.."
                    --config "$<CONFIG>"
                    --pin
            COMMENT "Installing rayrai_tcp_viewer desktop launcher"
            VERBATIM)
    else()
        message(WARNING
            "RAISIM_EXAMPLE_DESKTOP_LAUNCHER is ON but ${_viewer_launcher_script} is missing")
    endif()
endif()

# Terrain-grounded mixed forest from rsc/forest; --assets overrides this path.
create_rayrai_executable(rayrai_forest src/rayrai/worlds/rayrai_forest.cpp)
target_compile_features(rayrai_forest PRIVATE cxx_std_20)
# The scene examples below build a raisim::World from a .rscene file (or an XML file that includes
# one) and rely on raisin::RayraiWindow applying the world's scene itself. rayrai/RsceneVisuals.hpp
# declares raisin::rsceneVisuals() since then; an older package would show only the physics bodies,
# so these examples are skipped against it.
get_target_property(_rayrai_include_dirs rayrai INTERFACE_INCLUDE_DIRECTORIES)
set(_rayrai_applies_world_rscene OFF)
foreach(_rayrai_include_dir IN LISTS _rayrai_include_dirs)
    if(EXISTS "${_rayrai_include_dir}/rayrai/RsceneVisuals.hpp")
        file(STRINGS "${_rayrai_include_dir}/rayrai/RsceneVisuals.hpp" _rayrai_rscene_accessor
            REGEX "rsceneVisuals\\(")
        if(_rayrai_rscene_accessor)
            set(_rayrai_applies_world_rscene ON)
        endif()
    endif()
endforeach()
foreach(_rscene_example IN ITEMS
        rayrai_forest_from_rscene  # the forest, from its .rscene file
        rayrai_city                # photoreal city from rsc/city, with an ANYmal C added in C++
        rayrai_city_from_xml       # the same city and robot from one XML file that includes the scene
        rayrai_warehouse)          # photoreal warehouse, with an ANYmal C added in C++
    if(_rayrai_applies_world_rscene)
        create_rayrai_executable(${_rscene_example} src/rayrai/worlds/${_rscene_example}.cpp)
        target_compile_features(${_rscene_example} PRIVATE cxx_std_20)
    else()
        message(STATUS "Skipping ${_rscene_example}: the installed rayrai does not apply a world's "
                       ".rscene scene (rayrai/RsceneVisuals.hpp has no rsceneVisuals())")
    endif()
endforeach()
# An off-road buggy with double-wishbone suspension (URDF closed by pin, equality and mimic
# constraints) driven with the arrow keys over an eroded meadow with a dirt track.
create_rayrai_executable(rayrai_offroad_buggy src/rayrai/worlds/rayrai_offroad_buggy.cpp)
# Tank Survival, the game the website runs: one source (raisim2Lib/wasm/src/tank_survival) builds this
# desktop executable and the browser page (raisim2Lib/wasm with the WebAssembly SDK).
create_rayrai_executable(rayrai_tank_survival ${CMAKE_CURRENT_SOURCE_DIR}/../wasm/src/tank_survival/main.cpp)
target_compile_features(rayrai_tank_survival PRIVATE cxx_std_20)
target_compile_definitions(rayrai_tank_survival PRIVATE TANK_SURVIVAL_EXAMPLE)
# A gun firing a solid round and an explosive shell at a wall of crates, and a charge going off beside it.
create_rayrai_executable(rayrai_explosion_projectile src/rayrai/dynamics/rayrai_explosion_projectile.cpp)
# Three spherical pendulums with no, a little and a lot of joint friction, coming to rest inside their friction cones.
create_rayrai_executable(rayrai_spherical_joint_friction src/rayrai/dynamics/rayrai_spherical_joint_friction.cpp)
target_compile_features(rayrai_offroad_buggy PRIVATE cxx_std_20)
# A pond in a meadow: rayrai water with grass and trees on its banks and the sun reflected on it.
create_rayrai_executable(rayrai_water_pond src/rayrai/worlds/rayrai_water_pond.cpp)
target_compile_features(rayrai_water_pond PRIVATE cxx_std_20)
# A creek running into a pool: rayrai's shallow-water simulation with balls floating on the current.
create_rayrai_executable(rayrai_water_stream src/rayrai/worlds/rayrai_water_stream.cpp)
target_compile_features(rayrai_water_stream PRIVATE cxx_std_20)

# Keep the URDF and its meshes together in the resource copy selected at runtime.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExampleResources.cmake")
if(WIN32)
    set(_example_resource_dir "${CMAKE_BINARY_DIR}/bin/rsc")
else()
    set(_example_resource_dir "${CMAKE_BINARY_DIR}/examples/rsc")
endif()
sync_example_resources(offroad_buggy_resources
    "${CMAKE_CURRENT_SOURCE_DIR}/../rsc/offroad_buggy"
    "${_example_resource_dir}/offroad_buggy")
add_dependencies(rayrai_deformable_terrain offroad_buggy_resources)
add_dependencies(rayrai_offroad_buggy offroad_buggy_resources)
option(RAISIM_FOREST_COLLISION_BENCHMARK "Build the forest collision benchmark" OFF)
if(RAISIM_FOREST_COLLISION_BENCHMARK)
    create_executable(forest_collision_benchmark tools/benchmark_forest_collision.cpp)
    target_compile_features(forest_collision_benchmark PRIVATE cxx_std_20)
    target_include_directories(forest_collision_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/rayrai/worlds)
    target_compile_definitions(forest_collision_benchmark PRIVATE
        FOREST_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../rsc/forest")
endif()

get_property(_server_examples GLOBAL PROPERTY RAISIM_SERVER_EXAMPLES)
file(GENERATE OUTPUT "$<TARGET_FILE_DIR:primitive_grid>/raisim_server_examples.tsv"
     CONTENT "# name\tcategory\ttitle\n${_server_examples}")

# Manual regression and debug programs are opt-in.
option(RAISIM_DEBUG_TOOLS "Build manual regression and debug tools" OFF)
if(RAISIM_DEBUG_TOOLS)
    create_executable(object_lifecycle_stress tools/debug/object_lifecycle_stress.cpp)
    create_rayrai_executable(rayrai_heightmap_replacement tools/debug/rayrai_heightmap_replacement.cpp)
endif()
