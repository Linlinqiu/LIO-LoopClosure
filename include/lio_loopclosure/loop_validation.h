#pragma once

// Pure parameter and ICP-initialization logic for the optional hardened loop
// validation path. Kept free of ROS/PCL/GTSAM so it can be unit tested.

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>

#include <eigen3/Eigen/Dense>

namespace lio_loopclosure
{

enum class LoopIcpInitialization
{
    TranslationOnly,
    RelativeRotation,
    ScanContextYaw,
};

inline const char* loopIcpInitializationName(LoopIcpInitialization mode)
{
    switch (mode) {
        case LoopIcpInitialization::TranslationOnly:
            return "translation";
        case LoopIcpInitialization::RelativeRotation:
            return "relative_rotation";
        case LoopIcpInitialization::ScanContextYaw:
            return "scan_context_yaw";
    }
    return "translation";
}

inline std::optional<LoopIcpInitialization> parseLoopIcpInitialization(const std::string& value)
{
    if (value == "translation")
        return LoopIcpInitialization::TranslationOnly;
    if (value == "relative_rotation")
        return LoopIcpInitialization::RelativeRotation;
    if (value == "scan_context_yaw")
        return LoopIcpInitialization::ScanContextYaw;
    return std::nullopt;
}

// Defaults are the values used by the upstream implementation. They are also
// the effective values in legacy mode, whatever is configured.
struct LoopValidationOptions
{
    double keyframe_voxel_size { 0.4 };
    int submap_search_num { 5 };
    int min_source_points { 50 };
    int min_target_points { 200 };
    double max_correspondence_distance { 50.0 };
    int max_iterations { 30 };
    double transformation_epsilon { 1e-6 };
    double euclidean_fitness_epsilon { 1e-6 };
    int ransac_iterations { 5 };
    double fitness_score_threshold { 0.3 };
    LoopIcpInitialization icp_initialization { LoopIcpInitialization::TranslationOnly };
    double pose_distance_threshold { 0.0 };
    int confirmation_count { 1 };
};

inline LoopValidationOptions upstreamLoopValidationOptions()
{
    return LoopValidationOptions{};
}

// This is the single compatibility boundary: PR2/PR3/PR4 knobs are effective
// only in hardened mode. Legacy never takes a configured override.
inline LoopValidationOptions effectiveLoopValidationOptions(
    const bool hardened,
    const LoopValidationOptions& configured)
{
    return hardened ? configured : LoopValidationOptions{};
}

// ICP runs on clouds already expressed in the camera_init/world frame:
//     source = current cloud in world, target = history cloud in world.
// The returned matrix therefore maps p_current_world -> p_history_world.
inline Eigen::Matrix4f makeLoopIcpInitialGuess(
    const LoopIcpInitialization mode,
    const Eigen::Matrix4f& history_world,
    const Eigen::Matrix4f& current_world,
    const float scan_context_yaw_rad = 0.0f)
{
    const Eigen::Vector3f t_history = history_world.block<3, 1>(0, 3);
    const Eigen::Vector3f t_current = current_world.block<3, 1>(0, 3);

    if (mode == LoopIcpInitialization::TranslationOnly) {
        // Exact upstream fallback: translation difference, identity rotation.
        Eigen::Matrix4f guess = Eigen::Matrix4f::Identity();
        guess.block<3, 1>(0, 3) = t_history - t_current;
        return guess;
    }

    Eigen::Matrix3f rotation = Eigen::Matrix3f::Identity();
    if (mode == LoopIcpInitialization::RelativeRotation) {
        // World-to-world correction using both predicted poses:
        //     A = T_history_world * T_current_world^-1.
        rotation = history_world.block<3, 3>(0, 0) *
                   current_world.block<3, 3>(0, 0).transpose();
    } else {
        // Scan Context right-shifts the history descriptor until it matches the
        // current descriptor. That observed shift is the history-frame yaw
        // correction (for estimated world yaws yaw_h and yaw_c):
        //     shift    = (yaw_h - yaw_c) mod 2pi
        //     rotation = Rz(yaw_h - yaw_c) = R_h * R_c^T.
        // Rotate about the current position, not the world/map origin.
        rotation = Eigen::AngleAxisf(scan_context_yaw_rad, Eigen::Vector3f::UnitZ())
                       .toRotationMatrix();
    }

    Eigen::Matrix4f guess = Eigen::Matrix4f::Identity();
    guess.block<3, 3>(0, 0) = rotation;
    // Rotate the current cloud about t_current, then move it to t_history.
    guess.block<3, 1>(0, 3) = t_history - rotation * t_current;
    return guess;
}

} // namespace lio_loopclosure
