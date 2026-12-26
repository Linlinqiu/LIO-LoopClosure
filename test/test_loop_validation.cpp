#include <gtest/gtest.h>

#include <cmath>

#include "lio_loopclosure/loop_validation.h"

namespace
{

using lio_loopclosure::LoopIcpInitialization;

Eigen::Matrix4f makePose(
    const float x, const float y, const float z,
    const float yaw, const float pitch = 0.0f, const float roll = 0.0f)
{
    const Eigen::Affine3f pose =
        Eigen::Translation3f(x, y, z) *
        Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ()) *
        Eigen::AngleAxisf(pitch, Eigen::Vector3f::UnitY()) *
        Eigen::AngleAxisf(roll, Eigen::Vector3f::UnitX());
    return pose.matrix();
}

Eigen::Vector3f apply(const Eigen::Matrix4f& transform, const Eigen::Vector3f& point)
{
    return transform.block<3, 3>(0, 0) * point + transform.block<3, 1>(0, 3);
}

TEST(LoopValidationOptions, LegacyIgnoresEveryOverride)
{
    lio_loopclosure::LoopValidationOptions configured;
    configured.keyframe_voxel_size = 0.15;
    configured.submap_search_num = 2;
    configured.min_source_points = 11;
    configured.min_target_points = 12;
    configured.max_correspondence_distance = 3.0;
    configured.max_iterations = 7;
    configured.transformation_epsilon = 1e-4;
    configured.euclidean_fitness_epsilon = 2e-4;
    configured.ransac_iterations = 0;
    configured.fitness_score_threshold = 0.05;
    configured.icp_initialization = LoopIcpInitialization::ScanContextYaw;
    configured.pose_distance_threshold = 2.0;
    configured.confirmation_count = 3;

    const auto legacy = lio_loopclosure::effectiveLoopValidationOptions(false, configured);
    const auto upstream = lio_loopclosure::upstreamLoopValidationOptions();
    EXPECT_DOUBLE_EQ(legacy.keyframe_voxel_size, 0.4);
    EXPECT_EQ(legacy.submap_search_num, 5);
    EXPECT_EQ(legacy.min_source_points, 50);
    EXPECT_EQ(legacy.min_target_points, 200);
    EXPECT_DOUBLE_EQ(legacy.max_correspondence_distance, 50.0);
    EXPECT_EQ(legacy.max_iterations, 30);
    EXPECT_DOUBLE_EQ(legacy.transformation_epsilon, 1e-6);
    EXPECT_DOUBLE_EQ(legacy.euclidean_fitness_epsilon, 1e-6);
    EXPECT_EQ(legacy.ransac_iterations, 5);
    EXPECT_DOUBLE_EQ(legacy.fitness_score_threshold, 0.3);
    EXPECT_EQ(legacy.icp_initialization, LoopIcpInitialization::TranslationOnly);
    EXPECT_DOUBLE_EQ(legacy.pose_distance_threshold, 0.0);
    EXPECT_EQ(legacy.confirmation_count, 1);
    EXPECT_DOUBLE_EQ(legacy.keyframe_voxel_size, upstream.keyframe_voxel_size);
    EXPECT_DOUBLE_EQ(legacy.fitness_score_threshold, upstream.fitness_score_threshold);
    EXPECT_DOUBLE_EQ(legacy.pose_distance_threshold, upstream.pose_distance_threshold);
    EXPECT_EQ(legacy.icp_initialization, upstream.icp_initialization);
}

TEST(LoopValidationOptions, HardenedUsesConfiguredOverrides)
{
    lio_loopclosure::LoopValidationOptions configured;
    configured.keyframe_voxel_size = 0.15;
    configured.max_correspondence_distance = 3.0;
    configured.fitness_score_threshold = 0.05;
    configured.icp_initialization = LoopIcpInitialization::RelativeRotation;
    configured.pose_distance_threshold = 2.0;
    configured.confirmation_count = 3;

    const auto hardened = lio_loopclosure::effectiveLoopValidationOptions(true, configured);
    EXPECT_DOUBLE_EQ(hardened.keyframe_voxel_size, 0.15);
    EXPECT_DOUBLE_EQ(hardened.max_correspondence_distance, 3.0);
    EXPECT_DOUBLE_EQ(hardened.fitness_score_threshold, 0.05);
    EXPECT_EQ(hardened.icp_initialization, LoopIcpInitialization::RelativeRotation);
    EXPECT_DOUBLE_EQ(hardened.pose_distance_threshold, 2.0);
    EXPECT_EQ(hardened.confirmation_count, 3);
}

TEST(LoopValidationInitialization, TranslationOnlyMatchesUpstreamEvenWhenRotated)
{
    const Eigen::Matrix4f history = makePose(5.0f, -2.0f, 0.5f, 0.8f, 0.1f, -0.05f);
    const Eigen::Matrix4f current = makePose(-3.0f, 4.0f, 0.2f, -0.4f, -0.08f, 0.06f);
    const Eigen::Matrix4f guess = lio_loopclosure::makeLoopIcpInitialGuess(
        LoopIcpInitialization::TranslationOnly, history, current, 1.23f);

    EXPECT_TRUE((guess.block<3, 3>(0, 0).isApprox(Eigen::Matrix3f::Identity())));
    const Eigen::Vector3f expected_translation =
        (history.block<3, 1>(0, 3) - current.block<3, 1>(0, 3)).eval();
    EXPECT_TRUE((guess.block<3, 1>(0, 3).isApprox(expected_translation)));
    EXPECT_TRUE(guess.row(3).isApprox(Eigen::RowVector4f(0.0f, 0.0f, 0.0f, 1.0f)));
}

TEST(LoopValidationInitialization, RelativeRotationMapsCurrentWorldCloudToHistoryWorld)
{
    const Eigen::Matrix4f history = makePose(5.0f, -2.0f, 0.5f, 1.1f, 0.1f, -0.05f);
    const Eigen::Matrix4f current = makePose(-3.0f, 4.0f, 0.2f, -0.7f, -0.08f, 0.06f);
    const Eigen::Matrix4f guess = lio_loopclosure::makeLoopIcpInitialGuess(
        LoopIcpInitialization::RelativeRotation, history, current);
    const Eigen::Matrix3f expected_rotation =
        history.block<3, 3>(0, 0) * current.block<3, 3>(0, 0).transpose();
    const Eigen::Vector3f t_history = history.block<3, 1>(0, 3);
    const Eigen::Vector3f t_current = current.block<3, 1>(0, 3);

    EXPECT_TRUE((guess.block<3, 3>(0, 0).isApprox(expected_rotation, 1e-6f)));
    for (const Eigen::Vector3f& world_point : {
             Eigen::Vector3f(1.0f, 2.0f, 3.0f),
             Eigen::Vector3f(-7.0f, 0.5f, 1.25f),
             t_current}) {
        const Eigen::Vector3f expected = expected_rotation * (world_point - t_current) + t_history;
        EXPECT_TRUE(apply(guess, world_point).isApprox(expected, 1e-4f));
    }
    EXPECT_TRUE((apply(guess, t_current).isApprox(t_history, 1e-5f)));

    // The legacy guess is deliberately different when a rotation is present.
    const Eigen::Matrix4f legacy = lio_loopclosure::makeLoopIcpInitialGuess(
        LoopIcpInitialization::TranslationOnly, history, current);
    EXPECT_FALSE(guess.isApprox(legacy, 1e-3f));
}

TEST(LoopValidationInitialization, RelativeRotationReducesToTranslationAtEqualRotation)
{
    const Eigen::Matrix4f history = makePose(5.0f, -2.0f, 0.5f, 0.8f);
    const Eigen::Matrix4f current = makePose(-3.0f, 4.0f, 0.2f, 0.8f);
    const Eigen::Matrix4f relative = lio_loopclosure::makeLoopIcpInitialGuess(
        LoopIcpInitialization::RelativeRotation, history, current);
    const Eigen::Matrix4f legacy = lio_loopclosure::makeLoopIcpInitialGuess(
        LoopIcpInitialization::TranslationOnly, history, current);
    EXPECT_TRUE(relative.isApprox(legacy, 1e-5f));
}

TEST(LoopValidationInitialization, ScanContextYawRotatesAboutCurrentPositionWithUpstreamShiftSign)
{
    // A +60 degree current-vs-history yaw becomes history's -60 degree
    // correction. The raw SC shift for this case is 50 of 60 sectors = +300 deg;
    // Rz(+300 deg) == Rz(-60 deg), so the returned shift value is already the
    // correction rotation to apply.
    const Eigen::Matrix4f history = makePose(4.0f, -1.0f, 0.2f, 30.0f * EIGEN_PI / 180.0f);
    const Eigen::Matrix4f current = makePose(-2.0f, 3.0f, -0.4f, 90.0f * EIGEN_PI / 180.0f);
    const float raw_sc_shift = 300.0f * EIGEN_PI / 180.0f;
    const Eigen::Matrix4f by_shift = lio_loopclosure::makeLoopIcpInitialGuess(
        LoopIcpInitialization::ScanContextYaw, history, current, raw_sc_shift);
    const Eigen::Matrix4f by_relative_pose = lio_loopclosure::makeLoopIcpInitialGuess(
        LoopIcpInitialization::RelativeRotation, history, current);
    const Eigen::Matrix4f by_wrapped_shift = lio_loopclosure::makeLoopIcpInitialGuess(
        LoopIcpInitialization::ScanContextYaw, history, current, -60.0f * EIGEN_PI / 180.0f);

    EXPECT_TRUE(by_shift.isApprox(by_relative_pose, 1e-5f));
    EXPECT_TRUE(by_wrapped_shift.isApprox(by_relative_pose, 1e-5f));
    EXPECT_TRUE((apply(by_shift, current.block<3, 1>(0, 3))
                     .isApprox(history.block<3, 1>(0, 3), 1e-5f)));

    // Sanity check the hand-derived SC shift used above with the same circular
    // right-shift convention as Scancontext.cpp.
    constexpr int kSectors = 60;
    constexpr int kHistorySector = 10;
    constexpr int kYawDeltaSectors = 10;
    const int current_sector = (kHistorySector - kYawDeltaSectors + kSectors) % kSectors;
    int best_shift = -1;
    for (int shift = 0; shift < kSectors; ++shift) {
        // circshift(history, shift) writes history[c] at c + shift; therefore
        // the shifted history at current_sector came from current_sector - shift.
        const int shifted_history_sector = (current_sector - shift + kSectors) % kSectors;
        if (shifted_history_sector == kHistorySector) {
            best_shift = shift;
            break;
        }
    }
    EXPECT_EQ(best_shift, 50);
    EXPECT_NEAR(best_shift * 6.0f * EIGEN_PI / 180.0f, raw_sc_shift, 1e-6f);
}

TEST(LoopValidationInitialization, NamesRoundTripAndUnknownNameIsRejected)
{
    for (const auto mode : {
             LoopIcpInitialization::TranslationOnly,
             LoopIcpInitialization::RelativeRotation,
             LoopIcpInitialization::ScanContextYaw}) {
        const auto parsed = lio_loopclosure::parseLoopIcpInitialization(
            lio_loopclosure::loopIcpInitializationName(mode));
        ASSERT_TRUE(parsed.has_value());
        EXPECT_EQ(*parsed, mode);
    }
    EXPECT_FALSE(lio_loopclosure::parseLoopIcpInitialization("not_a_mode").has_value());
}

} // namespace
