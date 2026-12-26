#include <fstream>
#include <math.h>
#include <cmath>
#include <vector>
#include <deque>
#include <mutex>
#include <queue>
#include <thread>
#include <iostream>
#include <string>
#include <optional>
#include <atomic>
#include <limits>
#include <csignal>
#include <csetjmp>
#include <execinfo.h>
#include <cstdlib>
#include <algorithm>
#include <filesystem>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/impl/search.hpp>
#include <pcl/range_image/range_image.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/common/common.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/registration/icp.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/filter.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/octree/octree_pointcloud_voxelcentroid.h>
#include <pcl/filters/crop_box.h> 
#include <pcl_conversions/pcl_conversions.h>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <std_srvs/srv/empty.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>

#include <eigen3/Eigen/Dense>

#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot2.h>
#include <gtsam/geometry/Pose2.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/navigation/GPSFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/ISAM2.h>

#include "lio_loopclosure/common.h"
#include "lio_loopclosure/loop_validation.h"
#include "lio_loopclosure/tic_toc.h"

#include "scancontext/Scancontext.h"

using namespace gtsam;

using std::cout;
using std::endl;

void sigsegv_handler(int sig) {
    std::cerr << "\n=== SIGSEGV (signal " << sig << ") at: ===" << std::endl;
    void* array[32];
    int size = backtrace(array, 32);
    char** symbols = backtrace_symbols(array, size);
    for (int i = 0; i < size; ++i) {
        std::cerr << "  #" << i << ": " << symbols[i] << std::endl;
    }
    free(symbols);
    std::cerr << "===========================" << std::endl;
    std::_Exit(139); // 128+11 = 139 (SIGSEGV exit code convention)
}

// sigsetjmp buffer for recovering from SIGSEGV inside ICP
static sigjmp_buf icp_jmpbuf;
static std::atomic<bool> icp_in_sigsegv {false};

// SIGSEGV handler for ICP recovery — longjmp back to safe point
void icp_sigsegv_handler(int sig) {
    icp_in_sigsegv.store(true);
    siglongjmp(icp_jmpbuf, 1);
}

double keyframeMeterGap;
double keyframeDegGap, keyframeRadGap;
double translationAccumulated = 1000000.0; // large value means must add the first given frame.
double rotaionAccumulated = 1000000.0; // large value means must add the first given frame.

bool isNowKeyFrame = false; 

Pose6D odom_pose_prev {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; // init 
Pose6D odom_pose_curr {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; // init pose is zero 

std::queue<nav_msgs::msg::Odometry::ConstSharedPtr> odometryBuf;
std::queue<sensor_msgs::msg::PointCloud2::ConstSharedPtr> fullResBuf;
struct TimedScanContextCloud {
    double stamp;
    sensor_msgs::msg::PointCloud2::ConstSharedPtr msg;
};
std::deque<TimedScanContextCloud> scanContextBuf;
std::queue<sensor_msgs::msg::NavSatFix::ConstSharedPtr> gpsBuf;
struct SCLoopCandidate {
    int prev_idx;
    int curr_idx;
    float yaw_diff_rad;
    double sc_distance { std::numeric_limits<double>::max() };
    double sc_dist_threshold { 0.0 };
};

std::queue<SCLoopCandidate> scLoopICPBuf;

extern std::shared_ptr<rclcpp::Node> g_node;
extern std::shared_ptr<tf2_ros::TransformBroadcaster> g_tf_broadcaster;

std::atomic<bool> g_stop_requested {false};
std::atomic<bool> g_ros_interfaces_alive {true};

static inline void requestStop()
{
    g_stop_requested.store(true);
}

static inline bool shouldKeepRunning()
{
    return !g_stop_requested.load() && rclcpp::ok();
}

static inline bool canUseRosInterfaces()
{
    return !g_stop_requested.load() && g_ros_interfaces_alive.load() && static_cast<bool>(g_node);
}

std::mutex mBuf;
std::mutex mKF;

std::atomic<double> lastOdomWallTime {-1.0};
std::atomic<double> lastFullResCloudWallTime {-1.0};
std::atomic<double> lastScanContextCloudWallTime {-1.0};
std::atomic<double> lastKeyframeWallTime {-1.0};
std::atomic<double> lastLoopFactorWallTime {-1.0};
std::atomic<double> lastIsamUpdateWallTime {-1.0};
std::atomic<bool> scPgoIdleReported {false};
const double SC_PGO_IDLE_SEC = 10.0;

static inline void markScPgoActive()
{
    scPgoIdleReported.store(false);
}

double timeLaserOdometry = 0.0;
double timeLaser = 0.0;

pcl::PointCloud<PointType>::Ptr laserCloudFullRes(new pcl::PointCloud<PointType>());
pcl::PointCloud<PointType>::Ptr laserCloudMapAfterPGO(new pcl::PointCloud<PointType>());

std::vector<pcl::PointCloud<PointType>::Ptr> keyframeLaserClouds; 
std::vector<Pose6D> keyframePoses;
std::vector<Pose6D> keyframePosesUpdated;
std::vector<double> keyframeTimes;
int recentIdxUpdated = 0;

gtsam::NonlinearFactorGraph gtSAMgraph;
std::atomic<bool> gtSAMgraphMade {false};
gtsam::Values initialEstimate;
gtsam::ISAM2 *isam;
gtsam::Values isamCurrentEstimate;

noiseModel::Diagonal::shared_ptr priorNoise;
noiseModel::Diagonal::shared_ptr odomNoise;
noiseModel::Base::shared_ptr robustLoopNoise;
noiseModel::Base::shared_ptr robustGPSNoise;

pcl::VoxelGrid<PointType> downSizeFilterScancontext;
SCManager scManager;
double scDistThres, scMaximumRadius;
double keyframeVoxelSize;
int loopIcpSubmapSearchNum;
int loopIcpMinSourcePoints;
int loopIcpMinTargetPoints;
double loopIcpMaxCorrespondenceDistance;
int loopIcpMaxIterations;
double loopIcpTransformationEpsilon;
double loopIcpEuclideanFitnessEpsilon;
int loopIcpRansacIterations;
double loopIcpFitnessScoreThreshold;
std::string loopValidationMode = "legacy";
lio_loopclosure::LoopIcpInitialization loopIcpInitialization =
    lio_loopclosure::LoopIcpInitialization::TranslationOnly;
double loopPoseDistanceThreshold = 0.0;
int loopConfirmationCount = 1;

struct LoopConfirmationState {
    int prev_idx = -1;
    int last_curr_idx = -1;
    int count = 0;
};
LoopConfirmationState loopConfirmationState;

pcl::VoxelGrid<PointType> downSizeFilterICP;
std::mutex mtxICP;
std::mutex mtxPosegraph;
std::mutex mtxRecentPose;
std::mutex mtxSC;
std::atomic<int> recentIdxUpdatedAtomic {0};
std::atomic<bool> loopQueuedOrRunning {false};
std::atomic<bool> pgoMapRefreshRequested {false};

pcl::PointCloud<PointType>::Ptr laserCloudMapPGO(new pcl::PointCloud<PointType>());
pcl::VoxelGrid<PointType> downSizeFilterMapPGO;
bool laserCloudMapPGORedraw = true;

// bool useGPS = true;
bool useGPS = false;
sensor_msgs::msg::NavSatFix::ConstSharedPtr currGPS;
bool hasGPSforThisKF = false;
bool gpsOffsetInitialized = false; 
double gpsAltitudeInitOffset = 0.0;
double recentOptimizedX = 0.0;
double recentOptimizedY = 0.0;

std::shared_ptr<rclcpp::Node> g_node;
std::shared_ptr<tf2_ros::TransformBroadcaster> g_tf_broadcaster;

rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubMapAftPGO;
rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftPGO;
rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPathAftPGO;
rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLoopScanLocal;
rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLoopSubmapLocal;
rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomRepubVerifier;

rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr subLaserCloudFullRes;
rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr subScanContextCloud;
rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr subLaserOdometry;
rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr subGPS;
rclcpp::Service<std_srvs::srv::Empty>::SharedPtr g_save_map_service;

std::string save_directory;
std::string map_save_directory;
std::string pgKITTIformat, pgScansDirectory;
std::string odomKITTIformat;
std::fstream pgTimeSaveStream;

struct SaveBothMapsResult {
    bool has_keyframes = false;
    bool corrected_saved = false;
    bool uncorrected_saved = false;
    bool dense_saved = false;
    std::string corrected_path;
    std::string uncorrected_path;
    std::string dense_path;
    std::string map_directory;
    size_t corrected_points = 0;
    size_t uncorrected_points = 0;
    size_t dense_points = 0;
};

std::string padZeros(int val, int num_digits = 6) {
  std::ostringstream out;
  out << std::internal << std::setfill('0') << std::setw(num_digits) << val;
  return out.str();
}

gtsam::Pose3 Pose6DtoGTSAMPose3(const Pose6D& p)
{
    return gtsam::Pose3( gtsam::Rot3::RzRyRx(p.roll, p.pitch, p.yaw), gtsam::Point3(p.x, p.y, p.z) );
} // Pose6DtoGTSAMPose3

void saveOdometryVerticesKITTIformat(std::string _filename)
{
    std::vector<Pose6D> keyframePosesSnapshot;
    {
        std::lock_guard<std::mutex> lock(mKF);
        keyframePosesSnapshot = keyframePoses;
    }

    // ref from gtsam's original code "dataset.cpp"
    std::fstream stream(_filename.c_str(), std::fstream::out);
    for(const auto& _pose6d: keyframePosesSnapshot) {
        gtsam::Pose3 pose = Pose6DtoGTSAMPose3(_pose6d);
        Point3 t = pose.translation();
        Rot3 R = pose.rotation();
        auto col1 = R.column(1); // Point3
        auto col2 = R.column(2); // Point3
        auto col3 = R.column(3); // Point3

        stream << col1.x() << " " << col2.x() << " " << col3.x() << " " << t.x() << " "
               << col1.y() << " " << col2.y() << " " << col3.y() << " " << t.y() << " "
               << col1.z() << " " << col2.z() << " " << col3.z() << " " << t.z() << std::endl;
    }
}

void saveOptimizedVerticesKITTIformat(gtsam::Values _estimates, std::string _filename)
{
    using namespace gtsam;

    // ref from gtsam's original code "dataset.cpp"
    std::fstream stream(_filename.c_str(), std::fstream::out);

    for(const auto& key_value: _estimates) {
        auto p = dynamic_cast<const GenericValue<Pose3>*>(&key_value.value);
        if (!p) continue;

        const Pose3& pose = p->value();

        Point3 t = pose.translation();
        Rot3 R = pose.rotation();
        auto col1 = R.column(1); // Point3
        auto col2 = R.column(2); // Point3
        auto col3 = R.column(3); // Point3

        stream << col1.x() << " " << col2.x() << " " << col3.x() << " " << t.x() << " "
               << col1.y() << " " << col2.y() << " " << col3.y() << " " << t.y() << " "
               << col1.z() << " " << col2.z() << " " << col3.z() << " " << t.z() << std::endl;
    }
}

void laserOdometryHandler(const nav_msgs::msg::Odometry::ConstSharedPtr &_laserOdometry)
{
    std::lock_guard<std::mutex> lock(mBuf);
    odometryBuf.push(_laserOdometry);
    lastOdomWallTime.store(rclcpp::Clock(RCL_STEADY_TIME).now().seconds());
    markScPgoActive();
} // laserOdometryHandler

void laserCloudFullResHandler(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &_laserCloudFullRes)
{
    std::lock_guard<std::mutex> lock(mBuf);
    fullResBuf.push(_laserCloudFullRes);
    lastFullResCloudWallTime.store(rclcpp::Clock(RCL_STEADY_TIME).now().seconds());
    markScPgoActive();
} // laserCloudFullResHandler

void scanContextCloudHandler(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &_scanContextCloud)
{
    std::lock_guard<std::mutex> lock(mBuf);
    scanContextBuf.push_back(TimedScanContextCloud{rclcpp::Time(_scanContextCloud->header.stamp).seconds(), _scanContextCloud});
    lastScanContextCloudWallTime.store(rclcpp::Clock(RCL_STEADY_TIME).now().seconds());
    markScPgoActive();
    while (scanContextBuf.size() > 2000) {
        scanContextBuf.pop_front();
    }
} // scanContextCloudHandler

void gpsHandler(const sensor_msgs::msg::NavSatFix::ConstSharedPtr &_gps)
{
    if(useGPS) {
        std::lock_guard<std::mutex> lock(mBuf);
        gpsBuf.push(_gps);
        markScPgoActive();
    }
} // gpsHandler

void reportScPgoIdleIfReady()
{
    if (scPgoIdleReported.load() || lastOdomWallTime.load() < 0.0)
        return;

    const double now = rclcpp::Clock(RCL_STEADY_TIME).now().seconds();
    const double most_recent_input = std::max({
        lastOdomWallTime.load(),
        lastFullResCloudWallTime.load(),
        lastScanContextCloudWallTime.load()
    });
    const double most_recent_work = std::max({
        lastKeyframeWallTime.load(),
        lastLoopFactorWallTime.load(),
        lastIsamUpdateWallTime.load(),
        most_recent_input
    });

    size_t odom_queue_size = 0;
    size_t fullres_queue_size = 0;
    size_t icp_queue_size = 0;
    {
        std::lock_guard<std::mutex> lock(mBuf);
        odom_queue_size = odometryBuf.size();
        fullres_queue_size = fullResBuf.size();
        icp_queue_size = scLoopICPBuf.size();
    }

    size_t pending_factors = 0;
    size_t pending_initial = 0;
    {
        std::lock_guard<std::mutex> graph_lock(mtxPosegraph);
        pending_factors = gtSAMgraph.size();
        pending_initial = initialEstimate.size();
    }

    const bool no_recent_input = (now - most_recent_input) > SC_PGO_IDLE_SEC;
    const bool no_recent_work = (now - most_recent_work) > SC_PGO_IDLE_SEC;
    const bool buffers_drained = odom_queue_size == 0 && fullres_queue_size == 0;
    const bool loop_drained = icp_queue_size == 0 && !loopQueuedOrRunning.load();
    const bool graph_drained = pending_factors == 0 && pending_initial == 0;
    const bool map_refreshed = !pgoMapRefreshRequested.load();

    if (no_recent_input && no_recent_work && buffers_drained && loop_drained && graph_drained && map_refreshed) {
        RCLCPP_WARN(g_node->get_logger(), "[LIO-LoopClosure] idle: no new odom/cloud for %.1f s, loop/ICP queue drained, graph optimized. Safe to call: ros2 service call /save_map std_srvs/srv/Empty. remaining_odom=%zu remaining_cloud=%zu remaining_icp=%zu",
                 SC_PGO_IDLE_SEC, odom_queue_size, fullres_queue_size, icp_queue_size);
        scPgoIdleReported.store(true);
    }
}

void process_idle_status(void)
{
    rclcpp::WallRate rate(1.0);
    while (shouldKeepRunning()) {
        rate.sleep();
        if (!shouldKeepRunning())
            break;
        reportScPgoIdleIfReady();
    }
}

void initNoises( void )
{
    gtsam::Vector priorNoiseVector6(6);
    priorNoiseVector6 << 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12;
    priorNoise = noiseModel::Diagonal::Variances(priorNoiseVector6);

    gtsam::Vector odomNoiseVector6(6);
    // odomNoiseVector6 << 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4;
    odomNoiseVector6 << 1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4;
    odomNoise = noiseModel::Diagonal::Variances(odomNoiseVector6);

    double loopNoiseScore = 0.5; // constant is ok...
    gtsam::Vector robustNoiseVector6(6); // gtsam::Pose3 factor has 6 elements (6D)
    robustNoiseVector6 << loopNoiseScore, loopNoiseScore, loopNoiseScore, loopNoiseScore, loopNoiseScore, loopNoiseScore;
    robustLoopNoise = gtsam::noiseModel::Robust::Create(
                    gtsam::noiseModel::mEstimator::Cauchy::Create(1), // optional: replacing Cauchy by DCS or GemanMcClure is okay but Cauchy is empirically good.
                    gtsam::noiseModel::Diagonal::Variances(robustNoiseVector6) );

    double bigNoiseTolerentToXY = 1000000000.0; // 1e9
    double gpsAltitudeNoiseScore = 250.0; // if height is misaligned after loop clsosing, use this value bigger
    gtsam::Vector robustNoiseVector3(3); // gps factor has 3 elements (xyz)
    robustNoiseVector3 << bigNoiseTolerentToXY, bigNoiseTolerentToXY, gpsAltitudeNoiseScore; // means only caring altitude here. (because LOAM-like-methods tends to be asymptotically flyging)
    robustGPSNoise = gtsam::noiseModel::Robust::Create(
                    gtsam::noiseModel::mEstimator::Cauchy::Create(1), // optional: replacing Cauchy by DCS or GemanMcClure is okay but Cauchy is empirically good.
                    gtsam::noiseModel::Diagonal::Variances(robustNoiseVector3) );

} // initNoises

Pose6D getOdom(nav_msgs::msg::Odometry::ConstSharedPtr _odom)
{
    auto tx = _odom->pose.pose.position.x;
    auto ty = _odom->pose.pose.position.y;
    auto tz = _odom->pose.pose.position.z;

    double roll, pitch, yaw;
    geometry_msgs::msg::Quaternion quat = _odom->pose.pose.orientation;
    tf2::Matrix3x3(tf2::Quaternion(quat.x, quat.y, quat.z, quat.w)).getRPY(roll, pitch, yaw);

    return Pose6D{tx, ty, tz, roll, pitch, yaw}; 
} // getOdom

Pose6D diffTransformation(const Pose6D& _p1, const Pose6D& _p2)
{
    Eigen::Affine3f SE3_p1 = pcl::getTransformation(_p1.x, _p1.y, _p1.z, _p1.roll, _p1.pitch, _p1.yaw);
    Eigen::Affine3f SE3_p2 = pcl::getTransformation(_p2.x, _p2.y, _p2.z, _p2.roll, _p2.pitch, _p2.yaw);
    Eigen::Matrix4f SE3_delta0 = SE3_p1.matrix().inverse() * SE3_p2.matrix();
    Eigen::Affine3f SE3_delta; SE3_delta.matrix() = SE3_delta0;
    float dx, dy, dz, droll, dpitch, dyaw;
    pcl::getTranslationAndEulerAngles (SE3_delta, dx, dy, dz, droll, dpitch, dyaw);
    // std::cout << "delta : " << dx << ", " << dy << ", " << dz << ", " << droll << ", " << dpitch << ", " << dyaw << std::endl;

    return Pose6D{double(abs(dx)), double(abs(dy)), double(abs(dz)), double(abs(droll)), double(abs(dpitch)), double(abs(dyaw))};
} // SE3Diff

pcl::PointCloud<PointType>::Ptr local2global(const pcl::PointCloud<PointType>& cloudIn, const Pose6D& tf)
{
    pcl::PointCloud<PointType>::Ptr cloudOut(new pcl::PointCloud<PointType>());

    int cloudSize = cloudIn.size();
    cloudOut->resize(cloudSize);

    Eigen::Affine3f transCur = pcl::getTransformation(tf.x, tf.y, tf.z, tf.roll, tf.pitch, tf.yaw);

    int numberOfCores = 4;
    #pragma omp parallel for num_threads(numberOfCores)
    for (int i = 0; i < cloudSize; ++i)
    {
        const auto &pointFrom = cloudIn.points[i];
        cloudOut->points[i].x = transCur(0,0) * pointFrom.x + transCur(0,1) * pointFrom.y + transCur(0,2) * pointFrom.z + transCur(0,3);
        cloudOut->points[i].y = transCur(1,0) * pointFrom.x + transCur(1,1) * pointFrom.y + transCur(1,2) * pointFrom.z + transCur(1,3);
        cloudOut->points[i].z = transCur(2,0) * pointFrom.x + transCur(2,1) * pointFrom.y + transCur(2,2) * pointFrom.z + transCur(2,3);
        cloudOut->points[i].intensity = pointFrom.intensity;
    }

    return cloudOut;
}

void pubPath( void )
{
    if (!shouldKeepRunning())
        return;

    if (!canUseRosInterfaces())
        return;

    std::vector<Pose6D> keyframePosesUpdatedSnapshot;
    std::vector<double> keyframeTimesSnapshot;
    {
        std::lock_guard<std::mutex> lock(mKF);
        keyframePosesUpdatedSnapshot = keyframePosesUpdated;
        keyframeTimesSnapshot = keyframeTimes;
    }

    int publish_count = std::min(recentIdxUpdatedAtomic.load(), int(std::min(keyframePosesUpdatedSnapshot.size(), keyframeTimesSnapshot.size())));
    if (publish_count <= 0)
        return;

    // pub odom and path
    nav_msgs::msg::Odometry odomAftPGO;
    nav_msgs::msg::Path pathAftPGO;
    pathAftPGO.header.frame_id = "camera_init";
    for (int node_idx=0; node_idx < publish_count; node_idx++)
    {
        const Pose6D& pose_est = keyframePosesUpdatedSnapshot.at(node_idx); // upodated poses

        nav_msgs::msg::Odometry odomAftPGOthis;
        odomAftPGOthis.header.frame_id = "camera_init";
        odomAftPGOthis.child_frame_id = "/aft_pgo";
        odomAftPGOthis.header.stamp = rclcpp::Time(static_cast<int64_t>(keyframeTimesSnapshot.at(node_idx) * 1e9), RCL_ROS_TIME);
        odomAftPGOthis.pose.pose.position.x = pose_est.x;
        odomAftPGOthis.pose.pose.position.y = pose_est.y;
        odomAftPGOthis.pose.pose.position.z = pose_est.z;
        tf2::Quaternion q_tf;
        q_tf.setRPY(pose_est.roll, pose_est.pitch, pose_est.yaw);
        odomAftPGOthis.pose.pose.orientation = tf2::toMsg(q_tf);
        odomAftPGO = odomAftPGOthis;

        geometry_msgs::msg::PoseStamped poseStampAftPGO;
        poseStampAftPGO.header = odomAftPGOthis.header;
        poseStampAftPGO.pose = odomAftPGOthis.pose.pose;

        pathAftPGO.header.stamp = odomAftPGOthis.header.stamp;
        pathAftPGO.header.frame_id = "camera_init";
        pathAftPGO.poses.push_back(poseStampAftPGO);
    }
    if (!canUseRosInterfaces())
        return;
    pubOdomAftPGO->publish(odomAftPGO); // last pose
    pubPathAftPGO->publish(pathAftPGO); // poses

    // TF deduplication — same logic as ROS1: skip if stamp + pose unchanged
    static rclcpp::Time last_tf_stamp;
    static Pose6D last_tf_pose {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    double current_roll, current_pitch, current_yaw;
    tf2::Matrix3x3(tf2::Quaternion(
        odomAftPGO.pose.pose.orientation.x,
        odomAftPGO.pose.pose.orientation.y,
        odomAftPGO.pose.pose.orientation.z,
        odomAftPGO.pose.pose.orientation.w)).getRPY(current_roll, current_pitch, current_yaw);
    const Pose6D current_tf_pose {
        odomAftPGO.pose.pose.position.x,
        odomAftPGO.pose.pose.position.y,
        odomAftPGO.pose.pose.position.z,
        current_roll,
        current_pitch,
        current_yaw
    };

    rclcpp::Time current_tf_stamp(odomAftPGO.header.stamp);
    const bool same_stamp = (last_tf_stamp.nanoseconds() != 0) && (current_tf_stamp.nanoseconds() == last_tf_stamp.nanoseconds());
    const bool same_pose = std::abs(current_tf_pose.x - last_tf_pose.x) < 1e-9 &&
                           std::abs(current_tf_pose.y - last_tf_pose.y) < 1e-9 &&
                           std::abs(current_tf_pose.z - last_tf_pose.z) < 1e-9 &&
                           std::abs(current_tf_pose.roll - last_tf_pose.roll) < 1e-9 &&
                           std::abs(current_tf_pose.pitch - last_tf_pose.pitch) < 1e-9 &&
                           std::abs(current_tf_pose.yaw - last_tf_pose.yaw) < 1e-9;
    if (!(same_stamp && same_pose)) {
        geometry_msgs::msg::TransformStamped transform_stamped;
        transform_stamped.header.stamp = odomAftPGO.header.stamp;
        transform_stamped.header.frame_id = "camera_init";
        transform_stamped.child_frame_id = "/aft_pgo";
        transform_stamped.transform.translation.x = odomAftPGO.pose.pose.position.x;
        transform_stamped.transform.translation.y = odomAftPGO.pose.pose.position.y;
        transform_stamped.transform.translation.z = odomAftPGO.pose.pose.position.z;
        transform_stamped.transform.rotation = odomAftPGO.pose.pose.orientation;
        g_tf_broadcaster->sendTransform(transform_stamped);
        last_tf_stamp = current_tf_stamp;
        last_tf_pose = current_tf_pose;
    }
} // pubPath

void updatePoses(void)
{
    std::lock_guard<std::mutex> lock(mKF);
    int estimate_size = std::min(int(isamCurrentEstimate.size()), int(keyframePosesUpdated.size()));
    for (int node_idx=0; node_idx < estimate_size; node_idx++)
    {
        Pose6D& p =keyframePosesUpdated[node_idx];
        p.x = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).translation().x();
        p.y = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).translation().y();
        p.z = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).translation().z();
        p.roll = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).rotation().roll();
        p.pitch = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).rotation().pitch();
        p.yaw = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).rotation().yaw();
    }

    if (estimate_size <= 0)
        return;

    const gtsam::Pose3& lastOptimizedPose = isamCurrentEstimate.at<gtsam::Pose3>(estimate_size - 1);
    {
        std::lock_guard<std::mutex> pose_lock(mtxRecentPose);
        recentOptimizedX = lastOptimizedPose.translation().x();
        recentOptimizedY = lastOptimizedPose.translation().y();
    }

    recentIdxUpdatedAtomic.store(estimate_size);
    recentIdxUpdated = estimate_size;
} // updatePoses

void runISAM2opt(void)
{
    // called when a variable added 
    isam->update(gtSAMgraph, initialEstimate);
    isam->update();
    
    gtSAMgraph.resize(0);
    initialEstimate.clear();

    isamCurrentEstimate = isam->calculateEstimate();
    updatePoses();
}

pcl::PointCloud<PointType>::Ptr transformPointCloud(pcl::PointCloud<PointType>::Ptr cloudIn, gtsam::Pose3 transformIn)
{
    pcl::PointCloud<PointType>::Ptr cloudOut(new pcl::PointCloud<PointType>());

    PointType *pointFrom;

    int cloudSize = cloudIn->size();
    cloudOut->resize(cloudSize);

    Eigen::Affine3f transCur = pcl::getTransformation(
                                    transformIn.translation().x(), transformIn.translation().y(), transformIn.translation().z(), 
                                    transformIn.rotation().roll(), transformIn.rotation().pitch(), transformIn.rotation().yaw() );
    
    int numberOfCores = 8; // TODO move to yaml 
    #pragma omp parallel for num_threads(numberOfCores)
    for (int i = 0; i < cloudSize; ++i)
    {
        pointFrom = &cloudIn->points[i];
        cloudOut->points[i].x = transCur(0,0) * pointFrom->x + transCur(0,1) * pointFrom->y + transCur(0,2) * pointFrom->z + transCur(0,3);
        cloudOut->points[i].y = transCur(1,0) * pointFrom->x + transCur(1,1) * pointFrom->y + transCur(1,2) * pointFrom->z + transCur(1,3);
        cloudOut->points[i].z = transCur(2,0) * pointFrom->x + transCur(2,1) * pointFrom->y + transCur(2,2) * pointFrom->z + transCur(2,3);
        cloudOut->points[i].intensity = pointFrom->intensity;
    }
    return cloudOut;
} // transformPointCloud

pcl::PointCloud<PointType> makeICPCloud(const int& key, const int& submap_size)
{
    // Deep-copy cloud and pose data within lock — no shared_ptr manipulation.
    // Keyframe clouds are already downsampled (leaf=0.4) when stored,
    // so we skip the redundant VoxelGrid pass that caused SIGSEGV via
    // setInputCloud() holding a shared_ptr to a stack-referenced Ptr&.
    std::vector<pcl::PointCloud<PointType>> localCloudCopies;
    std::vector<Pose6D> localPoses;
    localCloudCopies.reserve(2 * submap_size + 1);
    localPoses.reserve(2 * submap_size + 1);

    {
        std::lock_guard<std::mutex> lock(mKF);
        for (int i = -submap_size; i <= submap_size; ++i) {
            int keyNear = key + i;
            if (keyNear < 0 || keyNear >= int(keyframeLaserClouds.size()))
                continue;
            if (keyNear >= int(keyframePosesUpdated.size()))
                continue;
            // Dereference shared_ptr to get const ref — no shared_ptr copy,
            // no refcount change. Then deep-copy the points vector.
            const auto& src_cloud = *keyframeLaserClouds[keyNear];
            localCloudCopies.emplace_back();
            localCloudCopies.back().width = src_cloud.width;
            localCloudCopies.back().height = src_cloud.height;
            localCloudCopies.back().is_dense = src_cloud.is_dense;
            localCloudCopies.back().sensor_origin_ = src_cloud.sensor_origin_;
            localCloudCopies.back().sensor_orientation_ = src_cloud.sensor_orientation_;
            localCloudCopies.back().points = src_cloud.points; // deep copies the point vector
            localPoses.push_back(keyframePosesUpdated[keyNear]);
        }
    }
    RCLCPP_INFO(g_node->get_logger(), "[SC loop] Deep-copied %zu clouds for key=%d submap=%d", localCloudCopies.size(), key, submap_size);

    pcl::PointCloud<PointType> result;
    for (size_t i = 0; i < localCloudCopies.size(); ++i) {
        try {
            auto transformed = local2global(localCloudCopies[i], localPoses[i]);
            if (transformed->empty())
                continue;
            result += *transformed;
        } catch (const std::exception& e) {
            RCLCPP_ERROR(g_node->get_logger(), "[SC loop] Exception transforming cloud %zu: %s. Skip.", i, e.what());
            continue;
        }
    }
    RCLCPP_INFO(g_node->get_logger(), "[SC loop] Merged cloud has %zu points", result.size());

    if (result.empty())
        return result;

    // Remove NaN
    std::vector<int> nan_indices;
    pcl::removeNaNFromPointCloud(result, result, nan_indices);
    result.is_dense = true;

    return result;
} // makeICPCloud


namespace {
struct ICPMatchStats {
    std::size_t correspondence_points { 0 };
    std::size_t inlier_points { 0 };
};

ICPMatchStats computeICPMatchStats(
    const pcl::PointCloud<PointType>& source,
    const pcl::PointCloud<PointType>::ConstPtr& target,
    const Eigen::Matrix4f& transform,
    const double max_correspondence_distance,
    const double inlier_distance)
{
    ICPMatchStats stats;
    if (source.empty() || !target || target->empty())
        return stats;

    pcl::PointCloud<PointType> transformed_source;
    pcl::transformPointCloud(source, transformed_source, transform);

    pcl::KdTreeFLANN<PointType> kdtree;
    kdtree.setInputCloud(target);

    const double max_correspondence_sq = max_correspondence_distance * max_correspondence_distance;
    const double inlier_sq = inlier_distance * inlier_distance;
    std::vector<int> indices(1);
    std::vector<float> squared_distances(1);
    for (const auto& point : transformed_source.points) {
        if (kdtree.nearestKSearch(point, 1, indices, squared_distances) < 1)
            continue;
        const double squared_distance = static_cast<double>(squared_distances[0]);
        if (squared_distance <= max_correspondence_sq)
            ++stats.correspondence_points;
        if (squared_distance <= inlier_sq)
            ++stats.inlier_points;
    }
    return stats;
}

int declareIntParameterAtLeast(
    const rclcpp::Node::SharedPtr& node,
    const std::string& name,
    const int default_value,
    const int minimum)
{
    node->declare_parameter<int>(name, default_value);
    const int value = node->get_parameter(name).as_int();
    if (value < minimum) {
        RCLCPP_WARN(node->get_logger(),
                    "Parameter '%s' must be >= %d; using default %d.",
                    name.c_str(), minimum, default_value);
        return default_value;
    }
    return value;
}

double declarePositiveDoubleParameter(
    const rclcpp::Node::SharedPtr& node,
    const std::string& name,
    const double default_value)
{
    node->declare_parameter<double>(name, default_value);
    const double value = node->get_parameter(name).as_double();
    if (!std::isfinite(value) || value <= 0.0) {
        RCLCPP_WARN(node->get_logger(),
                    "Parameter '%s' must be finite and > 0; using default %.6g.",
                    name.c_str(), default_value);
        return default_value;
    }
    return value;
}

double declareNonNegativeDoubleParameter(
    const rclcpp::Node::SharedPtr& node,
    const std::string& name,
    const double default_value)
{
    node->declare_parameter<double>(name, default_value);
    const double value = node->get_parameter(name).as_double();
    if (!std::isfinite(value) || value < 0.0) {
        RCLCPP_WARN(node->get_logger(),
                    "Parameter '%s' must be finite and >= 0; using default %.6g.",
                    name.c_str(), default_value);
        return default_value;
    }
    return value;
}

std::string declareChoiceParameter(
    const rclcpp::Node::SharedPtr& node,
    const std::string& name,
    const std::string& default_value,
    const std::vector<std::string>& choices)
{
    node->declare_parameter<std::string>(name, default_value);
    const std::string value = node->get_parameter(name).as_string();
    if (std::find(choices.begin(), choices.end(), value) == choices.end()) {
        std::string joined;
        for (const auto& choice : choices) {
            if (!joined.empty())
                joined += ", ";
            joined += choice;
        }
        RCLCPP_WARN(node->get_logger(),
                    "Parameter '%s' must be one of [%s]; using default '%s'.",
                    name.c_str(), joined.c_str(), default_value.c_str());
        return default_value;
    }
    return value;
}

void configureICP(pcl::IterativeClosestPoint<PointType, PointType>& icp)
{
    icp.setMaxCorrespondenceDistance(loopIcpMaxCorrespondenceDistance);
    icp.setMaximumIterations(loopIcpMaxIterations);
    icp.setTransformationEpsilon(loopIcpTransformationEpsilon);
    icp.setEuclideanFitnessEpsilon(loopIcpEuclideanFitnessEpsilon);
    icp.setRANSACIterations(loopIcpRansacIterations);
}
} // namespace


std::optional<gtsam::Pose3> doICPVirtualRelative(int _loop_kf_idx, int _curr_kf_idx, float _yaw_diff_rad)
{
    // Build source (current keyframe alone) and target (history submap) clouds.
    // makeICPCloud returns by value — no shared_ptr refcount manipulation.
    const int historyKeyframeSearchNum = loopIcpSubmapSearchNum;
    pcl::PointCloud<PointType> cureKeyframeCloud = makeICPCloud(_curr_kf_idx, 0);
    pcl::PointCloud<PointType> targetKeyframeCloud = makeICPCloud(_loop_kf_idx, historyKeyframeSearchNum);
    if (cureKeyframeCloud.empty() || targetKeyframeCloud.empty()) {
        RCLCPP_WARN(g_node->get_logger(),
                    "[SC loop] ICP rejected prev=%d curr=%d reason=empty_cloud source_empty=%d target_empty=%d.",
                    _loop_kf_idx, _curr_kf_idx, cureKeyframeCloud.empty() ? 1 : 0,
                    targetKeyframeCloud.empty() ? 1 : 0);
        return std::nullopt;
    }

    std::vector<int> indices_source, indices_target;
    pcl::removeNaNFromPointCloud(cureKeyframeCloud, cureKeyframeCloud, indices_source);
    pcl::removeNaNFromPointCloud(targetKeyframeCloud, targetKeyframeCloud, indices_target);

    if (cureKeyframeCloud.size() < static_cast<std::size_t>(loopIcpMinSourcePoints) ||
        targetKeyframeCloud.size() < static_cast<std::size_t>(loopIcpMinTargetPoints)) {
        RCLCPP_WARN(g_node->get_logger(),
                    "[SC loop] ICP rejected prev=%d curr=%d reason=too_few_points source=%zu target=%zu source_min=%d target_min=%d.",
                    _loop_kf_idx, _curr_kf_idx, cureKeyframeCloud.size(), targetKeyframeCloud.size(),
                    loopIcpMinSourcePoints, loopIcpMinTargetPoints);
        return std::nullopt;
    }

    // loop verification via ROS pub
    if (canUseRosInterfaces()) {
        sensor_msgs::msg::PointCloud2 cureKeyframeCloudMsg;
        pcl::toROSMsg(cureKeyframeCloud, cureKeyframeCloudMsg);
        cureKeyframeCloudMsg.header.frame_id = "camera_init";
        pubLoopScanLocal->publish(cureKeyframeCloudMsg);

        sensor_msgs::msg::PointCloud2 targetKeyframeCloudMsg;
        pcl::toROSMsg(targetKeyframeCloud, targetKeyframeCloudMsg);
        targetKeyframeCloudMsg.header.frame_id = "camera_init";
        pubLoopSubmapLocal->publish(targetKeyframeCloudMsg);
    }

    // Wrap shared_ptrs around our value clouds for PCL's shared_ptr-based API
    // These are lightweight wrappers created just before use — no storage or aliasing.
    pcl::PointCloud<PointType>::Ptr cureKeyframeCloudPtr(new pcl::PointCloud<PointType>(cureKeyframeCloud));
    pcl::PointCloud<PointType>::Ptr targetKeyframeCloudPtr(new pcl::PointCloud<PointType>(targetKeyframeCloud));

    Pose6D curr_pose_est;
    Pose6D loop_pose_est;
    {
        std::lock_guard<std::mutex> lock(mKF);
        if (_curr_kf_idx < 0 || _loop_kf_idx < 0 ||
            _curr_kf_idx >= int(keyframePosesUpdated.size()) ||
            _loop_kf_idx >= int(keyframePosesUpdated.size())) {
            RCLCPP_WARN(g_node->get_logger(),
                        "[SC loop] ICP rejected prev=%d curr=%d reason=invalid_pose_index pose_size=%zu.",
                        _loop_kf_idx, _curr_kf_idx, keyframePosesUpdated.size());
            return std::nullopt;
        }
        curr_pose_est = keyframePosesUpdated[_curr_kf_idx];
        loop_pose_est = keyframePosesUpdated[_loop_kf_idx];
    }

    const float dx = static_cast<float>(loop_pose_est.x - curr_pose_est.x);
    const float dy = static_cast<float>(loop_pose_est.y - curr_pose_est.y);
    const float dz = static_cast<float>(loop_pose_est.z - curr_pose_est.z);

    // The initial guess is selected by loop_icp_init (effective only in
    // hardened mode). Legacy resolves to the upstream translation-only guess.
    lio_loopclosure::LoopIcpInitialization effective_init_mode = loopIcpInitialization;
    float effective_sc_yaw_rad = _yaw_diff_rad;
    if (effective_init_mode == lio_loopclosure::LoopIcpInitialization::ScanContextYaw &&
        !std::isfinite(effective_sc_yaw_rad)) {
        RCLCPP_WARN(g_node->get_logger(),
                    "[SC loop] ICP init=scan_context_yaw has non-finite SC yaw prev=%d curr=%d; falling back to translation.",
                    _loop_kf_idx, _curr_kf_idx);
        effective_init_mode = lio_loopclosure::LoopIcpInitialization::TranslationOnly;
        effective_sc_yaw_rad = 0.0f;
    }
    const Eigen::Matrix4f history_world =
        Pose6DtoGTSAMPose3(loop_pose_est).matrix().cast<float>();
    const Eigen::Matrix4f current_world =
        Pose6DtoGTSAMPose3(curr_pose_est).matrix().cast<float>();
    const Eigen::Matrix4f init_guess = lio_loopclosure::makeLoopIcpInitialGuess(
        effective_init_mode, history_world, current_world, effective_sc_yaw_rad);
    const float guess_yaw_deg = rad2deg(std::atan2(init_guess(1, 0), init_guess(0, 0)));

    bool best_converged = false;
    double best_score = std::numeric_limits<double>::max();
    Eigen::Matrix4f best_transform = Eigen::Matrix4f::Identity();

    RCLCPP_INFO(g_node->get_logger(),
                "[SC loop] ICP input prev=%d curr=%d source=%zu target=%zu trans_init=[%.3f %.3f %.3f] icp_init=%s guess_yaw_deg=%.3f sc_yaw_deg=%.3f",
                _loop_kf_idx, _curr_kf_idx, cureKeyframeCloudPtr->size(), targetKeyframeCloudPtr->size(),
                dx, dy, dz,
                lio_loopclosure::loopIcpInitializationName(effective_init_mode),
                guess_yaw_deg, rad2deg(effective_sc_yaw_rad));

    pcl::IterativeClosestPoint<PointType, PointType> icp_try;
    configureICP(icp_try);
    icp_try.setInputSource(cureKeyframeCloudPtr);
    icp_try.setInputTarget(targetKeyframeCloudPtr);

    pcl::PointCloud<PointType> unused_result;
    icp_try.align(unused_result, init_guess);

    const bool converged = icp_try.hasConverged();
    const double score = icp_try.getFitnessScore();
    if (converged && std::isfinite(score)) {
        best_converged = true;
        best_score = score;
        best_transform = icp_try.getFinalTransformation();
    }

    const double inlier_distance = std::sqrt(loopIcpFitnessScoreThreshold);
    if (best_converged == false) {
        RCLCPP_WARN(g_node->get_logger(),
                    "[SC loop] ICP rejected prev=%d curr=%d reason=not_converged best_fitness=%f threshold=%.3f icp_init=%s.",
                    _loop_kf_idx, _curr_kf_idx, best_score, loopIcpFitnessScoreThreshold,
                    lio_loopclosure::loopIcpInitializationName(effective_init_mode));
        return std::nullopt;
    }
    if (best_score > loopIcpFitnessScoreThreshold) {
        const ICPMatchStats stats = computeICPMatchStats(
            cureKeyframeCloud, targetKeyframeCloudPtr, best_transform,
            loopIcpMaxCorrespondenceDistance, inlier_distance);
        RCLCPP_INFO(g_node->get_logger(),
                    "[SC loop] ICP rejected prev=%d curr=%d reason=fitness_above_threshold fitness=%f threshold=%.3f matched_points=%zu inlier_points=%zu icp_init=%s.",
                    _loop_kf_idx, _curr_kf_idx, best_score, loopIcpFitnessScoreThreshold,
                    stats.correspondence_points, stats.inlier_points,
                    lio_loopclosure::loopIcpInitializationName(effective_init_mode));
        return std::nullopt;
    }

    // Get pose transformation
    float x, y, z, roll, pitch, yaw;
    Eigen::Matrix4f transform_matrix = best_transform;
    if (!transform_matrix.allFinite()) {
        RCLCPP_WARN(g_node->get_logger(),
                    "[SC loop] ICP rejected prev=%d curr=%d reason=non_finite_transform.",
                    _loop_kf_idx, _curr_kf_idx);
        return std::nullopt;
    }

    const ICPMatchStats stats = computeICPMatchStats(
        cureKeyframeCloud, targetKeyframeCloudPtr, transform_matrix,
        loopIcpMaxCorrespondenceDistance, inlier_distance);
    RCLCPP_INFO(g_node->get_logger(),
                "[SC loop] ICP accepted prev=%d curr=%d fitness=%f threshold=%.3f matched_points=%zu inlier_points=%zu icp_init=%s.",
                _loop_kf_idx, _curr_kf_idx, best_score, loopIcpFitnessScoreThreshold,
                stats.correspondence_points, stats.inlier_points,
                lio_loopclosure::loopIcpInitializationName(effective_init_mode));

    Eigen::Affine3f correctionLidarFrame;
    correctionLidarFrame.matrix() = transform_matrix;
    pcl::getTranslationAndEulerAngles (correctionLidarFrame, x, y, z, roll, pitch, yaw);

    // ICP was run between clouds that were already transformed to the global
    // camera_init frame. PCL therefore returns a global-frame correction A that
    // maps the current/source global cloud onto the history/target global cloud:
    //     p_history_world ~= A * p_current_world
    // The BetweenFactor(prev, curr) measurement must instead be the relative
    // pose from the history keyframe to the corrected current keyframe:
    //     Z_prev_curr = T_world_prev^-1 * (A * T_world_curr)
    gtsam::Pose3 icpCorrection = Pose3(Rot3::RzRyRx(roll, pitch, yaw), Point3(x, y, z));
    gtsam::Pose3 posePrev = Pose6DtoGTSAMPose3(loop_pose_est);
    gtsam::Pose3 poseCurr = Pose6DtoGTSAMPose3(curr_pose_est);
    gtsam::Pose3 correctedPoseCurr = icpCorrection.compose(poseCurr);

    return posePrev.between(correctedPoseCurr);
} // doICPVirtualRelative

std::optional<sensor_msgs::msg::PointCloud2::ConstSharedPtr> findNearestScanContextCloud(
    const double target_stamp,
    const double max_time_diff_sec)
{
    std::lock_guard<std::mutex> lock(mBuf);

    while (!scanContextBuf.empty() && scanContextBuf.front().stamp < target_stamp - max_time_diff_sec) {
        scanContextBuf.pop_front();
    }

    if (scanContextBuf.empty()) {
        return std::nullopt;
    }

    auto best_it = scanContextBuf.end();
    double best_diff = max_time_diff_sec;
    for (auto it = scanContextBuf.begin(); it != scanContextBuf.end(); ++it) {
        const double diff = std::abs(it->stamp - target_stamp);
        if (diff <= best_diff) {
            best_diff = diff;
            best_it = it;
        }
        if (it->stamp > target_stamp + max_time_diff_sec) {
            break;
        }
    }

    if (best_it == scanContextBuf.end()) {
        return std::nullopt;
    }

    sensor_msgs::msg::PointCloud2::ConstSharedPtr best_msg = best_it->msg;
    scanContextBuf.erase(scanContextBuf.begin(), std::next(best_it));
    return best_msg;
}

void process_pg()
{
    while(shouldKeepRunning())
    {
        while ( true )
        {
            if (!shouldKeepRunning())
                break;
            //
            // pop and check keyframe is or not
            //
            pcl::PointCloud<PointType>::Ptr thisKeyFrame(new pcl::PointCloud<PointType>());
            pcl::PointCloud<PointType>::Ptr thisScanContextCloud(new pcl::PointCloud<PointType>());
            Pose6D pose_curr {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            bool should_break = false;
            double thisKeyframeStamp = 0.0;
            {
                std::lock_guard<std::mutex> lock(mBuf);
                if (odometryBuf.empty() || fullResBuf.empty())
                {
                    should_break = true;
                }
                else
                {
                    while (!odometryBuf.empty() && rclcpp::Time(odometryBuf.front()->header.stamp).seconds() < rclcpp::Time(fullResBuf.front()->header.stamp).seconds())
                        odometryBuf.pop();
                    if (odometryBuf.empty())
                    {
                        should_break = true;
                    }
                    else
                    {
                    // Time equal check
                    timeLaserOdometry = rclcpp::Time(odometryBuf.front()->header.stamp).seconds();
                    timeLaser = rclcpp::Time(fullResBuf.front()->header.stamp).seconds();
                    thisKeyframeStamp = timeLaserOdometry;

                    laserCloudFullRes->clear();
                    pcl::fromROSMsg(*fullResBuf.front(), *thisKeyFrame);
                    fullResBuf.pop();

                    pose_curr = getOdom(odometryBuf.front());
                    odometryBuf.pop();

                    // find nearest gps
                    hasGPSforThisKF = false;
                    double eps = 0.1; // find a gps topioc arrived within eps second
                    while (!gpsBuf.empty()) {
                        auto thisGPS = gpsBuf.front();
                        auto thisGPSTime = rclcpp::Time(thisGPS->header.stamp).seconds();
                        if( abs(thisGPSTime - timeLaserOdometry) < eps ) {
                            currGPS = thisGPS;
                            hasGPSforThisKF = true;
                            break;
                        }
                        gpsBuf.pop();
                    }
                    }
                }
            }
            if (should_break)
                break;

            constexpr double kScanContextMatchToleranceSec = 0.05;
            const auto scan_context_msg = findNearestScanContextCloud(thisKeyframeStamp, kScanContextMatchToleranceSec);
            if (scan_context_msg) {
                pcl::fromROSMsg(*scan_context_msg.value(), *thisScanContextCloud);
            }

            //
            // Early reject by counting local delta movement (for equi-spereated kf drop)
            // 
            odom_pose_prev = odom_pose_curr;
            odom_pose_curr = pose_curr;
            Pose6D dtf = diffTransformation(odom_pose_prev, odom_pose_curr); // dtf means delta_transform

            double delta_translation = sqrt(dtf.x*dtf.x + dtf.y*dtf.y + dtf.z*dtf.z); // note: absolute value. 
            translationAccumulated += delta_translation;
            rotaionAccumulated += (dtf.roll + dtf.pitch + dtf.yaw); // sum just naive approach.  

            if( translationAccumulated > keyframeMeterGap || rotaionAccumulated > keyframeRadGap ) {
                isNowKeyFrame = true;
                translationAccumulated = 0.0; // reset 
                rotaionAccumulated = 0.0; // reset 
            } else {
                isNowKeyFrame = false;
            }

            if( ! isNowKeyFrame ) 
                continue; 

            if( !gpsOffsetInitialized ) {
                if(hasGPSforThisKF) { // if the very first frame 
                    gpsAltitudeInitOffset = currGPS->altitude;
                    gpsOffsetInitialized = true;
                } 
            }

            //
            // Save data and Add consecutive node 
            //
            pcl::PointCloud<PointType>::Ptr thisKeyFrameDS(new pcl::PointCloud<PointType>());
            downSizeFilterScancontext.setInputCloud(thisKeyFrame);
            downSizeFilterScancontext.filter(*thisKeyFrameDS);

            pcl::PointCloud<PointType>::Ptr thisScanContextCloudDS(new pcl::PointCloud<PointType>());
            if (!thisScanContextCloud->empty()) {
                downSizeFilterScancontext.setInputCloud(thisScanContextCloud);
                downSizeFilterScancontext.filter(*thisScanContextCloudDS);
            }

            int prev_node_idx = -1;
            int curr_node_idx = -1;
            Pose6D pose_prev_copy;
            Pose6D pose_curr_copy;
            bool has_prev_node = false;
            {
                std::lock_guard<std::mutex> lock(mKF);
                keyframeLaserClouds.push_back(thisKeyFrameDS);
                keyframePoses.push_back(pose_curr);
                keyframePosesUpdated.push_back(pose_curr); // init
                keyframeTimes.push_back(timeLaserOdometry);

                curr_node_idx = int(keyframePoses.size()) - 1;
                if (curr_node_idx > 0) {
                    prev_node_idx = curr_node_idx - 1;
                    pose_prev_copy = keyframePoses.at(prev_node_idx);
                    has_prev_node = true;
                }
                pose_curr_copy = keyframePoses.at(curr_node_idx);
                laserCloudMapPGORedraw = true;
                pgoMapRefreshRequested.store(true);
                lastKeyframeWallTime.store(rclcpp::Clock(RCL_STEADY_TIME).now().seconds());
                markScPgoActive();
            }

            if( ! gtSAMgraphMade /* prior node */) {
                const int init_node_idx = 0;
                gtsam::Pose3 poseOrigin = Pose6DtoGTSAMPose3(pose_curr_copy);

                std::lock_guard<std::mutex> graph_lock(mtxPosegraph);
                gtSAMgraph.add(gtsam::PriorFactor<gtsam::Pose3>(init_node_idx, poseOrigin, priorNoise));
                initialEstimate.insert(init_node_idx, poseOrigin);
                gtSAMgraphMade.store(true);

                cout << "posegraph prior node " << init_node_idx << " added" << endl;
            } else if (has_prev_node) {
                gtsam::Pose3 poseFrom = Pose6DtoGTSAMPose3(pose_prev_copy);
                gtsam::Pose3 poseTo = Pose6DtoGTSAMPose3(pose_curr_copy);

                std::lock_guard<std::mutex> graph_lock(mtxPosegraph);
                gtSAMgraph.add(gtsam::BetweenFactor<gtsam::Pose3>(prev_node_idx, curr_node_idx, poseFrom.between(poseTo), odomNoise));

                if(hasGPSforThisKF) {
                    double curr_altitude_offseted = currGPS->altitude - gpsAltitudeInitOffset;
                    double recent_x, recent_y;
                    {
                        std::lock_guard<std::mutex> pose_lock(mtxRecentPose);
                        recent_x = recentOptimizedX;
                        recent_y = recentOptimizedY;
                    }
                    gtsam::Point3 gpsConstraint(recent_x, recent_y, curr_altitude_offseted); // in this example, only adjusting altitude (for x and y, very big noises are set)
                    gtSAMgraph.add(gtsam::GPSFactor(curr_node_idx, gpsConstraint, robustGPSNoise));
                    cout << "GPS factor added at node " << curr_node_idx << endl;
                }
                initialEstimate.insert(curr_node_idx, poseTo);

                if(curr_node_idx % 100 == 0)
                    cout << "posegraph odom node " << curr_node_idx << " added." << endl;
            }

            {
                std::lock_guard<std::mutex> lock(mtxSC);
                const pcl::PointCloud<PointType>::Ptr& scInputCloud = thisScanContextCloudDS->empty() ? thisKeyFrameDS : thisScanContextCloudDS;
                scManager.makeAndSaveScancontextAndKeys(*scInputCloud);
            }

            // if want to print the current graph, use gtSAMgraph.print("\nFactor Graph:\n");

            // save utility
            pgTimeSaveStream << timeLaser << std::endl; // path 
        }

        // ps. 
        // scan context detector is running in another thread (in constant Hz, e.g., 1 Hz)
        // pub path and point cloud in another thread

        // wait (must required for running the while loop)
        std::chrono::milliseconds dura(2);
        std::this_thread::sleep_for(dura);
    }
} // process_pg

void performSCLoopClosure(void)
{
    int keyframe_count;
    {
        std::lock_guard<std::mutex> lock(mKF);
        keyframe_count = int(keyframePoses.size());
    }

    if( keyframe_count < scManager.NUM_EXCLUDE_RECENT) { // do not try too early
        loopConfirmationState = LoopConfirmationState{};
        return;
    }

    SCLoopDetection detection;
    int curr_sc_idx = -1;
    {
        std::lock_guard<std::mutex> lock(mtxSC);
        detection = scManager.detectLoopClosureIDWithInfo();
        curr_sc_idx = int(scManager.polarcontexts_.size()) - 1;
    }

    int SCclosestHistoryFrameID = detection.loop_id;
    if( SCclosestHistoryFrameID == -1 ) {
        loopConfirmationState = LoopConfirmationState{};
        return;
    }

    int curr_node_idx = -1;
    double pose_distance = -1.0;
    {
        std::lock_guard<std::mutex> lock(mKF);
        if (curr_sc_idx < 0 || curr_sc_idx >= int(keyframePoses.size()) ||
            curr_sc_idx >= int(keyframePosesUpdated.size())) {
            RCLCPP_WARN(g_node->get_logger(), "[SC loop] Scan Context index %d is inconsistent with %zu keyframes. Skip.", curr_sc_idx, keyframePoses.size());
            loopConfirmationState = LoopConfirmationState{};
            return;
        }
        if (SCclosestHistoryFrameID < 0 ||
            SCclosestHistoryFrameID >= int(keyframePosesUpdated.size())) {
            RCLCPP_WARN(g_node->get_logger(), "[SC loop] Scan Context candidate %d is inconsistent with %zu optimized poses. Skip.", SCclosestHistoryFrameID, keyframePosesUpdated.size());
            loopConfirmationState = LoopConfirmationState{};
            return;
        }
        curr_node_idx = curr_sc_idx;
        const Pose6D& prev_pose = keyframePosesUpdated[SCclosestHistoryFrameID];
        const Pose6D& curr_pose = keyframePosesUpdated[curr_node_idx];
        const double dx = prev_pose.x - curr_pose.x;
        const double dy = prev_pose.y - curr_pose.y;
        const double dz = prev_pose.z - curr_pose.z;
        pose_distance = std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    const bool hardened = loopValidationMode == "hardened";
    if (hardened && loopPoseDistanceThreshold > 0.0 &&
        pose_distance > loopPoseDistanceThreshold) {
        RCLCPP_INFO(g_node->get_logger(),
                    "[SC loop] candidate rejected prev=%d curr=%d reason=pose_distance pose_distance=%.6f pose_threshold=%.6f sc_distance=%.6f sc_threshold=%.6f.",
                    SCclosestHistoryFrameID, curr_node_idx, pose_distance,
                    loopPoseDistanceThreshold, detection.sc_distance,
                    detection.sc_dist_threshold);
        loopConfirmationState = LoopConfirmationState{};
        return;
    }

    int confirmation = 1;
    if (hardened && loopConfirmationCount > 1) {
        if (loopConfirmationState.prev_idx == SCclosestHistoryFrameID &&
            curr_node_idx > loopConfirmationState.last_curr_idx) {
            confirmation = std::min(loopConfirmationState.count + 1, loopConfirmationCount);
        } else if (loopConfirmationState.prev_idx == SCclosestHistoryFrameID &&
                   curr_node_idx == loopConfirmationState.last_curr_idx) {
            confirmation = loopConfirmationState.count;
        } else {
            confirmation = 1;
        }
        loopConfirmationState = LoopConfirmationState{
            SCclosestHistoryFrameID, curr_node_idx, confirmation};
        if (confirmation < loopConfirmationCount) {
            RCLCPP_INFO(g_node->get_logger(),
                        "[SC loop] candidate confirmation prev=%d curr=%d confirmation=%d/%d sc_distance=%.6f sc_threshold=%.6f pose_distance=%.6f.",
                        SCclosestHistoryFrameID, curr_node_idx, confirmation,
                        loopConfirmationCount, detection.sc_distance,
                        detection.sc_dist_threshold, pose_distance);
            return;
        }
    } else {
        loopConfirmationState = LoopConfirmationState{};
    }

    if( loopQueuedOrRunning.load() )
        return;

    const int prev_node_idx = SCclosestHistoryFrameID;
    const float yaw_diff_rad = detection.yaw_diff_rad;
    RCLCPP_INFO(g_node->get_logger(),
                "[SC loop] candidate prev=%d curr=%d sc_distance=%.6f sc_threshold=%.6f yaw_diff_rad=%.6f pose_distance=%.6f confirmation=%d/%d.",
                prev_node_idx, curr_node_idx, detection.sc_distance,
                detection.sc_dist_threshold, yaw_diff_rad, pose_distance,
                confirmation, loopConfirmationCount);

    {
        std::lock_guard<std::mutex> lock(mBuf);
        scLoopICPBuf.push(SCLoopCandidate{prev_node_idx, curr_node_idx, yaw_diff_rad,
                                          detection.sc_distance, detection.sc_dist_threshold});
        loopQueuedOrRunning.store(true);
        markScPgoActive();
    }
    loopConfirmationState = LoopConfirmationState{};
    // addding actual 6D constraints in the other thread, icp_calculation.
} // performSCLoopClosure

void process_lcd(void)
{
    float loopClosureFrequency = 1.0; // can change
    rclcpp::WallRate rate(loopClosureFrequency);
    while (shouldKeepRunning())
    {
        rate.sleep();
        if (!shouldKeepRunning())
            break;
        performSCLoopClosure();
        // performRSLoopClosure(); // TODO
    }
} // process_lcd

void process_icp(void)
{
    while(shouldKeepRunning())
    {
        SCLoopCandidate loop_candidate;
        bool has_loop_candidate = false;
        {
            std::lock_guard<std::mutex> lock(mBuf);
            if( scLoopICPBuf.size() > 30 ) {
                RCLCPP_WARN(g_node->get_logger(), "Too many loop clousre candidates to be ICPed is waiting ... Do process_lcd less frequently (adjust loopClosureFrequency)");
            }
            if ( !scLoopICPBuf.empty() ) {
                loop_candidate = scLoopICPBuf.front();
                scLoopICPBuf.pop();
                has_loop_candidate = true;
            }
        }

        if (has_loop_candidate)
        {
            if (!shouldKeepRunning()) {
                loopQueuedOrRunning.store(false);
                break;
            }
            markScPgoActive();
            const int prev_node_idx = loop_candidate.prev_idx;
            const int curr_node_idx = loop_candidate.curr_idx;
            const float yaw_diff_rad = loop_candidate.yaw_diff_rad;

            {
                std::lock_guard<std::mutex> lock(mKF);
                if (prev_node_idx < 0 || curr_node_idx < 0 ||
                    prev_node_idx >= int(keyframeLaserClouds.size()) ||
                    curr_node_idx >= int(keyframeLaserClouds.size()) ||
                    prev_node_idx >= int(keyframePosesUpdated.size()) ||
                    curr_node_idx >= int(keyframePosesUpdated.size())) {
                    RCLCPP_WARN(g_node->get_logger(), "[SC loop] Invalid keyframe index pair (%d, %d), skip.", prev_node_idx, curr_node_idx);
                    loopQueuedOrRunning.store(false);
                    continue;
                }
            }

            RCLCPP_INFO(g_node->get_logger(),
                        "[SC loop] ICP start prev=%d curr=%d sc_distance=%.6f sc_threshold=%.6f yaw_diff_rad=%.6f.",
                        prev_node_idx, curr_node_idx, loop_candidate.sc_distance,
                        loop_candidate.sc_dist_threshold, yaw_diff_rad);
            std::optional<gtsam::Pose3> relative_pose_optional = std::nullopt;

            // Install ICP SIGSEGV handler and set jump point for recovery
            struct sigaction icp_act, old_act;
            icp_act.sa_handler = icp_sigsegv_handler;
            sigemptyset(&icp_act.sa_mask);
            icp_act.sa_flags = 0;
            sigaction(SIGSEGV, &icp_act, &old_act);

            icp_in_sigsegv.store(false);
            if (sigsetjmp(icp_jmpbuf, 1) == 0) {
                // Normal path — run ICP
                relative_pose_optional = doICPVirtualRelative(prev_node_idx, curr_node_idx, yaw_diff_rad);
            } else {
                // SIGSEGV recovered — skip this loop candidate
                RCLCPP_ERROR(g_node->get_logger(),
                             "[SC loop] ICP rejected prev=%d curr=%d reason=icp_sigsegv.",
                             prev_node_idx, curr_node_idx);
            }

            // Restore default SIGSEGV handler
            sigaction(SIGSEGV, &old_act, nullptr);

            if(relative_pose_optional) {
                gtsam::Pose3 relative_pose = relative_pose_optional.value();
                {
                    std::lock_guard<std::mutex> graph_lock(mtxPosegraph);
                    gtSAMgraph.add(gtsam::BetweenFactor<gtsam::Pose3>(prev_node_idx, curr_node_idx, relative_pose, robustLoopNoise));
                }
                lastLoopFactorWallTime.store(rclcpp::Clock(RCL_STEADY_TIME).now().seconds());
                markScPgoActive();
                pgoMapRefreshRequested.store(true);
                RCLCPP_INFO(g_node->get_logger(),
                            "[SC loop] Loop factor inserted prev=%d curr=%d.",
                            prev_node_idx, curr_node_idx);
            }
            loopQueuedOrRunning.store(false);
        }

        // wait (must required for running the while loop)
        std::chrono::milliseconds dura(2);
        std::this_thread::sleep_for(dura);
    }
} // process_icp

void process_viz_path(void)
{
    float hz = 10.0;
    rclcpp::WallRate rate(hz);
    while (shouldKeepRunning()) {
        rate.sleep();
        if (!shouldKeepRunning())
            break;
        if(recentIdxUpdatedAtomic.load() > 1) {
            pubPath();
        }
    }
}

void process_isam(void)
{
    float hz = 1;
    rclcpp::WallRate rate(hz);
    while (shouldKeepRunning()) {
        rate.sleep();
        if (!shouldKeepRunning())
            break;

        bool has_pending_graph = false;
        {
            std::lock_guard<std::mutex> graph_lock(mtxPosegraph);
            has_pending_graph = gtSAMgraphMade && (gtSAMgraph.size() > 0 || initialEstimate.size() > 0);
        }
        if (!has_pending_graph)
            continue;

        gtsam::Values estimateSnapshot;
        try {
            std::lock_guard<std::mutex> graph_lock(mtxPosegraph);
            RCLCPP_INFO(g_node->get_logger(), "[PGO] Start ISAM2 optimization.");
            runISAM2opt();
            lastIsamUpdateWallTime.store(rclcpp::Clock(RCL_STEADY_TIME).now().seconds());
            markScPgoActive();
            pgoMapRefreshRequested.store(true);
            estimateSnapshot = isamCurrentEstimate;
            RCLCPP_INFO(g_node->get_logger(), "[PGO] Finished ISAM2 optimization with %zu estimates.", estimateSnapshot.size());
        } catch (const std::exception& e) {
            RCLCPP_ERROR(g_node->get_logger(), "[PGO] ISAM2 optimization failed: %s", e.what());
            continue;
        } catch (...) {
            RCLCPP_ERROR(g_node->get_logger(), "[PGO] ISAM2 optimization failed with unknown exception.");
            continue;
        }

        saveOptimizedVerticesKITTIformat(estimateSnapshot, pgKITTIformat); // pose
        saveOdometryVerticesKITTIformat(odomKITTIformat); // pose
    }
}

void pubMap(void)
{
    if (!shouldKeepRunning())
        return;

    if (!canUseRosInterfaces())
        return;

    int SKIP_FRAMES = 2; // sparse map visulalization to save computations
    int counter = 0;

    std::vector<pcl::PointCloud<PointType>::Ptr> cloudsSnapshot;
    std::vector<Pose6D> posesSnapshot;
    {
        std::lock_guard<std::mutex> lock(mKF);
        int map_count = std::min(recentIdxUpdatedAtomic.load(), int(std::min(keyframeLaserClouds.size(), keyframePosesUpdated.size())));
        cloudsSnapshot.reserve(map_count);
        posesSnapshot.reserve(map_count);
        for (int node_idx=0; node_idx < map_count; node_idx++) {
            cloudsSnapshot.push_back(keyframeLaserClouds[node_idx]);
            posesSnapshot.push_back(keyframePosesUpdated[node_idx]);
        }
    }

    laserCloudMapPGO->clear();
    for (size_t node_idx=0; node_idx < cloudsSnapshot.size(); node_idx++) {
        if(counter % SKIP_FRAMES == 0 && cloudsSnapshot[node_idx]) {
            *laserCloudMapPGO += *local2global(*cloudsSnapshot[node_idx], posesSnapshot[node_idx]);
        }
        counter++;
    }

    std::vector<int> nan_indices;
    pcl::removeNaNFromPointCloud(*laserCloudMapPGO, *laserCloudMapPGO, nan_indices);

    downSizeFilterMapPGO.setInputCloud(laserCloudMapPGO);
    downSizeFilterMapPGO.filter(*laserCloudMapPGO);

    nan_indices.clear();
    pcl::removeNaNFromPointCloud(*laserCloudMapPGO, *laserCloudMapPGO, nan_indices);

    sensor_msgs::msg::PointCloud2 laserCloudMapPGOMsg;
    pcl::toROSMsg(*laserCloudMapPGO, laserCloudMapPGOMsg);
    laserCloudMapPGOMsg.header.frame_id = "camera_init";
    if (canUseRosInterfaces())
        pubMapAftPGO->publish(laserCloudMapPGOMsg);
}

/// Build and save two PCD maps for comparison:
///   - corrected_map.pcd  — keyframe clouds transformed by ISAM2-optimized poses
///   - uncorrected_map.pcd — same keyframe clouds transformed by raw odometry poses
SaveBothMapsResult saveBothMapsPure(void)
{
    SaveBothMapsResult result;
    result.map_directory = map_save_directory;

    // Snapshot all data under lock
    std::vector<pcl::PointCloud<PointType>::Ptr> cloudsSnapshot;
    std::vector<Pose6D> odomPoses;     // raw odometry poses (uncorrected)
    std::vector<Pose6D> optPoses;      // ISAM2-optimized poses (corrected)
    {
        std::lock_guard<std::mutex> lock(mKF);
        int n = std::min(keyframeLaserClouds.size(), keyframePoses.size());
        n = std::min(int(n), int(keyframePosesUpdated.size()));
        cloudsSnapshot.reserve(n);
        odomPoses.reserve(n);
        optPoses.reserve(n);
        for (int i = 0; i < n; i++) {
            cloudsSnapshot.push_back(keyframeLaserClouds[i]);
            odomPoses.push_back(keyframePoses[i]);
            optPoses.push_back(keyframePosesUpdated[i]);
        }
    }

    if (cloudsSnapshot.empty()) {
        result.has_keyframes = false;
        return result;
    }
    result.has_keyframes = true;

    // --- Corrected map (after PGO) ---
    pcl::PointCloud<PointType>::Ptr correctedMap(new pcl::PointCloud<PointType>());
    for (size_t i = 0; i < cloudsSnapshot.size(); i++) {
        if (cloudsSnapshot[i])
            *correctedMap += *local2global(*cloudsSnapshot[i], optPoses[i]);
    }
    pcl::VoxelGrid<PointType> vg;
    vg.setLeafSize(0.4f, 0.4f, 0.4f);
    vg.setInputCloud(correctedMap);
    pcl::PointCloud<PointType>::Ptr filteredCorrected(new pcl::PointCloud<PointType>());
    vg.filter(*filteredCorrected);

    std::string correctedPath = map_save_directory + "corrected_map.pcd";
    result.corrected_path = correctedPath;
    result.corrected_points = filteredCorrected->size();
    result.corrected_saved = (pcl::io::savePCDFileASCII(correctedPath, *filteredCorrected) == 0);

    // --- Uncorrected map (raw odometry only) ---
    pcl::PointCloud<PointType>::Ptr uncorrectedMap(new pcl::PointCloud<PointType>());
    for (size_t i = 0; i < cloudsSnapshot.size(); i++) {
        if (cloudsSnapshot[i])
            *uncorrectedMap += *local2global(*cloudsSnapshot[i], odomPoses[i]);
    }
    vg.setInputCloud(uncorrectedMap);
    pcl::PointCloud<PointType>::Ptr filteredUncorrected(new pcl::PointCloud<PointType>());
    vg.filter(*filteredUncorrected);

    std::string uncorrectedPath = map_save_directory + "uncorrected_map.pcd";
    result.uncorrected_path = uncorrectedPath;
    result.uncorrected_points = filteredUncorrected->size();
    result.uncorrected_saved = (pcl::io::savePCDFileASCII(uncorrectedPath, *filteredUncorrected) == 0);

    // Also save a version of the corrected map downsampled to 0.1 m for CloudCompare viewing
    pcl::PointCloud<PointType>::Ptr denseCorrected(new pcl::PointCloud<PointType>());
    *denseCorrected = *correctedMap;
    pcl::VoxelGrid<PointType> vgDense;
    vgDense.setLeafSize(0.1f, 0.1f, 0.1f);
    vgDense.setInputCloud(denseCorrected);
    pcl::PointCloud<PointType>::Ptr denseFiltered(new pcl::PointCloud<PointType>());
    vgDense.filter(*denseFiltered);
    std::string densePath = map_save_directory + "corrected_map_dense.pcd";
    result.dense_path = densePath;
    result.dense_points = denseFiltered->size();
    result.dense_saved = (pcl::io::savePCDFileASCII(densePath, *denseFiltered) == 0);

    return result;
}

void logSaveBothMapsResult(const SaveBothMapsResult& result)
{
    if (!result.has_keyframes) {
        RCLCPP_WARN(g_node->get_logger(), "[saveBothMaps] No keyframes to save.");
        return;
    }

    if (result.corrected_saved)
        RCLCPP_INFO(g_node->get_logger(), "[saveBothMaps] Corrected map saved: %s (%zu points)", result.corrected_path.c_str(), result.corrected_points);
    else
        RCLCPP_ERROR(g_node->get_logger(), "[saveBothMaps] Failed to save corrected map to %s", result.corrected_path.c_str());

    if (result.uncorrected_saved)
        RCLCPP_INFO(g_node->get_logger(), "[saveBothMaps] Uncorrected map saved: %s (%zu points)", result.uncorrected_path.c_str(), result.uncorrected_points);
    else
        RCLCPP_ERROR(g_node->get_logger(), "[saveBothMaps] Failed to save uncorrected map to %s", result.uncorrected_path.c_str());

    if (result.dense_saved)
        RCLCPP_INFO(g_node->get_logger(), "[saveBothMaps] Dense corrected map saved: %s (%zu points)", result.dense_path.c_str(), result.dense_points);
    else
        RCLCPP_ERROR(g_node->get_logger(), "[saveBothMaps] Failed to save dense corrected map to %s", result.dense_path.c_str());

    RCLCPP_INFO(g_node->get_logger(), "[saveBothMaps] Maps saved under %s", result.map_directory.c_str());
}

void saveBothMaps(void)
{
    logSaveBothMapsResult(saveBothMapsPure());
}
// ROS service callback: /save_map
void saveMapCallback(const std::shared_ptr<std_srvs::srv::Empty::Request> /*req*/,
                     std::shared_ptr<std_srvs::srv::Empty::Response> /*res*/)
{
    if (!canUseRosInterfaces() || g_stop_requested.load())
        return;

    RCLCPP_INFO(g_node->get_logger(), "[saveMapCallback] Triggered by service call.");
    saveBothMaps();
}

void process_viz_map(void)
{
    float vizmapFrequency = 0.5; // refresh map visualization every 2s when requested
    rclcpp::WallRate rate(vizmapFrequency);
    while (shouldKeepRunning()) {
        rate.sleep();
        if (!shouldKeepRunning())
            break;
        if(recentIdxUpdatedAtomic.load() > 1 && pgoMapRefreshRequested.exchange(false)) {
            pubMap();
        }
    }
} // pointcloud_viz


int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    g_stop_requested.store(false);
    g_ros_interfaces_alive.store(true);
    g_node = std::make_shared<rclcpp::Node>("laserPGO");
    g_tf_broadcaster = std::make_shared<tf2_ros::TransformBroadcaster>(g_node);

    // Install SIGSEGV handler for debugging loop-closure crashes
    signal(SIGSEGV, sigsegv_handler);

    g_node->declare_parameter<std::string>("save_directory", "/");
    save_directory = g_node->get_parameter("save_directory").as_string();
    g_node->declare_parameter<std::string>("map_save_directory", save_directory);
    map_save_directory = g_node->get_parameter("map_save_directory").as_string();
    pgKITTIformat = save_directory + "optimized_poses.txt";
    odomKITTIformat = save_directory + "odom_poses.txt";
    pgTimeSaveStream = std::fstream(save_directory + "times.txt", std::fstream::out);
    pgTimeSaveStream.precision(std::numeric_limits<double>::max_digits10);
    pgScansDirectory = save_directory + "Scans/";
    std::error_code fs_error;
    std::filesystem::remove_all(pgScansDirectory, fs_error);
    std::filesystem::create_directories(pgScansDirectory, fs_error);
    std::filesystem::create_directories(map_save_directory, fs_error);

    g_node->declare_parameter<double>("keyframe_meter_gap", 2.0);
    keyframeMeterGap = g_node->get_parameter("keyframe_meter_gap").as_double();
    g_node->declare_parameter<double>("keyframe_deg_gap", 10.0);
    keyframeDegGap = g_node->get_parameter("keyframe_deg_gap").as_double();
    keyframeRadGap = deg2rad(keyframeDegGap);

    g_node->declare_parameter<double>("sc_dist_thres", 0.2);
    scDistThres = g_node->get_parameter("sc_dist_thres").as_double();
    g_node->declare_parameter<double>("sc_max_radius", 80.0);
    scMaximumRadius = g_node->get_parameter("sc_max_radius").as_double();

    // Declare and validate every knob so configuration mistakes are reported,
    // then resolve once against the mode. Legacy ignores all PR2/PR3/PR4
    // overrides and uses the upstream constants.
    lio_loopclosure::LoopValidationOptions configuredLoopOptions;
    configuredLoopOptions.keyframe_voxel_size =
        declarePositiveDoubleParameter(g_node, "keyframe_voxel_size", 0.4);
    configuredLoopOptions.submap_search_num =
        declareIntParameterAtLeast(g_node, "loop_icp_submap_search_num", 5, 0);
    configuredLoopOptions.min_source_points =
        declareIntParameterAtLeast(g_node, "loop_icp_min_source_points", 50, 1);
    configuredLoopOptions.min_target_points =
        declareIntParameterAtLeast(g_node, "loop_icp_min_target_points", 200, 1);
    configuredLoopOptions.max_correspondence_distance = declarePositiveDoubleParameter(
        g_node, "loop_icp_max_correspondence_distance", 50.0);
    configuredLoopOptions.max_iterations =
        declareIntParameterAtLeast(g_node, "loop_icp_max_iterations", 30, 1);
    configuredLoopOptions.transformation_epsilon = declarePositiveDoubleParameter(
        g_node, "loop_icp_transformation_epsilon", 1e-6);
    configuredLoopOptions.euclidean_fitness_epsilon = declarePositiveDoubleParameter(
        g_node, "loop_icp_euclidean_fitness_epsilon", 1e-6);
    configuredLoopOptions.ransac_iterations =
        declareIntParameterAtLeast(g_node, "loop_icp_ransac_iterations", 5, 0);
    configuredLoopOptions.fitness_score_threshold = declarePositiveDoubleParameter(
        g_node, "loop_icp_fitness_score_threshold", 0.3);
    const std::string loopIcpInitName = declareChoiceParameter(
        g_node, "loop_icp_init", "translation",
        std::vector<std::string>{"translation", "relative_rotation", "scan_context_yaw"});
    configuredLoopOptions.icp_initialization =
        lio_loopclosure::parseLoopIcpInitialization(loopIcpInitName).value_or(
            lio_loopclosure::LoopIcpInitialization::TranslationOnly);
    loopValidationMode = declareChoiceParameter(
        g_node, "loop_validation_mode", "legacy",
        std::vector<std::string>{"legacy", "hardened"});
    configuredLoopOptions.pose_distance_threshold = declareNonNegativeDoubleParameter(
        g_node, "loop_pose_distance_threshold", 0.0);
    configuredLoopOptions.confirmation_count = declareIntParameterAtLeast(
        g_node, "loop_confirmation_count", 1, 1);

    const bool hardened = loopValidationMode == "hardened";
    const lio_loopclosure::LoopValidationOptions effectiveLoopOptions =
        lio_loopclosure::effectiveLoopValidationOptions(hardened, configuredLoopOptions);
    keyframeVoxelSize = effectiveLoopOptions.keyframe_voxel_size;
    loopIcpSubmapSearchNum = effectiveLoopOptions.submap_search_num;
    loopIcpMinSourcePoints = effectiveLoopOptions.min_source_points;
    loopIcpMinTargetPoints = effectiveLoopOptions.min_target_points;
    loopIcpMaxCorrespondenceDistance = effectiveLoopOptions.max_correspondence_distance;
    loopIcpMaxIterations = effectiveLoopOptions.max_iterations;
    loopIcpTransformationEpsilon = effectiveLoopOptions.transformation_epsilon;
    loopIcpEuclideanFitnessEpsilon = effectiveLoopOptions.euclidean_fitness_epsilon;
    loopIcpRansacIterations = effectiveLoopOptions.ransac_iterations;
    loopIcpFitnessScoreThreshold = effectiveLoopOptions.fitness_score_threshold;
    loopIcpInitialization = effectiveLoopOptions.icp_initialization;
    loopPoseDistanceThreshold = effectiveLoopOptions.pose_distance_threshold;
    loopConfirmationCount = effectiveLoopOptions.confirmation_count;
    RCLCPP_INFO(g_node->get_logger(),
                "[SC loop] validation mode=%s effective keyframe_voxel_size=%.3f icp_submap=%d min_source=%d min_target=%d max_corr=%.3f max_iters=%d transform_eps=%.3g fitness_eps=%.3g ransac_iters=%d fitness_threshold=%.3f icp_init=%s pose_distance_threshold=%.3f confirmation=%d.",
                loopValidationMode.c_str(), keyframeVoxelSize, loopIcpSubmapSearchNum,
                loopIcpMinSourcePoints, loopIcpMinTargetPoints,
                loopIcpMaxCorrespondenceDistance, loopIcpMaxIterations,
                loopIcpTransformationEpsilon, loopIcpEuclideanFitnessEpsilon,
                loopIcpRansacIterations, loopIcpFitnessScoreThreshold,
                lio_loopclosure::loopIcpInitializationName(loopIcpInitialization),
                loopPoseDistanceThreshold, loopConfirmationCount);

    ISAM2Params parameters;
    parameters.relinearizeThreshold = 0.01;
    parameters.relinearizeSkip = 1;
    isam = new ISAM2(parameters);
    initNoises();

    scManager.setSCdistThres(scDistThres);
    scManager.setMaximumRadius(scMaximumRadius);

    const float filter_size = static_cast<float>(keyframeVoxelSize);
    downSizeFilterScancontext.setLeafSize(filter_size, filter_size, filter_size);
    downSizeFilterICP.setLeafSize(filter_size, filter_size, filter_size);

    double mapVizFilterSize;
    g_node->declare_parameter<double>("mapviz_filter_size", 0.4);
    mapVizFilterSize = g_node->get_parameter("mapviz_filter_size").as_double();
    downSizeFilterMapPGO.setLeafSize(mapVizFilterSize, mapVizFilterSize, mapVizFilterSize);

    subLaserCloudFullRes = g_node->create_subscription<sensor_msgs::msg::PointCloud2>("/velodyne_cloud_registered_local", 100, laserCloudFullResHandler);
    subScanContextCloud = g_node->create_subscription<sensor_msgs::msg::PointCloud2>("/cloud_for_scancontext", 100, scanContextCloudHandler);
    subLaserOdometry = g_node->create_subscription<nav_msgs::msg::Odometry>("/aft_mapped_to_init", 100, laserOdometryHandler);
    subGPS = g_node->create_subscription<sensor_msgs::msg::NavSatFix>("/gps/fix", 100, gpsHandler);

    pubOdomAftPGO = g_node->create_publisher<nav_msgs::msg::Odometry>("/aft_pgo_odom", 100);
    pubOdomRepubVerifier = g_node->create_publisher<nav_msgs::msg::Odometry>("/repub_odom", 100);
    pubPathAftPGO = g_node->create_publisher<nav_msgs::msg::Path>("/aft_pgo_path", 100);
    pubMapAftPGO = g_node->create_publisher<sensor_msgs::msg::PointCloud2>("/aft_pgo_map", 100);

    pubLoopScanLocal = g_node->create_publisher<sensor_msgs::msg::PointCloud2>("/loop_scan_local", 100);
    pubLoopSubmapLocal = g_node->create_publisher<sensor_msgs::msg::PointCloud2>("/loop_submap_local", 100);

    std::thread posegraph_slam {process_pg}; // pose graph construction
    std::thread lc_detection {process_lcd}; // loop closure detection
    // Service to trigger map saving on demand:  ros2 service call /save_map std_srvs/srv/Empty
    g_save_map_service = g_node->create_service<std_srvs::srv::Empty>("/save_map", saveMapCallback);

    std::thread icp_calculation {process_icp}; // loop constraint calculation via icp
    std::thread isam_update {process_isam}; // if you want to call less isam2 run (for saving redundant computations and no real-time visulization is required), uncommment this and comment all the above runisam2opt when node is added.

    std::thread viz_map {process_viz_map}; // visualization - map (refresh only after loop insertion)
    std::thread viz_path {process_viz_path}; // visualization - path (high frequency)
    std::thread idle_status {process_idle_status}; // one-shot idle prompt for safe map saving

    rclcpp::spin(g_node);

    requestStop();
    g_ros_interfaces_alive.store(false);

    g_save_map_service.reset();
    subLaserCloudFullRes.reset();
    subScanContextCloud.reset();
    subLaserOdometry.reset();
    subGPS.reset();
    pubMapAftPGO.reset();
    pubOdomAftPGO.reset();
    pubPathAftPGO.reset();
    pubLoopScanLocal.reset();
    pubLoopSubmapLocal.reset();
    pubOdomRepubVerifier.reset();
    g_tf_broadcaster.reset();

    posegraph_slam.join();
    lc_detection.join();
    icp_calculation.join();
    isam_update.join();
    viz_map.join();
    viz_path.join();
    idle_status.join();

    const SaveBothMapsResult shutdown_save_result = saveBothMapsPure();
    std::cout << "[main] Shutting down, saving both maps..." << std::endl;
    if (!shutdown_save_result.has_keyframes) {
        std::cout << "[saveBothMaps] No keyframes to save." << std::endl;
    } else {
        if (shutdown_save_result.corrected_saved)
            std::cout << "[saveBothMaps] Corrected map saved: " << shutdown_save_result.corrected_path << " (" << shutdown_save_result.corrected_points << " points)" << std::endl;
        else
            std::cerr << "[saveBothMaps] Failed to save corrected map to " << shutdown_save_result.corrected_path << std::endl;

        if (shutdown_save_result.uncorrected_saved)
            std::cout << "[saveBothMaps] Uncorrected map saved: " << shutdown_save_result.uncorrected_path << " (" << shutdown_save_result.uncorrected_points << " points)" << std::endl;
        else
            std::cerr << "[saveBothMaps] Failed to save uncorrected map to " << shutdown_save_result.uncorrected_path << std::endl;

        if (shutdown_save_result.dense_saved)
            std::cout << "[saveBothMaps] Dense corrected map saved: " << shutdown_save_result.dense_path << " (" << shutdown_save_result.dense_points << " points)" << std::endl;
        else
            std::cerr << "[saveBothMaps] Failed to save dense corrected map to " << shutdown_save_result.dense_path << std::endl;

        std::cout << "[saveBothMaps] Maps saved under " << shutdown_save_result.map_directory << std::endl;
    }

    g_node.reset();
    if (rclcpp::ok())
        rclcpp::shutdown();

    return 0;
}
