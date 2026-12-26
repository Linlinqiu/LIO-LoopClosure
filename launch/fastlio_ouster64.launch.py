from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    rviz_lio_loopclosure = LaunchConfiguration('rviz_lio_loopclosure')
    save_directory = LaunchConfiguration('save_directory')
    map_save_directory = LaunchConfiguration('map_save_directory')
    keyframe_meter_gap = LaunchConfiguration('keyframe_meter_gap')
    keyframe_deg_gap = LaunchConfiguration('keyframe_deg_gap')
    sc_dist_thres = LaunchConfiguration('sc_dist_thres')
    sc_max_radius = LaunchConfiguration('sc_max_radius')
    mapviz_filter_size = LaunchConfiguration('mapviz_filter_size')
    keyframe_voxel_size = LaunchConfiguration('keyframe_voxel_size')
    loop_icp_submap_search_num = LaunchConfiguration('loop_icp_submap_search_num')
    loop_icp_min_source_points = LaunchConfiguration('loop_icp_min_source_points')
    loop_icp_min_target_points = LaunchConfiguration('loop_icp_min_target_points')
    loop_icp_max_correspondence_distance = LaunchConfiguration('loop_icp_max_correspondence_distance')
    loop_icp_max_iterations = LaunchConfiguration('loop_icp_max_iterations')
    loop_icp_transformation_epsilon = LaunchConfiguration('loop_icp_transformation_epsilon')
    loop_icp_euclidean_fitness_epsilon = LaunchConfiguration('loop_icp_euclidean_fitness_epsilon')
    loop_icp_ransac_iterations = LaunchConfiguration('loop_icp_ransac_iterations')
    loop_icp_fitness_score_threshold = LaunchConfiguration('loop_icp_fitness_score_threshold')
    loop_validation_mode = LaunchConfiguration('loop_validation_mode')
    loop_icp_init = LaunchConfiguration('loop_icp_init')
    loop_pose_distance_threshold = LaunchConfiguration('loop_pose_distance_threshold')
    loop_confirmation_count = LaunchConfiguration('loop_confirmation_count')

    pgo_node = Node(
        package='lio_loopclosure',
        executable='alaserPGO',
        name='alaserPGO',
        output='screen',
        parameters=[
            {
                'keyframe_meter_gap': keyframe_meter_gap,
                'keyframe_deg_gap': keyframe_deg_gap,
                'sc_dist_thres': sc_dist_thres,
                'sc_max_radius': sc_max_radius,
                'mapviz_filter_size': mapviz_filter_size,
                'keyframe_voxel_size': keyframe_voxel_size,
                'loop_icp_submap_search_num': loop_icp_submap_search_num,
                'loop_icp_min_source_points': loop_icp_min_source_points,
                'loop_icp_min_target_points': loop_icp_min_target_points,
                'loop_icp_max_correspondence_distance': loop_icp_max_correspondence_distance,
                'loop_icp_max_iterations': loop_icp_max_iterations,
                'loop_icp_transformation_epsilon': loop_icp_transformation_epsilon,
                'loop_icp_euclidean_fitness_epsilon': loop_icp_euclidean_fitness_epsilon,
                'loop_icp_ransac_iterations': loop_icp_ransac_iterations,
                'loop_icp_fitness_score_threshold': loop_icp_fitness_score_threshold,
                'loop_validation_mode': loop_validation_mode,
                'loop_icp_init': loop_icp_init,
                'loop_pose_distance_threshold': loop_pose_distance_threshold,
                'loop_confirmation_count': loop_confirmation_count,
                'save_directory': save_directory,
                'map_save_directory': map_save_directory,
            },
        ],
        remappings=[
            ('/aft_mapped_to_init',              '/Odometry'),
            ('/velodyne_cloud_registered_local', '/cloud_registered_body'),
            ('/cloud_for_scancontext',           '/cloud_registered_lidar'),
        ],
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz_lio_loopclosure',
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare('lio_loopclosure'),
            'rviz_cfg',
            'lio_loopclosure.rviz',
        ])],
        output='screen',
        condition=IfCondition(rviz_lio_loopclosure),
    )

    return LaunchDescription([
        DeclareLaunchArgument('rviz_lio_loopclosure', default_value='true'),
        DeclareLaunchArgument('keyframe_meter_gap', default_value='0.5'),
        DeclareLaunchArgument('keyframe_deg_gap', default_value='10.0'),
        DeclareLaunchArgument('sc_dist_thres', default_value='0.2'),
        DeclareLaunchArgument('sc_max_radius', default_value='80.0'),
        DeclareLaunchArgument('mapviz_filter_size', default_value='0.4'),
        DeclareLaunchArgument('keyframe_voxel_size', default_value='0.4'),
        DeclareLaunchArgument('loop_icp_submap_search_num', default_value='5'),
        DeclareLaunchArgument('loop_icp_min_source_points', default_value='50'),
        DeclareLaunchArgument('loop_icp_min_target_points', default_value='200'),
        DeclareLaunchArgument('loop_icp_max_correspondence_distance', default_value='50.0'),
        DeclareLaunchArgument('loop_icp_max_iterations', default_value='30'),
        DeclareLaunchArgument('loop_icp_transformation_epsilon', default_value='1e-6'),
        DeclareLaunchArgument('loop_icp_euclidean_fitness_epsilon', default_value='1e-6'),
        DeclareLaunchArgument('loop_icp_ransac_iterations', default_value='5'),
        DeclareLaunchArgument('loop_icp_fitness_score_threshold', default_value='0.3'),
        DeclareLaunchArgument('loop_validation_mode', default_value='legacy'),
        DeclareLaunchArgument(
            'loop_icp_init',
            default_value='translation',
            description='hardened only: translation, relative_rotation or scan_context_yaw',
        ),
        DeclareLaunchArgument('loop_pose_distance_threshold', default_value='0.0'),
        DeclareLaunchArgument('loop_confirmation_count', default_value='1'),
        DeclareLaunchArgument(
            'save_directory',
            default_value=[EnvironmentVariable('HOME'), '/linqiu/datasets/data/'],
        ),
        DeclareLaunchArgument(
            'map_save_directory',
            default_value=[EnvironmentVariable('HOME'), '/linqiu/datasets/map/'],
        ),
        pgo_node,
        rviz_node,
    ])
