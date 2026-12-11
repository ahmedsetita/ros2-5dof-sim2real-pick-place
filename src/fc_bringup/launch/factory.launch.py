import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    bringup_dir = get_package_share_directory('fc_bringup')

    sim_arg = DeclareLaunchArgument('sim', default_value='true')
    det_arg = DeclareLaunchArgument('detector', default_value='yolo')
    world_arg = DeclareLaunchArgument('world', default_value='factory.sdf')
    box_z_arg = DeclareLaunchArgument('box_z_plane', default_value='0.025')
    roi_x_arg = DeclareLaunchArgument('roi_x_min', default_value='-10.0')
    use_sim_time_arg = DeclareLaunchArgument('use_sim_time', default_value='true')

    sim_cfg = LaunchConfiguration('sim')
    det_cfg = LaunchConfiguration('detector')
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    box_z_plane = ParameterValue(LaunchConfiguration('box_z_plane'), value_type=float)
    roi_x_min = ParameterValue(LaunchConfiguration('roi_x_min'), value_type=float)

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(bringup_dir, 'launch', 'sim.launch.py')),
        launch_arguments={'world': LaunchConfiguration('world')}.items(),
        condition=IfCondition(sim_cfg),
    )

    ov2640_node = Node(
        package='fc_perception',
        executable='ov2640_sim',
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(sim_cfg),
        output='screen',
    )

    yolo_node = Node(
        package='fc_perception',
        executable='yolo_detector',
        parameters=[{
            'image_topic': '/arm_cam/image',
            'box_z_plane': box_z_plane,
            'roi_x_min': roi_x_min,
            'use_sim_time': use_sim_time,
        }],
        condition=IfCondition(PythonExpression(["'", det_cfg, "' == 'yolo'"])),
        output='screen',
    )

    hsv_node = Node(
        package='fc_perception',
        executable='box_detector',
        parameters=[{
            'image_topic': '/arm_cam/image',
            'box_z_plane': box_z_plane,
            'use_sim_time': use_sim_time,
        }],
        condition=IfCondition(PythonExpression(["'", det_cfg, "' == 'hsv'"])),
        output='screen',
    )

    sort_server = Node(
        package='fc_mission',
        executable='sort_action_server',
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen',
    )

    return LaunchDescription([
        sim_arg, det_arg, world_arg, box_z_arg, roi_x_arg, use_sim_time_arg,
        sim_launch, ov2640_node, yolo_node, hsv_node, sort_server,
    ])
