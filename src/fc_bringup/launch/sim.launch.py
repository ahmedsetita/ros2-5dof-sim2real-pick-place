import os, xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler, SetEnvironmentVariable, TimerAction
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    desc = get_package_share_directory('fc_description')
    gz = get_package_share_directory('fc_gazebo')
    robot_desc = xacro.process_file(os.path.join(desc, 'urdf', 'fc_arm.urdf.xacro')).toxml()

    world_arg = DeclareLaunchArgument('world', default_value='factory.sdf')
    world_path = PathJoinSubstitution([gz, 'worlds', LaunchConfiguration('world')])

    set_ign_plugin = SetEnvironmentVariable(
        name='IGN_GAZEBO_SYSTEM_PLUGIN_PATH',
        value='/opt/ros/humble/lib:' + os.environ.get('IGN_GAZEBO_SYSTEM_PLUGIN_PATH', '')
    )
    set_gz_plugin = SetEnvironmentVariable(
        name='GZ_SIM_SYSTEM_PLUGIN_PATH',
        value='/opt/ros/humble/lib:' + os.environ.get('GZ_SIM_SYSTEM_PLUGIN_PATH', '')
    )

    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_desc, 'use_sim_time': True}],
        output='screen'
    )
    gazebo = ExecuteProcess(cmd=['ign', 'gazebo', '-r', world_path], output='screen')
    clock = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/world/factory/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock',
            '/fc_cam/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo',
        ],
        remappings=[('/world/factory/clock', '/clock')],
        output='screen'
    )
    cam_img = Node(
        package='ros_gz_image',
        executable='image_bridge',
        arguments=['/fc_cam/image'],
        output='screen'
    )
    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', 'robot_description', '-name', 'fc_arm'],
        output='screen'
    )
    jsb = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster', '--controller-manager-timeout', '30']
    )
    arm = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['arm_controller', '--controller-manager-timeout', '30']
    )
    grip = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['gripper_controller', '--controller-manager-timeout', '30']
    )

    return LaunchDescription([
        world_arg,
        set_ign_plugin, set_gz_plugin,
        rsp, gazebo, clock, cam_img,
        TimerAction(period=6.0, actions=[spawn]),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb])),
        RegisterEventHandler(OnProcessExit(target_action=jsb, on_exit=[arm])),
        RegisterEventHandler(OnProcessExit(target_action=arm, on_exit=[grip])),
    ])
