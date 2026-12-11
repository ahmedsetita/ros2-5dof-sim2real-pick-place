import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder

def generate_launch_description():
    urdf_path = os.path.join(
        get_package_share_directory('fc_description'), 'urdf', 'fc_arm.urdf.xacro'
    )
    rviz_cfg = os.path.join(
        get_package_share_directory('fc_moveit_config'), 'config', 'moveit.rviz'
    )
    moveit_config = (
        MoveItConfigsBuilder('fc_arm', package_name='fc_moveit_config')
        .robot_description(file_path=urdf_path)
        .robot_description_semantic(file_path='config/fc_arm.srdf')
        .robot_description_kinematics(file_path='config/kinematics.yaml')
        .joint_limits(file_path='config/joint_limits.yaml')
        .planning_pipelines(default_planning_pipeline='ompl', pipelines=['ompl'])
        .to_moveit_configs()
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_cfg],
        output='screen',
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.planning_pipelines,
            moveit_config.joint_limits,
            {'use_sim_time': True},
        ],
    )
    return LaunchDescription([rviz_node])
