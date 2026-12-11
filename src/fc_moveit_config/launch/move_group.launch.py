import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder

def generate_launch_description():
    urdf_path = os.path.join(
        get_package_share_directory('fc_description'), 'urdf', 'fc_arm.urdf.xacro'
    )
    moveit_config = (
        MoveItConfigsBuilder('fc_arm', package_name='fc_moveit_config')
        .robot_description(file_path=urdf_path)
        .robot_description_semantic(file_path='config/fc_arm.srdf')
        .robot_description_kinematics(file_path='config/kinematics.yaml')
        .joint_limits(file_path='config/joint_limits.yaml')
        .trajectory_execution(file_path='config/moveit_controllers.yaml')
        .planning_pipelines(default_planning_pipeline='ompl', pipelines=['ompl'])
        .to_moveit_configs()
    )

    move_group_node = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        output='screen',
        parameters=[
            moveit_config.to_dict(),
            {
                'use_sim_time': True,
                'allow_trajectory_execution': True,
                'moveit_manage_controllers': True,
                'trajectory_execution.allowed_execution_duration_scaling': 1.5,
                'trajectory_execution.allowed_goal_duration_margin': 1.0,
                'trajectory_execution.allowed_start_tolerance': 0.05,
            },
        ],
    )
    return LaunchDescription([move_group_node])
