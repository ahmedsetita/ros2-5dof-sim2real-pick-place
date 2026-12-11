from setuptools import find_packages, setup

package_name = 'fc_mission'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ahmed',
    maintainer_email='ahmed@todo.todo',
    description='Autonomous vision-guided pick and place mission',
    license='MIT',
    entry_points={
        'console_scripts': [
            'vision_pick_place = fc_mission.vision_pick_place:main',
            'sort_action_server = fc_mission.sort_action_server:main',
        ],
    },
)
