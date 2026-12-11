from setuptools import find_packages, setup

package_name = 'fc_grasping'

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
    description='Grasping and Pick-and-Place node for factory cell arm',
    license='MIT',
    entry_points={
        'console_scripts': [
            'pick_place = fc_grasping.pick_place:main',
        ],
    },
)
