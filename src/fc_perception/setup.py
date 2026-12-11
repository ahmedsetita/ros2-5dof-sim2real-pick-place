from setuptools import find_packages, setup

package_name = 'fc_perception'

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
    description='Eye-in-Hand perception (HSV + YOLO), OV2640 sim & dataset generation',
    license='MIT',
    entry_points={
        'console_scripts': [
            'box_detector = fc_perception.box_detector:main',
            'yolo_detector = fc_perception.yolo_detector:main',
            'dataset_generator = fc_perception.dataset_generator:main',
            'ov2640_sim = fc_perception.ov2640_sim:main',
        ],
    },
)
