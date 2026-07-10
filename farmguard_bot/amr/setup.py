from setuptools import find_packages, setup

package_name = 'amr'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, [
            'package.xml',
            'README.md',
        ]),
        ('share/' + package_name + '/Flow_documents', [
            'Flow_documents/patrol_run_commands.md',
            'Flow_documents/patrol_architecture.md',
            'Flow_documents/patrol_run_commands.pdf',
            'Flow_documents/patrol_architecture.pdf',
            'Flow_documents/patrol_three_file_flow.html',
            'Flow_documents/patrol_three_file_flow.pdf',
        ]),
        ('share/' + package_name + '/models', [
            'models/best.pt',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='yoonsik',
    maintainer_email='yoonsik276@gmail.com',
    description='FarmGuard AMR patrol nodes',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'farmguard_patrol_system = amr.farmguard_patrol_system:main',
            'webcam_observer = amr.webcam_observer:main',
            'animal_depth_detector = amr.animal_depth_detector_bytetrack:main',
            'patrol_tracking = amr.patrol_tracking:main',
            'amr_undock = amr.amr_undock:main',
            'amr_dock = amr.amr_dock:main',
            'patrol_node = amr.patrol_node:main',
            'patrol_detection = amr.patrol_detection:main',
            'follow_wait_true = amr.follow_wait_true:main',
        ],
    },
)
