from pathlib import Path

from herding_control import (
    ControllerConfig,
    HerdingSupervisor,
    OccupancyMap,
    Point2D,
    Pose2D,
)


ROOT = Path(__file__).resolve().parent
MAP_PATH = ROOT / "clean_map_horizontal_center_exit.pgm"

occupancy_map = OccupancyMap.from_pgm(MAP_PATH, resolution=0.05)
supervisor = HerdingSupervisor(
    occupancy_map,
    ControllerConfig(exit_x_m=2.8, exit_y_m=0.0),
)

hunter1 = Pose2D(x=2.59, y=1.88, yaw=0.0)
hunter2 = Pose2D(x=3.01, y=1.88, yaw=0.0)
animal = Point2D(x=1.0, y=1.0)

pair_order = supervisor.plan_pair_orders(
    hunter_poses=(hunter1, hunter2),
    animal_position=animal,
    phase="formation",  # change to "active" after siren
)

for order in pair_order.orders:
    print(
        f"Hunter {order.hunter_id + 1}: "
        f"next=({order.next_waypoint.x:.2f}, {order.next_waypoint.y:.2f}), "
        f"final=({order.target_pose.x:.2f}, {order.target_pose.y:.2f}, "
        f"yaw={order.target_pose.yaw:.2f}rad)"
    )
