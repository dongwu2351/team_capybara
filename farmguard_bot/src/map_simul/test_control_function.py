from pathlib import Path

from control_function import control_hunter

root = Path(__file__).resolve().parent
result = control_hunter(
    hunter_id=0,
    hunter_pose=(2.59, 1.88, 0.0),
    partner_pose=(3.01, 1.88, 0.0),
    animal_position=(1.0, 1.0),
    pgm_path=str(root / "clean_map_horizontal_center_exit.pgm"),
    phase="formation",
)

assert result["path_found"]
assert result["expected_spacing_m"] == 1.2
print(result)
