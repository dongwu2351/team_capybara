from pathlib import Path
import shutil
from herding_control import OccupancyMap

def test_unicode_space_pgm_path(tmp_path:Path):
    folder=tmp_path/"한글 경로";folder.mkdir();target=folder/"맵 파일.pgm";shutil.copy2("clean_map_horizontal_center_exit.pgm",target);assert OccupancyMap.from_pgm(target,.05).width_m>0
