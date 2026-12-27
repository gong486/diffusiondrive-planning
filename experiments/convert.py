"""Run the upstream data converter without importing unrelated model registries."""
import os
from pathlib import Path
import runpy
import sys
import types

repo = Path(os.environ["DIFFUSIONDRIVE_ROOT"]).resolve()
if not (repo / "data/nuscenes/maps/expansion").is_dir():
    raise FileNotFoundError("Extract map expansion under data/nuscenes/maps first")
infos = repo / "data/infos/mini"
if infos.exists() and any(infos.glob("*.pkl")):
    raise FileExistsError(f"Already converted: {infos}")
infos.mkdir(exist_ok=True, parents=True)
os.chdir(repo)
sys.path.insert(0, str(repo))
for name, relative in [('projects.mmdet3d_plugin', 'projects/mmdet3d_plugin'),
                       ('projects.mmdet3d_plugin.datasets', 'projects/mmdet3d_plugin/datasets')]:
    namespace = types.ModuleType(name)
    namespace.__path__ = [str(repo / relative)]
    sys.modules[name] = namespace
sys.argv = ['nuscenes_converter.py', 'nuscenes', '--root-path', './data/nuscenes',
            '--canbus', './data/nuscenes', '--out-dir', './data/infos',
            '--extra-tag', 'nuscenes', '--version', 'v1.0-mini']
runpy.run_path(str(repo / 'tools/data_converter/nuscenes_converter.py'), run_name='__main__')
