"""Load the exact official UrdfConverter artifact without runtime URDF import."""
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import yaml


def apply_compiled_spawn(robot_cfg):
    from isaaclab.sim.spawners.from_files.from_files_cfg import FileCfg, UsdFileCfg
    from isaaclab.sim.converters import UrdfConverterCfg
    root = Path(__file__).resolve().parents[1]
    asset = root / "robots/g1/assets/compiled"
    manifest = json.loads((asset / "manifest.json").read_text())
    for name, expected in manifest["files_sha256"].items():
        if hashlib.sha256((asset / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Compiled official asset changed: " + name)
    source = robot_cfg.spawn
    if hashlib.sha256(Path(source.asset_path).read_bytes()).hexdigest() != manifest["urdf_sha256"]:
        raise ValueError("Official URDF differs from the compiled artifact source")
    recorded_config = yaml.safe_load((asset / "config.yaml").read_text())
    current_config = source.to_dict()
    for item in fields(UrdfConverterCfg):
        if item.name not in {"asset_path", "usd_dir", "usd_file_name", "force_usd_conversion"}:
            if current_config[item.name] != recorded_config[item.name]:
                raise ValueError("Official converter configuration differs from compiled asset: " + item.name)
    shared = {item.name: getattr(source, item.name) for item in fields(FileCfg) if item.name != "func"}
    robot_cfg.spawn = UsdFileCfg(usd_path=str(asset / "main.usd"), **shared)
    return manifest
