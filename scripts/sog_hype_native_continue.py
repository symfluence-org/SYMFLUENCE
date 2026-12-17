"""Stage/launch an isolated native HYPE+MODFLOW continuation with active parameters.

Run after sog_hype_lake_calibration.py has finished. All mutable domain files
live below output/sogid_groundwater/native_hype_continue; source domains are read
only. The lake worktree is used without modifying its code or queued runs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "output/sogid_groundwater"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--resume", type=Path, help="Completed isolated run whose native best parameters seed this run")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--radius", type=float, default=0.1)
    parser.add_argument(
        "--v6", action="store_true", help="Use v6 K-zone geometry and seed from the completed active-parameter run"
    )
    parser.add_argument("--output", type=Path, default=STUDY / "native_hype_continue")
    args = parser.parse_args()
    lake_run = STUDY / "native_hype_lake"
    if not (lake_run / "scores.csv").exists():
        raise RuntimeError("Finish the native lake-rating calibration first")
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Use a fresh output directory: {out}")
    base_name = "config_SOG_LAKE_HYPE_V6CAL.yaml" if args.v6 else "config_SOG_LAKE_HYPE_V5CAL.yaml"
    config_path_source = args.resume / "config.yaml" if args.resume else STUDY / "code" / base_name
    config = yaml.safe_load(config_path_source.read_text())
    source_data = Path(config["system"]["data_dir"])
    domain_name = config["domain"]["name"]
    source = source_data / f"domain_{domain_name}"
    data = out / "data"
    project = data / f"domain_{domain_name}"
    project.mkdir(parents=True)
    # Snapshot everything the native optimizer may modify; no shared symlinks.
    for relative in ("shapefiles", "data/attributes", "data/forcing/HYPE_input", "settings/MODFLOW"):
        shutil.copytree(source / relative, project / relative)
    settings = project / "settings/HYPE"
    previous = source if args.resume else STUDY / "native_hype_continue/data" / f"domain_{domain_name}"
    has_zone = bool(config["model"]["modflow"].get("k_zone_shapefile"))
    if args.v6 or args.resume:
        shutil.copytree(previous / "settings/HYPE", settings)
        grid = json.loads((project / "settings/MODFLOW/basin_grid.json").read_text())
        if has_zone and not any(any(float(v) > 0 for v in row) for row in grid.get("k_zone_frac", [])):
            raise RuntimeError("The staged MODFLOW geometry lacks the v6 K zone")
    else:
        shutil.copytree(lake_run / "settings/HYPE", settings)
        shutil.copy2(lake_run / "best_par.txt", settings / "par.txt")
    experiment = (
        out.name if args.resume else ("sog_hype_mf6_native_v6_active" if args.v6 else "sog_hype_mf6_native_active")
    )
    shape_dir = project / "shapefiles/catchment/semidistributed"
    target = shape_dir / experiment
    if not target.exists():
        target.symlink_to("sog_lake", target_is_directory=True)
    if args.resume:
        old_id = config["domain"]["experiment_id"]
        optimization = previous / f"optimization/COUPLED_GW/dds_{old_id}"
        if not (optimization / f"{old_id}_dds_final_evaluation.json").exists():
            raise RuntimeError("Resume source has not completed final native evaluation")
        source_best = optimization / f"{old_id}_dds_best_params.json"
    else:
        source_best = (
            previous
            / "optimization/COUPLED_GW/dds_sog_hype_mf6_native_active/sog_hype_mf6_native_active_dds_best_params.json"
            if args.v6
            else source / "optimization/COUPLED_GW/dds_sog_hype_mf6_v5cal/sog_hype_mf6_v5cal_dds_best_params.json"
        )
    initial = json.loads(source_best.read_text())["best_params"]
    if args.resume:
        pass
    elif args.v6:
        v6 = json.loads(
            (
                source / "optimization/COUPLED_GW/dds_sog_hype_mf6_v6cal/sog_hype_mf6_v6cal_dds_best_params.json"
            ).read_text()
        )
        initial["K_ZONE_FACTOR"] = v6["best_params"]["K_ZONE_FACTOR"]
    else:
        rating = json.loads((lake_run / "best_params.json").read_text())
        initial.update(gratk=rating["gratk"], gratp=rating["gratp"], kc=1.0)
    initial.pop("cevp", None)
    config["system"].update(data_dir=str(data), random_seed=args.seed, num_processes=1)
    config["domain"]["experiment_id"] = experiment
    hype = config["model"]["hype"]
    names = [n for n in hype["params_to_calibrate"].split(",") if n != "cevp"]
    if "kc" not in names:
        names.append("kc")
    hype["params_to_calibrate"] = ",".join(names)
    hype["param_bounds"].update(gratk={"min": 1.0, "max": 1000.0, "transform": "log"}, gratp=[1.0, 5.0], kc=[0.3, 1.5])
    config["optimization"].update(
        iterations=args.iterations, initial_guess=initial, dds={"r": args.radius}, checkpoint_interval=10
    )
    config_path = out / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    command = [
        str(ROOT / ".venv/bin/symfluence"),
        "workflow",
        "steps",
        "calibrate_model",
        "--config",
        str(config_path),
    ]
    record = {
        "command": command,
        "hype_parameters": names,
        "iterations": args.iterations,
        "selection_period": config["domain"]["calibration_period"],
        "resume_source": str(args.resume) if args.resume else None,
        "seed": args.seed,
        "dds_radius": args.radius,
        "source_domain": str(source),
        "isolated_domain": str(project),
    }
    if args.launch:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT.parent / "SYMFLUENCE-lake2hype/src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        # The existing lake worktree's worker does not flatten typed install
        # paths. Preserve binary discovery when moving the mutable data root.
        env["PATH"] = os.pathsep.join(
            [
                str(config["model"]["hype"]["install_path"]),
                str(config["model"]["modflow"]["install_path"]),
                env.get("PATH", ""),
            ]
        )
        with (out / "calibration.log").open("w") as log:
            process = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        record["pid"] = process.pid
    (out / "run.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
