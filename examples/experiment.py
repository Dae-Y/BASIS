# Author: Daehwan Yeo
# Last modified: 07/12/2026
# Description: Simple CLI for BASIS model experiments.

import argparse
import json
import ehtim as eh

from pathlib import Path

from BASIS.models.base import BaseModel
from BASIS.modules.bilbyHelper import BilbyHelper
from simulate import simulate


def fit_model(run_dir, ncpu):
    if ncpu < 1:
        raise ValueError("ncpu must be positive.")

    config = json.loads((run_dir / "config.json").read_text())
    options = {**config["fit"], "ncpu": ncpu}

    # Use a fresh output directory for each fit.
    outdir = run_dir / "bilby"
    outdir.mkdir(exist_ok=False)

    fit = BilbyHelper(
        str(run_dir / "simulated.uvfits"),
        config["models"], outdir=str(outdir), **options
    )

    # Save the fitting settings and actual model priors.
    fit.model.save_params_to_file(run_dir / "fitting_parameters.json")
    (run_dir / "fit_settings.json").write_text(json.dumps(options, indent=4))

    result = fit.run()
    # Load observation metadata for plotting.
    ref_obs = eh.obsdata.load_uvfits(str(run_dir / "simulated.uvfits"))
    parameters = fit.plot_results(result, reference_obs=ref_obs)

    parameters = {key: float(value) for key, value in parameters.items()}
    (run_dir / "fitted_parameters.json").write_text(json.dumps(parameters, indent=4))


def main():
    parser = argparse.ArgumentParser(description="BASIS experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect")
    inspect.add_argument("--model", nargs="+", default=["gauss"])

    sim = commands.add_parser("simulate")
    sim.add_argument("--config", required=True)
    sim.add_argument("--reference-uvfits", required=True)
    sim.add_argument("--run-dir", type=Path, required=True)

    fit = commands.add_parser("fit")
    fit.add_argument("--run-dir", type=Path, required=True)
    fit.add_argument("--ncpu", type=int, default=1)

    args = parser.parse_args()

    if args.command == "inspect":
        model = BaseModel(model_list=args.model)
        print("Parameters:", model.params)
        print("Limits:", model.param_limits)
        print("Fixed:", model.param_fixed)
    elif args.command == "simulate":
        simulate(args.config, args.reference_uvfits, args.run_dir)
    elif args.command == "fit":
        fit_model(args.run_dir, args.ncpu)


if __name__ == "__main__":
    main()
