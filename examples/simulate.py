# Author: Daehwan Yeo
# Last modified: 07/12/2026
# Description: Generate synthetic VLBI observations.

import json
from pathlib import Path

import ehtim as eh
import numpy as np
import matplotlib.pyplot as plt
from BASIS.models.base import BaseModel
from BASIS.modules.utils import to_numpy


def simulate(config_path, reference_uvfits, run_dir):
    # Load experiment settings.
    config = json.loads(Path(config_path).read_text())
    imgdim, fov = config["imgdim"], config["fov"]

    # Initialise the model and change selected parameters.
    model = BaseModel(model_list=config["models"], dim=imgdim, fov=fov)
    model.set_params({**model.params, **config["parameters"]})

    # Load the reference observation and create an empty image.
    ref_obs = eh.obsdata.load_uvfits(str(reference_uvfits))
    image = eh.image.make_empty(
        imgdim, fov * 1e-6 / 206265,
        ref_obs.ra, ref_obs.dec, rf=ref_obs.rf
    )

    # Generate the image and synthetic observation.
    sky = to_numpy(model.sky_map())
    image._imdict["I"] = sky
    new_obs = image.copy().observe_same_nonoise(ref_obs, ttype="fast")

    # Save the configuration, parameters, image and observation.
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    config["reference_uvfits"] = str(Path(reference_uvfits).resolve())

    (run_dir / "config.json").write_text(json.dumps(config, indent=4))
    model.save_params_to_file(run_dir / "true_parameters.json")
    new_obs.save_uvfits(str(run_dir / "simulated.uvfits"))


    # Save the numerical image and its astronomical plot.
    np.save(run_dir / "ground_truth.npy", sky)

    fig = image.display(show=False)
    fig.savefig(run_dir / "ground_truth.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
