from __future__ import annotations

import argparse

from annolid.engine.models.simulation_runner import (
    SimulationRunnerPlugin,
    _add_simulation_predict_args,
)
from annolid.engine.registry import ModelPluginBase, register_model


@register_model
class FlyBodyPlugin(ModelPluginBase):
    name = "flybody"
    description = "Fit Annolid keypoints into FlyBody targets/IK or run connectome-wired behavioral rollouts."
    predict_examples = (
        "annolid-run predict flybody --help-model",
        "annolid-run predict flybody --pose-schema pose_schema.json --write-mapping-template flybody.yaml",
        "annolid-run predict flybody --input pose.ndjson --mapping flybody.yaml --out-ndjson flybody.ndjson --dry-run",
        "annolid-run predict flybody --rollout-steps 60 --behavior walk_imitation --dynamics spiking --out-ndjson walk.ndjson --dry-run",
        "annolid-run predict flybody --input pose.ndjson --depth-ndjson depth.ndjson --mapping flybody.yaml --out-ndjson flybody.ndjson --smooth-mode ema --max-gap-frames 2 --ik-max-steps 4000",
    )
    predict_help_sections = (
        (
            "Required inputs",
            (
                "--input",
                "--mapping",
                "--out-ndjson",
                "--write-mapping-template",
            ),
        ),
        (
            "Schema and labeling",
            (
                "--pose-schema",
                "--depth-ndjson",
                "--depth-sample-mode",
                "--video-name",
                "--template-keypoints",
            ),
        ),
        (
            "FlyBody controls",
            (
                "--dry-run",
                "--default-z",
                "--env-factory",
                "--ik-function",
                "--ik-max-steps",
                "--rollout-steps",
                "--behavior",
                "--dynamics",
                "--connectome-path",
                "--seed",
                "--smooth-mode",
                "--max-gap-frames",
                "--min-score",
                "--ema-alpha",
                "--fps",
            ),
        ),
    )

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        _add_simulation_predict_args(
            parser, include_backend=False, include_rat_ncap_args=False
        )

    def predict(self, args: argparse.Namespace) -> int:
        args.backend = "flybody"
        return int(SimulationRunnerPlugin().predict(args))
