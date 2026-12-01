#!/usr/bin/env python3
"""Recreate Kevin's discrete clone from the archived demonstrations only."""
import argparse
from hashlib import sha256
import importlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn

SOURCE = "5e1fd34c147200472f48c0358c4852b6b4245afb"
DATA = "grasp_dataset/shape_families/diverse_n10_p1_20261122_103654_seed84210"
SEED = 4210


def freeze(repository):
    def blob(path):
        return subprocess.check_output(["git", "-C", str(repository), "show", f"{SOURCE}:{path}"])

    paths = ["train_behavior_cloning.py", "train_shape_grasp_model.py",
             f"{DATA}/trials.csv", f"{DATA}/settings.json",
             f"{DATA}/behavior_cloning/demonstrations.csv"]
    contents = {p: blob(p) for p in paths}
    with TemporaryDirectory(prefix="frozen-kevin-bc-") as tmp:
        root = Path(tmp)
        for path, content in contents.items():
            (root / Path(path).name).write_bytes(content)
        sys.path.insert(0, tmp)
        try:
            reference = importlib.import_module("train_behavior_cloning")
            settings = json.loads(contents[f"{DATA}/settings.json"])
            cups, _, demonstrations = reference.build_tables(pd.read_csv(root / "trials.csv"), settings)
            saved = pd.read_csv(root / "demonstrations.csv", dtype={"fraction_label": str})
            pd.testing.assert_frame_equal(saved, demonstrations)
            estimator = reference.make_classifier(SEED)
            features = list(reference.CUP_FEATURES)
            estimator.fit(demonstrations[features], demonstrations.fraction_label)
        finally:
            sys.path.remove(tmp)
    scaler, model = estimator.steps[0][1], estimator.steps[1][1]
    logits = (demonstrations[features].to_numpy() - scaler.mean_) / scaler.scale_ @ model.coef_.T + model.intercept_
    np.testing.assert_array_equal(model.classes_[logits.argmax(axis=1)], estimator.predict(demonstrations[features]))
    trained = cups[cups.scenario.isin(demonstrations.scenario)]
    profiles = {row.geometry_id: reference.profile_for(row, settings)
                for row in trained.itertuples(index=False)}
    return dict(source_commit=SOURCE, training_dataset=DATA, source_sha256={
        p: sha256(b).hexdigest() for p, b in contents.items()}, seed=SEED,
        sklearn_version=sklearn.__version__, demonstrations=len(demonstrations),
        training_scenarios=len(trained), training_families=sorted(trained.shape_family.unique()),
        training_profile_hashes=sorted({sha256(json.dumps(profile, separators=(",", ":")).encode()).hexdigest()
                                       for profile in profiles.values()}),
        features=features, classes=model.classes_.tolist(), parameters=model.get_params(),
        mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
        coefficients=model.coef_.tolist(), intercept=model.intercept_.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(freeze(args.repository), indent=2, allow_nan=False) + "\n")
