"""Inference for Kevin's frozen cup-to-grasp discrete logistic clone."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from vendor.shasha.generate_shape_families import calc_inertia

CHECKPOINT = Path(__file__).resolve().parent / "models/behavior_cloning/kevin_logistic.json"
RADIUS_FRACTIONS = (0., .2, .4, .6, .8, 1.)
FEATURES = ("height_m", "mass_kg", "com_fraction", "max_diameter_m",
            *(f"radius_at_{round(f * 100):02d}" for f in RADIUS_FRACTIONS))
CLASSES = ("0.33", "0.47", "0.60", "0.73", "0.80")


def radius_at(profile, height, fraction):
    # Match profile_at in Kevin's pinned training dependency, including knots.
    local = float(np.clip((fraction * height) / height, 0, 1))
    for (za, ra), (zb, rb) in zip(profile[:-1], profile[1:]):
        if local <= zb + 1e-10:
            t = float(np.clip((local - za) / (zb - za), 0, 1))
            return ra + t * (rb - ra)
    return profile[-1][1]


def cup_features(trial):
    profile = trial["normalized_height_radius_m"]
    height, mass = trial["height_m"], trial["mass_kg"]
    rings = np.asarray(profile, dtype=float)
    if (rings.ndim != 2 or rings.shape[1] != 2 or len(rings) < 2
            or not np.isfinite(rings).all() or not np.isfinite([height, mass]).all()
            or height <= 0 or mass <= 0 or rings[0, 0] != 0 or rings[-1, 0] != 1
            or np.any(np.diff(rings[:, 0]) <= 0) or np.any(rings[:, 1] <= 0)):
        raise ValueError("Invalid vessel observation for the BC policy")
    com, _, _ = calc_inertia(profile, height, mass)
    features = (height, mass, com / height, 2 * float(rings[:, 1].max()),
                *(radius_at(profile, height, f) for f in RADIUS_FRACTIONS))
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite BC cup features")
    return dict(zip(FEATURES, features))


class BehaviorClone:
    def __init__(self, path=CHECKPOINT):
        raw = path.read_bytes()
        self.sha256 = sha256(raw).hexdigest()
        self.metadata = json.loads(raw)
        self.mean, self.scale, self.weights, self.bias = (
            np.asarray(self.metadata[k], dtype=float)
            for k in ("mean", "scale", "coefficients", "intercept")
        )
        if (tuple(self.metadata["features"]) != FEATURES or tuple(self.metadata["classes"]) != CLASSES
                or self.mean.shape != (10,) or self.scale.shape != (10,)
                or self.weights.shape != (5, 10) or self.bias.shape != (5,)
                or np.any(self.scale <= 0)
                or not all(np.isfinite(x).all() for x in (self.mean, self.scale, self.weights, self.bias))):
            raise ValueError("Incompatible BC checkpoint")

    def predict(self, trial):
        features = cup_features(trial)
        z = (np.array(list(features.values())) - self.mean) / self.scale
        scores = self.weights @ z + self.bias
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite BC action scores")
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        action = CLASSES[int(scores.argmax())]
        fraction = float(action)
        height = trial["height_m"]
        width = 2 * radius_at(trial["normalized_height_radius_m"], height, fraction)
        return dict(features=features, standardized_features=z.tolist(),
                    class_probabilities=dict(zip(CLASSES, probs.tolist())),
                    fraction=fraction, grasp_height_m=fraction * height,
                    local_width_m=width)
