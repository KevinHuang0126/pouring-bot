import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from drake_trajectory_export import TrajectoryRecorder
from visualize_pour import station_grasp_transform


def test_station_playback_inverts_measured_post_lift_transform(tmp_path):
    rotation = Rotation.from_euler("x", .4).as_matrix()
    translation = np.array([.1, .2, -.1])
    (tmp_path / "station_motion.json").write_text(json.dumps({
        "grasp_observations": {"lift": {
            "relative_rotation": rotation.tolist(), "relative_xyz_m": translation.tolist(),
        }},
    }))
    inverse_rotation, inverse_translation, _ = station_grasp_transform(tmp_path, None)
    np.testing.assert_allclose(inverse_rotation @ rotation, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(inverse_translation + inverse_rotation @ translation, np.zeros(3))


def test_legacy_station_playback_uses_upright_reference_and_saved_grasp_height(tmp_path):
    pytest.importorskip("pydrake")
    from grasp_planner import GRASP_POINT_G

    rotation = Rotation.from_euler("z", .5)
    quat = rotation.as_quat(scalar_first=True)
    recorder = TrajectoryRecorder()
    recorder.rows = [[t, "source", .5, 0., .3, *quat] for t in (5., 6.)]
    recorder.save(tmp_path / "source_trajectory.csv")
    (tmp_path / "station_motion.json").write_text("{}")
    (tmp_path / "vessel_geometry.json").write_text('{"grasp_height_m": 0.12}')
    pose_rotation, offset, _ = station_grasp_transform(tmp_path, .5)
    np.testing.assert_allclose(rotation.as_matrix() @ pose_rotation, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(offset + pose_rotation @ GRASP_POINT_G, [0., 0., .12], atol=1e-12)
    with pytest.raises(ValueError, match="outside"):
        station_grasp_transform(tmp_path, 5.)
