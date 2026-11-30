# Handoff: record a successful hourglass pour in MeshCat

Branch: `kevin/behavior-cloning`, cut from `main` at `7c57c7e`. Nothing on this branch is committed. Unfinished grasp-model work from `kevin/ml-improvements` is in the stash `wip: kevin/ml-improvements before behavior-cloning branch`. Leave that stash alone.

## What is on this branch

`main` already has the Drake pouring station (`visualize_station.py`), the shape generator, and the 450-trial grasp dataset. This branch adds offline grasp-height experiments on those saved trials. No camera image is an input. The numbers come from the generated vessel profile.

- `train_behavior_cloning.py` fits a logistic regression that copies a successful finger height. The cup is the observation. The action is one of 33, 47, 60, 73, or 80 percent. The loss is cross-entropy. On new sizes of known shapes it pours 69 of 90. On a held-out family it pours 58 of 90.
- `adapt_grasp_to_new_shapes.py` scores each height from the local radius, slope, and distance to the center of mass, and retries after labeling the farthest cups of a new family.
- `improve_behavior_cloning.py` compares nearest-cup lookup, a local-neighborhood score, and handing the choice to the 60 percent controller when the cup is far or the model is unsure. The local neighborhood pours 67 of 90 on a new family and 43 of 90 on a new size.
- `bc_videos/` holds three matplotlib videos of that fit (`expert_data.mp4`, `training.mp4`, `model_output.mp4`). Those are charts, not MeshCat.
- `show_workspace.py` opens the station in MeshCat and orbits the camera. It does not run a pour.

The writeup’s random forest, not the clone, has been scored on hourglasses. In `grasp_dataset/novel_shape_tests/novel_n5_20261122_101555_seed93717/comparison_120_vs_450.csv`, column `large_ml_success` is 1 for four of the five hourglasses. The forest picked 60 percent on all five. Cup index 3, `novel_hourglass_7992f47c45c1_003`, failed at every sampled height.

## The recording

One MeshCat view of the real Drake station: the iiwa, the gripper, the table, the source holder, the receiving beaker, and one hourglass. The arm grasps that hourglass and finishes the pour motion that the station already counts as success (`Pouring motion completed: True`).

Use the cup that already succeeded, so the shot is not a new experiment.

| | |
|---|---|
| Vessel | `novel_hourglass_d8bd4900776b_000` |
| Files | `models/generated/novel_hourglass_d8bd4900776b_000.sdf` and the `part_00` through `part_04` objs next to it |
| Height | 0.15121120800122292 m |
| Mouth radius | 0.0274744 m |
| Grasp height | 0.09072672480073375 m (60 percent) |
| Table position | x = 0.508 m, y = −0.047 m |
| Saved outcome | `large_ml_success` = 1 in the comparison CSV. The 60 percent trial is `logs/trial_0003.log` in that novel-shape folder. |

`generate_shape_families.py --family` cannot name `hourglass`. That family lives only in `test_novel_shape_transfer.py`. Do not regenerate the mesh. Call `generate_shape_families.run_station` on the sdf that is already there. `run_generated_vessel.py` will fail on this sdf: it looks for collision parts named `base` and `neck`.

The pour the station completes is the arm tilting the vessel to 95 degrees over 10 seconds and returning. No liquid stream is drawn. Do not expect a visible water jet. Success is the motion plus the printed line `Pouring motion completed: True`.

`visualize_station.py` sets `simulator.set_target_realtime_rate(0.0)` near line 856. At 0.0 the motion finishes before a person can record it. For this shot, set that value to `1.0`, run the pour, then put `0.0` back. Do not commit that edit.

A person following commands should use `manual_record_instructions.md`. The agent’s job is to get the station to that pour, keep MeshCat up through the grasp, the tilt, and the return to the holder, and leave an mp4 in `bc_videos/hourglass_pour.mp4`.

Kevin’s choices for this shot:

- Capture: screen recording of the MeshCat browser tab. Save `bc_videos/hourglass_pour.mp4`. No MeshCat HTML animation.
- Camera: one fixed three-quarter view for the whole motion. Frame the arm, the hourglass in the holder, and the receiving beaker. Do not orbit and do not follow the cup.
- Vessel: `novel_hourglass_d8bd4900776b_000` at 60 percent. Do not generate a new hourglass.
- Span: the entire sequence, from the first arm motion through the pour tilt and the return to the holder.
- Speed: real time. `simulator.set_target_realtime_rate(1.0)` for the run, then put `0.0` back.

Stop when the terminal prints `Pouring motion completed: True` and the arm has returned the cup. If it prints `False`, do not keep the video. Try the same command again once. If it fails again, switch to `novel_hourglass_477d5f1768d5_001` or `novel_hourglass_dea17560721c_002` or `novel_hourglass_7353fb4d6d20_004`, still at 60 percent of that cup’s own height. Do not use `novel_hourglass_7992f47c45c1_003`.
