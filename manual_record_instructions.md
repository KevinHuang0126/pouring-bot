# Record an hourglass pour in MeshCat

You are making one video of the simulated arm picking up an hourglass-shaped cup and tilting it through the pour. The cup and the finger height below already succeeded in a saved trial. You are replaying that pour slowly enough to film.

Do this from the `pouring-bot` folder on the branch `kevin/behavior-cloning`. Use the same Python you normally use for `visualize_station.py`. That Python must have Drake (`pydrake`) installed.

The video will show the arm and the cup. It will not show a stream of liquid. The simulator does not draw one. The pour is the tilt. You are done when the terminal says `Pouring motion completed: True`.

## 1. Slow the simulation down

Open `visualize_station.py` and find this block, near line 856:

```python
simulator.set_target_realtime_rate(
    0.0
)
```

Change `0.0` to `1.0`. Save the file. Put it back to `0.0` when you are finished recording. Do not commit that change.

At `0.0` the pour finishes faster than you can start a recording.

## 2. Start the pour

From the `pouring-bot` folder, run:

```bash
python3 - <<'PY'
import generate_shape_families as g
g.run_station(
    "novel_hourglass_d8bd4900776b_000",
    0.15121120800122292,
    0.0274744,
    0.09072672480073375,
    0.508,
    -0.047,
)
PY
```

What those numbers are: the vessel file already in `models/generated/`, the cup height in meters, the mouth radius, the finger height (60 percent of the cup, the height that poured), and the cup’s position on the table.

A browser tab should open. The terminal prints a line like `Meshcat: http://127.0.0.1:...`. If the tab does not open, copy that address into the browser yourself, immediately.

## 3. Record the browser window

Start a screen recording of that browser window as soon as the station is visible.

On a Mac: press Shift-Command-5, choose Record Selected Portion or Record Window, and select the MeshCat tab.

Leave the camera where it is. You want one steady view that shows the arm, the hourglass in the holder, and the beaker it pours toward.

Let the arm approach, grasp, lift, carry, tilt, and put the cup back. The tilt lasts about 10 seconds. The return after the tilt is part of the shot. Keep recording until the cup is back at the holder.

## 4. Check that it poured

When the motion stops, the terminal prints `Pouring motion completed:` followed by `True` or `False`.

- `True`: stop the screen recording. Save the movie as `bc_videos/hourglass_pour.mp4`.
- `False`: discard the movie. Press Enter in the terminal to close MeshCat, then run the same command once more. If the second run is also `False`, stop and tell Kevin. Do not switch the grasp height on your own.

Press Enter in the terminal when you are ready to close MeshCat.

## 5. Put the simulator back

In `visualize_station.py`, change `set_target_realtime_rate` back to `0.0`.

## If the mesh is missing

The command expects these files:

- `models/generated/novel_hourglass_d8bd4900776b_000.sdf`
- `models/generated/novel_hourglass_d8bd4900776b_000_part_00.obj` through `part_04.obj`

If they are not there, do not invent a new hourglass. The profile for this cup is under `novel_hourglass_d8bd4900776b_000` in `grasp_dataset/novel_shape_tests/novel_n5_20261122_101555_seed93717/settings.json`. Regenerating it is a code change, not part of this recording.
