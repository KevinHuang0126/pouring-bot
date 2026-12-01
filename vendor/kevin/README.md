# Archived upstream trainers

These two files are exact copies from Kevin’s behavior-cloning branch at
`5e1fd34c147200472f48c0358c4852b6b4245afb`. The BC trainer filters trials,
extracts successful demonstrations, and fits the discrete logistic policy.
The second file supplies profile interpolation and preserves the upstream
random forest feature and training implementation.

The benchmark loads frozen artifacts and does not invoke either trainer.
Use [the export procedure](../../docs/BEHAVIOR_CLONING.md) to reproduce the
BC checkpoint from the pinned original expert data.
