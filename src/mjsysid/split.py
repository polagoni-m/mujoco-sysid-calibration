"""Train/test split, fixed by trajectory before any fitting was run.

The 14 recordings fall into four families (10 s excitation runs 00-06,
20 s runs 07-10, a 75 s slow large-amplitude run 11, and 6 s aggressive runs
12-13 that hit the 8 N m torque clip). The test set takes at least one
trajectory from every family except the single long run 11, which stays in
training because it is the only one that covers large angles.
"""

ALL = [f"trajectory_{i:02d}" for i in range(14)]
TEST = ["trajectory_02", "trajectory_05", "trajectory_09", "trajectory_13"]
TRAIN = [n for n in ALL if n not in TEST]
