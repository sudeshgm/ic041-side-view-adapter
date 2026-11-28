import numpy as np
from ic041.scene_meta import iter_log_scenes, NUM_FRAMES, CUR, PREV


def _frame(i, x, y, yaw, roadblocks=("1",)):
    return {"token": f"tok{i}", "log_name": "L", "map_location": "m", "timestamp": 1000 * i,
            "roadblock_ids": list(roadblocks), "ego2global_translation": np.array([x, y, 0.0]),
            "ego2global_rotation": np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
            "ego_dynamic_state": [1.0, 0.0, 0.1, 0.0], "driving_command": np.array([0, 1, 0, 0]),
            "cams": {c: {"data_path": f"L/{c}/{i}.jpg"} for c in ("CAM_F0", "CAM_L0", "CAM_R0")}}


def test_window_rules_and_future():
    n = 20
    frames = [_frame(i, 2.0 * i, 0.0, 0.0) for i in range(n)]  # straight line, 2 m per frame
    recs = list(iter_log_scenes(frames))
    assert len(recs) == n - NUM_FRAMES + 1  # windows of 14 frames
    r = recs[0]
    assert r["token"] == f"tok{CUR}" and r["prev_token"] == f"tok{PREV}"
    assert r["future"].shape == (8, 3)
    assert np.allclose(r["future"][:, 0], 2.0 * np.arange(1, 9))  # 2 m per 0.5 s step
    assert np.allclose(r["future"][:, 1:], 0.0)
    assert r["status"].shape == (8,) and r["status"][1] == 1.0
    assert r["path_F0_prev"].endswith(f"{PREV}.jpg") and r["path_L0"].endswith(f"{CUR}.jpg")


def test_no_route_and_token_filter():
    frames = [_frame(i, i, 0, 0, roadblocks=() if i == CUR else ("1",)) for i in range(NUM_FRAMES + 2)]
    toks = [r["token"] for r in iter_log_scenes(frames)]
    assert f"tok{CUR}" not in toks and f"tok{CUR+1}" in toks
    only = list(iter_log_scenes(frames, tokens={f"tok{CUR+2}"}))
    assert [r["token"] for r in only] == [f"tok{CUR+2}"]
