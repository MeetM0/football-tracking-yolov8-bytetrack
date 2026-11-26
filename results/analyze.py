"""Summarise tracker CSV logs into numbers + per-frame series for the report."""
import json
import sys

import pandas as pd


def summarise(path):
    df = pd.read_csv(path)
    frames = df["frame"].nunique()
    per_frame_ms = df.groupby("frame")["ms"].first()
    d = df.dropna(subset=["cls"])
    ball = d[d["cls"].str.lower().str.contains("ball")]
    people = d[~d["cls"].str.lower().str.contains("ball")]
    tracked = people[people["track_id"] >= 0]

    lengths = tracked.groupby("track_id")["frame"].agg(["min", "max", "count"])
    births = lengths["min"]
    late_births = int((births > 10).sum())
    full = int((lengths["count"] >= 0.9 * frames).sum())

    active = tracked.groupby("frame")["track_id"].nunique().reindex(range(frames), fill_value=0)
    dets = people.groupby("frame").size().reindex(range(frames), fill_value=0)
    ball_frames = ball["frame"].nunique()

    # new-ID events per frame (where fragmentation happens)
    birth_counts = births.value_counts().sort_index()

    out = {
        "frames": int(frames),
        "mean_ms": round(float(per_frame_ms.mean()), 1),
        "fps": round(1000.0 / float(per_frame_ms.mean()), 2),
        "mean_people_dets": round(float(dets.mean()), 1),
        "mean_active_tracks": round(float(active.mean()), 1),
        "unique_ids": int(len(lengths)),
        "ids_at_start": int((births <= 10).sum()),
        "late_births": late_births,
        "tracks_full_clip": full,
        "mean_track_len": round(float(lengths["count"].mean()), 1),
        "median_track_len": float(lengths["count"].median()),
        "ball_frames": int(ball_frames),
        "ball_rate": round(100.0 * ball_frames / frames, 1),
        "mean_ball_conf": round(float(ball["conf"].mean()), 3) if len(ball) else 0.0,
        "active_series": [int(v) for v in active.values],
        "ball_series": [1 if f in set(ball["frame"]) else 0 for f in range(frames)],
        "birth_frames": {int(k): int(v) for k, v in birth_counts.items() if k > 10},
    }
    return out


if __name__ == "__main__":
    res = {}
    for name in sys.argv[1:]:
        res[name] = summarise(name)
        r = dict(res[name])
        r.pop("active_series")
        r.pop("ball_series")
        print(name, json.dumps(r, indent=1))
    json.dump(res, open("/home/claude/work/analysis.json", "w"))
