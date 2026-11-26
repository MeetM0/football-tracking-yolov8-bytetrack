"""
Football player tracking: YOLOv8 detection + ByteTrack multi-object tracking.

Local, script version of track_players_with_bytetrack_yolov8.ipynb so it runs on a
laptop (CPU or Apple-silicon MPS) instead of Colab.

Usage:
    python track.py --source input/08fd33_4.mp4 --weights weights/best.pt --out output/demo_tracked.mp4
"""
import argparse
import time
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

# Okabe-Ito colour-blind-safe palette (BGR for OpenCV)
CLASS_COLORS = {
    "player": (178, 114, 0),        # blue
    "goalkeeper": (0, 159, 230),    # orange
    "ball": (66, 228, 240),         # yellow
    "referee": (167, 121, 204),     # pink/purple
    "staff": (115, 158, 0),         # green
}


def class_kind(name):
    n = name.lower()
    if "ball" in n:
        return "ball"
    if "goal" in n:
        return "goalkeeper"
    if "referee" in n:
        return "referee"
    if "staff" in n:
        return "staff"
    return "player"


def draw_ellipse(frame, box, color, track_id):
    x1, y1, x2, y2 = box
    cx = int((x1 + x2) / 2)
    y_bottom = int(y2)
    width = int(x2 - x1)
    if width < 4:
        width = 4
    cv2.ellipse(frame, (cx, y_bottom), (width, int(0.35 * width)), 0, -45, 235, color, 2, cv2.LINE_AA)
    if track_id is None:
        return
    label = str(track_id)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    rx1 = cx - tw // 2 - 5
    ry1 = y_bottom + 6
    cv2.rectangle(frame, (rx1, ry1), (rx1 + tw + 10, ry1 + th + 8), color, -1)
    cv2.putText(frame, label, (rx1 + 5, ry1 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def draw_ball(frame, box, color):
    x1, y1, x2, y2 = box
    cx = int((x1 + x2) / 2)
    top = int(y1)
    pts = np.array([[cx, top], [cx - 10, top - 20], [cx + 10, top - 20]], np.int32)
    cv2.drawContours(frame, [pts], 0, color, -1)
    cv2.drawContours(frame, [pts], 0, (0, 0, 0), 2)


def draw_hud(frame, frame_idx, n_tracks, fps_proc, device):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (20, 20), (560, 150), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    lines = [
        "YOLOv8 + ByteTrack  |  device: " + device,
        "frame " + str(frame_idx) + "   active tracks: " + str(n_tracks),
        "processing speed: " + format(fps_proc, ".1f") + " fps",
    ]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (35, 60 + i * 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    # legend
    x = w - 330
    cv2.rectangle(frame, (x - 15, 20), (w - 20, 20 + 34 * 5 + 14), (20, 20, 20), -1)
    for i, kind in enumerate(["player", "goalkeeper", "referee", "staff", "ball"]):
        y = 50 + i * 34
        cv2.circle(frame, (x + 10, y - 7), 10, CLASS_COLORS[kind], -1)
        cv2.putText(frame, kind, (x + 35, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--out", default="output/demo_tracked.mp4")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--csv", default="", help="optional: write per-frame detections/tracks to this CSV")
    args = ap.parse_args()

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    trails = defaultdict(lambda: deque(maxlen=25))
    log = None
    if args.csv:
        log = open(args.csv, "w")
        log.write("frame,track_id,cls,conf,x1,y1,x2,y2,ms\n")
    frame_idx = 0
    t_start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames and frame_idx >= args.max_frames:
            break

        # ByteTrack is built into ultralytics; persist=True keeps tracklets across frames
        t0 = time.time()
        res = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=args.imgsz,
                          conf=args.conf, device=args.device, verbose=False)[0]

        ms = (time.time() - t0) * 1000
        n_tracks = 0
        boxes = res.boxes
        if log is not None:
            if boxes is None or len(boxes) == 0:
                log.write(str(frame_idx) + ",,,,,,,," + format(ms, ".1f") + "\n")
            else:
                if boxes.id is not None:
                    ids_l = boxes.id.cpu().numpy().astype(int)
                else:
                    ids_l = [-1] * len(boxes)
                for j in range(len(boxes)):
                    b = boxes.xyxy[j].cpu().numpy()
                    row = [frame_idx, ids_l[j], model.names[int(boxes.cls[j])], format(float(boxes.conf[j]), ".3f")]
                    row += [format(v, ".1f") for v in b] + [format(ms, ".1f")]
                    log.write(",".join(str(v) for v in row) + "\n")
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            ids = None
            if boxes.id is not None:
                ids = boxes.id.cpu().numpy().astype(int)
            # keep only the most confident ball
            ball_done = False
            order = np.argsort(-boxes.conf.cpu().numpy())
            for i in order:
                kind = class_kind(model.names[cls[i]])
                color = CLASS_COLORS[kind]
                if kind == "ball":
                    if ball_done:
                        continue
                    draw_ball(frame, xyxy[i], color)
                    ball_done = True
                    continue
                tid = None
                if ids is not None:
                    tid = int(ids[i])
                    n_tracks += 1
                    x1, y1, x2, y2 = xyxy[i]
                    trails[tid].append((int((x1 + x2) / 2), int(y2)))
                    pts = list(trails[tid])
                    for a, b in zip(pts[:-1], pts[1:]):
                        cv2.line(frame, a, b, color, 1, cv2.LINE_AA)
                draw_ellipse(frame, xyxy[i], color, tid)

        frame_idx += 1
        fps_proc = frame_idx / (time.time() - t_start)
        draw_hud(frame, frame_idx, n_tracks, fps_proc, args.device)
        writer.write(frame)
        if frame_idx % 25 == 0:
            print("frame", frame_idx, "tracks", n_tracks, "speed", format(fps_proc, ".2f"), "fps", flush=True)

    cap.release()
    writer.release()
    if log is not None:
        log.close()
    print("done:", frame_idx, "frames ->", args.out)


if __name__ == "__main__":
    main()
