# Football Players Tracking with YOLOv8 + ByteTrack

**Project report (website):** https://meetm0.github.io/football-tracking-yolov8-bytetrack/
**Report (PDF):** [report/Football_Players_Tracking_Report.pdf](report/Football_Players_Tracking_Report.pdf)
**Presentation:** [presentation/Football_Players_Tracking_YOLOv8_ByteTrack.pptx](presentation/Football_Players_Tracking_YOLOv8_ByteTrack.pptx) ([PDF](presentation/Football_Players_Tracking_YOLOv8_ByteTrack.pdf))
**Presentation recording (narrated, 11 min):** https://youtu.be/s8FM-xoFxwg
**Video demonstration:** on the [website, section 9](https://meetm0.github.io/football-tracking-yolov8-bytetrack/#video)

Detect and track every player, goalkeeper, referee and the ball in broadcast football video, and give every player an ID that stays the same across frames.

![demo](docs/assets/demo_poster.jpg)

## Pipeline

| Input | Detect | Track | Output |
|---|---|---|---|
| Broadcast match video | **YOLOv8**: player, goalkeeper, referee, ball (fine-tuned on Roboflow football data) | **ByteTrack**: Kalman filter + IoU matching gives each player a fixed ID | Annotated video + per-player tracks |

**Data:** Roboflow [football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) for training · SoccerNet-Tracking for testing · [DFL Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout) clips for the demo.

## Run it locally

```bash
git clone https://github.com/MeetM0/football-tracking-yolov8-bytetrack.git
cd football-tracking-yolov8-bytetrack
pip install -r requirements.txt

# put YOLOv8 football weights in weights/best.pt and a clip in input/
python track.py --source input/08fd33_4.mp4 --weights weights/best.pt \
                --out output/demo_tracked.mp4 --imgsz 1280 --device cpu   # mps on a Mac, 0 on an NVIDIA GPU
```

`track.py` is a script version of the tracking notebook. It runs ByteTrack through Ultralytics (`tracker="bytetrack.yaml"`) and draws class-coloured ellipses with track IDs, short motion trails, a ball marker and a status HUD.

## Repository

| File | What it is |
|---|---|
| `track.py` | Run tracking on any video (CPU / MPS / CUDA) |
| `train_yolov8_football_players.ipynb` | YOLOv8 fine-tuning (640 px, 300 epochs, 204 images) |
| `train_yolo5_football_players.ipynb` | YOLOv5m at 1280 px (better on the ball) |
| `track_players_with_bytetrack_yolov8.ipynb` / `_yolov5.ipynb` | Notebook versions of detection + ByteTrack |
| `docs/` | GitHub Pages project report (website), demo video, slide recording |
| `presentation/` | Slides (.pptx with speaker notes, and PDF) |
| `results/` | Per-frame track logs (640 px and 1280 px runs), `analyze.py`, summary JSON |

## Detector results (validation: 38 images, 905 instances)

| Model | all mAP50-95 | ball mAP50-95 | player mAP50-95 | referee mAP50-95 |
|---|---|---|---|---|
| YOLOv8m · 640 | 0.585 | 0.164 | 0.796 | 0.637 |
| YOLOv8l · 640 | 0.613 | 0.206 | 0.814 | 0.679 |
| YOLOv5m · 1280 | **0.675** | **0.335** | **0.864** | **0.717** |

The ball is the hard class: at 640 px it covers only a few pixels. Running at 1280 px helps a lot.

## Tracking results (300 frames, CPU)

| Metric | 640 px | 1280 px |
|---|---|---|
| Frames with ball detected | 7.0% | **57.7%** |
| Unique track IDs | 55 | 54 |
| Tracks lasting ≥ 90% of clip | 20 | **22** |
| Speed (fps, CPU) | **2.14** | 0.57 |

## How ByteTrack works

1. **Predict:** a Kalman filter predicts where each existing track will be in the new frame.
2. **First match:** high-confidence detections are matched to those predictions by IoU.
3. **Second match:** low-confidence detections (often partly hidden players) are matched to the tracks still left over.
4. **Lost tracks** are kept for *n* frames so they can be re-found, then deleted.

ByteTrack's weak spot: when players bunch up, their boxes overlap heavily and IDs can swap.

## Team

Meet Moondra (264152008) · Rinku Saini (264152012) · Anmol Kumar (264152002). EE5340 Video Analytics, IIT Guwahati. Supervisor: Prof. Prithwijit Guha

## Credits and references

- Builds on [Darkmyter/Football-Players-Tracking](https://github.com/Darkmyter/Football-Players-Tracking): training/tracking notebooks, results tables and architecture write-up.
- Demo detector weights: [Mostafa-Nafie/Football-Object-Detection](https://github.com/Mostafa-Nafie/Football-Object-Detection).
- Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
- Jocher, Chaurasia and Qiu, *Ultralytics YOLOv8*, 2023.
- Redmon et al., *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016.
- Cioppa et al., *SoccerNet-Tracking*, CVPRW 2022.
