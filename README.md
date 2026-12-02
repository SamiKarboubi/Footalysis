# Footalysis

**From broadcast pixels to metres on the grass.**

Footalysis takes a single broadcast clip of a football match and works out who each player is, which team they play for, who has the ball, how fast each player is running and how far they have gone. It uses only the video: no tracking data, no GPS vests, no hand-drawn pitch annotations per frame.

![Annotated output frame](ProjectOverview.png)

---

## The idea: follow one record

The whole pipeline is a set of steps that each add a field to the same record. Every detected object in every frame lives in a dictionary, `tracks[object][frame][track_id]`, and every stage in `main.py` adds one more field to it.

This is what player `12` looks like after passing through all the stages:

```python
tracks["players"][frame][12] = {
    "bbox":                 [x1, y1, x2, y2],  # 1. YOLO detection + ByteTrack identity
    "position":             (x, y),            # 2. foot point, in image pixels
    "position_adjusted":    (x', y'),          # 3. same point with camera pan removed
    "position_transformed": [mx, my],          # 4. projected onto the pitch, in metres
    "speed":                21.4,              # 5. km/h over a 5-frame window
    "distance":             18.5,              # 5. metres covered since the start of the clip
    "team":                 1,                 # 6. from jersey colour clustering
    "team_color":           [b, g, r],         # 6. used to draw the ellipse
    "has_ball":             True,              # 7. closest player to the ball
}
```

Each numbered comment is one stage. If you read them in order, you have read the whole project.

### 1. Detect and track

A YOLOv5l model fine-tuned on football footage (classes: `ball`, `goalkeeper`, `player`, `referee`) runs over the clip in batches of 20 frames. Goalkeepers are merged into `player` before tracking, so the tracker only has to handle one kind of person. [ByteTrack](https://github.com/ifzhang/ByteTrack) (through `supervision`) then gives every player and referee an ID that stays the same from frame to frame.

The ball is handled differently. It is too small and fast for ByteTrack to keep reliably, so it gets the fixed ID `1`. Frames where the ball is not detected are filled by linear interpolation between the frames where it is.

### 2. Pick a point

A bounding box is not a position. For players the position is the bottom-centre of the box, where the feet touch the grass. For the ball it is the centre of the box.

### 3. Remove the camera

Broadcast cameras pan to follow the play, so a player standing still can still move across the image. Shi-Tomasi corners are taken from two fixed vertical strips of the frame, followed from frame to frame with pyramidal Lucas-Kanade optical flow, and the largest displacement is taken as the camera movement. Every position is shifted back by that amount. Movements under 5 px are treated as noise.

### 4. Project onto the pitch

Four pixel coordinates are mapped to the corners of a 68 m × 23.32 m patch of grass (the full width of the pitch, and a band of mowing stripes along its length). The perspective transform built from them turns a foot position in the image into a position in metres. Points that fall outside that patch get `None` and are left out of all measurements, so the numbers are not skewed by extrapolation.

### 5. Measure speed and distance

Every 5 frames, the distance between a player's two projected positions is divided by the elapsed time (at 24 fps) to get a speed in km/h. These distances are added up to get the total distance covered.

### 6. Split the teams

For each player, the top half of the bounding box (the shirt, not the shorts or the grass) is clustered into two colours with K-means. The cluster found in most of the four corners is taken to be the background, and the other one is the shirt. On the first frame, all shirt colours are clustered again into two groups, which gives the two team colours. After that, each track ID is classified once and the result is cached.

### 7. Give the ball to someone

The ball goes to the player whose feet (the bottom-left or bottom-right corner of the box) are closest to it, provided they are within 70 px. When nobody is that close, possession stays with the team that last had the ball. The overlay shows each team's share of possession frames up to the current frame.

---

## Assumptions built in for this clip

Some values are tuned to the sample clip and do not carry over to other footage on their own. They are listed here so it is clear what you would need to change for another match:

| Assumption | Where | Why it exists |
|---|---|---|
| Four pixel corners of the pitch patch | `view_transformer/view_transformer.py` | The homography needs known reference points. Detecting pitch keypoints automatically would remove this. |
| Feature strips at columns `0–20` and `900–1050` | `camera_movement_estimator/camera_movement_estimator.py` | Strips chosen by hand for this clip as stable places to measure camera movement. |
| 24 fps | `speed_and_distance_estimator.py`, `utils/video_utils.py` | Frame rate of the source clip. |
| Team overrides `{98, 150, 137, 191} -> 1` | `main.py` | Goalkeepers wear a kit of neither team's colour, so colour clustering puts them in the wrong team. |
| 70 px possession radius | `player_ball_assigner/player_ball_assigner.py` | Measured in pixels, so it depends on how far the camera is from the play. |

---

## Running it

```bash
pip install -r requirements.txt
python main.py
```

The annotated video is written to `output_videos/output_video.avi`.

The `stubs/` folder already contains the detections and camera movement for the sample clip in `input_videos/`, so `main.py` runs without a GPU or model weights. To process a new clip, put the fine-tuned weights at `models/best.pt`, delete the stubs (or pass `read_from_stub=False`), and update the values in the table above.

`yolo_inference.py` runs the raw detector on its own, which is useful for checking what the model sees before any tracking.

## Training the detector

The detector is `yolov5l` (Ultralytics), fine-tuned for 10 epochs at 640 px on the [Roboflow football-players-detection dataset](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/1) (CC BY 4.0). The generic COCO `person` class does not tell players, goalkeepers and referees apart, and it often misses a ball that is only a few pixels wide, which is why the model was fine-tuned.

## Layout

```
main.py                         the pipeline, stage by stage
trackers/                       detection, ByteTrack, ball interpolation, drawing
camera_movement_estimator/      optical-flow camera compensation
view_transformer/               pixel -> metre homography
speed_and_distance_estimator/   km/h and cumulative distance
team_assigner/                  jersey colour clustering
player_ball_assigner/           possession
utils/                          video I/O and bounding-box helpers
notebooks/                      exploration of the jersey colour clustering
stubs/                          cached detections and camera movement for the sample clip
```

## Limitations

- **Speeds are noisy.** A 5-frame window is about 0.2 s, so detection jitter is amplified into the speed. Smoothing the projected positions (for example with a Kalman filter or a moving average) before taking differences would help.
- **IDs can switch.** When two players cross, ByteTrack sometimes swaps their IDs, and the swap carries over into their accumulated distance.
- **Possession is a 2D approximation.** A ball in the air above a player's head counts as close to that player.

## Acknowledgements

The pipeline's structure follows Abdullah Tarek's football analysis tutorial with YOLO and OpenCV. The sample clip comes from the DFL Bundesliga Data Shootout on Kaggle.
