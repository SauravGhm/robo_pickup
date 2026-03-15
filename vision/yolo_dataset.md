# YOLO Dataset Format (Red Ball)

Directory layout:

```
data/vision/yolo/
  images/
    train/
    val/
  labels/
    train/
    val/
  data.yaml
```

Label format (YOLO txt):
```
<class_id> <x_center> <y_center> <width> <height>
```
All values normalized to [0,1] relative to image width/height.

Class list (default):
```
0: red_ball
```

Example `data.yaml`:
```
path: data/vision/yolo
train: images/train
val: images/val
names:
  0: red_ball
```

Bootstrap labels:
- Use `scripts/vision/capture_yolo_autolabel.py` to generate initial labels from HSV masks.
- Review and correct labels using a labeling tool (e.g., labelImg) before training.

Training (Ultralytics):
```
# after installing ultralytics
# yolo detect train data=data/vision/yolo/data.yaml model=yolov8n.pt epochs=100 imgsz=640
```

Export model to `data/models/red_ball.pt` and set:
- `DETECTOR_BACKEND = "yolo"`
- `YOLO_MODEL_PATH = data/models/red_ball.pt`
