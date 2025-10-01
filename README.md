# Person Detection Project

Detect people in images, videos, and live webcam feed using YOLOv3-tiny and OpenCV.

## Features
- Detect people in images, video files, and webcam feed
- Real-time detection for live video
- Bounding boxes with class names and confidence scores
- Supports YOLO preprocessing (resize, channel split, rotation)

## How to Run

### For Images
```bash
python detect_people.py --image images/sample_image.jpeg

python detect_people.py --video videos/sample_video.mp4

python detect_people.py --webcam


---

## **4. Add Command-Line Options in Code (Optional but Nice)**

You can make one script handle all three modes:

```python
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--image", help="Path to input image")
parser.add_argument("--video", help="Path to input video")
parser.add_argument("--webcam", action="store_true", help="Use webcam")
args = parser.parse_args()
