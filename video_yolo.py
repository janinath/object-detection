import cv2
import numpy as np

# Load YOLO
yolo = cv2.dnn.readNet("./yolov3-tiny.weights", "./yolov3-tiny.cfg")
with open("./coco.names", "r") as f:
    classes = f.read().splitlines()

def yolo_detect(frame, conf_threshold=0.7):
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255, (320,320), (0,0,0), swapRB=True, crop=False)
    yolo.setInput(blob)
    output_layer_names = yolo.getUnconnectedOutLayersNames()
    outputs = yolo.forward(output_layer_names)

    boxes, confidences, class_ids = [], [], []

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > conf_threshold:
                cx, cy = int(detection[0]*width), int(detection[1]*height)
                w, h = int(detection[2]*width), int(detection[3]*height)
                x, y = int(cx - w/2), int(cy - h/2)
                boxes.append([x,y,w,h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    if len(indexes) > 0:
        indexes = np.array(indexes).flatten()
        for i in indexes:
            x, y, w, h = boxes[i]
            label = f"{classes[class_ids[i]]} {round(confidences[i],2)}"
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, label, (x,y-10), cv2.FONT_HERSHEY_PLAIN, 2, (255,255,255), 2)
    return frame

# ------------------- Video Processing -------------------

video_path = "input_video.mp4"  # your video file
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise ValueError("Cannot open video file")

# Optional: save output to file
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output_video.avi", fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    detected_frame = yolo_detect(frame)

    cv2.imshow("Video YOLO Detection", detected_frame)
    out.write(detected_frame)  # save frame to output video

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
