# import cv2
# import numpy as np

# # ------------------- Load YOLO -------------------
# yolo = cv2.dnn.readNet("./yolo/yolov3-tiny.weights", "./yolo/yolov3-tiny.cfg")
# with open("./yolo/coco.names", "r") as f:
#     classes = f.read().splitlines()

# # ------------------- Functions -------------------

# def yolo_detect(frame, conf_threshold=0.7):
#     """
#     Detect objects in the given frame using YOLOv3-tiny
#     """
#     height, width = frame.shape[:2]

#     # Create blob from image
#     blob = cv2.dnn.blobFromImage(frame, 1/255, (320,320), (0,0,0), swapRB=True, crop=False)
#     yolo.setInput(blob)

#     # Get output layers
#     output_layer_names = yolo.getUnconnectedOutLayersNames()
#     outputs = yolo.forward(output_layer_names)

#     boxes, confidences, class_ids = [], [], []

#     # Process each detection
#     for output in outputs:
#         for detection in output:
#             scores = detection[5:]
#             class_id = np.argmax(scores)
#             confidence = scores[class_id]
#             if confidence > conf_threshold:
#                 cx, cy = int(detection[0]*width), int(detection[1]*height)
#                 w, h = int(detection[2]*width), int(detection[3]*height)
#                 x, y = int(cx - w/2), int(cy - h/2)
#                 boxes.append([x, y, w, h])
#                 confidences.append(float(confidence))
#                 class_ids.append(class_id)

#     indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

#     # # Draw bounding boxes
#     # for i in indexes.flatten():
#     #     x, y, w, h = boxes[i]
#     #     label = f"{classes[class_ids[i]]} {round(confidences[i],2)}"
#     #     cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
#     #     cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

#     # Handle case when indexes is empty
#     if len(indexes) > 0:
#         if isinstance(indexes, tuple) or isinstance(indexes, list):
#             indexes = np.array(indexes).flatten()
#         for i in indexes:
#             x, y, w, h = boxes[i]
#             label = str(classes[class_ids[i]])
#             confidence_score = str(round(confidences[i],2))
#             cv2.rectangle(frame, (x,y), (x+w,y+h), color=(0,255,0), thickness=2)
#             cv2.putText(frame, label+" "+confidence_score, (x, y+20), cv2.FONT_HERSHEY_PLAIN, 2, (255,255,255), 2)
#         return frame

# # ------------------- Webcam Capture -------------------

# cap = cv2.VideoCapture(0)  # 0 = default webcam

# if not cap.isOpened():
#     print("Cannot access webcam")
#     exit()

# print("Press 'q' to quit the webcam feed")

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # Resize frame for faster processing
#     frame_resized = cv2.resize(frame, (640, 480))

#     # Optional: rotate frame 90 degrees
#     # frame_resized = cv2.rotate(frame_resized, cv2.ROTATE_90_CLOCKWISE)

#     # Detect objects
#     detected_frame = yolo_detect(frame_resized)

#     # Show frame
#     cv2.imshow("Webcam YOLO Detection", detected_frame)

#     # Quit on 'q'
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()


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

# Webcam capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise ValueError("Cannot access webcam")

print("Press 'q' to quit the webcam feed")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    # Optional resize for speed
    frame_resized = cv2.resize(frame, (640,480))

    detected_frame = yolo_detect(frame_resized)

    if detected_frame is not None and detected_frame.size > 0:
        cv2.imshow("Webcam YOLO Detection", detected_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
