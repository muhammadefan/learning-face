import cv2
import time
import os
import numpy as np
import onnxruntime as ort
import mediapipe as mp
from mediapipe.tasks import python
from ultralytics import YOLO


class AntiSpoof:
    def __init__(self,
                 weights: str = None,
                 model_img_size: int = 128):
        super().__init__()
        self.weights = weights
        self.model_img_size = model_img_size
        self.ort_session, self.input_name = self._init_session_(self.weights)
        
    def _init_session_(self, onnx_model_path: str):
        ort_session = None
        input_name = None
        
        if not os.path.isfile(onnx_model_path):
            raise FileNotFoundError(f"Model file not found: {onnx_model_path}")
        
        # Get available providers
        available_providers = ort.get_available_providers()
        print(f"Available ONNX Runtime providers: {available_providers}")
        
        # Priority order: CUDA (GPU) -> CPU
        providers = []
        if 'CUDAExecutionProvider' in available_providers:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            print("GPU available - using CUDAExecutionProvider")
        else:
            providers = ['CPUExecutionProvider']
            print("GPU not available - using CPUExecutionProvider")
        
        try:
            # Create session with prioritized providers
            ort_session = ort.InferenceSession(
                onnx_model_path, 
                providers=providers
            )
            
            # Check which provider is actually being used
            current_provider = ort_session.get_providers()
            print(f"ONNX Runtime using: {current_provider}")
            
        except Exception as e:
            print(f"Error initializing ONNX Runtime: {e}")
            # Fallback to CPU if all else fails
            try:
                ort_session = ort.InferenceSession(
                    onnx_model_path, 
                    providers=['CPUExecutionProvider']
                )
                print("Fallback to CPUExecutionProvider")
            except Exception as e2:
                raise RuntimeError(f"Failed to initialize ONNX Runtime: {e2}")
        
        input_name = ort_session.get_inputs()[0].name
        return ort_session, input_name
    
    def preprocessing(self, img): 
        new_size = self.model_img_size
        old_size = img.shape[:2]  # old_size is in (height, width) format

        ratio = float(new_size) / max(old_size)
        scaled_shape = tuple([int(x * ratio) for x in old_size])

        # new_size should be in (width, height) format
        img = cv2.resize(img, (scaled_shape[1], scaled_shape[0]))

        delta_w = new_size - scaled_shape[1]
        delta_h = new_size - scaled_shape[0]
        top, bottom = delta_h // 2, delta_h - (delta_h // 2)
        left, right = delta_w // 2, delta_w - (delta_w // 2)

        img = cv2.copyMakeBorder(img, top, bottom, left, right, 
                                 cv2.BORDER_CONSTANT, value=[0, 0, 0])
        img = img.transpose(2, 0, 1).astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        return img

    def postprocessing(self, prediction):
        softmax = lambda x: np.exp(x) / np.sum(np.exp(x), axis=-1, keepdims=True)
        pred = softmax(prediction)
        return pred

    def __call__(self, imgs: list):
        if not self.ort_session:
            return False

        preds = []
        for img in imgs:
            onnx_result = self.ort_session.run([],
                {self.input_name: self.preprocessing(img)})
            pred = onnx_result[0]
            pred = self.postprocessing(pred)
            preds.append(pred)
        return preds

class SwinV2AntiSpoof(AntiSpoof):
    def __init__(self, weights: str = None, model_img_size: int = 224):
        super().__init__(weights, model_img_size)
    
    def preprocessing(self, img):
        img = cv2.resize(img, (self.model_img_size, self.model_img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0).astype(np.float32)
        return img

# ==========================================================
# Load Face Detection model
model_face = YOLO("models/yolov8n-face.pt")

# Load Anti Spoof model
swinv2_model_path = os.path.join(os.getcwd(), "models/face-spoof-model-swinv2.onnx")
swinv2_antispoof = SwinV2AntiSpoof(swinv2_model_path, model_img_size=224)

# # Initialize face detection module
# base_options = python.BaseOptions(
#     model_asset_path="models/blaze_face_short_range.tflite"
# )
# options = mp.tasks.vision.FaceDetectorOptions(
#     base_options=base_options,
#     min_detection_confidence=0.7
# )
# detector = mp.tasks.vision.FaceDetector.create_from_options(options)

# Initialize video capture
cap = cv2.VideoCapture(0)

frame_count = 0
start_time = time.time()
fps = 0

while True:
    success, frame = cap.read()

    # Calculate FPS
    frame_count += 1
    elapsed_time = time.time() - start_time

    if elapsed_time >= 1.0:
        fps = frame_count / elapsed_time
        frame_count = 0
        start_time = time.time()

    # Detect face
    # frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    frame = cv2.resize(frame, (640, 480))
    
    results = model_face(frame, conf=0.7, iou=0.5, device="cpu", verbose=False)

    face_crop = None
    best_area = 0

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            score = box.conf[0]

            # Choose the largest face (means the closest one)
            expand = 20
            area = (x2 - x1) * (y2 - y1)
            if area > best_area:
                best_area = area
                face_crop = frame[y1: y2+expand, x1: x2+expand, :]

            # Predict liveness
            face_pred = swinv2_antispoof([face_crop])[0]
            pred_class = int(np.argmax(face_pred))
            confidence = float(face_pred[0][pred_class])
            liveness = 'real' if pred_class == 0 else 'fake'

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                # f"{score:.2f}",
                f"{liveness}: {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    # result = detector.detect(mp_image)
    # h, w, _ = frame.shape

    # face_crop = None
    # best_area = 0

    # for detection in result.detections:
    #     bbox = detection.bounding_box
    #     x1 = bbox.origin_x
    #     y1 = bbox.origin_y
    #     x2 = x1 + bbox.width
    #     y2 = y1 + bbox.height

    #     cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    #     score = detection.categories[0].score

    #     # Choose the largest face (means the closest one)
    #     expand = 20
    #     area = (x2 - x1) * (y2 - y1)
    #     if area > best_area:
    #         best_area = area
    #         face_crop = frame[y1: y2+expand, x1: x2+expand, :]

    #     # Predict liveness
    #     face_pred = swinv2_antispoof([face_crop])[0]
    #     pred_class = int(np.argmax(face_pred))
    #     confidence = float(face_pred[0][pred_class])
    #     liveness = 'real' if pred_class == 0 else 'fake'

    #     cv2.putText(
    #         frame,
    #         # f"{score:.2f}",
    #         f"{liveness}: {confidence:.2f}",
    #         (x1, y1 - 10),
    #         cv2.FONT_HERSHEY_SIMPLEX,
    #         0.8,
    #         (0, 255, 0),
    #         2
    #     )

    # Show cropped face window
    if face_crop is not None and face_crop.size != 0:
        face_crop_resized = cv2.resize(face_crop, (224, 224))
        cv2.imshow("Detected Face (Crop)", face_crop_resized)

    # Draw FPS text on frame
    cv2.putText(
        frame, f"FPS: {fps:.2f}", (20, 40), 
        cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 
        2
    )

    # Show camera window
    cv2.imshow("Streaming", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()