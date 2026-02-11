import numpy as np
import onnxruntime as ort
import cv2
import os
from fastapi import FastAPI, Form, UploadFile, File, status
from fastapi.responses import JSONResponse
from ultralytics import YOLO


app = FastAPI(title="FR-API")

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

def get_faces(image):
    image = cv2.resize(image, (640, 480))
    result = model_face(image, conf=0.5, iou=0.5, device="cpu", verbose=False)
    # result = insightface_app.get(image)
    if len(result) == 0:
        return False, None
    
    return True, result

# Load Face Detection model
model_face = YOLO("models/yolov8n-face.pt")

# Load Anti Spoof model
swinv2_model_path = os.path.join(os.getcwd(), "models/face-spoof-model-swinv2.onnx")
swinv2_antispoof = SwinV2AntiSpoof(swinv2_model_path, model_img_size=224)


@app.get("/")
def read_root():
    message = f"Welcome to FR-API System"
    return {"message": message}

async def get_image(image: UploadFile):
    try:
        contents = await image.read()
        image_bytes = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        return image
    except Exception as e:
        return None
    
@app.post("/analytics/fr/face-liveness/v5", summary='One person in the frame')
async def face_liveness_v4(image: UploadFile = File(...)):
    image = await get_image(image)
    if image is None:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"message": "Not valid image"})

    has_face, results = get_faces(image)
    if not has_face:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"message": "image face not detected"}
        )
    
    # print(f"image datatype: {type(image)}")
    # print(f"image shape: {image.shape}")

    face_crop = None
    best_area = 0
    outputs = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Choose the largest face (means the closest one)
            expand = 20
            area = (x2 - x1) * (y2 - y1)
            if area > best_area:
                best_area = area
                face_crop = image[y1: y2+expand, x1: x2+expand, :]

                # print(f"face_crop image datatype: {type(face_crop)}")
                # print(f"face_crop image shape: {face_crop.shape}")

                # Check "real" or "fake" face image
                pred = swinv2_antispoof([face_crop])[0]
                pred_class = int(np.argmax(pred))

                # Get liveness status and confidence score
                liveness = "real" if pred_class == 0 else "fake"
                confidence = float(pred[0][pred_class])

                result = {"liveness": liveness, "confidence": f"{confidence:.8f}"}
                outputs.append(result)

    return {"results": outputs}
