import cv2
import numpy as np
import torch
import time
import warnings
import os
import urllib.request


from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor

warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")

# ---------- Load models ----------

# YOLOv8n (CPU OK)
yolo_model = YOLO("yolov8n.pt")

# SAM (ViT-B)
sam_checkpoint = "sam_vit_b_01ec64.pth"
sam_url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"

# Auto-download SAM checkpoint if missing
if not os.path.exists(sam_checkpoint):
    print("SAM checkpoint not found. Downloading...")
    urllib.request.urlretrieve(sam_url, sam_checkpoint)
    print("Download complete.")

# Load SAM
sam = sam_model_registry["vit_b"]()
sam.load_state_dict(torch.load(sam_checkpoint, map_location="cpu"))
sam.eval()
predictor = SamPredictor(sam)


# ---------- Webcam loop ----------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Running. Press SPACE to run YOLO+SAM on current frame, Q to quit.")

# Stable colors per class
rng = np.random.default_rng(12345)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Webcam", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
# Detection and classification works on a frame that is captured by pressing space
    if key == 32:  # SPACE
        captured = frame.copy()
        h, w, _ = captured.shape

        # ---------- YOLO detection ----------
        results = yolo_model(captured, verbose=False)
        det = results[0]

        # Prepare SAM
        rgb = cv2.cvtColor(captured, cv2.COLOR_BGR2RGB)
        predictor.set_image(rgb)

        overlay = captured.copy()

        if det.boxes is not None and len(det.boxes) > 0:
            print("\n==================== NEW FRAME ====================")

            for box in det.boxes:
                obj_start = time.time()

                # YOLO box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                label = det.names[cls_id]

                # Clamp to image bounds
                x1 = max(0, min(x1, w - 1))
                x2 = max(0, min(x2, w - 1))
                y1 = max(0, min(y1, h - 1))
                y2 = max(0, min(y2, h - 1))

                # Validate box
                if x2 <= x1 or y2 <= y1:
                    print("Skipping invalid box")
                    continue

                # ---------- SAM segmentation ----------
                box_prompt = np.array([[x1, y1, x2, y2]])

                masks, scores, _ = predictor.predict(
                    box=box_prompt,
                    multimask_output=False
                )

                mask = masks[0]
                if mask.ndim == 3:
                    mask = mask[0]  # handle CHW

                mask = mask.astype(np.uint8)

                # Stable color per class
                color = rng.integers(0, 255, size=3, dtype=np.uint8)

                colored_mask = np.zeros_like(captured, dtype=np.uint8)
                colored_mask[mask == 1] = color

                overlay = cv2.addWeighted(overlay, 1.0, colored_mask, 0.5, 0)

                # Draw bounding box
                cv2.rectangle(
                    overlay, (x1, y1), (x2, y2),
                    tuple(int(c) for c in color), 2
                )

                text = f"{label} {conf:.2f}"
                pos = (x1, max(0, y1 - 10))

                cv2.putText(overlay, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(overlay, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2, cv2.LINE_AA)

                # ---------- SAVE PERSON SEGMENT ----------
                if label == "person":
                    rgba = cv2.cvtColor(captured, cv2.COLOR_BGR2BGRA)
                    rgba[mask == 0] = (0, 0, 0, 0)

                    person_crop = rgba[y1:y2, x1:x2]

                    if person_crop.size > 0:
                        filename = f"person_{int(time.time()*1000)}.png"
                        cv2.imwrite(filename, person_crop)
                        print(f"Saved segmented person as {filename}")

                # ---------- LOGGING ----------
                obj_time = (time.time() - obj_start) * 1000
                print(f"Object: {label}")
                print(f"  YOLO confidence: {conf:.3f}")
                print(f"  Processing time: {obj_time:.1f} ms")
                print("--------------------------------------------------")

        else:
            print("\nNo objects detected by YOLO.")

        cv2.imshow("YOLO + SAM Result", overlay)

cap.release()
cv2.destroyAllWindows()
