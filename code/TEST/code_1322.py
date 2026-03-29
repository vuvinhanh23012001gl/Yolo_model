import cv2
import numpy as np
import os
from ultralytics import YOLO

# ================= CONFIG =================
DETECT_MODEL_PATH = r"D:\Disk Code Software\YOLO\runs\detect\train6\weights\best.pt"
SEGMENT_MODEL_PATH = r"D:\Disk Code Software\YOLO\runs\segment\train4\weights\best.pt"
IMAGE_PATH = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\detect_obj\label_chek\img_260319_004312_745.jpg"

PADDING_SCALE = 0.1

# ================= COLOR =================
def get_color_by_class(cls_id):
    color_map = {
        0: (0, 255, 0),
        1: (0, 128, 0),
        2: (255, 0, 0),
        4: (255, 0, 255)
    }
    return color_map.get(cls_id, (0, 255, 255))

# ================= LOAD =================
model_detect = YOLO(DETECT_MODEL_PATH)
model_segment = YOLO(SEGMENT_MODEL_PATH)

img = cv2.imread(IMAGE_PATH)
h_img, w_img = img.shape[:2]
output = img.copy()

# ===== TXT OUTPUT =====
txt_path = os.path.splitext(IMAGE_PATH)[0] + ".txt"
open(txt_path, "w").close()

# ================= DETECT =================
results_detect = model_detect(img)

for r in results_detect:
    boxes = r.boxes.xyxy.cpu().numpy()

    for box in boxes:
        x1, y1, x2, y2 = map(int, box)

        # ===== PADDING =====
        w = x2 - x1
        h = y2 - y1

        pad_w = int(w * PADDING_SCALE)
        pad_h = int(h * PADDING_SCALE)

        x1_p = max(0, x1 - pad_w)
        y1_p = max(0, y1 - pad_h)
        x2_p = min(w_img, x2 + pad_w)
        y2_p = min(h_img, y2 + pad_h)

        crop = img[y1_p:y2_p, x1_p:x2_p]
        if crop.size == 0:
            continue

        # ===== SEGMENT =====
        results_seg = model_segment(crop)

        for rs in results_seg:
            if rs.masks is None:
                continue

            masks = rs.masks.data.cpu().numpy()
            seg_cls_ids = rs.boxes.cls.cpu().numpy().astype(int)

            # 👉 LOOP TỪNG OBJECT SEGMENT
            for j, m in enumerate(masks):
                cls_id = seg_cls_ids[j]

                mask = (m * 255).astype(np.uint8)
                mask = cv2.resize(mask, (crop.shape[1], crop.shape[0]))

                # ===== MASK -> POLYGON =====
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for cnt in contours:
                    if len(cnt) < 3:
                        continue

                    if cv2.contourArea(cnt) < 50:
                        continue

                    epsilon = 0.005 * cv2.arcLength(cnt, True)
                    cnt = cv2.approxPolyDP(cnt, epsilon, True)

                    polygon = []
                    for point in cnt:
                        x = point[0][0] + x1_p
                        y = point[0][1] + y1_p

                        x_norm = x / w_img
                        y_norm = y / h_img

                        polygon.append(x_norm)
                        polygon.append(y_norm)

                    # ===== SAVE TXT =====
                    with open(txt_path, "a") as f:
                        line = str(cls_id) + " " + " ".join(map(str, polygon))
                        f.write(line + "\n")

                # ===== VẼ MASK =====
                mask_full = np.zeros((h_img, w_img), dtype=np.uint8)
                mask_full[y1_p:y2_p, x1_p:x2_p] = mask

                color = get_color_by_class(cls_id)
                colored = np.zeros_like(output)

                for c in range(3):
                    colored[:, :, c] = (mask_full / 255) * color[c]

                output = cv2.addWeighted(output, 1, colored, 0.5, 0)

# ===== SHOW =====
cv2.imshow("Result", output)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Saved:", txt_path)