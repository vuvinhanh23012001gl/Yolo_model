from ultralytics import YOLO
import cv2
import os
import numpy as np

# ================= CONFIG =================
DETECT_MODEL_PATH = r"D:\Disk Code Software\YOLO\runs\detect\train8\weights\best.pt"
SEGMENT_MODEL_PATH = r"D:\Disk Code Software\YOLO\runs\segment\train6\weights\best.pt"

IMAGE_FOLDER = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\img"
LABEL_FOLDER = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\all_labels"

MAX_IMAGES = 0
PADDING_SCALE = 0.1
IOU_THRESHOLD = 0.5

os.makedirs(LABEL_FOLDER, exist_ok=True)

model_detect = YOLO(DETECT_MODEL_PATH)
model_segment = YOLO(SEGMENT_MODEL_PATH)

image_files = [f for f in os.listdir(IMAGE_FOLDER)
               if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

if MAX_IMAGES > 0:
    image_files = image_files[:MAX_IMAGES]

print(f"Total images: {len(image_files)}")

for img_name in image_files:
    img_path = os.path.join(IMAGE_FOLDER, img_name)

    img = cv2.imread(img_path)
    if img is None:
        continue

    h_img, w_img = img.shape[:2]

    txt_name = os.path.splitext(img_name)[0] + ".txt"
    txt_path = os.path.join(LABEL_FOLDER, txt_name)
    open(txt_path, "w").close()

    # ===== GLOBAL PIXEL MASK =====
    global_mask = np.zeros((h_img, w_img), dtype=np.uint8)

    # ===== OBJECT LIST =====
    kept_masks = []

    results_detect = model_detect(img, device="cuda")

    for r in results_detect:
        if r.boxes is None:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            bw = x2 - x1
            bh = y2 - y1

            pad_x = int(bw * PADDING_SCALE)
            pad_y = int(bh * PADDING_SCALE)

            x1_p = max(0, x1 - pad_x)
            y1_p = max(0, y1 - pad_y)
            x2_p = min(w_img, x2 + pad_x)
            y2_p = min(h_img, y2 + pad_y)

            crop = img[y1_p:y2_p, x1_p:x2_p]
            if crop.size == 0:
                continue

            results_seg = model_segment(crop, device="cuda")

            for rs in results_seg:
                if rs.masks is None:
                    continue

                masks = rs.masks.data.cpu().numpy()
                seg_cls_ids = rs.boxes.cls.cpu().numpy().astype(int)

                # ===== SORT AREA =====
                areas = []
                for i in range(len(masks)):
                    area = np.sum((masks[i] > 0.5).astype(np.uint8))
                    areas.append((i, area))
                areas.sort(key=lambda x: x[1], reverse=True)

                for idx, _ in areas:
                    m = masks[idx]
                    cls_id = seg_cls_ids[idx]

                    mask = (m > 0.5).astype(np.uint8)
                    mask = cv2.resize(mask, (crop.shape[1], crop.shape[0]))

                    # ===== MAP TO FULL IMAGE =====
                    full_mask = np.zeros((h_img, w_img), dtype=np.uint8)
                    full_mask[y1_p:y2_p, x1_p:x2_p] = mask

                    # ===== (1) FILTER OBJECT TRÙNG =====
                    keep = True
                    for old_mask in kept_masks:
                        inter = np.logical_and(full_mask, old_mask).sum()
                        union = np.logical_or(full_mask, old_mask).sum()
                        if union == 0:
                            continue
                        iou = inter / union
                        if iou > IOU_THRESHOLD:
                            keep = False
                            break

                    if not keep:
                        continue

                    # ===== (2) REMOVE PIXEL OVERLAP =====
                    overlap = cv2.bitwise_and(full_mask, global_mask)
                    full_mask = cv2.subtract(full_mask, overlap)

                    # nếu mất hết pixel thì bỏ
                    if cv2.countNonZero(full_mask) < 50:
                        continue

                    # ===== UPDATE =====
                    global_mask = cv2.bitwise_or(global_mask, full_mask)
                    kept_masks.append(full_mask)

                    # ===== CONTOUR =====
                    contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    for cnt in contours:
                        if len(cnt) < 3:
                            continue
                        if cv2.contourArea(cnt) < 50:
                            continue

                        epsilon = 0.005 * cv2.arcLength(cnt, True)
                        cnt = cv2.approxPolyDP(cnt, epsilon, True)

                        polygon = []
                        for point in cnt:
                            x = point[0][0]
                            y = point[0][1]

                            polygon.append(x / w_img)
                            polygon.append(y / h_img)

                        with open(txt_path, "a") as f:
                            f.write(str(cls_id) + " " + " ".join(map(str, polygon)) + "\n")

    print(f"✅ Done: {img_name}")

print("🎯 ALL DONE!")