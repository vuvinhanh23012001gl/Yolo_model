from ultralytics import YOLO
import os
import cv2
import shutil

# ================= CONFIG =================
MODEL_PATH = r"D:\Disk Code Software\YOLO\runs\detect\train6\weights\best.pt"
IMAGE_FOLDER = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\img"

OUTPUT_LABEL_FOLDER = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\detect_obj\auto_obj_labels"
OUTPUT_IMAGE_FOLDER = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\detect_obj\auto_obj_labels_img"

CONF_THRESHOLD = 0.5
IMG_SIZE = 640
MAX_IMAGES = 1200

FILTER_CLASS = None  # vd: [0]

# ==========================================

os.makedirs(OUTPUT_LABEL_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_IMAGE_FOLDER, exist_ok=True)

model = YOLO(MODEL_PATH)

image_exts = [".jpg", ".jpeg", ".png", ".bmp"]
image_files = [f for f in os.listdir(IMAGE_FOLDER)
               if os.path.splitext(f)[1].lower() in image_exts]

if MAX_IMAGES > 0:
    image_files = image_files[:MAX_IMAGES]

print(f"Total images: {len(image_files)}")

# ================= PROCESS =================
no_obj_count = 0
saved_count = 0

for img_name in image_files:
    img_path = os.path.join(IMAGE_FOLDER, img_name)

    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ Lỗi ảnh: {img_name}")
        continue

    h, w = img.shape[:2]

    results = model(img, imgsz=IMG_SIZE, conf=CONF_THRESHOLD)
    result = results[0]

    txt_name = os.path.splitext(img_name)[0] + ".txt"
    txt_path = os.path.join(OUTPUT_LABEL_FOLDER, txt_name)

    lines = []

    if result.boxes is not None:
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if conf < CONF_THRESHOLD:
                continue

            if FILTER_CLASS is not None and cls not in FILTER_CLASS:
                continue

            x1, y1, x2, y2 = box.xyxy[0]

            # clamp bbox
            x1 = max(0, min(w, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h, y1))
            y2 = max(0, min(h, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            # YOLO format
            x_center = ((x1 + x2) / 2) / w
            y_center = ((y1 + y2) / 2) / h
            width = (x2 - x1) / w
            height = (y2 - y1) / h

            if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and
                    0 <= width <= 1 and 0 <= height <= 1):
                continue

            lines.append(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    # ===== CHỈ LƯU KHI CÓ NHÃN =====
    if len(lines) > 0:
        # lưu label
        with open(txt_path, "w") as f:
            f.write("\n".join(lines))

        # copy ảnh sang folder mới
        dst_img_path = os.path.join(OUTPUT_IMAGE_FOLDER, img_name)
        shutil.copy(img_path, dst_img_path)

        saved_count += 1
        print(f"✅ Saved: {img_name}")

    else:
        no_obj_count += 1
        print(f"⚠️ No object: {img_name}")

print("===== DONE ALL =====")
print(f"✅ Images saved: {saved_count}")
print(f"⚠️ Images no object: {no_obj_count}")