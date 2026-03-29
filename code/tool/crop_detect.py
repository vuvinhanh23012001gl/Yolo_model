from ultralytics import YOLO
import cv2
import os

# ================= CONFIG =================
MODEL_PATH = r"D:\Disk Code Software\YOLO\runs\detect\train8\weights\best.pt"
IMAGE_FOLDER = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\img"
SAVE_DIR = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\crop"

MAX_IMAGES = 2000          # 0 = all
MAX_CROPS = 400         # 🔥 giới hạn tổng crop
CONF_THRESHOLD = 0.5     # 🔥 lọc confidence
PADDING_SCALE = 0.1      # padding bbox
RESIZE = 224             # resize output (None = giữ nguyên)

# Nếu chỉ muốn lấy 1 số class (vd class 0)
FILTER_CLASS = None      # vd: [0] hoặc None = lấy tất cả

# ==========================================

os.makedirs(SAVE_DIR, exist_ok=True)

# Load model
model = YOLO(MODEL_PATH)

# Lấy danh sách ảnh
image_files = [f for f in os.listdir(IMAGE_FOLDER)
               if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

if MAX_IMAGES > 0:
    image_files = image_files[:MAX_IMAGES]

print(f"Total images: {len(image_files)}")

# ================= PROCESS =================
count = 0
skip_no_obj = 0

for img_name in image_files:
    if count >= MAX_CROPS:
        print("⚠️ Đã đạt MAX_CROPS, dừng!")
        break

    img_path = os.path.join(IMAGE_FOLDER, img_name)

    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ Lỗi đọc ảnh: {img_name}")
        continue

    h, w = img.shape[:2]

    # Predict
    results = model(img, device="cuda")

    has_object = False

    for r in results:
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            continue

        for box in boxes:
            if count >= MAX_CROPS:
                break

            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # ===== filter =====
            if conf < CONF_THRESHOLD:
                continue

            if FILTER_CLASS is not None and cls not in FILTER_CLASS:
                continue

            has_object = True

            # ===== bbox =====
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            bw = x2 - x1
            bh = y2 - y1

            # ===== padding =====
            pad_x = int(bw * PADDING_SCALE)
            pad_y = int(bh * PADDING_SCALE)

            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)

            # ===== crop =====
            crop = img[y1:y2, x1:x2]

            # ===== check lỗi =====
            if crop is None or crop.size == 0:
                continue

            # ===== resize giảm dung lượng =====
            if RESIZE is not None:
                crop = cv2.resize(crop, (RESIZE, RESIZE))

            # ===== đặt tên file =====
            name = os.path.splitext(img_name)[0]
            filename = os.path.join(SAVE_DIR, f"{name}_{count}.jpg")

            # ===== lưu =====
            cv2.imwrite(filename, crop)

            print(f"✅ Saved: {filename}")
            count += 1

    if not has_object:
        skip_no_obj += 1

print("🎯 DONE!")
print(f"Total crop: {count}")
print(f"Images no object: {skip_no_obj}")