import os

IMAGE_FOLDER = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\img"
LABEL_FOLDER = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\detect_obj\auto_obj_labels"

image_exts = [".jpg", ".jpeg", ".png", ".bmp"]

no_label_images = []

for img_name in os.listdir(IMAGE_FOLDER):
    if os.path.splitext(img_name)[1].lower() not in image_exts:
        continue

    base_name = os.path.splitext(img_name)[0]
    txt_path = os.path.join(LABEL_FOLDER, base_name + ".txt")

    # Không có file label
    if not os.path.exists(txt_path):
        no_label_images.append(img_name)
        continue

    # File có nhưng rỗng
    if os.path.getsize(txt_path) == 0:
        no_label_images.append(img_name)

print(f"Tổng ảnh không có nhãn: {len(no_label_images)}")

# In ra danh sách
for img in no_label_images:
    print(img)