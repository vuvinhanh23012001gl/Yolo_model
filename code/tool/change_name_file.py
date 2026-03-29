import os

folder_path = r"C:\Users\vuthi\Desktop\test_tool\dmmmmmmmm\common\common\detect_obj\save_crop"

files = os.listdir(folder_path)

for i, file in enumerate(files):
    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
        old_path = os.path.join(folder_path, file)
        new_name = f"img_{i}.jpg"   # đổi format nếu muốn
        new_path = os.path.join(folder_path, new_name)

        os.rename(old_path, new_path)

print("Done!")