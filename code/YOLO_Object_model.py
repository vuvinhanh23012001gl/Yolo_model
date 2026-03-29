from ultralytics import YOLO
import torch

def main():
    # ================= DEVICE =================
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device đang dùng:", device)

    # ================= PATH =================
    yaml_path = r"D:\Disk Code Software\YOLO\Yaml_obj\oil.yaml"

    # ================= LOAD MODEL =================
    model = YOLO("yolo11n.pt")   # auto download nếu chưa có

    # ================= TRAIN =================
    model.train(
        data=yaml_path,
        epochs=300,
        imgsz=640,
        batch=16,
        device=device,     # dùng biến cho chắc
        workers=2,         # ⚠️ Windows nên để 0–2
        cache=True,        # tăng tốc
        amp=True           # dùng GPU hiệu quả hơn
    )

# 🔥 BẮT BUỘC trên Windows
if __name__ == "__main__":
    main()