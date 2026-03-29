from ultralytics import YOLO
import torch
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device đang dùng:", device)

    yaml_path = r"D:\Disk Code Software\YOLO\Yaml_segment\oil.yaml"

    # Load model segmentation (pretrained)
    model = YOLO("yolo11n-seg.pt")
    # Train
    model.train(
        data=yaml_path,
        epochs=400,
        imgsz=640,
        batch=16,
        device=device
    )
# 🔥 BẮT BUỘC trên Windows
if __name__ == "__main__":
    main()