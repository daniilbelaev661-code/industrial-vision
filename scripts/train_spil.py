from ultralytics import YOLO

def main():
    # Указываем путь к NDJSON файлу
    model = YOLO("yolov8n.pt")
    model.train(data="spill-detectionv1iyolov11.ndjson", epochs=50, imgsz=640, device=0)

if __name__ == "__main__":
    main()