from ultralytics import YOLO
# python -m venv .venv


if __name__ == '__main__':
    DroneTrain = YOLO("yolo26n.pt")
    results = DroneTrain.train(data="VisDrone.yaml", epochs=1, imgsz=640, device=0, fraction=0.05)