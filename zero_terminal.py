import subprocess
import sys


try:
  from ultralytics import YOLO
except ImportError:
  subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
  from ultralytics import YOLO


def main():

  model = YOLO("yolo26n.pt")


  model.train(
      data="VisDrone.yaml",  
      epochs=100,
      imgsz=640,
      batch=16,
      device=0,  
      seed=0,
      project="resultsplots",
      name="yolo26n_run",
  )


  metrics = model.val()
  print(f"mAP50: {metrics.box.map50:.4f}")
  print(f"mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
  main()
