import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('runs/detect/v11s+all/weights/best.pt')
    model.val(data='data/data.yaml',
              split='val',
              imgsz=224,
              batch=64,
              iou=0.5,
              conf=0.01,
              # rect=False,
              save_json=True, # if you need to cal coco metrice
              project='runs/val',
              name='exp',
              workers=4,
              )