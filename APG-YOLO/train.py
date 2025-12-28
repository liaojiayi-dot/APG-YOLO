from ultralytics.data.loaders import LOADERS

from ultralytics import YOLO
from ultralytics import RTDETR
import warnings
warnings.filterwarnings('ignore')

"""批量注释ctrl+/,光标改变FN+Insert,在路径中加入cmd可以跳转到命令窗口中"""
if __name__ == '__main__':
    # 直接使用预训练模型创建模型
    # model = YOLO('yolo11s.pt')
    # model.train(**{'cfg':'ultralytics/cfg/exp1.yaml', 'data':'dataset/data.yaml'})

    # 使用yaml配置文件来创建模型,并导入预训练权重.  159
    model = YOLO('ultralytics/cfg/models/Add11/yolo11s-CSPStage-AIFI-Inception.yaml')
    #model = YOLO('yolov8n.pt')
    model.train(data='data/data.yaml', epochs=100, imgsz=224, device=0, batch=64, workers=4, iou=0.7)

    # 模型验证
    # model = YOLO('runs/detect/yolo11s-18000/weights/best.pt')
    # model.val(**{'cfg':'ultralytics/cfg/models/Add11/yolo11s.yaml', 'data':'data/data.yaml'})

    # 模型推理
    # model = YOLO('runs/detect/yolov8n_exp/best.pt')
    # model.predict(source='dataset/images/test', **{'save':True})

    # 模型导出
    # model = YOLO("yolo11m.pt")  # load an official model
    # model.export(format="onnx")


