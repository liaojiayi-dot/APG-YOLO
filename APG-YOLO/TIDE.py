from tidecv import TIDE
from tidecv.datasets import COCO, COCOResult


# json文件
annFile = 'annotations.json'  # 数据集标注json文件路径
resFile = 'runs/val/v11-all/predictions.json'  # yolo系列val保存的json结果文件路径
gt = COCO(annFile)
bbox_results = COCOResult(resFile)
tide = TIDE()
# 注意mode参数，TIDE.BOX是边界框评估，TIDE.MASK是segmentation所使用.
# name参数为字符串，是画图图片标题，以及在控制台评估内容第一行呈现的
tide.evaluate_range(gt, bbox_results, mode=TIDE.BOX, name='Yolov11s+GFPN+PKI+AIFI')
# 打印在控制台中运行的评估
tide.summarize()
# 图像的形式呈现出来
tide.plot()
