from ultralytics import YOLO

if __name__ == "__main__":
    # Load a pretrained YOLOv8 model
    model = YOLO("best.pt")

    # Perform inference on an image
    results = model(r"data\test\images\8_jpg.rf.517ad97d87ade068a3ebc3e7921a91d6.jpg")

    results[0].show()
    pass