from ultralytics import YOLO


def main():
    # 加载预训练的深度模型
    model = YOLO("yolo26n-depth.pt")

    # 在 NYU Depth V2 数据集上训练
    # Windows 下 DataLoader 默认多进程，必须从主模块启动
    model.train(data="datasets/folder2-depth/folder2-depth.yaml", epochs=100, imgsz=640)


if __name__ == "__main__":
    main()
