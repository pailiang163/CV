"""把文件夹 2 里的原图转成 Ultralytics YOLO depth 训练集。

深度计算与 infer.py 保持一致：DA3Metric-Large 的输出按同一套焦距换算成米。
标注保存为 uint16 PNG，depth_scale=1000（数值 1000 = 1 米，0 表示无效）。
"""

import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.data.utils import load_depth, save_depth_png
from depth_anything_3.api import DepthAnything3


IMAGE_DIR = Path("2")
DATASET_DIR = Path("datasets") / "folder2-depth"
DA3_PATH = "depth-anything/da3metric-large"

# 与 infer.py 相同的相机焦距（已按 1280x720 相对 1920x1080 缩放）
FX = 1186.9277068068 * (1280 / 1920)
FY = 1186.9652075892 * (720 / 1080)
FOCAL = (FX + FY) / 2.0

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VAL_EVERY = 5  # 按文件名排序后，每 5 张抽 1 张做验证，减轻连续帧泄漏
DEPTH_SCALE = 1000


def list_source_images(image_dir: Path) -> list[Path]:
    """只取文件夹根目录下的原图，不包含 output 里的可视化结果。"""
    images = [
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(images, key=lambda path: path.name)


def predict_depth_meter(da3, frame: np.ndarray) -> np.ndarray:
    """复用 infer.py 的米制深度换算，并恢复到原图尺寸。"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with torch.inference_mode():
        prediction = da3.inference([rgb])

    raw_depth = prediction.depth[0]
    if isinstance(raw_depth, torch.Tensor):
        raw_depth = raw_depth.detach().cpu().numpy()
    raw_depth = np.asarray(raw_depth, dtype=np.float32)

    focal_scaled = FOCAL * (raw_depth.shape[1] / frame.shape[1])
    depth_meter = focal_scaled * raw_depth / 300.0
    depth_meter = cv2.resize(
        depth_meter,
        (frame.shape[1], frame.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    return depth_meter


def write_yaml(dataset_dir: Path, train_count: int, val_count: int) -> Path:
    yaml_path = dataset_dir / "folder2-depth.yaml"
    root = dataset_dir.resolve().as_posix()
    yaml_path.write_text(
        "\n".join(
            [
                "# YOLO depth dataset generated from folder 2",
                f"path: {root}",
                "train: images/train",
                "val: images/val",
                "",
                "nc: 1",
                "names:",
                "  0: depth",
                "",
                "channels: 3",
                f"depth_scale: {DEPTH_SCALE}",
                "",
                f"# images: train={train_count}, val={val_count}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    images = list_source_images(IMAGE_DIR)
    if not images:
        raise SystemExit(f"没有找到图片: {IMAGE_DIR.resolve()}")

    for split in ("train", "val"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "depth" / split).mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Images: {len(images)}")
    print("Loading DA3MetricLarge...")
    da3 = DepthAnything3.from_pretrained(DA3_PATH).to(device=device)
    da3.eval()

    train_count = 0
    val_count = 0
    failed = []

    for index, image_path in enumerate(images):
        split = "val" if index % VAL_EVERY == 0 else "train"
        frame = cv2.imread(str(image_path))
        if frame is None:
            failed.append(image_path.name)
            print(f"[{index + 1}/{len(images)}] 无法读取 {image_path.name}")
            continue

        try:
            depth_meter = predict_depth_meter(da3, frame)
            image_out = DATASET_DIR / "images" / split / image_path.name
            depth_out = DATASET_DIR / "depth" / split / f"{image_path.stem}.png"
            shutil.copy2(image_path, image_out)
            save_depth_png(depth_out, depth_meter, scale=DEPTH_SCALE)
        except Exception as exc:
            failed.append(image_path.name)
            print(f"[{index + 1}/{len(images)}] 失败 {image_path.name}: {exc}")
            continue

        if split == "train":
            train_count += 1
        else:
            val_count += 1
        if (index + 1) % 10 == 0 or index + 1 == len(images):
            valid = np.isfinite(depth_meter) & (depth_meter > 0)
            median = float(np.median(depth_meter[valid])) if valid.any() else float("nan")
            print(
                f"[{index + 1}/{len(images)}] {split} {image_path.name} "
                f"depth {depth_meter.shape[1]}x{depth_meter.shape[0]} median={median:.2f}m"
            )

    yaml_path = write_yaml(DATASET_DIR, train_count, val_count)

    sample_depth = next((DATASET_DIR / "depth").rglob("*.png"), None)
    if sample_depth is not None:
        loaded = load_depth(sample_depth, DEPTH_SCALE)
        print(f"抽查 {sample_depth.name}: {loaded.shape}, max={loaded.max():.2f}m")

    print(f"完成: train={train_count}, val={val_count}, failed={len(failed)}")
    print(f"数据集: {DATASET_DIR.resolve()}")
    print(f"配置: {yaml_path.resolve()}")
    if failed:
        print("失败文件:", ", ".join(failed))


if __name__ == "__main__":
    main()
