'''
pip install "git+https://github.com/apple-aiml-research/ml-depth-pro-2"
pip install ultralytics opencv-python huggingface_hub safetensors
'''

import os
import sys
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch

# 本文件与已安装的 depth_pro_2 包同名，先避开脚本目录再导入包。
_SCRIPT_DIR = Path(__file__).resolve().parent
_SAVED_PATH = sys.path[:]
sys.path[:] = [
    entry
    for entry in sys.path
    if Path(entry or ".").resolve() != _SCRIPT_DIR
]
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor

sys.path[:] = _SAVED_PATH

from ultralytics import YOLO
from ultralytics.utils import ops


# ================= 配置 =================

IMAGE_DIR = r"C:\YS_data\4cls\实车测试检出\usa1202树干漏检\original"
OUTPUT_DIR = os.path.join(IMAGE_DIR, "output_depthpro2")
RESULT_DIR = os.path.join(OUTPUT_DIR, "result2")
DEPTH_DIR = os.path.join(OUTPUT_DIR, "depth2")

# 与 yolo_obs_depth.py 相同的分割模型
SEG_MODEL = r"models\best_pnd_v2.pt"
SEG_IMGSZ = 640
YOLO_IOU = 0.25

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_W = 1280
IMG_H = 720

# 相机内参：1280x720
FX = 791.2851378712
FY = 791.3101383928
CX = 639.175677569
CY = 359.208026608

YOLO_CONF = 0.2

# 测距方式："bbox_bottom" 取检测框下边中点；"box_center" 取检测框中间 60% 区域
DIST_MODE = "bbox_bottom"
# 下边中点取 (2r+1)×(2r+1) 邻域深度中位数，3 表示 7×7
BOTTOM_PATCH_RADIUS = 3

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_source_images(image_dir):
    """只取文件夹根目录下的原图，不包含 output 里的可视化结果。"""
    images = [
        name
        for name in os.listdir(image_dir)
        if os.path.isfile(os.path.join(image_dir, name))
        and os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
    ]
    return sorted(images)


def predict_depth(depth_model, transform, rgb):
    with torch.inference_mode():
        depth_result = depth_model.infer(
            transform(rgb),
            f_px=FX
        )
        depth_map = (
            depth_result["depth"]
            .detach()
            .float()
            .cpu()
            .numpy()
        )
    return np.squeeze(depth_map)


def save_depth_visualization(depth_map, output_path):
    valid_depth = depth_map[
        np.isfinite(depth_map) & (depth_map > 0)
    ]
    if len(valid_depth) == 0:
        return

    depth_vis = np.nan_to_num(
        depth_map,
        nan=0.0,
        posinf=0.0
    )
    depth_vis = np.clip(depth_vis, 0, 10)
    depth_vis = (depth_vis / 10 * 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
    cv2.imwrite(output_path, depth_vis)


def instance_masks(res, img_h, img_w):
    """把分割结果的像素掩膜还原到原图尺寸，返回 (N, H, W) 的布尔数组。"""
    if res.masks is None or len(res.masks.data) == 0:
        return np.zeros((0, img_h, img_w), dtype=bool)
    scaled = ops.scale_masks(res.masks.data[None].float(), (img_h, img_w))[0]
    return (scaled > 0.5).cpu().numpy()


def bbox_bottom_depth(depth_map, x1, x2, y2):
    """取检测框下边中点邻域内有效深度的中位数，返回 (深度, 中点)。"""
    h, w = depth_map.shape[:2]
    px = int(np.clip(round((x1 + x2) / 2.0), 0, w - 1))
    py = int(np.clip(y2 - 1, 0, h - 1))

    r = BOTTOM_PATCH_RADIUS
    patch = depth_map[
        max(0, py - r):min(h, py + r + 1),
        max(0, px - r):min(w, px + r + 1),
    ]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if len(valid) < 3:
        return None, (px, py)
    return float(np.median(valid)), (px, py)


def box_center_depth(depth_map, x1, y1, x2, y2):
    """取检测框中间 60% 区域有效深度的中位数，返回 (深度, 框中心)。"""
    bw = x2 - x1
    bh = y2 - y1
    sx1 = x1 + int(bw * 0.2)
    sx2 = x2 - int(bw * 0.2)
    sy1 = y1 + int(bh * 0.2)
    sy2 = y2 - int(bh * 0.2)
    roi = depth_map[sy1:sy2, sx1:sx2]
    point = (int((x1 + x2) / 2), int((y1 + y2) / 2))

    valid = roi[np.isfinite(roi) & (roi > 0)]
    if len(valid) == 0:
        return None, point
    return float(np.median(valid)), point


def annotate_distances(image, depth_map, results):
    output = image.copy()
    overlay = output.copy()
    h, w = image.shape[:2]
    summaries = []
    drawings = []

    for result in results:
        if result.boxes is None:
            continue

        masks = instance_masks(result, h, w)
        for index, box in enumerate(result.boxes):
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            if DIST_MODE == "box_center":
                z, (u, v) = box_center_depth(depth_map, x1, y1, x2, y2)
            else:
                z, (u, v) = bbox_bottom_depth(depth_map, x1, x2, y2)
            if z is None:
                continue

            X = (u - CX) / FX * z
            Y = (v - CY) / FY * z
            Z = z
            distance = float(np.sqrt(X * X + Y * Y + Z * Z))

            class_name = result.names[cls_id]
            label = (
                f"{class_name} "
                f"{conf:.2f} "
                f"Z:{Z:.2f}m "
                f"D:{distance:.2f}m"
            )
            summaries.append(
                f"{class_name}: Z={Z:.3f}m, Distance={distance:.3f}m"
            )

            mask = masks[index] if index < len(masks) else None
            if mask is not None and np.any(mask):
                overlay[mask] = (0, 255, 0)
            drawings.append((x1, y1, x2, y2, u, v, label, mask))

    output = cv2.addWeighted(overlay, 0.35, output, 0.65, 0)
    for x1, y1, x2, y2, u, v, label, mask in drawings:
        if mask is not None and np.any(mask):
            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(output, contours, -1, (0, 255, 0), 2)
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(output, (u, v), 4, (0, 0, 255), -1)
        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    return output, summaries


def process_image(image_path, depth_model, transform, detector):
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取，跳过: {image_path}")
        return False

    h, w = image.shape[:2]
    if (w, h) != (IMG_W, IMG_H):
        print(
            f"尺寸不是 {IMG_W}x{IMG_H}，跳过: "
            f"{os.path.basename(image_path)} ({w}x{h})"
        )
        return False

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    depth_map = predict_depth(depth_model, transform, rgb)

    results = detector.predict(
        source=image,
        conf=YOLO_CONF,
        iou=YOLO_IOU,
        imgsz=SEG_IMGSZ,
        verbose=False
    )
    output, summaries = annotate_distances(image, depth_map, results)
    for line in summaries:
        print(line)
    if not summaries:
        print("未检测到有效目标")

    name = os.path.basename(image_path)
    cv2.imwrite(os.path.join(RESULT_DIR, name), output)
    save_depth_visualization(
        depth_map,
        os.path.join(DEPTH_DIR, name)
    )
    return True


def main():
    images = list_source_images(IMAGE_DIR)
    if not images:
        raise SystemExit(f"没有找到图片: {os.path.abspath(IMAGE_DIR)}")

    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(DEPTH_DIR, exist_ok=True)

    print("Loading DepthPro2...")
    depth_model = DepthPro2.from_pretrained(
        "apple/DepthPro2-S",
        precision=torch.bfloat16
    )
    depth_model = depth_model.to(DEVICE).eval()
    transform = partial(to_normalized_tensor, device=DEVICE)
    print("DepthPro2 loaded")

    detector = YOLO(SEG_MODEL, task="segment")
    print(f"分割模型: {SEG_MODEL}")
    print(f"类别: {detector.names}")

    print(f"Device: {DEVICE}")
    print(f"Images: {len(images)}")
    print(f"Input: {os.path.abspath(IMAGE_DIR)}")
    print(f"Output: {os.path.abspath(OUTPUT_DIR)}")

    success = 0
    failed = 0
    for index, name in enumerate(images, start=1):
        image_path = os.path.join(IMAGE_DIR, name)
        print(f"\n[{index}/{len(images)}] {name}")
        try:
            if process_image(image_path, depth_model, transform, detector):
                success += 1
            else:
                failed += 1
        except Exception as exc:
            failed += 1
            print(f"失败: {name}: {exc}")

    print("\nFinished!")
    print(f"Success: {success}, Failed: {failed}")
    print(f"Result: {os.path.abspath(RESULT_DIR)}")
    print(f"Depth: {os.path.abspath(DEPTH_DIR)}")


if __name__ == "__main__":
    main()
