import os
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils import ops
from ultralytics.utils.plotting import colorize_depth

# ===================== 基础配置区 =====================
IMG_FOLDER = r"2"  # 图片文件夹路径
OUTPUT_FOLDER = r"2\output_obs"  # 输出结果保存目录
seg_model_path = r"models\best_pnd_v2.pt"  # yolo11s-seg 训练的分割模型
depth_model_path = "yolo26s-depth.pt"
# 距离阈值配置
MIN_DEPTH = 0.5    # 有效最小测距(米)
MAX_DEPTH = 30.0   # 有效最大测距(米)
SAFE_DIST = 1.5    # 安全距离阈值，小于则触发避障告警
# 深度可视化配置
VIS_VMIN = 0
VIS_VMAX = 30.0
DEPTH_CMAP = "inferno"
DEPTH_MODE = "metric"
# 模型参数
TRAIN_IMGSZ = 640
CONF_THRESH = 0.25
IOU_THRESH = 0.25
# 测距方式："bbox_bottom" 取检测框下边中点；"mask_near" 取掩膜内最近 20% 深度
DIST_MODE = "bbox_bottom"
# 下边中点取 (2r+1)×(2r+1) 邻域深度中位数，3 表示 7×7
BOTTOM_PATCH_RADIUS = 3
NEAR_PERCENT = 20
MIN_VALID_PIXELS = 10
# 功能开关：关闭全局深度热力背景
ENABLE_GLOBAL_DEPTH_BG = False


def instance_masks(res, img_h, img_w):
    """把分割结果的像素掩膜还原到原图尺寸，返回 (N, H, W) 的布尔数组。"""
    if res.masks is None or len(res.masks.data) == 0:
        return np.zeros((0, img_h, img_w), dtype=bool)
    scaled = ops.scale_masks(res.masks.data[None].float(), (img_h, img_w))[0]
    return (scaled > 0.5).cpu().numpy()


def mask_distance(depth_map, mask):
    """在实例像素掩膜内计算最近有效距离，并返回采样点。"""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.nan, None

    depths = depth_map[ys, xs]
    valid = (depths > MIN_DEPTH) & (depths < MAX_DEPTH) & np.isfinite(depths)
    if int(valid.sum()) < MIN_VALID_PIXELS:
        return np.nan, None

    depths = depths[valid]
    xs = xs[valid]
    ys = ys[valid]
    cutoff = np.percentile(depths, NEAR_PERCENT)
    near = depths <= cutoff
    if int(near.sum()) < 3:
        near = np.ones(len(depths), dtype=bool)
    dist = float(np.median(depths[near]))
    point = (int(np.median(xs[near])), int(np.median(ys[near])))
    return dist, point


def bbox_bottom_distance(depth_map, xyxy):
    """取检测框下边中点邻域内有效深度的中位数，并返回该中点。"""
    img_h, img_w = depth_map.shape[:2]
    x1, _, x2, y2 = xyxy
    px = int(np.clip(round((x1 + x2) / 2.0), 0, img_w - 1))
    py = int(np.clip(round(y2) - 1, 0, img_h - 1))

    r = BOTTOM_PATCH_RADIUS
    patch = depth_map[
        max(0, py - r):min(img_h, py + r + 1),
        max(0, px - r):min(img_w, px + r + 1),
    ]
    valid = patch[(patch > MIN_DEPTH) & (patch < MAX_DEPTH) & np.isfinite(patch)]
    if len(valid) < 3:
        return np.nan, (px, py)
    return float(np.median(valid)), (px, py)


def build_class_colors(num_classes):
    """按类别数量在色相上均匀取色，类别增减都不需要改颜色表。"""
    count = max(int(num_classes), 1)
    colors = []
    for index in range(count):
        hue = int(179 * index / count)
        bgr = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
        colors.append(tuple(int(channel) for channel in bgr))
    return tuple(colors)


def class_name_of(names, cls_id):
    """从模型自带的类别表取名称，表里没有该编号时仍能显示。"""
    if isinstance(names, dict):
        if cls_id in names:
            return str(names[cls_id])
        if str(cls_id) in names:
            return str(names[str(cls_id)])
    elif isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
        return str(names[cls_id])
    return f"cls_{cls_id}"


# ===================== 模型加载 =====================
model_seg = YOLO(seg_model_path, task="segment")
model_depth = YOLO(depth_model_path)
cls_names = model_seg.names or {}
class_colors = build_class_colors(len(cls_names))
print(f"模型类别数：{len(cls_names)}")
print(f"模型类别列表：{cls_names}")
# 创建输出文件夹
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
# 支持的图片后缀
img_exts = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG")
# ===================== 遍历文件夹图片 =====================
img_list = [f for f in os.listdir(IMG_FOLDER) if f.endswith(img_exts)]
print(f"共找到 {len(img_list)} 张图片\n")
for img_name in img_list:
    img_path = os.path.join(IMG_FOLDER, img_name)
    print(f"===== 处理图片：{img_name} =====")
    img = cv2.imread(img_path)
    if img is None:
        print(f"图片读取失败，跳过：{img_name}")
        continue
    img_h, img_w = img.shape[:2]
    draw_img = img.copy()
    # ===================== 模型推理 =====================
    res_seg = model_seg(
        img,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
        imgsz=TRAIN_IMGSZ,
        verbose=False
    )[0]
    res_depth = model_depth(
        img,
        task="depth",
        imgsz=TRAIN_IMGSZ,
        verbose=False
    )[0]
    if res_depth.depth is None:
        print(f"{img_name} 深度推理无输出，跳过")
        continue
    # ===================== 深度图预处理 =====================
    depth_raw = np.squeeze(res_depth.depth.data.cpu().numpy())
    depth_map = cv2.resize(
        depth_raw,
        (img_w, img_h),
        interpolation=cv2.INTER_LINEAR
    )
    if ENABLE_GLOBAL_DEPTH_BG:
        full_depth_color = colorize_depth(
            depth_map,
            vmin=VIS_VMIN,
            vmax=VIS_VMAX,
            cmap=DEPTH_CMAP,
            mode=DEPTH_MODE
        )
        draw_img = cv2.addWeighted(draw_img, 0.7, full_depth_color, 0.3, 0)

    # ===================== 全类别分割结果测距 =====================
    masks = instance_masks(res_seg, img_h, img_w)
    if res_seg.boxes is None or len(masks) == 0:
        print("当前图片未分割到目标")
    else:
        overlay = draw_img.copy()
        instances = []
        for index, box in enumerate(res_seg.boxes):
            if index >= len(masks):
                break
            cls_id = int(box.cls[0])
            cls_name = class_name_of(cls_names, cls_id)
            color = class_colors[cls_id % len(class_colors)]
            mask = masks[index]
            xyxy = box.xyxy[0].cpu().numpy()
            if DIST_MODE == "mask_near":
                dist, point = mask_distance(depth_map, mask)
            else:
                dist, point = bbox_bottom_distance(depth_map, xyxy)
            x1, y1, _, y2 = xyxy
            anchor = (
                int(np.clip(round(x1), 0, img_w - 1)),
                int(np.clip(round(y1), 0, img_h - 1)),
                int(np.clip(round(y2), 0, img_h - 1)),
            )
            overlay[mask] = color
            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            instances.append((cls_name, color, contours, dist, point, anchor))
            dist_text = "invalid" if np.isnan(dist) else f"{dist:.2f}m"
            point_text = "none" if point is None else f"({point[0]},{point[1]})"
            print(f"{cls_name}: point={point_text}, dist={dist_text}")
            if not np.isnan(dist) and dist < SAFE_DIST:
                print(f"近距离告警：{cls_name} 距离 {dist:.2f}m")

        draw_img = cv2.addWeighted(overlay, 0.35, draw_img, 0.65, 0)
        for cls_name, color, contours, dist, point, anchor in instances:
            cv2.drawContours(draw_img, contours, -1, color, thickness=2)
            if point is not None:
                cv2.circle(draw_img, point, 4, (0, 0, 255), -1)
            x1, y1, y2 = anchor
            dist_text = "invalid" if np.isnan(dist) else f"{dist:.2f}m"
            text_base_y = y1 - 8
            if text_base_y < 20:
                text_base_y = min(img_h - 5, y2 + 22)
            cv2.putText(
                draw_img,
                f"{cls_name} {dist_text}",
                (x1, text_base_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.55,
                color=color,
                thickness=2
            )
            if not np.isnan(dist) and dist < SAFE_DIST:
                cv2.putText(
                    draw_img,
                    "!DANGER!",
                    (x1, min(img_h - 5, text_base_y + 24)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.6,
                    color=(0, 0, 255),
                    thickness=2
                )

    out_img_path = os.path.join(OUTPUT_FOLDER, img_name)
    cv2.imwrite(out_img_path, draw_img)
    print(f"结果已保存：{out_img_path}\n")
print("===== 全部图片处理完成 =====")
