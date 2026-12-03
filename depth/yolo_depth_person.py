import os
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import colorize_depth
# ===================== 基础配置区 =====================
IMG_FOLDER = r"2"  # 图片文件夹路径
OUTPUT_FOLDER = r"2\output"  # 输出结果保存目录
det_model_path = "yolo11n.pt"
depth_model_path = "last.pt"
# 距离阈值配置
MIN_DEPTH = 0.5    # 有效最小测距(米)
MAX_DEPTH = 20.0   # 有效最大测距(米)
SAFE_DIST = 1.5    # 安全距离阈值，小于则触发避障告警
# 深度可视化配置
VIS_VMIN = 0
VIS_VMAX = 20.0
DEPTH_CMAP = "inferno"
DEPTH_MODE = "metric"
# 模型参数
TARGET_CLS_NAME = "person"  # 只检测人
TRAIN_IMGSZ = 640
CONF_THRESH = 0.25
IOU_THRESH = 0.25
# 功能开关：关闭全局深度热力背景
ENABLE_GLOBAL_DEPTH_BG = False
# ===================== 模型加载 =====================
model_det = YOLO(det_model_path, task="detect")
model_depth = YOLO(depth_model_path)
cls_names = model_det.names
print(f"✅ 模型类别列表：{cls_names}")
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
        print(f"❌ 图片读取失败，跳过：{img_name}")
        continue
    img_h, img_w = img.shape[:2]
    draw_img = img.copy()
    # ===================== 模型推理 =====================
    # 检测推理
    res_det = model_det(
        img,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
        imgsz=TRAIN_IMGSZ,
        verbose=False
    )[0]
    # 深度推理
    res_depth = model_depth(
        img,
        task="depth",
        imgsz=TRAIN_IMGSZ,
        verbose=False
    )[0]
    if res_depth.depth is None:
        print(f"❌ {img_name} 深度推理无输出，跳过")
        continue
    # ===================== 深度图预处理 =====================
    depth_raw = np.squeeze(res_depth.depth.data.cpu().numpy())
    depth_map = cv2.resize(
        depth_raw,
        (img_w, img_h),
        interpolation=cv2.INTER_LINEAR
    )
    # 可选：叠加全局深度热力背景
    if ENABLE_GLOBAL_DEPTH_BG:
        full_depth_color = colorize_depth(
            depth_map,
            vmin=VIS_VMIN,
            vmax=VIS_VMAX,
            cmap=DEPTH_CMAP,
            mode=DEPTH_MODE
        )
        draw_img = cv2.addWeighted(draw_img, 0.7, full_depth_color, 0.3, 0)
    # ===================== 检测结果渲染 =====================
    if res_det.boxes is not None:
        boxes = res_det.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = cls_names[cls_id]
            if cls_name != TARGET_CLS_NAME:
                continue
            # 归一化坐标转像素坐标
            xn1, yn1, xn2, yn2 = box.xyxyn[0].cpu().numpy()
            x1 = int(round(xn1 * img_w))
            y1 = int(round(yn1 * img_h))
            x2 = int(round(xn2 * img_w))
            y2 = int(round(yn2 * img_h))
            # 坐标防越界
            x1 = np.clip(x1, 0, img_w - 1)
            x2 = np.clip(x2, 0, img_w - 1)
            y1 = np.clip(y1, 0, img_h - 1)
            y2 = np.clip(y2, 0, img_h - 1)

            # ========== 核心：框底边中点 +3×3邻域中位数 ==========
            # 原图底边中点
            cx_o = (x1 + x2) / 2.0
            cy_o = y2
            # 映射到深度图坐标（深度图已经resize到原图尺寸，直接用原图像素）
            cx_d = int(np.clip(round(cx_o), 0, img_w -1))
            cy_d = int(np.clip(round(cy_o), 0, img_h -1))
            win_size = 1
            x1_win = max(0, cx_d - win_size)
            x2_win = min(img_w, cx_d + win_size + 1)
            y1_win = max(0, cy_d - win_size)
            y2_win = min(img_h, cy_d + win_size + 1)
            patch = depth_map[y1_win:y2_win, x1_win:x2_win]
            valid_depth_mask = (patch > MIN_DEPTH) & (patch < MAX_DEPTH)
            valid_depth_vals = patch[valid_depth_mask]

            if len(valid_depth_vals) < 3:
                dist = np.nan
                box_color = [128, 128, 128]
            else:
                dist = np.median(valid_depth_vals)
                single_depth_mat = np.array([[dist]], dtype=np.float32)
                color_result = colorize_depth(
                    single_depth_mat,
                    vmin=VIS_VMIN,
                    vmax=VIS_VMAX,
                    cmap=DEPTH_CMAP,
                    mode=DEPTH_MODE
                )
                box_color = color_result[0, 0].tolist()

            # 绘制框
            cv2.rectangle(draw_img, (x1, y1), (x2, y2), box_color, thickness=2)
            # 绘制底边中点红点
            cv2.circle(draw_img, (int(cx_o), int(cy_o)), 4, (0,0,255), -1)

            label_text = f"{cls_name} {dist:.2f}m"
            text_base_y = y1 - 8
            if text_base_y < 20:
                text_base_y = y2 + 22
            cv2.putText(
                draw_img,
                label_text,
                (x1, text_base_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.55,
                color=box_color,
                thickness=2
            )
            # 近距离告警
            if not np.isnan(dist) and dist < SAFE_DIST:
                warn_text = "!DANGER!"
                warn_y = text_base_y + 24
                print(f"⚠️ 近距离告警：{cls_name} 距离 {dist:.2f}m")
                cv2.putText(
                    draw_img,
                    warn_text,
                    (x1, warn_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.6,
                    color=(0, 0, 255),
                    thickness=2
                )
            print(f"Person: bbox[{x1},{y1},{x2},{y2}], bottom_center=({cx_o:.1f},{cy_o:.1f}), dist={dist:.2f}")
    else:
        print("ℹ️ 当前图片未检测到人")
    # 保存渲染图到output文件夹
    out_img_path = os.path.join(OUTPUT_FOLDER, img_name)
    cv2.imwrite(out_img_path, draw_img)
    print(f"✅ 结果已保存：{out_img_path}\n")
print("===== 全部图片处理完成 =====")
