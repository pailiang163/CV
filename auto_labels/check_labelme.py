#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能标注审核工具 (Label Review Tool)
- 结合 类别整理.xlsx，显示中文名称、合并后大类与详细定义说明
- 颜色系统：不同类别不同颜色，且通过合并后大类（人/动物/可通行/不可通行）明显区分
- 交互功能：点击画面标注立即查看中文名称、详细审核准则，支持图元高亮与双向列表联动
- 审核流程：按 B 键标记不合格，自动移动图片和 JSON 到不合格目录并切到下一张
- 标签编辑：修改标签(E) / 删除标注(Del)，并将【原 JSON+图片】与【修改后 JSON+图片】复制到指定双目录（仅复制，不剪切）
- 新建标注：多边形(N) / 矩形(R) 绘制后选择标签，追加写入 JSON，同样复制原/改双目录
- 视图控制：鼠标滚轮平滑缩放、拖拽平移、双击居中、按空格对比原图
- 数据扫描：默认递归子文件夹（--no-recursive 仅扫当前目录），输出目录保留子目录结构；
  没有 JSON 的图片也会加载（--labeled-only 关闭），首次新建标注时自动生成 labelme 格式 JSON
"""

import argparse
from datetime import datetime
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

# 仅 Linux 下禁用输入法框架（避免 ibus 监听 inotify 导致 No space left on device 报错）
# Windows 下必须保留系统输入法，否则 QLineEdit 无法输入中文
if sys.platform.startswith("linux"):
    os.environ["QT_IM_MODULE"] = "xim"
    os.environ["XMODIFIERS"] = "@im=none"

from PyQt5.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    pyqtSignal,
)
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QImageReader,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSlider,
    QSplitter,
    QStatusBar,
    QStyle,
    QToolBar,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

# 支持的图片格式后缀
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

# 4 个合并后大类的主色调与样式
CATEGORY_GROUP_META = {
    "人": {
        "badge_color": "#E91E63",  # 醒目品红/粉红
        "badge_bg": "#4A1224",
        "default_color": "#FF2A85",
        "desc": "行人整体，不可拆分",
    },
    "动物": {
        "badge_color": "#FFB300",  # 琥珀金黄
        "badge_bg": "#4D3600",
        "default_color": "#FFC107",
        "desc": "各类动物及拟真雕塑",
    },
    "可通行": {
        "badge_color": "#00E676",  # 翡翠绿
        "badge_bg": "#004724",
        "default_color": "#00C853",
        "desc": "草地、落叶、枯草等安全区域",
    },
    "不可通行": {
        "badge_color": "#FF5252",  # 警戒红/珊瑚红
        "badge_bg": "#4D1515",
        "default_color": "#FF7043",
        "desc": "各类硬质障碍物、危险边缘",
    },
    "未分类": {
        "badge_color": "#9E9E9E",
        "badge_bg": "#37474F",
        "default_color": "#B0BEC5",
        "desc": "未知类别",
    },
}

# 精心调配的各类专属色彩方案（明亮、鲜艳、高对比，彻底告别暗沉发黑）
PRESET_COLORS = {
    # 1. 人类 (粉红/紫红系)
    "people": "#FF1493",  # 靓丽深粉红
    # 2. 动物 (暖金黄/亮橙黄系)
    "dw": "#FFB300",  # 亮琥珀金黄
    # 3. 可通行 (统一绿色家族：翠绿、黄绿、薄荷绿、青绿、嫩草绿等)
    "grass": "#00C853",  # 草地: 经典翠绿
    "zc": "#76FF03",  # 杂草: 鲜亮黄绿
    "leaf": "#00E676",  # 落叶: 嫩薄荷绿
    "ok_area": "#00F5D4",  # 可通行区域: 清新碧青绿
    "gs": "#CCFF00",  # 果实: 鲜柠檬酸橙绿
    "wg": "#A7C957",  # 枯草: 明快黄草绿
    # 4. 不可通行 (障碍物：完全避开纯绿色与亮金黄/亮粉，采用明亮鲜艳的高区分度冷暖色)
    # 交通/车辆/移动类
    "vehicle": "#FF5722",  # 车类: 鲜橙红
    "scooter": "#FF7043",  # 滑板车: 珊瑚橙
    "hb": "#FF3D00",  # 平衡车: 炽红
    "road": "#4A90E2",  # 马路铺面: 鲜明钢青蓝
    # 设施/建筑物
    "wall": "#9C27B0",  # 墙面: 鲜明紫
    "fence": "#48CAE4",  # 围栏: 明亮天蓝
    "step": "#7E57C2",  # 台阶: 亮蓝紫
    "pole": "#78909C",  # 立柱/路桩: 亮银蓝灰
    "goaldoor": "#2196F3",  # 足球门: 明亮皇家蓝
    "fireplug": "#FF1744",  # 消防栓: 警示艳红
    "manholecover": "#FF69B4",  # 井盖: 粉色
    "ws": "#FF9100",  # 标识牌: 醒目亮橙
    # 植物/自然硬质障碍 (大幅提亮，避免发黑)
    "trunk": "#B07D62",  # 树干/根: 暖亮红木色
    "branch": "#CD853F",  # 树枝: 秘鲁亮棕
    "mgmb": "#D4A373",  # 木棍/木板: 亮砂木色
    "stone": "#B0BEC5",  # 景观石: 浅明岩石白灰
    "zs": "#E07A5F",  # 砖石水泥: 亮赤陶红
    "ga": "#90E0EF",  # 碎石区: 亮浅冰蓝
    "shrub": "#00A896",  # 灌木: 明亮松石青
    "smc": "#02C39A",  # 树苗丛: 鲜亮海青绿
    "schh": "#F72585",  # 蔬菜花卉: 鲜艳玫红
    "bareland": "#E0A96D",  # 裸土地: 暖明黄土褐
    # 水域/坑洼
    "pool": "#0077B6",  # 水池边缘: 亮海蓝
    "Jsq": "#00B4D8",  # 积水区: 鲜水蓝
    "pit": "#D00000",  # 坑类: 警示鲜赤红
    # 游乐/休闲/小杂物
    "ar": "#B5179E",  # 大型游乐设施: 明洋紫
    "ps": "#7209B7",  # 帐篷/伞: 亮紫罗兰
    "ball": "#FF6D00",  # 球类: 荧光橙
    "tools": "#3A86FF",  # 环卫工具: 电光宝蓝
    "parterre": "#C77DFF",  # 花架/花盆: 浅亮紫
    "tube": "#00B4D8",  # 水管: 亮水青蓝
    "rope": "#FFEA00",  # 绳索: 亮黄
    "bucket": "#0096C7",  # 桶类: 鲜天蓝
    "pc": "#48CAE4",  # 袋类/包类: 亮浅蓝
    "pg": "#90E0EF",  # 瓶罐: 冰爽天青
    "box": "#DDA15E",  # 箱类: 亮牛皮纸金
    "dz": "#E63946",  # 垫子: 鲜亮朱红
    "zy": "#1D3557",  # 桌椅: 亮海蓝
    "dmxzw": "#E2E8F0",  # 地面小杂物: 纯净亮银灰
    "sundries": "#FB8500",  # 移动杂物: 亮金橙
    "lg": "#FF006E",  # 休闲物品: 鲜亮霓虹粉
    "heap": "#8D6E63",  # 堆类: 浅明泥堆色
    "jgzsw": "#06D6A0",  # 景观装饰物: 鲜亮翡翠青
}


def load_category_definitions(xlsx_path):
    """读取 类别整理.xlsx，零外部第三方依赖。

    返回字典:
      {
         label: {
            "label": "people",
            "name": "行人",
            "merged": "人",
            "desc": "定义说明文字..."
         }
      }
    """
    if not os.path.isfile(xlsx_path):
        print(f"提示: 未找到类别表格文件: {xlsx_path}")
        return {}

    cats = {}
    try:
        with zipfile.ZipFile(xlsx_path, "r") as z:
            shared_strings = []
            if "xl/sharedStrings.xml" in z.namelist():
                tree = ET.fromstring(z.read("xl/sharedStrings.xml"))
                ns_main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
                for elem in tree.findall(f"{ns_main}si"):
                    texts = [
                        t.text
                        for t in elem.iter(f"{ns_main}t")
                        if t.text
                    ]
                    shared_strings.append("".join(texts))

            sheet_tree = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
            ns = {"ns": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            rows = []
            for row_elem in sheet_tree.findall(".//ns:row", ns):
                row_cells = {}
                for c in row_elem.findall("ns:c", ns):
                    r_ref = c.get("r", "")
                    col_letters = "".join([ch for ch in r_ref if ch.isalpha()])
                    t = c.get("t")
                    v = c.find("ns:v", ns)
                    val = ""
                    if v is not None and v.text:
                        if t == "s" and int(v.text) < len(shared_strings):
                            val = shared_strings[int(v.text)]
                        else:
                            val = v.text
                    row_cells[col_letters] = val
                rows.append(row_cells)

        for r in rows[1:]:
            tag = r.get("A", "").strip().replace("\u200c", "")
            name = r.get("B", "").strip().replace("\u200c", "")
            merged = r.get("C", "").strip().replace("\u200c", "")
            desc = r.get("D", "").strip().replace("\u200c", "")
            if tag and tag != "标签名称":
                cats[tag] = {
                    "label": tag,
                    "name": name or tag,
                    "merged": merged or "未分类",
                    "desc": desc or "暂无定义说明",
                }
    except Exception as e:
        print(f"解析 Excel 失败 ({e})，尝试 openpyxl/pandas 作为备选...")
        try:
            import openpyxl

            wb = openpyxl.load_workbook(xlsx_path)
            sheet = wb.active
            for row in sheet.iter_rows(values_only=True):
                if not row or not row[0]:
                    continue
                tag = str(row[0]).strip().replace("\u200c", "")
                if tag == "标签名称":
                    continue
                name = str(row[1]).strip().replace("\u200c", "") if len(row) > 1 and row[1] else tag
                merged = str(row[2]).strip().replace("\u200c", "") if len(row) > 2 and row[2] else "未分类"
                desc = str(row[3]).strip().replace("\u200c", "") if len(row) > 3 and row[3] else "暂无定义说明"
                cats[tag] = {
                    "label": tag,
                    "name": name,
                    "merged": merged,
                    "desc": desc,
                }
        except Exception as e2:
            print(f"备选解析失败: {e2}")

    return cats


def get_color_for_category(label, merged_group="未分类"):
    """根据类别及所属大类获取唯一的辨识颜色。"""
    cleaned_label = label.strip().replace("\u200c", "")
    if cleaned_label in PRESET_COLORS:
        return QColor(PRESET_COLORS[cleaned_label])

    # 如果没有预设色彩，根据大类范围生成稳定的区分颜色
    import hashlib

    h_val = int(hashlib.md5(cleaned_label.encode("utf-8")).hexdigest()[:6], 16)
    if merged_group == "可通行":
        # 绿色系区间 (75° - 155°)
        hue = 75 + (h_val % 80)
        return QColor.fromHsl(hue, 200, 130)
    elif merged_group == "人":
        # 洋红/紫红区间 (315° - 345°)
        hue = 315 + (h_val % 30)
        return QColor.fromHsl(hue, 230, 140)
    elif merged_group == "动物":
        # 金黄/暖橙区间 (35° - 55°)
        hue = 35 + (h_val % 20)
        return QColor.fromHsl(hue, 240, 140)
    else:
        # 不可通行 / 障碍物区间 (冷暖色交替，排除绿色和金黄区间)
        hues = [0, 15, 30, 180, 200, 220, 240, 260, 280, 300]
        hue = hues[h_val % len(hues)]
        sat = 180 + (h_val % 60)
        lit = 130 + (h_val % 50)
        return QColor.fromHsl(hue, sat, lit)


class PolygonBadgeLabelItem(QGraphicsItem):
    """胶囊型标注文字徽章：微黑半透明底衬 + 对应类别彩色细边框 + 清晰饱满白字。"""

    def __init__(self, text, badge_color, parent=None):
        super().__init__(parent)
        self.text = text
        self.badge_color = badge_color
        self.font = QFont("sans-serif", 10, QFont.Bold)
        self.setZValue(35)

        fm = QFontMetrics(self.font)
        text_w = (
            fm.horizontalAdvance(text)
            if hasattr(fm, "horizontalAdvance")
            else fm.width(text)
        )
        text_h = fm.height()
        self.pad_x = 6
        self.pad_y = 3
        self.w = text_w + self.pad_x * 2
        self.h = text_h + self.pad_y * 2

    def boundingRect(self):
        return QRectF(-self.w / 2, -self.h / 2, self.w, self.h)

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.boundingRect()

        painter.setBrush(QBrush(QColor(18, 20, 24, 210)))
        painter.setPen(QPen(self.badge_color, 1.2))
        painter.drawRoundedRect(rect, 4, 4)

        painter.setFont(self.font)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(rect, Qt.AlignCenter, self.text)


class InteractivePolygonItem(QGraphicsPolygonItem):
    """支持悬浮高亮、点击联动、小目标智能避让与线框模式的专业图元。"""

    def __init__(self, shape_info, cat_meta, on_selected_cb):
        polygon = QPolygonF([QPointF(x, y) for x, y in shape_info["points"]])
        super().__init__(polygon)

        self.shape_info = shape_info
        self.cat_meta = cat_meta
        self.on_selected_cb = on_selected_cb
        self.is_selected = False
        self.alpha = 0.30
        self.is_wireframe = False
        self.text_display_mode = 0  # 0: 智能避让, 1: 纯净无字, 2: 全部常显

        self.poly_rect = polygon.boundingRect()
        self.is_small_target = (
            self.poly_rect.width() < 60
            or self.poly_rect.height() < 36
            or (self.poly_rect.width() * self.poly_rect.height()) < 2400
        )

        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setZValue(10)

        self.base_color = get_color_for_category(
            shape_info["label"], cat_meta.get("merged", "未分类")
        )
        self.update_style()

        tooltip_txt = (
            f"<b>【{cat_meta.get('merged', '大类')}】 {cat_meta.get('name', shape_info['label'])}</b> "
            f"<code>({shape_info['label']})</code><br>"
            f"<hr style='border: 0; height: 1px; background: #555;'>"
            f"<b>判定准则：</b>{cat_meta.get('desc', '暂无定义说明')}"
        )
        self.setToolTip(tooltip_txt)

        self.text_item = None
        self.init_center_text()

    def init_center_text(self):
        pts = self.shape_info.get("points", [])
        if not pts:
            return

        name_cn = self.cat_meta.get("name", self.shape_info["label"])
        self.text_item = PolygonBadgeLabelItem(name_cn, self.base_color, self)

        if self.is_small_target:
            cx = self.poly_rect.center().x()
            cy = self.poly_rect.top() - 12
        else:
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)

        self.text_item.setPos(cx, cy)
        self.update_text_visibility(self.text_display_mode)

    def set_display_mode(self, mode):
        self.text_display_mode = mode
        self.update_text_visibility(mode)

    def update_text_visibility(self, mode, is_hover=False):
        if not self.text_item:
            return
        if mode == 1:
            self.text_item.setVisible(self.is_selected or is_hover)
        elif mode == 0:
            if self.is_small_target:
                self.text_item.setVisible(self.is_selected or is_hover)
            else:
                self.text_item.setVisible(True)
        else:
            self.text_item.setVisible(True)

    def set_wireframe_mode(self, is_wireframe):
        self.is_wireframe = is_wireframe
        self.update_style()

    def set_polygon_alpha(self, alpha):
        self.alpha = alpha
        self.update_style()

    def set_selected(self, selected):
        self.is_selected = selected
        self.setZValue(30 if selected else 10)
        if self.text_item:
            self.text_item.setZValue(38 if selected else 35)
        self.update_style()
        self.update_text_visibility(self.text_display_mode)

    def update_style(self, hover=False):
        fill_col = QColor(self.base_color)
        if self.is_wireframe:
            fill_col.setAlphaF(0.0)
            pen_width = 2.4 if self.is_selected else 1.8
        elif self.is_selected:
            fill_col.setAlphaF(min(1.0, self.alpha + 0.35))
            pen_width = 3.0
        elif hover:
            fill_col.setAlphaF(min(1.0, self.alpha + 0.2))
            pen_width = 2.2
        else:
            fill_col.setAlphaF(self.alpha)
            pen_width = 1.8

        if self.is_selected:
            pen = QPen(QColor("#FFFFFF"), pen_width, Qt.SolidLine)
        elif hover:
            pen = QPen(self.base_color.lighter(130), pen_width, Qt.SolidLine)
        else:
            pen = QPen(self.base_color, pen_width, Qt.SolidLine)

        self.setBrush(QBrush(fill_col))
        self.setPen(pen)

    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        if self.is_selected:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setBrush(QBrush(QColor("#FFFFFF")))
            painter.setPen(QPen(QColor("#000000"), 1.2))
            poly = self.polygon()
            for i in range(poly.count()):
                painter.drawEllipse(poly.at(i), 3.0, 3.0)

    def hoverEnterEvent(self, event):
        if not self.is_selected:
            self.update_style(hover=True)
        self.update_text_visibility(self.text_display_mode, is_hover=True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        if not self.is_selected:
            self.update_style(hover=False)
        self.update_text_visibility(self.text_display_mode, is_hover=False)
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.on_selected_cb(self)
            event.accept()
        else:
            super().mousePressEvent(event)


class DrawingPreviewItem(QGraphicsItem):
    """新建标注时的实时预览图元：半透明填充 + 顶点圆点，线宽与圆点大小不随缩放变化。"""

    def __init__(self, color):
        super().__init__()
        self.color = QColor(color)
        self.points = []
        self.vertices = []
        self.rect = None
        self.view_scale = 1.0
        self.setZValue(100)

    def set_geometry(self, points, rect, view_scale, vertices=()):
        self.prepareGeometryChange()
        self.points = points
        self.vertices = list(vertices)
        self.rect = rect
        self.view_scale = max(view_scale, 1e-6)
        self.update()

    def boundingRect(self):
        if self.rect is not None:
            r = QRectF(self.rect)
        elif self.points:
            r = QPolygonF(self.points).boundingRect()
        else:
            return QRectF()
        m = 10.0 / self.view_scale
        return r.adjusted(-m, -m, m, m)

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(self.color, 2)
        pen.setCosmetic(True)
        fill = QColor(self.color)
        fill.setAlphaF(0.18)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill))
        if self.rect is not None:
            painter.drawRect(self.rect)
            return
        if len(self.points) >= 2:
            painter.drawPolygon(QPolygonF(self.points))
        r = 4.0 / self.view_scale
        dot_pen = QPen(QColor("#000000"), 1)
        dot_pen.setCosmetic(True)
        painter.setPen(dot_pen)
        for i, p in enumerate(self.vertices):
            # 首点放大并着色，提示可点击首点闭合
            rr = r * 1.6 if i == 0 else r
            painter.setBrush(QBrush(self.color if i == 0 else QColor("#FFFFFF")))
            painter.drawEllipse(p, rr, rr)


class ZoomableGraphicsView(QGraphicsView):
    """支持滚轮平滑缩放、鼠标拖拽平移、双击全图自适应的专业视图控件。

    绘制模式 (draw_mode = "polygon" / "rectangle") 下：
    - 多边形：左键逐点添加，点击首点 / 双击 / Enter 闭合，右键或 Backspace 撤销上一点
    - 矩形：左键按下拖拽松开
    - 中键拖拽平移，滚轮缩放
    """

    CLOSE_DIST_PX = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QBrush(QColor("#18191C")))
        self.setFrameShape(QFrame.NoFrame)
        self._auto_fit_on_resize = True

        self.draw_mode = None
        self.draw_color = QColor("#00E5FF")
        self.on_shape_drawn = None  # 回调 (shape_type, [[x, y], ...])
        self.on_draw_hint = None  # 回调 (提示文本)
        self._draw_points = []
        self._rect_start = None
        self._cursor_pos = None
        self._preview_item = None
        self._pan_last = None

    # ---------------- 绘制模式 ----------------
    def set_draw_mode(self, mode):
        self.cancel_drawing()
        self.draw_mode = mode
        if mode:
            self.setDragMode(QGraphicsView.NoDrag)
            self.viewport().setCursor(Qt.CrossCursor)
            self.setFocus()
        else:
            self.viewport().unsetCursor()
            self.setDragMode(QGraphicsView.ScrollHandDrag)

    def is_drawing(self):
        return bool(self._draw_points) or self._rect_start is not None

    def cancel_drawing(self):
        self._draw_points = []
        self._rect_start = None
        self._cursor_pos = None
        if self._preview_item is not None and self._preview_item.scene() is not None:
            self._preview_item.scene().removeItem(self._preview_item)
        self._preview_item = None

    def undo_last_point(self):
        if self._draw_points:
            self._draw_points.pop()
            self._update_preview()
            self._hint(f"已撤销上一点，剩余 {len(self._draw_points)} 个点")

    def finish_polygon(self):
        if self.draw_mode != "polygon" or not self._draw_points:
            return
        if len(self._draw_points) < 3:
            self._hint("多边形至少需要 3 个点")
            return
        pts = [[round(p.x(), 2), round(p.y(), 2)] for p in self._draw_points]
        self.cancel_drawing()
        if self.on_shape_drawn:
            self.on_shape_drawn("polygon", pts)

    def _hint(self, msg):
        if self.on_draw_hint:
            self.on_draw_hint(msg)

    def _clamp(self, pos):
        r = self.sceneRect()
        return QPointF(
            min(max(pos.x(), r.left()), r.right()),
            min(max(pos.y(), r.top()), r.bottom()),
        )

    def _near_first_point(self, view_pos):
        if len(self._draw_points) < 3:
            return False
        d = self.mapFromScene(self._draw_points[0]) - view_pos
        return abs(d.x()) + abs(d.y()) <= self.CLOSE_DIST_PX

    def _update_preview(self):
        scene = self.scene()
        if scene is None:
            return
        if self._preview_item is None:
            self._preview_item = DrawingPreviewItem(self.draw_color)
            scene.addItem(self._preview_item)
        scale = self.transform().m11()
        if self.draw_mode == "rectangle" and self._rect_start is not None:
            end = self._cursor_pos or self._rect_start
            self._preview_item.set_geometry([], QRectF(self._rect_start, end).normalized(), scale)
        else:
            pts = list(self._draw_points)
            if pts and self._cursor_pos is not None:
                pts.append(self._cursor_pos)
            self._preview_item.set_geometry(pts, None, scale, self._draw_points)

    def mousePressEvent(self, event):
        if not self.draw_mode:
            super().mousePressEvent(event)
            return
        event.accept()
        self.setFocus()
        if event.button() == Qt.MiddleButton:
            self._pan_last = event.pos()
            self.viewport().setCursor(Qt.ClosedHandCursor)
            return
        if self.sceneRect().isEmpty():
            return
        pos = self._clamp(self.mapToScene(event.pos()))
        if event.button() == Qt.LeftButton:
            if self.draw_mode == "rectangle":
                self._rect_start = pos
                self._cursor_pos = pos
            elif self._near_first_point(event.pos()):
                self.finish_polygon()
                return
            else:
                self._draw_points.append(pos)
                self._cursor_pos = pos
            self._update_preview()
        elif event.button() == Qt.RightButton:
            if self.draw_mode == "rectangle":
                self.cancel_drawing()
            else:
                self.undo_last_point()

    def mouseMoveEvent(self, event):
        if not self.draw_mode:
            super().mouseMoveEvent(event)
            return
        if self._pan_last is not None:
            delta = event.pos() - self._pan_last
            self._pan_last = event.pos()
            self._auto_fit_on_resize = False
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            return
        if self.is_drawing():
            self._cursor_pos = self._clamp(self.mapToScene(event.pos()))
            self._update_preview()

    def mouseReleaseEvent(self, event):
        if not self.draw_mode:
            super().mouseReleaseEvent(event)
            return
        event.accept()
        if event.button() == Qt.MiddleButton:
            self._pan_last = None
            self.viewport().setCursor(Qt.CrossCursor)
            return
        if (
            event.button() == Qt.LeftButton
            and self.draw_mode == "rectangle"
            and self._rect_start is not None
        ):
            rect = QRectF(self._rect_start, self._clamp(self.mapToScene(event.pos()))).normalized()
            self.cancel_drawing()
            if rect.width() < 2 or rect.height() < 2:
                self._hint("矩形过小，已忽略")
                return
            pts = [
                [round(rect.left(), 2), round(rect.top(), 2)],
                [round(rect.right(), 2), round(rect.bottom(), 2)],
            ]
            if self.on_shape_drawn:
                self.on_shape_drawn("rectangle", pts)

    def keyPressEvent(self, event):
        if self.draw_mode:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.finish_polygon()
                return
            if event.key() == Qt.Key_Backspace:
                self.undo_last_point()
                return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        self._auto_fit_on_resize = False
        factor = 1.18 if event.angleDelta().y() > 0 else 1.0 / 1.18
        current_scale = self.transform().m11()
        if 0.05 < current_scale * factor < 30.0:
            self.scale(factor, factor)
            if self.is_drawing():
                self._update_preview()

    def mouseDoubleClickEvent(self, event):
        if self.draw_mode:
            event.accept()
            if event.button() == Qt.LeftButton and self.draw_mode == "polygon":
                self.finish_polygon()
            return
        if event.button() == Qt.LeftButton:
            self._auto_fit_on_resize = True
            self.fit_scene()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "_auto_fit_on_resize", True):
            self.fit_scene()

    def fit_scene(self):
        if self.scene() and not self.scene().sceneRect().isEmpty():
            vp_w = self.viewport().width()
            vp_h = self.viewport().height()
            if vp_w < 150 or vp_h < 150:
                from PyQt5.QtCore import QTimer
                QTimer.singleShot(60, self.fit_scene)
                return
            self.resetTransform()
            self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)


class ArrowMarkItem(QGraphicsItem):
    """带序号圆点的红色箭头批注图元，用于在返修弹窗中指出问题标注位置。"""

    def __init__(self, start, end, seq):
        super().__init__()
        self.start = QPointF(start)
        self.end = QPointF(end)
        self.seq = seq
        self.color = QColor("#FF1744")
        self.arrow_len = 16.0
        self.radius = 14.0
        self.setZValue(60)

    def set_seq(self, seq):
        self.seq = seq
        self.update()

    def boundingRect(self):
        x0 = min(self.start.x(), self.end.x())
        x1 = max(self.start.x(), self.end.x())
        y0 = min(self.start.y(), self.end.y())
        y1 = max(self.start.y(), self.end.y())
        return QRectF(x0 - 20, y0 - 20, x1 - x0 + 40, y1 - y0 + 40)

    def paint(self, painter, option, widget=None):
        import math

        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(self.color, 3.2)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawLine(self.start, self.end)

        dx = self.end.x() - self.start.x()
        dy = self.end.y() - self.start.y()
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return
        angle = math.atan2(dy, dx)
        a1 = angle - math.pi / 6
        a2 = angle + math.pi / 6
        p1 = QPointF(
            self.end.x() - self.arrow_len * math.cos(a1),
            self.end.y() - self.arrow_len * math.sin(a1),
        )
        p2 = QPointF(
            self.end.x() - self.arrow_len * math.cos(a2),
            self.end.y() - self.arrow_len * math.sin(a2),
        )
        painter.drawLine(self.end, p1)
        painter.drawLine(self.end, p2)

        painter.setBrush(QBrush(self.color))
        painter.setPen(QPen(QColor("#FFFFFF"), 2))
        r = self.radius
        painter.drawEllipse(self.start, r, r)
        painter.setFont(QFont("sans-serif", 11, QFont.Bold))
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(
            QRectF(self.start.x() - r, self.start.y() - r, r * 2, r * 2),
            Qt.AlignCenter,
            str(self.seq),
        )


class PenStrokeItem(QGraphicsItem):
    """画笔批注图元：自由手绘笔迹 + 起点序号圆，用于返修弹窗中的圈画批注。"""

    def __init__(self, path, color, width, seq):
        super().__init__()
        self.path = QPainterPath(path)
        self.color = QColor(color)
        self.width = float(width)
        self.seq = seq
        self.radius = 12.0
        self.setZValue(50)

    def set_seq(self, seq):
        self.seq = seq
        self.update()

    def boundingRect(self):
        return self.path.boundingRect().adjusted(-20, -20, 20, 20)

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(self.color, self.width)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QBrush(Qt.NoBrush))
        painter.drawPath(self.path)

        pt = self.path.pointAtPercent(0)
        painter.setBrush(QBrush(self.color))
        painter.setPen(QPen(QColor("#FFFFFF"), 2))
        r = self.radius
        painter.drawEllipse(pt, r, r)
        painter.setFont(QFont("sans-serif", 11, QFont.Bold))
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(
            QRectF(pt.x() - r, pt.y() - r, r * 2, r * 2),
            Qt.AlignCenter,
            str(self.seq),
        )


class MarkReasonRow(QFrame):
    """返修弹窗中的一条问题行：序号 + 目标名称 + 原因输入框 + 确认按钮 + 删除按钮。"""

    def __init__(self, seq, title, parent=None):
        super().__init__(parent)
        self.confirmed = False
        self.on_confirm_cb = None

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 3, 6, 3)
        lay.setSpacing(8)

        self.lbl_seq = QLabel(f"#{seq}")
        self.lbl_seq.setFixedWidth(40)
        self.lbl_seq.setStyleSheet(
            "font-weight: bold; color: #FF5252; font-size: 15px;"
        )
        lay.addWidget(self.lbl_seq)

        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet(
            "color: #EEEEEE; font-size: 12px; font-weight: 500;"
        )
        self.lbl_title.setMinimumWidth(230)
        lay.addWidget(self.lbl_title)

        self.edit = QLineEdit()
        self.edit.setPlaceholderText("请输入不合格原因...")
        self.edit.setStyleSheet(
            "QLineEdit { background: #2b2d30; border: 1px solid #4e5157;"
            " border-radius: 4px; padding: 4px 8px; color: #f0f0f0; }"
        )
        lay.addWidget(self.edit, 1)

        self.btn_confirm = QPushButton("确认")
        self.btn_confirm.setFixedWidth(64)
        self.btn_confirm.clicked.connect(self._on_confirm_clicked)
        lay.addWidget(self.btn_confirm)

        self.btn_del = QPushButton("删除")
        self.btn_del.setFixedWidth(56)
        self.btn_del.setToolTip("删除该条标记")
        lay.addWidget(self.btn_del)

    def _on_confirm_clicked(self):
        self.set_confirmed(not self.confirmed)

    def set_confirmed(self, confirmed):
        self.confirmed = confirmed
        self.edit.setReadOnly(confirmed)
        self.btn_confirm.setText("已确认" if confirmed else "确认")
        if confirmed:
            self.setStyleSheet(
                "QFrame#rowConfirmed { background-color: #16351F;"
                " border: 1px solid #00C853; border-radius: 5px; }"
            )
        else:
            self.setStyleSheet("")
        if self.on_confirm_cb:
            self.on_confirm_cb(confirmed)

    def get_confirmed(self):
        return self.confirmed

    def get_reason(self):
        return self.edit.text().strip()

    def get_title(self):
        return self.lbl_title.text()

    def set_seq(self, seq):
        self.lbl_seq.setText(f"#{seq}")


class RejectImageView(ZoomableGraphicsView):
    """返修弹窗专用的图片视图。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self._press_pos = None
        self._press_scene = None
        self.on_click_item_cb = None
        self.on_click_multi_cb = None
        self.on_click_blank_cb = None
        self.pen_mode = False
        self.pen_color = QColor("#FFD600")
        self.pen_width = 4.0
        self._pen_path = None
        self._pen_item = None
        self._pan = None
        self.on_pen_finished_cb = None

    def mousePressEvent(self, event):
        if self.pen_mode and event.button() == Qt.LeftButton:
            sp = self.mapToScene(event.pos())
            self._pen_path = QPainterPath(sp)
            self._pen_item = QGraphicsPathItem(self._pen_path)
            self._pen_item.setPen(
                QPen(self.pen_color, self.pen_width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            )
            self._pen_item.setBrush(QBrush(Qt.NoBrush))
            self._pen_item.setZValue(50)
            self.scene().addItem(self._pen_item)
            event.accept()
            return
        if event.button() == Qt.MiddleButton:
            self._pan = (
                event.pos(),
                self.horizontalScrollBar().value(),
                self.verticalScrollBar().value(),
            )
            event.accept()
            return
        self._press_pos = event.pos()
        self._press_scene = self.mapToScene(event.pos())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pen_path is not None and (event.buttons() & Qt.LeftButton):
            self._pen_path.lineTo(self.mapToScene(event.pos()))
            self._pen_item.setPath(self._pen_path)
            event.accept()
            return
        if self._pan is not None and (event.buttons() & Qt.MiddleButton):
            start_pos, h0, v0 = self._pan
            dx = event.pos().x() - start_pos.x()
            dy = event.pos().y() - start_pos.y()
            self.horizontalScrollBar().setValue(h0 - dx)
            self.verticalScrollBar().setValue(v0 - dy)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pen_path is not None and event.button() == Qt.LeftButton:
            self._pen_path.lineTo(self.mapToScene(event.pos()))
            path = self._pen_path
            self._pen_path = None
            if self._pen_item is not None:
                self.scene().removeItem(self._pen_item)
                self._pen_item = None
            if path.length() >= 6.0 and self.on_pen_finished_cb:
                self.on_pen_finished_cb(path, QColor(self.pen_color), self.pen_width)
            event.accept()
            return
        if self._pan is not None and event.button() == Qt.MiddleButton:
            self._pan = None
            event.accept()
            return
        if event.button() == Qt.LeftButton and self._press_pos is not None:
            if (event.pos() - self._press_pos).manhattanLength() < 8:
                hits = []
                for it in self.items(self._press_pos):
                    if isinstance(it, InteractivePolygonItem):
                        hits.append(it)
                if len(hits) == 1 and self.on_click_item_cb:
                    self.on_click_item_cb(hits[0])
                elif len(hits) > 1 and self.on_click_multi_cb:
                    self.on_click_multi_cb(hits, self._press_scene)
                elif not hits and self.on_click_blank_cb:
                    self.on_click_blank_cb(self._press_scene)
        self._press_pos = None
        super().mouseReleaseEvent(event)


class RejectReviewDialog(QDialog):
    """返修打回弹窗。"""

    def __init__(self, img_path, json_path, cat_definitions, parent=None):
        super().__init__(parent)
        self.img_path = img_path
        self.json_path = json_path
        self.cat_definitions = cat_definitions
        self.marks = []
        self.seq_counter = 0
        self.directions = [
            (1, -1), (1, 1), (-1, 1), (-1, -1),
            (0, -1), (0, 1), (1, 0), (-1, 0),
        ]
        self.img_w = 0
        self.img_h = 0

        self.setWindowTitle(f"返修打回 - {os.path.basename(img_path)}")
        self.resize(1220, 840)
        self.setStyleSheet(
            """
            QDialog { background-color: #1e1f22; }
            QWidget { color: #e0e0e0; font-family: "Microsoft YaHei", sans-serif; font-size: 13px; }
            QPushButton { background-color: #383a3e; border: 1px solid #4e5157;
                          border-radius: 5px; padding: 5px 14px; color: #f0f0f0; }
            QPushButton:hover { background-color: #45474c; border-color: #6c707e; }
            QPushButton:checked { background-color: #3a4d6b; border: 1px solid #6c8bc7;
                                   color: #ffffff; font-weight: bold; }
            QPushButton#btnReject { background-color: #b71c1c; border: 1px solid #e53935;
                                    color: #ffffff; font-weight: bold; }
            QComboBox { background-color: #2b2d30; border: 1px solid #4e5157;
                        border-radius: 4px; padding: 3px 8px; color: #f0f0f0; }
            QComboBox QAbstractItemView { background-color: #2b2d30; border: 1px solid #4e5157;
                                          selection-background-color: #3a4d6b; color: #f0f0f0; }
            QScrollArea { background-color: #232528; border: 1px solid #383a3e; border-radius: 6px; }
            QLabel#hint { color: #FFB300; font-size: 12px; }
            QMenu { background-color: #2b2d30; border: 1px solid #4e5157; padding: 4px; }
            QMenu::item { color: #f0f0f0; padding: 6px 22px; border-radius: 4px; }
            QMenu::item:selected { background-color: #3a4d6b; }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.lbl_hint = QLabel(
            "👆 箭头模式：点击下方图片中的【标注色块】添加箭头并填写原因；"
            "点击【空白处】可自由批注（如漏标）。每点一次出现一条原因输入框，可添加多条。"
        )
        self.lbl_hint.setObjectName("hint")
        root.addWidget(self.lbl_hint)

        tool_row = QHBoxLayout()
        tool_row.setSpacing(8)
        tool_row.addWidget(QLabel("批注工具:"))

        self.tool_mode = "arrow"
        self.btn_tool_arrow = QPushButton("箭头批注")
        self.btn_tool_arrow.setCheckable(True)
        self.btn_tool_arrow.setChecked(True)
        self.btn_tool_arrow.clicked.connect(lambda: self.set_tool_mode("arrow"))
        tool_row.addWidget(self.btn_tool_arrow)

        self.btn_tool_pen = QPushButton("画笔批注")
        self.btn_tool_pen.setCheckable(True)
        self.btn_tool_pen.clicked.connect(lambda: self.set_tool_mode("pen"))
        tool_row.addWidget(self.btn_tool_pen)

        tool_row.addSpacing(12)
        tool_row.addWidget(QLabel("画笔颜色:"))

        self.pen_colors = [
            ("红", "#FF1744"),
            ("黄", "#FFD600"),
            ("绿", "#00E676"),
            ("蓝", "#448AFF"),
            ("白", "#FFFFFF"),
        ]
        self.btn_colors = {}
        for name, col in self.pen_colors:
            b = QPushButton()
            b.setCheckable(True)
            b.setFixedSize(26, 26)
            b.setToolTip(f"画笔颜色：{name}")
            b.setStyleSheet(self._color_btn_style(col, checked=(col == "#FFD600")))
            b.clicked.connect(lambda checked=False, c=col: self.set_pen_color(c))
            tool_row.addWidget(b)
            self.btn_colors[col] = b

        tool_row.addSpacing(12)
        tool_row.addWidget(QLabel("粗细:"))
        self.combo_width = QComboBox()
        self.combo_width.addItems(["细 (2)", "中 (4)", "粗 (8)"])
        self.combo_width.setCurrentIndex(1)
        self.combo_width.currentIndexChanged.connect(self.on_pen_width_changed)
        tool_row.addWidget(self.combo_width)
        tool_row.addStretch(1)
        root.addLayout(tool_row)

        self.reason_scroll = QScrollArea()
        self.reason_scroll.setWidgetResizable(True)
        self.reason_scroll.setMaximumHeight(210)
        self.reason_container = QWidget()
        self.reason_layout = QVBoxLayout(self.reason_container)
        self.reason_layout.setContentsMargins(6, 6, 6, 6)
        self.reason_layout.setSpacing(4)
        self.reason_layout.addStretch()
        self.reason_scroll.setWidget(self.reason_container)
        root.addWidget(self.reason_scroll)

        self.scene = QGraphicsScene(self)
        self.view = RejectImageView(self)
        self.view.setScene(self.scene)
        self.view.on_click_item_cb = self.add_mark_for_polygon
        self.view.on_click_multi_cb = self.choose_from_overlaps
        self.view.on_click_blank_cb = self.add_free_mark
        self.view.on_pen_finished_cb = self.add_pen_mark
        root.addWidget(self.view, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_ok = QPushButton("确认打回并返修")
        self.btn_ok.setObjectName("btnReject")
        self.btn_ok.clicked.connect(self._on_ok_clicked)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_ok)
        root.addLayout(btn_row)

        self.load_content()
        from PyQt5.QtCore import QTimer

        QTimer.singleShot(80, self.view.fit_scene)

    def load_content(self):
        pixmap = QPixmap(self.img_path)
        self.pixmap_item = self.scene.addPixmap(pixmap)
        self.pixmap_item.setZValue(0)
        self.scene.setSceneRect(QRectF(pixmap.rect()))
        self.img_w, self.img_h = pixmap.width(), pixmap.height()

        shapes = []
        try:
            with open(self.json_path, "r", encoding="utf-8") as f:
                shapes = json.load(f).get("shapes", [])
        except Exception:
            shapes = []

        for shape in shapes:
            raw_label = shape.get("label", "unknown").strip().replace("\u200c", "")
            cat_meta = self.cat_definitions.get(
                raw_label,
                {
                    "label": raw_label,
                    "name": raw_label,
                    "merged": "未分类",
                    "desc": "暂无定义说明",
                },
            )
            points = shape.get("points", [])
            if shape.get("shape_type") == "rectangle" and len(points) == 2:
                (x1, y1), (x2, y2) = points
                points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            if len(points) < 3:
                continue
            item = InteractivePolygonItem(
                shape_info={"label": raw_label, "points": points},
                cat_meta=cat_meta,
                on_selected_cb=lambda it: None,
            )
            item.set_polygon_alpha(0.30)
            self.scene.addItem(item)

    def _color_btn_style(self, color, checked=False):
        border = "#FFFFFF" if checked else "#555555"
        return (
            f"background-color: {color}; border: 2px solid {border};"
            " border-radius: 5px;"
        )

    def set_pen_color(self, color):
        self.view.pen_color = QColor(color)
        for col, b in self.btn_colors.items():
            b.setStyleSheet(self._color_btn_style(col, checked=(col == color)))

    def on_pen_width_changed(self, idx):
        self.view.pen_width = [2.0, 4.0, 8.0][max(0, min(idx, 2))]

    def set_tool_mode(self, mode):
        self.tool_mode = mode
        is_pen = mode == "pen"
        self.btn_tool_arrow.setChecked(not is_pen)
        self.btn_tool_pen.setChecked(is_pen)
        self.view.pen_mode = is_pen
        self.view.setDragMode(
            QGraphicsView.NoDrag if is_pen else QGraphicsView.ScrollHandDrag
        )
        if is_pen:
            self.lbl_hint.setText(
                "✏️ 画笔模式：按住鼠标左键在图上圈画批注，松手后自动新增原因输入框；"
                "中键拖拽平移，滚轮缩放，双击画布适配窗口。"
            )
        else:
            self.lbl_hint.setText(
                "👆 箭头模式：点击下方图片中的【标注色块】添加箭头并填写原因；"
                "点击【空白处】可自由批注（如漏标）。每点一次出现一条原因输入框，可添加多条。"
            )

    def add_pen_mark(self, path, color, width):
        self.seq_counter += 1
        seq = self.seq_counter
        stroke = PenStrokeItem(path, color, width, seq)
        self.scene.addItem(stroke)
        title = "画笔批注"
        row = MarkReasonRow(seq, title)
        row.btn_del.clicked.connect(
            lambda checked=False, s=stroke, r=row: self.remove_mark(s, r)
        )
        row.on_confirm_cb = lambda c, r=row: self.on_row_confirm(r, c)
        self.reason_layout.insertWidget(self.reason_layout.count() - 1, row)
        self.marks.append({"seq": seq, "item": None, "arrow": stroke, "row": row})
        self.reason_scroll.ensureWidgetVisible(row)
        self.status_hint("已添加画笔批注，请填写不合格原因")

    def choose_from_overlaps(self, hits, scene_pos):
        marked_items = {m["item"] for m in self.marks if m["item"] is not None}
        menu = QMenu(self)
        menu.setTitle("该位置存在多个重叠标注，请选择要指向的标注：")
        for it in hits:
            label = it.shape_info["label"]
            name = it.cat_meta.get("name", label)
            group = it.cat_meta.get("merged", "未分类")
            already = "（已标记）" if it in marked_items else ""
            act = menu.addAction(f"【{group}】{name} ({label}){already}")
            act.setData(it)
        menu.addSeparator()
        act_cancel = menu.addAction("取消")
        chosen = menu.exec_(
            self.view.viewport().mapToGlobal(self.view.mapFromScene(scene_pos))
        )
        if chosen is None or chosen is act_cancel or chosen.data() is None:
            return
        self.add_mark_for_polygon(chosen.data())

    def add_mark_for_polygon(self, poly_item):
        if any(m["item"] is poly_item for m in self.marks):
            self.status_hint("该标注已添加标记，请直接在上方修改原因")
            return
        label = poly_item.shape_info["label"]
        name = poly_item.cat_meta.get("name", label)
        group = poly_item.cat_meta.get("merged", "未分类")
        title = f"【{group}】{name} ({label})"
        pts = poly_item.shape_info["points"]
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        center = QPointF(cx, cy)
        rect = poly_item.poly_rect
        offset = max(rect.width(), rect.height()) * 0.6 + 90
        start = self.pick_start(center, offset)
        self.add_mark(end=center, start=start, title=title, poly_item=poly_item)

    def add_free_mark(self, scene_pos):
        if not self.scene.sceneRect().contains(scene_pos):
            return
        title = f"自由批注 ({int(scene_pos.x())}, {int(scene_pos.y())})"
        start = self.pick_start(scene_pos, 80)
        self.add_mark(end=scene_pos, start=start, title=title, poly_item=None)

    def add_mark(self, end, start, title, poly_item):
        self.seq_counter += 1
        seq = self.seq_counter
        arrow = ArrowMarkItem(start, end, seq)
        self.scene.addItem(arrow)

        row = MarkReasonRow(seq, title)
        row.btn_del.clicked.connect(
            lambda checked=False, a=arrow, r=row: self.remove_mark(a, r)
        )
        row.on_confirm_cb = lambda c, r=row: self.on_row_confirm(r, c)
        self.reason_layout.insertWidget(self.reason_layout.count() - 1, row)

        self.marks.append({"seq": seq, "item": poly_item, "arrow": arrow, "row": row})
        self.reason_scroll.ensureWidgetVisible(row)

    def on_row_confirm(self, row, confirmed):
        if confirmed and not row.get_reason():
            QMessageBox.warning(self, "提示", "请先填写不合格原因，再点击【确认】")
            row.set_confirmed(False)
            return

    def _on_ok_clicked(self):
        unconfirmed = [m for m in self.marks if not m["row"].get_confirmed()]
        if unconfirmed:
            ret = QMessageBox.question(
                self,
                "存在未确认的问题",
                f"还有 {len(unconfirmed)} 个问题未点击【确认】。\n"
                "是否全部视为确认并归档？\n"
                "选择【否】可返回弹窗继续确认。",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ret != QMessageBox.Yes:
                return
        self.accept()

    def remove_mark(self, arrow, row):
        for i, m in enumerate(self.marks):
            if m["arrow"] is arrow:
                self.marks.pop(i)
                break
        self.scene.removeItem(arrow)
        row.setParent(None)
        row.deleteLater()
        self.renumber()

    def renumber(self):
        for i, m in enumerate(self.marks, 1):
            m["seq"] = i
            m["arrow"].set_seq(i)
            m["row"].set_seq(i)

    def pick_start(self, center, offset):
        margin = 26.0
        for dx, dy in self.directions:
            sx = center.x() + dx * offset
            sy = center.y() + dy * offset
            if margin <= sx <= self.img_w - margin and margin <= sy <= self.img_h - margin:
                return QPointF(sx, sy)
        dx, dy = self.directions[0]
        sx = max(margin, min(self.img_w - margin, center.x() + dx * offset))
        sy = max(margin, min(self.img_h - margin, center.y() + dy * offset))
        return QPointF(sx, sy)

    def status_hint(self, msg):
        if self.parent() and hasattr(self.parent(), "statusBar"):
            self.parent().statusBar().showMessage(msg, 3000)

    def get_marks(self):
        result = []
        for m in self.marks:
            result.append({"title": m["row"].get_title(), "reason": m["row"].get_reason()})
        return result

    def save_markup(self, save_path):
        if not self.marks:
            return None
        if self.img_w <= 0 or self.img_h <= 0:
            return None

        body = QImage(self.img_w, self.img_h, QImage.Format_ARGB32)
        body.fill(QColor("#18191C"))
        painter = QPainter(body)
        painter.setRenderHint(QPainter.Antialiasing)
        self.scene.render(painter)
        painter.end()

        lines = []
        for mm in self.marks:
            reason = mm["row"].get_reason()
            if not reason:
                reason = "(未填写原因)"
            lines.append((mm["seq"], f"{mm['row'].get_title()}: {reason}"))

        header_font = QFont("Microsoft YaHei", 12, QFont.Bold)
        fm = QFontMetrics(header_font)
        line_h = 26
        pad_x = 12
        pad_y = 6
        header_h = pad_y * 2 + line_h * len(lines)
        total_w = self.img_w
        total_h = header_h + self.img_h

        out = QImage(total_w, total_h, QImage.Format_ARGB32)
        out.fill(QColor("#2B2D30"))
        p = QPainter(out)
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(header_font)

        y = pad_y
        for seq, text in lines:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#FF1744"))
            p.drawRoundedRect(pad_x, y + 2, 30, 22, 4, 4)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(QRectF(pad_x, y + 2, 30, 22), Qt.AlignCenter, f"#{seq}")
            avail = total_w - pad_x * 2 - 38
            elided = fm.elidedText(text, Qt.ElideRight, avail)
            p.drawText(pad_x + 38, y + 20, elided)
            p.setPen(QPen(QColor("#3C3F41"), 1))
            p.drawLine(pad_x, y + line_h - 1, total_w - pad_x, y + line_h - 1)
            y += line_h

        p.fillRect(0, header_h, total_w, self.img_h, QColor("#18191C"))
        p.drawImage(0, header_h, body)
        p.end()

        ok = out.save(save_path)
        return save_path if ok else None


class LabelPickerDialog(QDialog):
    """带搜索框的标签选择弹窗。"""

    def __init__(self, display, tags, current_row=0, parent=None, title="修改标签"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(460, 560)
        self._display = display
        self._tags = tags
        self._current_tag = tags[current_row] if 0 <= current_row < len(tags) else None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        lay.addWidget(QLabel(f"{title}：搜索并选择标签（支持中文名 / 代号 / 大类）："))

        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("输入关键字，如：杂草、zc、可通行 ...")
        self.edit_search.setClearButtonEnabled(True)
        self.edit_search.textChanged.connect(self._apply_filter)
        self.edit_search.returnPressed.connect(self._accept_current)
        lay.addWidget(self.edit_search)

        self.list_widget = QListWidget()
        self.list_widget.itemDoubleClicked.connect(lambda _it: self._accept_current())
        lay.addWidget(self.list_widget, 1)

        self.lbl_count = QLabel("")
        self.lbl_count.setStyleSheet("color: #888888; font-size: 12px;")
        lay.addWidget(self.lbl_count)

        row = QHBoxLayout()
        row.addStretch()
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        self.btn_ok = QPushButton("确定")
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self._accept_current)
        row.addWidget(btn_cancel)
        row.addWidget(self.btn_ok)
        lay.addLayout(row)

        self.setStyleSheet(
            """
            QDialog { background-color: #1e1f22; }
            QWidget { color: #e0e0e0; font-size: 13px; }
            QLineEdit { background: #2b2d30; border: 1px solid #4e5157;
                        border-radius: 4px; padding: 5px 8px; color: #f0f0f0; }
            QListWidget { background-color: #232528; border: 1px solid #383a3e;
                          border-radius: 6px; padding: 4px; }
            QListWidget::item { padding: 6px 8px; border-radius: 4px; }
            QListWidget::item:hover { background-color: #313438; }
            QListWidget::item:selected { background-color: #3a4d6b; }
            QPushButton { background-color: #383a3e; border: 1px solid #4e5157;
                          border-radius: 5px; padding: 5px 16px; color: #f0f0f0; }
            QPushButton:hover { background-color: #45474c; }
            """
        )

        self._apply_filter("")
        for r in range(self.list_widget.count()):
            if self.list_widget.item(r).data(Qt.UserRole) == self._current_tag:
                self.list_widget.setCurrentRow(r)
                break
        self.edit_search.setFocus()

    def _apply_filter(self, text):
        kw = text.strip().lower()
        self.list_widget.clear()
        for disp, tag in zip(self._display, self._tags):
            if kw and kw not in disp.lower() and kw not in tag.lower():
                continue
            it = QListWidgetItem(disp)
            it.setData(Qt.UserRole, tag)
            self.list_widget.addItem(it)
        if self.list_widget.count():
            self.list_widget.setCurrentRow(0)
        self.lbl_count.setText(f"匹配 {self.list_widget.count()} / {len(self._tags)} 项")

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Up, Qt.Key_Down) and self.list_widget.count():
            cur = self.list_widget.currentRow()
            step = -1 if event.key() == Qt.Key_Up else 1
            self.list_widget.setCurrentRow(
                max(0, min(self.list_widget.count() - 1, cur + step))
            )
            event.accept()
            return
        super().keyPressEvent(event)

    def _accept_current(self):
        if self.list_widget.currentItem() is not None:
            self.accept()

    def selected_tag(self):
        it = self.list_widget.currentItem()
        return it.data(Qt.UserRole) if it else None


class ReviewLabelWindow(QMainWindow):
    """标注审核主窗口。"""

    def showEvent(self, event):
        super().showEvent(event)
        from PyQt5.QtCore import QTimer
        QTimer.singleShot(60, self.view.fit_scene)

    def __init__(
        self,
        data_dir,
        excel_path,
        reject_dir=None,
        orig_copy_dir=None,
        mod_copy_dir=None,
        start_idx=0,
        recursive=True,
        include_unlabeled=True,
    ):
        super().__init__()
        self.data_dir = os.path.abspath(data_dir)
        self.excel_path = (
            os.path.abspath(excel_path)
            if excel_path
            else os.path.join(self.data_dir, "类别整理.xlsx")
        )
        if not os.path.isfile(self.excel_path):
            alt_excel = os.path.join(os.path.dirname(self.data_dir), "类别整理.xlsx")
            if os.path.isfile(alt_excel):
                self.excel_path = alt_excel

        if reject_dir:
            self.reject_dir = os.path.abspath(reject_dir)
        else:
            self.reject_dir = os.path.abspath(self.data_dir.rstrip("/\\") + "_rejected")

        # 新增：标签修改/删除时的双目录复制路径（仅复制，不剪切）
        # 1. orig_copy_dir: 存放修改/删除前的源文件 JSON 与对应图片
        # 2. mod_copy_dir:  存放修改/删除后的 JSON 与对应图片
        base_trimmed = self.data_dir.rstrip("/\\")
        self.orig_copy_dir = (
            os.path.abspath(orig_copy_dir)
            if orig_copy_dir
            else os.path.abspath(base_trimmed + "_orig_copy")
        )
        self.mod_copy_dir = (
            os.path.abspath(mod_copy_dir)
            if mod_copy_dir
            else os.path.abspath(base_trimmed + "_modified_copy")
        )
        # 记录已备份过“原始版本”的 JSON 绝对路径，避免同文件多次修改时覆盖最初的原始版本
        self._backed_up_orig_jsons = set()
        self.last_draw_label = None

        self.cat_definitions = load_category_definitions(self.excel_path)
        print(f"已加载类别定义: {len(self.cat_definitions)} 个类别")
        print(f"修改前备份目录(复制): {self.orig_copy_dir}")
        print(f"修改后输出目录(复制): {self.mod_copy_dir}")

        self.pairs = self.scan_dataset(
            self.data_dir, recursive=recursive, include_unlabeled=include_unlabeled
        )
        sub_dirs = {os.path.dirname(jf) for jf, _ in self.pairs}
        unlabeled = sum(1 for jf, _ in self.pairs if not os.path.isfile(jf))
        print(
            f"扫描完成({'递归' if recursive else '仅当前目录'}): "
            f"{len(self.pairs)} 张图片（其中未标注无 JSON: {unlabeled} 张），分布于 {len(sub_dirs)} 个文件夹"
        )
        self.current_idx = max(0, min(start_idx, len(self.pairs) - 1)) if self.pairs else 0
        self.rejected_count = 0
        self.rejected_history = []
        self.current_items = []
        self.selected_item = None
        self.text_mode = 0
        self.is_wireframe = False
        self.show_overlay = True
        self.polygon_alpha = 0.30
        self.filter_labels = {"trunk","zc","smc","shrub","schh"}  # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        # 当需要同时看 N 个标签时候只需要在此集合中添加或更改即可！！！！！！
        self.filter_enabled = True

        self.log_file_path = os.path.join(self.data_dir, "review_custom_log.txt")
        self.last_log_timestamp = "尚未填写"
        self._log_dirty = False

        self.init_ui()
        self.load_custom_log()
        self.load_current_image()

    def _format_filter_labels(self):
        """将当前配置的 N 个过滤标签格式化为显示字符串。"""
        cleaned = sorted(
            {lbl.strip().replace("\u200c", "") for lbl in self.filter_labels if lbl and lbl.strip()}
        )
        return ", ".join(cleaned) if cleaned else "未指定标签"

    def scan_dataset(self, folder, recursive=True, include_unlabeled=True):
        """以图片为准收集 (JSON 路径, 图像路径)。

        recursive=True 时递归所有子文件夹；include_unlabeled=True 时没有 JSON 的图片也加入，
        其 JSON 路径为图片同名 .json（尚不存在，首次新建标注时创建）。
        """
        if not os.path.isdir(folder):
            return []

        # 输出目录若位于数据目录内部，不能被当成待审核数据再扫进来
        skip_dirs = {
            os.path.normcase(os.path.abspath(d))
            for d in (self.reject_dir, self.orig_copy_dir, self.mod_copy_dir)
        }

        pairs = []
        for root, dirs, files in os.walk(folder):
            dirs[:] = sorted(
                d
                for d in dirs
                if os.path.normcase(os.path.abspath(os.path.join(root, d))) not in skip_dirs
            )
            # 用目录内文件名表匹配，避免在网络盘上逐个 isfile 探测
            json_by_stem = {}
            imgs_by_stem = {}
            for f in files:
                stem, ext = os.path.splitext(f)
                ext = ext.lower()
                if ext == ".json":
                    json_by_stem[stem.lower()] = f
                elif ext in IMAGE_EXTS:
                    imgs_by_stem.setdefault(stem.lower(), []).append(f)
            for key in sorted(imgs_by_stem):
                # 同名多格式图片时按 IMAGE_EXTS 顺序只取一张
                img_name = min(
                    imgs_by_stem[key], key=lambda n: IMAGE_EXTS.index(os.path.splitext(n)[1].lower())
                )
                json_name = json_by_stem.get(key)
                if json_name is None:
                    if not include_unlabeled:
                        continue
                    json_name = os.path.splitext(img_name)[0] + ".json"
                pairs.append((os.path.join(root, json_name), os.path.join(root, img_name)))
            if not recursive:
                break
        return pairs

    def _rel_dir(self, path):
        """返回文件所在目录相对数据根目录的子路径，位于根目录时返回空串。"""
        rel = os.path.relpath(os.path.dirname(os.path.abspath(path)), self.data_dir)
        return "" if rel in (".", "") or rel.startswith("..") else rel

    def _display_name(self, path):
        """界面显示用名称：子文件夹中的图片显示相对路径，便于区分同名文件。"""
        return os.path.join(self._rel_dir(path), os.path.basename(path))

    def init_ui(self):
        self.setWindowTitle("智能标注审核工具 - Pro")
        self.resize(1600, 960)
        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #1e1f22;
            }
            QWidget {
                color: #e0e0e0;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
                font-size: 13px;
            }
            QToolBar {
                background-color: #2b2d30;
                border-bottom: 1px solid #3c3f41;
                spacing: 8px;
                padding: 4px 10px;
            }
            QPushButton {
                background-color: #383a3e;
                border: 1px solid #4e5157;
                border-radius: 5px;
                padding: 5px 14px;
                color: #f0f0f0;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #45474c;
                border-color: #6c707e;
            }
            QPushButton:pressed {
                background-color: #2e3034;
            }
            QPushButton#btnReject {
                background-color: #b71c1c;
                border: 1px solid #e53935;
                color: #ffffff;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton#btnReject:hover {
                background-color: #d32f2f;
                border-color: #ff5252;
            }
            QFrame#card {
                background-color: #2b2d30;
                border: 1px solid #3c3f41;
                border-radius: 8px;
            }
            QListWidget {
                background-color: #232528;
                border: 1px solid #383a3e;
                border-radius: 6px;
                padding: 4px;
            }
            QListWidget::item {
                padding: 6px 8px;
                border-radius: 4px;
                margin-bottom: 2px;
            }
            QListWidget::item:hover {
                background-color: #313438;
            }
            QListWidget::item:selected {
                background-color: #3a4d6b;
                border: 1px solid #4a88c7;
            }
            QSlider::groove:horizontal {
                height: 4px;
                background: #4e5157;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #3574f0;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #ffffff;
                width: 14px;
                margin-top: -5px;
                margin-bottom: -5px;
                border-radius: 7px;
            }
            QStatusBar {
                background-color: #1e1f22;
                border-top: 1px solid #3c3f41;
                color: #999999;
                font-size: 12px;
            }
            """
        )

        self.toolbar = QToolBar("MainToolbar")
        self.toolbar.setMovable(False)
        self.addToolBar(self.toolbar)

        self.btn_prev = QPushButton("◀ 上一张 (A)")
        self.btn_prev.clicked.connect(self.go_prev)
        self.toolbar.addWidget(self.btn_prev)

        self.btn_next = QPushButton("下一张 (D) ▶")
        self.btn_next.clicked.connect(self.go_next)
        self.toolbar.addWidget(self.btn_next)

        self.toolbar.addSeparator()
        lbl_jump = QLabel(" 进度:")
        self.toolbar.addWidget(lbl_jump)

        self.edit_idx = QLineEdit()
        self.edit_idx.setFixedWidth(50)
        self.edit_idx.setAlignment(Qt.AlignCenter)
        self.edit_idx.returnPressed.connect(self.jump_to_index)
        self.toolbar.addWidget(self.edit_idx)

        self.lbl_total = QLabel("/ 0 ")
        self.lbl_total.setStyleSheet("color: #aaaaaa; margin-right: 10px;")
        self.toolbar.addWidget(self.lbl_total)

        self.toolbar.addSeparator()
        self.btn_reject = QPushButton("✖ 标记为不合格 (B)")
        self.btn_reject.setObjectName("btnReject")
        self.btn_reject.clicked.connect(self.mark_as_rejected)
        self.toolbar.addWidget(self.btn_reject)

        self.btn_undo = QPushButton("↩ 撤销 (Ctrl+Z)")
        self.btn_undo.clicked.connect(self.undo_reject)
        self.toolbar.addWidget(self.btn_undo)

        self.toolbar.addSeparator()
        self.btn_fit = QPushButton("适应窗口 (F)")
        self.btn_fit.clicked.connect(self.fit_view)
        self.toolbar.addWidget(self.btn_fit)

        self.btn_toggle_overlay = QPushButton("显示标注 (空格)")
        self.btn_toggle_overlay.setCheckable(True)
        self.btn_toggle_overlay.setChecked(True)
        self.btn_toggle_overlay.clicked.connect(self.toggle_overlay)
        self.toolbar.addWidget(self.btn_toggle_overlay)

        self.btn_wireframe = QPushButton("纯线框 (W)")
        self.btn_wireframe.setCheckable(True)
        self.btn_wireframe.setChecked(False)
        self.btn_wireframe.clicked.connect(self.toggle_wireframe)
        self.toolbar.addWidget(self.btn_wireframe)

        lbl_alpha = QLabel(" 透明度:")
        lbl_alpha.setStyleSheet("color: #888888; margin-left: 8px;")
        self.toolbar.addWidget(lbl_alpha)
        self.slider_alpha = QSlider(Qt.Horizontal)
        self.slider_alpha.setRange(5, 90)
        self.slider_alpha.setValue(int(self.polygon_alpha * 100))
        self.slider_alpha.setFixedWidth(80)
        self.slider_alpha.valueChanged.connect(self.on_alpha_changed)
        self.toolbar.addWidget(self.slider_alpha)

        self.btn_toggle_text = QPushButton("标签: 智能避让 (T)")
        self.btn_toggle_text.clicked.connect(self.toggle_label_text)
        self.toolbar.addWidget(self.btn_toggle_text)

        self.btn_filter = QPushButton(f"仅显示 {self._format_filter_labels()} (M)")
        self.btn_filter.setCheckable(True)
        self.btn_filter.setChecked(self.filter_enabled)
        self.btn_filter.clicked.connect(self.toggle_filter)
        self.toolbar.addWidget(self.btn_filter)

        self.toolbar.addSeparator()
        self.btn_edit_label = QPushButton("✎ 修改标签 (E)")
        self.btn_edit_label.clicked.connect(self.edit_selected_label)
        self.toolbar.addWidget(self.btn_edit_label)

        self.btn_delete_shape = QPushButton("🗑 删除标注 (Del)")
        self.btn_delete_shape.clicked.connect(self.delete_selected_shape)
        self.toolbar.addWidget(self.btn_delete_shape)

        self.btn_draw_polygon = QPushButton("⬠ 多边形标注 (N)")
        self.btn_draw_polygon.setCheckable(True)
        self.btn_draw_polygon.clicked.connect(lambda: self.toggle_draw_mode("polygon"))
        self.toolbar.addWidget(self.btn_draw_polygon)

        self.btn_draw_rect = QPushButton("▭ 矩形标注 (R)")
        self.btn_draw_rect.setCheckable(True)
        self.btn_draw_rect.clicked.connect(lambda: self.toggle_draw_mode("rectangle"))
        self.toolbar.addWidget(self.btn_draw_rect)

        self.btn_toggle_log = QPushButton("日志 (Ctrl+L)")
        self.btn_toggle_log.setCheckable(True)
        self.btn_toggle_log.setChecked(True)
        self.btn_toggle_log.clicked.connect(self.toggle_log_panel)
        self.toolbar.addWidget(self.btn_toggle_log)

        root_container = QWidget()
        root_layout = QVBoxLayout(root_container)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        main_splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(main_splitter, 1)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        self.header_bar = QFrame()
        self.header_bar.setStyleSheet(
            """
            QFrame {
                background-color: #25282c;
                border-bottom: 2px solid #383b40;
                padding: 3px 12px;
            }
            """
        )
        header_layout = QHBoxLayout(self.header_bar)
        header_layout.setContentsMargins(10, 6, 10, 6)
        header_layout.setSpacing(12)

        self.lbl_top_filename = QLabel("📄 图像: -")
        self.lbl_top_filename.setStyleSheet(
            "font-size: 15px; font-weight: bold; color: #58a6ff;"
        )
        self.lbl_top_filename.setTextInteractionFlags(Qt.TextSelectableByMouse)
        header_layout.addWidget(self.lbl_top_filename)

        self.lbl_top_meta = QLabel("尺寸: - | 标注数: 0")
        self.lbl_top_meta.setStyleSheet(
            "color: #aaaaaa; font-size: 13px; font-weight: 500;"
        )
        header_layout.addWidget(self.lbl_top_meta)

        self.btn_copy_name = QPushButton("复制文件名")
        self.btn_copy_name.setFixedWidth(85)
        self.btn_copy_name.setStyleSheet(
            "padding: 2px 8px; font-size: 11px; font-weight: normal; background-color: #2f3237;"
        )
        self.btn_copy_name.clicked.connect(self.copy_current_filename)
        header_layout.addWidget(self.btn_copy_name)

        header_layout.addStretch()
        left_layout.addWidget(self.header_bar)

        self.scene = QGraphicsScene(self)
        self.view = ZoomableGraphicsView(self)
        self.view.setScene(self.scene)
        self.view.on_shape_drawn = self.add_new_shape
        self.view.on_draw_hint = lambda msg: self.status_bar.showMessage(msg, 3000)
        left_layout.addWidget(self.view)

        main_splitter.addWidget(left_panel)

        right_panel = QWidget()
        right_panel.setFixedWidth(390)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 10, 12, 10)
        right_layout.setSpacing(10)

        self.card_info = QFrame()
        self.card_info.setObjectName("card")
        card_layout = QVBoxLayout(self.card_info)
        card_layout.setContentsMargins(14, 12, 14, 12)
        card_layout.setSpacing(8)

        header_layout = QHBoxLayout()
        header_layout.setSpacing(8)
        self.lbl_badge = QLabel("大类")
        self.lbl_badge.setStyleSheet(
            "background-color: #37474F; color: #FFF; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: bold;"
        )
        self.lbl_badge.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(self.lbl_badge)

        self.lbl_cat_name = QLabel("未选中标注")
        self.lbl_cat_name.setStyleSheet("font-size: 17px; font-weight: bold; color: #FFFFFF;")
        header_layout.addWidget(self.lbl_cat_name)
        header_layout.addStretch()
        card_layout.addLayout(header_layout)

        self.lbl_cat_tag = QLabel("点击画面中的标注可查看详细判定准则")
        self.lbl_cat_tag.setStyleSheet("color: #888888; font-size: 12px; font-family: monospace;")
        card_layout.addWidget(self.lbl_cat_tag)

        self.scroll_desc = QScrollArea()
        self.scroll_desc.setWidgetResizable(True)
        self.scroll_desc.setFixedHeight(120)
        self.scroll_desc.setStyleSheet(
            "background-color: #212225; border: 1px solid #33363b; border-radius: 6px;"
        )
        self.lbl_desc_content = QLabel("请在画面上点击任意标注多边形，此处将完整展示《类别整理》中的中文定义、判定标准与特例规则。")
        self.lbl_desc_content.setWordWrap(True)
        self.lbl_desc_content.setStyleSheet("padding: 8px; color: #CCCCCC; line-height: 140%;")
        self.scroll_desc.setWidget(self.lbl_desc_content)
        card_layout.addWidget(self.scroll_desc)

        right_layout.addWidget(self.card_info)

        lbl_list_title = QLabel("当前图片标注清单:")
        lbl_list_title.setStyleSheet("font-weight: bold; color: #AAAAAA; font-size: 12px; margin-top: 4px;")
        right_layout.addWidget(lbl_list_title)

        self.list_shapes = QListWidget()
        self.list_shapes.itemClicked.connect(self.on_shape_item_clicked)
        right_layout.addWidget(self.list_shapes)

        self.card_stat = QFrame()
        self.card_stat.setObjectName("card")
        stat_layout = QVBoxLayout(self.card_stat)
        stat_layout.setContentsMargins(12, 10, 12, 10)
        stat_layout.setSpacing(6)

        self.lbl_filename = QLabel("文件名: -")
        self.lbl_filename.setStyleSheet("color: #BBBBBB; font-size: 11px;")
        self.lbl_filename.setWordWrap(True)
        stat_layout.addWidget(self.lbl_filename)

        self.lbl_stat = QLabel("标注数量: 0")
        self.lbl_stat.setStyleSheet("color: #AAAAAA; font-size: 12px;")
        stat_layout.addWidget(self.lbl_stat)

        self.lbl_rejected_stat = QLabel("本次已移入不合格: 0 张")
        self.lbl_rejected_stat.setStyleSheet("color: #FF5252; font-weight: bold; font-size: 12px;")
        stat_layout.addWidget(self.lbl_rejected_stat)

        right_layout.addWidget(self.card_stat)
        main_splitter.addWidget(right_panel)
        main_splitter.setStretchFactor(0, 1)

        self.log_panel = QFrame()
        self.log_panel.setStyleSheet(
            """
            QFrame {
                background-color: #25282c;
                border-top: 2px solid #3c3f41;
            }
            """
        )
        log_layout = QVBoxLayout(self.log_panel)
        log_layout.setContentsMargins(12, 6, 12, 8)
        log_layout.setSpacing(5)

        log_header = QHBoxLayout()
        log_header.setSpacing(10)

        lbl_log_title = QLabel("📝 个人审核日志")
        lbl_log_title.setStyleSheet(
            "font-weight: bold; color: #58a6ff; font-size: 13px; border: none;"
        )
        log_header.addWidget(lbl_log_title)

        self.lbl_log_time = QLabel(f"最后填写时间: {self.last_log_timestamp}")
        self.lbl_log_time.setStyleSheet(
            "color: #00E676; font-size: 12px; font-family: monospace; border: none;"
        )
        log_header.addWidget(self.lbl_log_time)

        log_header.addStretch()

        self.btn_insert_log_img = QPushButton("插入当前图片名")
        self.btn_insert_log_img.setFocusPolicy(Qt.NoFocus)
        self.btn_insert_log_img.setStyleSheet(
            "padding: 2px 10px; font-size: 12px; background-color: #2f3237;"
        )
        self.btn_insert_log_img.clicked.connect(self.insert_current_image_to_log)
        log_header.addWidget(self.btn_insert_log_img)

        log_layout.addLayout(log_header)

        self.edit_log = QPlainTextEdit()
        self.edit_log.setPlaceholderText(
            "在此自由书写审核日志（每次输入自动更新时间戳，退出软件时自动保存）..."
        )
        self.edit_log.setFixedHeight(105)
        self.edit_log.setStyleSheet(
            """
            QPlainTextEdit {
                background-color: #1e1f22;
                border: 1px solid #4e5157;
                border-radius: 5px;
                padding: 6px 8px;
                color: #f0f0f0;
                font-size: 13px;
                line-height: 140%;
            }
            QPlainTextEdit:focus {
                border: 1px solid #58a6ff;
            }
            """
        )
        self.edit_log.textChanged.connect(self.on_log_text_changed)
        log_layout.addWidget(self.edit_log)

        root_layout.addWidget(self.log_panel, 0)
        self.setCentralWidget(root_container)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage(
            "快捷键: [A/←] 上一张 | [D/→] 下一张 | [B] 不合格 | [W] 纯线框看边界 | [T] 标签模式 | [空格] 看原图 | [F] 适应"
        )

        QShortcut(QKeySequence("A"), self, self.go_prev)
        QShortcut(QKeySequence(Qt.Key_Left), self, self.go_prev)
        QShortcut(QKeySequence("D"), self, self.go_next)
        QShortcut(QKeySequence(Qt.Key_Right), self, self.go_next)
        QShortcut(QKeySequence("B"), self, self.mark_as_rejected)
        QShortcut(QKeySequence("W"), self, self.toggle_wireframe)
        QShortcut(QKeySequence("Ctrl+Z"), self, self.undo_reject)
        QShortcut(QKeySequence("U"), self, self.undo_reject)
        QShortcut(QKeySequence("T"), self, self.toggle_label_text)
        QShortcut(QKeySequence("F"), self, self.fit_view)
        QShortcut(QKeySequence("M"), self, self.toggle_filter)
        QShortcut(QKeySequence("E"), self, self.edit_selected_label)
        QShortcut(QKeySequence(Qt.Key_Delete), self, self.delete_selected_shape)
        QShortcut(QKeySequence(Qt.Key_Space), self, self.toggle_overlay)
        QShortcut(QKeySequence("Ctrl+L"), self, self.toggle_log_panel)
        QShortcut(QKeySequence(Qt.Key_Home), self, self.go_first)
        QShortcut(QKeySequence(Qt.Key_End), self, self.go_last)
        QShortcut(QKeySequence("N"), self, lambda: self.toggle_draw_mode("polygon"))
        QShortcut(QKeySequence("R"), self, lambda: self.toggle_draw_mode("rectangle"))
        QShortcut(QKeySequence(Qt.Key_Escape), self, self.on_escape)

    def on_log_text_changed(self):
        """每次填写或修改日志时自动更新时间戳。"""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.last_log_timestamp = now_str
        self.lbl_log_time.setText(f"最后填写时间: {now_str}")
        self._log_dirty = True

    def insert_current_image_to_log(self):
        """在日志光标位置插入当前时间和当前图像文件名。"""
        now_str = datetime.now().strftime("%H:%M:%S")
        if self.pairs and 0 <= self.current_idx < len(self.pairs):
            img_name = os.path.basename(self.pairs[self.current_idx][1])
            self.edit_log.insertPlainText(f"[{now_str}] ({img_name}) ")
        else:
            self.edit_log.insertPlainText(f"[{now_str}] ")
        self.edit_log.setFocus()

    def toggle_log_panel(self):
        """显示或隐藏日志书写面板。"""
        visible = not self.log_panel.isVisible()
        self.log_panel.setVisible(visible)
        self.btn_toggle_log.setChecked(visible)

    def load_custom_log(self):
        """启动时读取已保存的日志文件。"""
        if not os.path.isfile(self.log_file_path):
            return
        try:
            with open(self.log_file_path, "r", encoding="utf-8") as f:
                raw = f.read()
            lines = raw.splitlines()
            body = raw
            if lines and lines[0].startswith("# 最后填写时间: "):
                self.last_log_timestamp = lines[0].replace("# 最后填写时间: ", "").strip()
                start_idx = 2 if len(lines) > 1 and lines[1] == "" else 1
                body = "\n".join(lines[start_idx:])
            self.edit_log.blockSignals(True)
            self.edit_log.setPlainText(body)
            self.edit_log.blockSignals(False)
            self.lbl_log_time.setText(f"最后填写时间: {self.last_log_timestamp}")
            self._log_dirty = False
        except Exception as e:
            print(f"[读取日志失败] {e}")

    def save_custom_log(self):
        """将当前日志内容与最新时间戳写入磁盘。"""
        if not self._log_dirty:
            return
        content = self.edit_log.toPlainText()
        if not content.strip() and not os.path.isfile(self.log_file_path):
            return
        try:
            os.makedirs(os.path.dirname(self.log_file_path), exist_ok=True)
            with open(self.log_file_path, "w", encoding="utf-8") as f:
                f.write(f"# 最后填写时间: {self.last_log_timestamp}\n\n")
                f.write(content)
            self._log_dirty = False
            print(f"[日志已自动保存] {self.log_file_path} ({self.last_log_timestamp})")
        except Exception as e:
            print(f"[保存日志失败] {e}")

    def closeEvent(self, event):
        """退出主窗口时自动保存日志。"""
        self.save_custom_log()
        super().closeEvent(event)

    def load_current_image(self, keep_view=False):
        saved_view = None
        if keep_view:
            saved_view = (
                self.view.transform(),
                self.view.horizontalScrollBar().value(),
                self.view.verticalScrollBar().value(),
                self.view._auto_fit_on_resize,
            )
        self.view.cancel_drawing()
        self.scene.clear()
        self.current_items.clear()
        self.selected_item = None
        self.reset_info_card()
        self.list_shapes.clear()

        if not self.pairs:
            self.lbl_top_filename.setText("📄 图像: 无可用图片")
            self.lbl_top_meta.setText("已审核完毕")
            self.lbl_filename.setText("无可用图片")
            self.lbl_stat.setText("已审核完毕")
            self.edit_idx.setText("0")
            self.lbl_total.setText("/ 0")
            return

        json_path, img_path = self.pairs[self.current_idx]
        filename = self._display_name(img_path)
        self.lbl_top_filename.setText(
            f"📄 [{self.current_idx + 1}/{len(self.pairs)}] {filename}"
        )
        self.edit_idx.setText(str(self.current_idx + 1))
        self.lbl_total.setText(f"/ {len(self.pairs)}")
        self.lbl_filename.setText(f"{filename}")

        pixmap = QPixmap(img_path)
        if pixmap.isNull():
            self.lbl_top_meta.setText("图片读取失败")
            self.status_bar.showMessage(f"无法读取图片: {img_path}", 4000)
            return

        self.pixmap_item = self.scene.addPixmap(pixmap)
        self.pixmap_item.setZValue(0)
        self.scene.setSceneRect(QRectF(pixmap.rect()))

        shapes = []
        has_json = os.path.isfile(json_path)
        if has_json:
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    shapes = data.get("shapes", [])
            except Exception as e:
                self.status_bar.showMessage(f"读取 JSON 失败 ({e})", 4000)

        img_w, img_h = pixmap.width(), pixmap.height()
        filter_tip = f" | 仅显示 {self._format_filter_labels()}" if self.filter_enabled else ""
        json_tip = f"标注: {len(shapes)} 个" if has_json else "未标注（无 JSON，按 N/R 新建）"
        self.lbl_top_meta.setText(f"尺寸: {img_w}×{img_h} | {json_tip}{filter_tip}")

        cat_counter = Counter()

        for shape_idx, shape in enumerate(shapes):
            raw_label = shape.get("label", "unknown").strip().replace("\u200c", "")
            if self.filter_enabled and raw_label not in self.filter_labels:
                continue
            cat_meta = self.cat_definitions.get(
                raw_label,
                {
                    "label": raw_label,
                    "name": raw_label,
                    "merged": "未分类",
                    "desc": "未在类别整理表格中找到该标签说明",
                },
            )
            merged_cat = cat_meta.get("merged", "未分类")
            cat_counter[f"[{merged_cat}] {cat_meta.get('name', raw_label)}"] += 1

            points = shape.get("points", [])
            shape_type = shape.get("shape_type", "polygon")
            if shape_type == "rectangle" and len(points) == 2:
                (x1, y1), (x2, y2) = points
                points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

            if len(points) < 3:
                continue

            item = InteractivePolygonItem(
                shape_info={"label": raw_label, "points": points, "index": shape_idx},
                cat_meta=cat_meta,
                on_selected_cb=self.on_item_selected,
            )
            item.set_polygon_alpha(self.polygon_alpha)
            item.set_wireframe_mode(self.is_wireframe)
            item.set_display_mode(self.text_mode)
            self.scene.addItem(item)
            self.current_items.append(item)

            list_item = QListWidgetItem()
            group_name = cat_meta.get("merged", "未知")
            name_cn = cat_meta.get("name", raw_label)
            list_item.setText(f"【{group_name}】 {name_cn} ({raw_label})")

            pix = QPixmap(14, 14)
            pix.fill(item.base_color)
            list_item.setIcon(QIcon(pix))
            list_item.setData(Qt.UserRole, item)
            self.list_shapes.addItem(list_item)

        self.lbl_stat.setText(f"标注数量: {len(self.current_items)} 个")
        self.lbl_rejected_stat.setText(f"本次已移入不合格: {self.rejected_count} 张")

        if not self.show_overlay:
            for it in self.current_items:
                it.setVisible(False)

        if saved_view:
            tr, h, v, auto_fit = saved_view
            self.view._auto_fit_on_resize = auto_fit
            if not auto_fit:
                self.view.setTransform(tr)
                self.view.horizontalScrollBar().setValue(h)
                self.view.verticalScrollBar().setValue(v)
            else:
                self.view.fit_scene()
        else:
            self.view.fit_scene()

    def toggle_filter(self):
        self.filter_enabled = not self.filter_enabled
        self.btn_filter.setChecked(self.filter_enabled)
        self.load_current_image(keep_view=True)
        self.status_bar.showMessage(
            f"已开启：仅显示 {self._format_filter_labels()}"
            if self.filter_enabled
            else "已关闭过滤：显示全部标签",
            3000,
        )

    # ------------------------------------------------------------------
    # JSON 标签编辑：修改 / 删除，直接写回磁盘 + 双目录复制（仅复制不剪切）
    # ------------------------------------------------------------------
    def _read_current_json(self):
        """读取当前 JSON；图片尚无 JSON 时返回一份新的 labelme 格式空标注。"""
        json_path, img_path = self.pairs[self.current_idx]
        if not os.path.isfile(json_path):
            size = QImageReader(img_path).size()
            return json_path, img_path, {
                "version": "5.4.1",
                "flags": {},
                "shapes": [],
                "imagePath": os.path.basename(img_path),
                "imageData": None,
                "imageHeight": size.height(),
                "imageWidth": size.width(),
            }
        with open(json_path, "r", encoding="utf-8") as f:
            return json_path, img_path, json.load(f)

    @staticmethod
    def _write_json_atomic(json_path, data):
        """先写临时文件再替换，避免写入中断损坏原 JSON。"""
        tmp_path = json_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, json_path)

    def _copy_pair_to_dir(self, json_path, img_path, target_dir):
        """将指定的 JSON 和对应图片复制到 target_dir 下的同名子路径（仅复制，不剪切原文件）。"""
        dst_dir = os.path.join(target_dir, self._rel_dir(json_path))
        os.makedirs(dst_dir, exist_ok=True)
        dst_json = os.path.join(dst_dir, os.path.basename(json_path))
        dst_img = os.path.join(dst_dir, os.path.basename(img_path))
        # 原本未标注的图片没有 JSON，备份原状态时只复制图片
        if os.path.isfile(json_path):
            shutil.copy2(json_path, dst_json)
        if img_path and os.path.isfile(img_path):
            shutil.copy2(img_path, dst_img)
        return dst_json, dst_img

    def _backup_original_before_change(self, json_path, img_path):
        """在首次修改/删除某 JSON 前，复制一份原始 JSON 和对应图片到 orig_copy_dir。

        若该 JSON 在本次会话中已经被备份过原始版本，则不再覆盖，保留最原始的源文件状态。
        """
        abs_json = os.path.abspath(json_path)
        if abs_json not in self._backed_up_orig_jsons:
            self._copy_pair_to_dir(json_path, img_path, self.orig_copy_dir)
            self._backed_up_orig_jsons.add(abs_json)

    def _sync_modified_after_change(self, json_path, img_path):
        """修改/删除保存后，将最新的 JSON 和对应图片复制到 mod_copy_dir（仅复制，不剪切）。"""
        self._copy_pair_to_dir(json_path, img_path, self.mod_copy_dir)

    def _locate_selected_shape(self, data):
        """校验选中项与 JSON 中对应下标的标签一致，返回 (shapes, idx) 或 None。"""
        idx = self.selected_item.shape_info.get("index")
        shapes = data.get("shapes", [])
        if idx is None or not (0 <= idx < len(shapes)):
            return None
        cur = shapes[idx].get("label", "").strip().replace("\u200c", "")
        if cur != self.selected_item.shape_info["label"]:
            return None
        return shapes, idx

    def delete_selected_shape(self):
        """删除当前选中的标注，写入 JSON，并复制【原文件】与【修改后文件】到各自目录。"""
        if not self.pairs or not self.selected_item:
            self.status_bar.showMessage("请先点击选中一个标注再删除", 3000)
            return
        label = self.selected_item.shape_info["label"]
        name = self.selected_item.cat_meta.get("name", label)
        ret = QMessageBox.question(
            self,
            "删除标注",
            f"确定从 JSON 中删除该标注吗？\n\n{name} ({label})\n\n"
            "此操作会更新 JSON，并将【原 JSON+图片】与【修改后 JSON+图片】分别复制到指定目录（仅复制，不剪切）。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ret != QMessageBox.Yes:
            return
        try:
            json_path, img_path, data = self._read_current_json()
            loc = self._locate_selected_shape(data)
            if loc is None:
                QMessageBox.warning(self, "删除失败", "JSON 内容与界面不一致（可能已被外部修改），请重新加载后再试。")
                return
            shapes, idx = loc
            # 1. 先复制当前未修改的源文件 JSON + 图片到原文件目录
            self._backup_original_before_change(json_path, img_path)
            # 2. 更新并写回 JSON
            shapes.pop(idx)
            self._write_json_atomic(json_path, data)
            # 3. 复制修改后的 JSON + 图片到修改后目录
            self._sync_modified_after_change(json_path, img_path)
        except Exception as e:
            QMessageBox.critical(self, "删除失败", f"操作失败:\n{e}")
            return
        self.load_current_image(keep_view=True)
        self.status_bar.showMessage(
            f"已删除标注 {name} ({label})，已复制原文件与修改后文件至指定目录", 4500
        )
        print(f"[删除标注] {os.path.basename(json_path)}: {label} | 已同步复制到原/改目录")

    def edit_selected_label(self):
        """修改当前选中标注的标签名，写入 JSON，并复制【原文件】与【修改后文件】到各自目录。"""
        if not self.pairs or not self.selected_item:
            self.status_bar.showMessage("请先点击选中一个标注再修改标签", 3000)
            return
        old_label = self.selected_item.shape_info["label"]

        display, tags = self._label_choices(old_label)
        dlg = LabelPickerDialog(display, tags, tags.index(old_label), self)
        if dlg.exec_() != QDialog.Accepted:
            return
        new_label = dlg.selected_tag()
        if not new_label or new_label == old_label:
            return
        try:
            json_path, img_path, data = self._read_current_json()
            loc = self._locate_selected_shape(data)
            if loc is None:
                QMessageBox.warning(self, "修改失败", "JSON 内容与界面不一致（可能已被外部修改），请重新加载后再试。")
                return
            shapes, idx = loc
            # 1. 先复制当前未修改的源文件 JSON + 图片到原文件目录
            self._backup_original_before_change(json_path, img_path)
            # 2. 更新并写回 JSON
            shapes[idx]["label"] = new_label
            self._write_json_atomic(json_path, data)
            # 3. 复制修改后的 JSON + 图片到修改后目录
            self._sync_modified_after_change(json_path, img_path)
        except Exception as e:
            QMessageBox.critical(self, "修改失败", f"操作失败:\n{e}")
            return

        self.load_current_image(keep_view=True)
        for it in self.current_items:
            if it.shape_info.get("index") == idx:
                self.on_item_selected(it)
                break
        self.status_bar.showMessage(
            f"标签已修改: {old_label} -> {new_label}，已复制原文件与修改后文件至指定目录", 4500
        )
        print(
            f"[修改标签] {os.path.basename(json_path)}: {old_label} -> {new_label} | 已同步复制到原/改目录"
        )

    def _label_choices(self, ensure_label=None):
        """返回标签选择弹窗用的 (显示文本列表, 标签代号列表)，ensure_label 不在表格中时补到最前。"""
        entries = sorted(
            self.cat_definitions.values(), key=lambda c: (c["merged"], c["label"])
        )
        tags = [c["label"] for c in entries]
        display = [f"【{c['merged']}】{c['name']} ({c['label']})" for c in entries]
        if ensure_label and ensure_label not in tags:
            tags.insert(0, ensure_label)
            display.insert(0, f"【未分类】{ensure_label} ({ensure_label})")
        return display, tags

    # ------------------------------------------------------------------
    # 新建标注：多边形 / 矩形，写回 JSON + 双目录复制
    # ------------------------------------------------------------------
    def toggle_draw_mode(self, mode):
        """切换绘制模式；再次按同一模式则退出绘制，回到审核浏览。"""
        new_mode = None if self.view.draw_mode == mode else mode
        if new_mode and not self.pairs:
            new_mode = None
        self.view.set_draw_mode(new_mode)
        self.btn_draw_polygon.setChecked(new_mode == "polygon")
        self.btn_draw_rect.setChecked(new_mode == "rectangle")
        if new_mode == "polygon":
            self.status_bar.showMessage(
                "【多边形标注】左键加点 | 点首点/双击/Enter 闭合 | 右键/Backspace 撤点 | 中键拖动平移 | Esc 取消/退出"
            )
        elif new_mode == "rectangle":
            self.status_bar.showMessage(
                "【矩形标注】左键按下拖拽松开 | 右键取消当前框 | 中键拖动平移 | Esc 退出"
            )
        else:
            self.status_bar.showMessage("已退出标注模式", 2500)

    def on_escape(self):
        """Esc：正在画则取消当前图形，否则退出绘制模式。"""
        if self.view.is_drawing():
            self.view.cancel_drawing()
            self.status_bar.showMessage("已取消当前图形，继续标注或再按 Esc 退出", 3000)
        elif self.view.draw_mode:
            self.toggle_draw_mode(self.view.draw_mode)

    def add_new_shape(self, shape_type, points):
        """绘制完成后选择标签并追加写入 JSON，同时复制【原文件】与【修改后文件】到各自目录。"""
        if not self.pairs:
            return
        default_label = self.last_draw_label or (
            sorted(self.filter_labels)[0] if self.filter_enabled and self.filter_labels else None
        )
        display, tags = self._label_choices(default_label)
        cur_row = tags.index(default_label) if default_label in tags else 0
        dlg = LabelPickerDialog(display, tags, cur_row, self, title="新建标注")
        if dlg.exec_() != QDialog.Accepted or not dlg.selected_tag():
            self.status_bar.showMessage("已取消新建标注，图形已丢弃", 3000)
            self.view.setFocus()
            return
        label = dlg.selected_tag()
        try:
            json_path, img_path, data = self._read_current_json()
            self._backup_original_before_change(json_path, img_path)
            shapes = data.setdefault("shapes", [])
            shapes.append(
                {
                    "label": label,
                    "points": points,
                    "group_id": None,
                    "description": "",
                    "shape_type": shape_type,
                    "flags": {},
                }
            )
            new_idx = len(shapes) - 1
            self._write_json_atomic(json_path, data)
            self._sync_modified_after_change(json_path, img_path)
        except Exception as e:
            QMessageBox.critical(self, "新建标注失败", f"操作失败:\n{e}")
            return

        self.last_draw_label = label
        self.load_current_image(keep_view=True)
        for it in self.current_items:
            if it.shape_info.get("index") == new_idx:
                self.on_item_selected(it)
                break
        name = self.cat_definitions.get(label, {}).get("name", label)
        hidden_tip = (
            "（当前过滤未包含该标签，按 M 关闭过滤可见）"
            if self.filter_enabled and label not in self.filter_labels
            else ""
        )
        self.status_bar.showMessage(
            f"已新增{'多边形' if shape_type == 'polygon' else '矩形'}标注 {name} ({label})，"
            f"已复制原文件与修改后文件至指定目录{hidden_tip}",
            4500,
        )
        self.view.setFocus()
        print(f"[新增标注] {self._display_name(json_path)}: {label} ({shape_type}, {len(points)} 点) | 已同步复制到原/改目录")

    def reset_info_card(self):
        self.lbl_badge.setText("提示")
        self.lbl_badge.setStyleSheet(
            "background-color: #37474F; color: #FFF; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: bold;"
        )
        self.lbl_cat_name.setText("未选中标注")
        self.lbl_cat_tag.setText("点击画面中的标注可查看详细判定准则")
        self.lbl_desc_content.setText(
            "请在画面上点击任意标注多边形，此处将完整展示《类别整理》中的中文定义、判定标准与特例规则。"
        )

    def on_item_selected(self, selected_polygon_item):
        if self.selected_item:
            self.selected_item.set_selected(False)

        self.selected_item = selected_polygon_item
        self.selected_item.set_selected(True)

        meta = selected_polygon_item.cat_meta
        merged = meta.get("merged", "未分类")
        name = meta.get("name", selected_polygon_item.shape_info["label"])
        tag = selected_polygon_item.shape_info["label"]
        desc = meta.get("desc", "暂无定义说明")

        group_meta = CATEGORY_GROUP_META.get(merged, CATEGORY_GROUP_META["未分类"])
        self.lbl_badge.setText(merged)
        self.lbl_badge.setStyleSheet(
            f"background-color: {group_meta['badge_bg']}; color: {group_meta['badge_color']}; "
            f"border: 1px solid {group_meta['badge_color']}; padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: bold;"
        )

        self.lbl_cat_name.setText(name)
        self.lbl_cat_tag.setText(f"标签代码: {tag}  |  大类判定: {group_meta['desc']}")
        self.lbl_desc_content.setText(desc)

        for row in range(self.list_shapes.count()):
            it = self.list_shapes.item(row)
            if it.data(Qt.UserRole) == selected_polygon_item:
                self.list_shapes.setCurrentItem(it)
                self.list_shapes.scrollToItem(it)
                break

    def on_shape_item_clicked(self, list_item):
        item = list_item.data(Qt.UserRole)
        if item:
            self.on_item_selected(item)
            self.view.ensureVisible(item)

    def mark_as_rejected(self):
        if not self.pairs:
            return

        json_path, img_path = self.pairs[self.current_idx]

        dlg = RejectReviewDialog(img_path, json_path, self.cat_definitions, self)
        if dlg.exec_() != QDialog.Accepted:
            self.status_bar.showMessage("已取消打回，当前图片保持不变", 3000)
            return

        marks = dlg.get_marks()
        reject_sub_dir = os.path.join(self.reject_dir, self._rel_dir(json_path))
        os.makedirs(reject_sub_dir, exist_ok=True)

        dst_json = os.path.join(reject_sub_dir, os.path.basename(json_path))
        dst_img = os.path.join(reject_sub_dir, os.path.basename(img_path))

        try:
            if os.path.isfile(json_path):
                shutil.move(json_path, dst_json)
            shutil.move(img_path, dst_img)

            markup_path = None
            if marks:
                stem = os.path.splitext(os.path.basename(img_path))[0]
                markup_save = os.path.join(reject_sub_dir, stem + "_返修批注.png")
                try:
                    markup_path = dlg.save_markup(markup_save)
                except Exception as e:
                    markup_path = None
                    print(f"[批注图保存失败] {e}")

            self.rejected_count += 1
            self.rejected_history.append(
                (json_path, img_path, dst_json, dst_img, self.current_idx, markup_path)
            )

            if marks:
                print(f"[返修打回] {os.path.basename(img_path)} 不合格原因:")
                for m in marks:
                    print(f"  - {m['title']}: {m['reason'] or '(未填写)'}")
            print(f"[不合格已移出] {self._display_name(img_path)} -> {reject_sub_dir}")
            self.status_bar.showMessage(
                f"已移入返修目录: {self._display_name(img_path)} (累计不合格: {self.rejected_count}，误触可按 Ctrl+Z 撤销)",
                4500,
            )

            self.pairs.pop(self.current_idx)

            if not self.pairs:
                QMessageBox.information(
                    self,
                    "审核完成",
                    f"全部标注已审核完毕！\n本次共标记不合格: {self.rejected_count} 张",
                )
                self.load_current_image()
                return

            if self.current_idx >= len(self.pairs):
                self.current_idx = len(self.pairs) - 1

            self.load_current_image()

        except Exception as e:
            QMessageBox.critical(self, "移动失败", f"无法移动文件:\n{e}")

    def undo_reject(self):
        if not self.rejected_history:
            self.status_bar.showMessage("暂无可以撤销的不合格记录", 3000)
            return

        json_path, img_path, dst_json, dst_img, prev_idx, markup_path = self.rejected_history.pop()
        try:
            if os.path.isfile(dst_json):
                shutil.move(dst_json, json_path)
            if os.path.isfile(dst_img):
                shutil.move(dst_img, img_path)
            if markup_path and os.path.isfile(markup_path):
                try:
                    os.remove(markup_path)
                except Exception:
                    pass

            self.rejected_count = max(0, self.rejected_count - 1)
            insert_pos = min(prev_idx, len(self.pairs))
            self.pairs.insert(insert_pos, (json_path, img_path))
            self.current_idx = insert_pos
            self.load_current_image()
            self.status_bar.showMessage(
                f"已成功撤销并恢复: {os.path.basename(img_path)}", 4000
            )
            print(f"[已撤销恢复] {os.path.basename(img_path)} <- {self.reject_dir}")
        except Exception as e:
            QMessageBox.critical(self, "撤销失败", f"恢复文件失败:\n{e}")

    def go_prev(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            self.load_current_image()

    def go_next(self):
        if self.current_idx < len(self.pairs) - 1:
            self.current_idx += 1
            self.load_current_image()

    def go_first(self):
        if self.pairs and self.current_idx != 0:
            self.current_idx = 0
            self.load_current_image()

    def go_last(self):
        if self.pairs and self.current_idx != len(self.pairs) - 1:
            self.current_idx = len(self.pairs) - 1
            self.load_current_image()

    def jump_to_index(self):
        try:
            idx = int(self.edit_idx.text().strip()) - 1
            if 0 <= idx < len(self.pairs):
                self.current_idx = idx
                self.load_current_image()
            else:
                self.edit_idx.setText(str(self.current_idx + 1))
        except ValueError:
            self.edit_idx.setText(str(self.current_idx + 1))

    def fit_view(self):
        self.view._auto_fit_on_resize = True
        self.view.fit_scene()

    def toggle_overlay(self):
        self.show_overlay = not self.show_overlay
        for it in self.current_items:
            it.setVisible(self.show_overlay)
        self.btn_toggle_overlay.setChecked(self.show_overlay)
        self.btn_toggle_overlay.setText("显示标注 (空格)" if self.show_overlay else "仅看原图 (空格)")

    def toggle_wireframe(self):
        self.is_wireframe = not self.is_wireframe
        for it in self.current_items:
            it.set_wireframe_mode(self.is_wireframe)
        self.btn_wireframe.setChecked(self.is_wireframe)
        self.status_bar.showMessage(
            "已开启【纯线框模式】(无填充，真实物体边缘像素一览无余)"
            if self.is_wireframe
            else "已恢复【半透明填充模式】",
            3000,
        )

    def toggle_label_text(self):
        self.text_mode = (self.text_mode + 1) % 3
        for it in self.current_items:
            it.set_display_mode(self.text_mode)

        mode_names = {
            0: "标签: 智能避让 (T)",
            1: "标签: 纯净无字 (T)",
            2: "标签: 全部常显 (T)",
        }
        mode_tips = {
            0: "【智能避让】：小目标标签自动置顶外侧且默认隐藏，不遮挡画面，悬停时浮现",
            1: "【纯净无字】：全部隐藏标签文字，鼠标悬停或点击时单独浮现",
            2: "【全部常显】：所有目标均显示中文标签",
        }
        self.btn_toggle_text.setText(mode_names[self.text_mode])
        self.status_bar.showMessage(mode_tips[self.text_mode], 3500)

    def on_alpha_changed(self, value):
        self.polygon_alpha = value / 100.0
        for it in self.current_items:
            it.set_polygon_alpha(self.polygon_alpha)

    def copy_current_filename(self):
        if not self.pairs:
            return
        _, img_path = self.pairs[self.current_idx]
        filename = os.path.basename(img_path)
        QApplication.clipboard().setText(filename)
        self.status_bar.showMessage(f"已复制图像名到剪贴板: {filename}", 3000)


def parse_args():
    parser = argparse.ArgumentParser(description="智能标注审核工具 (结合类别整理.xlsx)")
    parser.add_argument(
        "folder",
        nargs="?",
        default=r"Z:\data20260930\固定障碍物-知行\0829-1",
        help="包含图片与 JSON 标注的数据集目录，",
    )
    parser.add_argument(
        "--excel",
        "-e",
        default="类别整理.xlsx",
        help="类别定义表格路径，默认为 ./类别整理.xlsx",
    )
    parser.add_argument(
        "--reject-dir",
        "-r",
        default=None,
        help="不合格图片和 JSON 保存目录，默认为 <folder>_rejected",
    )
    parser.add_argument(
        "--orig-dir",
        default=None,
        help="标签修改/删除时，存放【源文件 JSON 与对应图片】的复制目录，默认为 <folder>_orig_copy",
    )
    parser.add_argument(
        "--mod-dir",
        default=None,
        help="标签修改/删除时，存放【修改后 JSON 与对应图片】的复制目录，默认为 <folder>_modified_copy",
    )
    parser.add_argument(
        "--start",
        "-s",
        type=int,
        default=0,
        help="从第几张开始（0基索引，默认0）",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="只扫描 folder 当前目录，不递归子文件夹（默认递归）",
    )
    parser.add_argument(
        "--labeled-only",
        action="store_true",
        help="只加载已有 JSON 的图片（默认没有 JSON 的图片也加载，可直接新建标注）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("LabelReviewPro")

    window = ReviewLabelWindow(
        data_dir=args.folder,
        excel_path=args.excel,
        reject_dir=args.reject_dir,
        orig_copy_dir=args.orig_dir,
        mod_copy_dir=args.mod_dir,
        start_idx=args.start,
        recursive=not args.no_recursive,
        include_unlabeled=not args.labeled_only,
    )
    app.aboutToQuit.connect(window.save_custom_log)
    window.showMaximized()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()