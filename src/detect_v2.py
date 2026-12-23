import os
import re
import time
import argparse
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CARD_W = os.path.join(BASE, 'table','models','yolo11s_best.pt')
DEFAULT_JOKER_W = os.path.join(BASE, 'table','models','joker_best.pt')

# ===== 可调参数 =====
CARD_CONF = 0.45            # 52 类主模型阈值（原来 0.25 太松，容易出重复框）
JOKER_CONF = 0.25           # 王模型阈值（实测 126 张无王负样本在 0.20 仍零误报，故取低值提召回）
IMGSZ = 640                 # 推理分辨率；必须和训练时一致（王模型按 640 训就用 640，实测 960 反而掉点）

# --- 合并规则相关 ---
# 王和普通牌框重叠时谁赢：用"置信度 + 让步值"比大小
#   理由：52 类模型的类别集里根本没有"王"，它在王牌面上给出的任何标签必然是误判
#   （哪怕 0.7），所以王的置信度要打个折来比，等价于给王加一点优势。
#   0.20 的含义：王牌被判成普通牌且错误置信度高出 0.2 以内时，仍然信王模型。
JOKER_PRIOR = 0.20
SAME_CARD_IOU = 0.65        # 跨模型：两框 IoU 超过它 + 面积接近 -> 同一张牌，只留一个
SAME_CARD_AREA_TOL = 0.45   # 面积比容忍度（防止把扇形叠着的两张真牌合并掉）
CROSS_IOU = 0.85            # 同模型内跨类别重复框（YOLO 的 NMS 按类做，跨类不抑制），用更严的值

# --- 颜色判类（本方案的核心：模型只找角标，红/黑决定大小王）---
# 实测数据：361 个角标框，大王红像素数最小 30、中位 390；小王 231 个框最大 21。
# 所以用"绝对红像素数"而不是占比，判类准确率 99.7%（大王命中 129/130，小王零误报）。
RED_PX_MIN = 30          # 绝对红像素下限（以 1280x960 为基准，会按分辨率自动缩放）
RED_AREA_RATIO = 0.004   # 红像素占框面积的比例下限（太大会把小框大王误判成小王）
RED_S_MIN, RED_V_MIN = 90, 60
DEBUG_COLOR = False      # 打开后在框上显示红像素数

# --- 角标配对（可选，默认关） ---
# 你现有的 52 类模型其实是"角标检测器"：一张完整牌会给出两个框（左上角 + 右下角）。
# 开这个开关后，同一张牌的上下两个角标会被合并成一个框、只输出一次。
# 在你最终的"半遮摆放"里每张牌只露左上角，本来就只有 1 个框，不需要开。
PAIR_CORNERS = False
CARD_SIZE = None            # (宽, 高) 像素；None = 自动从画面里估

SUIT_CN = {"C": "梅花", "D": "方块", "H": "红桃", "S": "黑桃"}


# ---------- 标签 -> 中文 ----------
def card_cn(label):
    if not label or len(label) < 2:
        return label
    rank, suit = label[:-1], label[-1]
    return f"{SUIT_CN.get(suit, suit)}{rank}"


def joker_cn(name, frame=None, xyxy=None):
    """单类方案：模型只输出"这是 JOKER 角标"，大小王由颜色决定。

    若加载的仍是旧的 2 类模型（BIG/SMALL），会提示颜色优先，不会用模型的类别。
    """
    if frame is not None and xyxy is not None:
        cn, _ = classify_joker(frame, xyxy)
        return cn
    raw = str(name)
    if "大王" in raw:
        return "大王"
    if "小王" in raw:
        return "小王"
    n = re.sub(r"[^A-Z]", "", raw.upper())
    if n in ("BIG", "BIGJOKER", "JOKERBIG", "BJ", "REDJOKER"):
        return "大王"
    if n in ("SMALL", "SMALLJOKER", "JOKERSMALL", "SJ", "BLACKJOKER"):
        return "小王"
    return "王"


def count_red(frame, xyxy):
    """框内红像素数（严格红色阈值，避免灰红/粉红干扰）。"""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = map(int, xyxy)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return 0, 0
    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    v, s, hh = hsv[..., 2].astype(np.float32), hsv[..., 1].astype(np.float32), hsv[..., 0]
    red = (((hh < 12) | (hh > 168)) & (s > RED_S_MIN) & (v > RED_V_MIN))
    return int(red.sum()), roi.shape[0] * roi.shape[1]


def classify_joker(frame, xyxy):
    """返回 (中文类名, 红像素数)。红字=大王，黑字=小王。"""
    n_red, area = count_red(frame, xyxy)
    scale = (frame.shape[0] * frame.shape[1]) / float(1280 * 960)
    need = max(10, int(RED_PX_MIN * scale), int(RED_AREA_RATIO * area))
    return ("大王" if n_red >= need else "小王"), n_red


# ---------- 几何 ----------
def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def same_card(a, b, iou_th=SAME_CARD_IOU):
    """同一张牌：IoU 够高 且 面积接近。面积条件是为了不误合并扇形叠着的两张真牌。"""
    if iou(a, b) <= iou_th:
        return False
    aa, ab = area(a), area(b)
    if aa <= 0 or ab <= 0:
        return False
    return min(aa, ab) / max(aa, ab) >= SAME_CARD_AREA_TOL


def _center(d):
    x1, y1, x2, y2 = d["xyxy"]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def pair_corners(dets, card_size=None, tol=0.30):
    """把同一张牌的"左上角标 + 右下角标"两个框合并成一张牌。

    判据：同类标签、下方那个的偏移量 ≈ (卡宽, 卡高)。
    card_size 不传时，从画面里同标签成对出现的偏移量做网格投票自动估。
    半遮摆放里每张牌只有一个角标，不会触发配对，直接原样返回。
    """
    if len(dets) < 2:
        return dets

    cand = []
    for i in range(len(dets)):
        for j in range(len(dets)):
            if i == j or dets[i]["label"] != dets[j]["label"]:
                continue
            ci, cj = _center(dets[i]), _center(dets[j])
            dx, dy = cj[0] - ci[0], cj[1] - ci[1]
            if dy <= 0:                      # 只保留"上 -> 下"这一个方向
                continue
            cand.append((i, j, dx, dy))
    if not cand:
        return dets

    if card_size:
        cw, ch = float(card_size[0]), float(card_size[1])
    else:
        votes = {}
        for _, _, dx, dy in cand:
            key = (round(dx / 20), round(dy / 20))
            votes[key] = votes.get(key, 0) + 1
        (gx, gy), n = max(votes.items(), key=lambda kv: kv[1])
        if n < 2:                            # 没有成对的证据，不瞎猜
            return dets
        cw, ch = abs(gx) * 20.0, abs(gy) * 20.0
        if cw < 20 or ch < 30:
            return dets

    used = set()
    merged = []
    for i, j, dx, dy in sorted(cand, key=lambda t: abs(t[2] - cw) + abs(t[3] - ch)):
        if i in used or j in used:
            continue
        if abs(dx - cw) > tol * cw or abs(dy - ch) > tol * ch:
            continue
        used.add(i)
        used.add(j)
        a, b = dets[i]["xyxy"], dets[j]["xyxy"]
        merged.append({
            **dets[i],
            "xyxy": [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])],
            "corners": 2,
        })

    for k, d in enumerate(dets):
        if k not in used:
            merged.append(d)
    return merged


# ---------- 字体 ----------
def load_font(size=22):
    for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


# ---------- 推理 ----------
def _predict(model, frame, conf):
    out = []
    r = model.predict(frame, conf=conf, imgsz=IMGSZ, verbose=False)[0]
    for b in r.boxes:
        out.append({
            "label": r.names[int(b.cls[0])],
            "conf": float(b.conf[0]),
            "xyxy": [float(v) for v in b.xyxy[0].tolist()],
        })
    return out


def detect_all(card_model, joker_model, frame, warn=None):
    """【合并规则】一次贪心去重，解决三类冲突：
       1) 同一模型跨类别重复框（YOLO 的 NMS 是按类做的，'AS' 和 'AH' 会同时留下）
       2) 两个模型在同一张牌上各给一个框
       3) 52 类模型把王牌误认成某张普通牌（王模型赢，理由见 JOKER_WINS_OVER_CARD）
    """
    dets = []
    if card_model is not None:
        for d in _predict(card_model, frame, CARD_CONF):
            d["kind"], d["cn"] = "card", card_cn(d["label"])
            dets.append(d)
    if joker_model is not None:
        for d in _predict(joker_model, frame, JOKER_CONF):
            d["kind"] = "joker"
            d["cn"], d["red_px"] = classify_joker(frame, d["xyxy"])
            dets.append(d)

    # 王带让步值排序：王牌面上 52 类模型的输出一定是错的，所以给王一点优势
    for d in dets:
        d["score"] = d["conf"] + (JOKER_PRIOR if d["kind"] == "joker" else 0.0)
    dets.sort(key=lambda d: d["score"], reverse=True)

    kept = []
    for d in dets:
        dup = False
        for k in kept:
            # 跨模型比框形状差异大，用 0.65；同模型跨类别用更严的 0.85
            th = CROSS_IOU if k["kind"] == d["kind"] else SAME_CARD_IOU
            if same_card(d["xyxy"], k["xyxy"], th):
                dup = True
                break
        if not dup:
            kept.append(d)

    # 可选：把同一张牌的上下两个角标框合并成一个
    if PAIR_CORNERS:
        kept = pair_corners(kept, CARD_SIZE)
    return kept


# ---------- 绘制 ----------
COLORS = {"大王": (90, 90, 255), "小王": (235, 235, 235), "card": (60, 220, 60), "王": (90, 200, 255)}


def draw(frame, dets):
    if not dets:
        return frame
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    drw = ImageDraw.Draw(img)
    font = load_font(22)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["xyxy"])
        color = COLORS.get(d["cn"], COLORS["card"])
        drw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = f"{d['cn']} {d['conf']:.2f}"
        tb = drw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 8)
        drw.rectangle([x1, ty, x1 + tw + 10, ty + th + 8], fill=color)
        drw.text((x1 + 5, ty + 3), text, font=font, fill=(0, 0, 0))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# ---------- 主程序 ----------
