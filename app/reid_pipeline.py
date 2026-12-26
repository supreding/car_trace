# -*- coding: utf-8 -*-
"""PaddleDetection 检测/裁剪 + 车辆属性 + FastReID 特征提取流水线。

训练/批处理环境使用此模块，Flask 只读取生成后的 crop 和 embedding。
两个上游项目均采用可选导入，未安装或未配置权重时会给出明确错误，不会静默
退回旧的通用分类特征。

输入是 build_db.py 建好的 granary.db；输出：
- reid_crops/{capture_id:08d}.jpg 车辆裁剪图
- captures 表的 vehicle_crop_path/vehicle_box/crop_source/detection_count
- captures 表的 vehicle_color(+conf)/vehicle_type(+conf)/attr_model_version
- captures 表的 reid_embedding/reid_source/reid_model_version
- order_attributes 表：订单级多数投票属性（用于展示降噪，不覆盖单图证据）
"""
from __future__ import annotations

import argparse
import collections
import collections.abc
import importlib.util
import json
import multiprocessing
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from collections import Counter, defaultdict

import build_db

# FastReID 1.3 仍使用 Python 3.7 时代的 collections.Mapping 写法。
if not hasattr(collections, "Mapping"):
    collections.Mapping = collections.abc.Mapping
if not hasattr(collections, "MutableMapping"):
    collections.MutableMapping = collections.abc.MutableMapping
if not hasattr(collections, "Sequence"):
    collections.Sequence = collections.abc.Sequence


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if not spec or not spec.loader:
        raise RuntimeError(f"无法加载模块：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PaddleVehicleCropper:
    """调用 PaddleDetection 导出的检测模型，返回整车框。"""

    def __init__(self, model_dir: Path, device: str = "GPU", threshold: float = 0.35):
        self.model_dir = Path(model_dir).resolve()
        if not (self.model_dir / "infer_cfg.yml").is_file():
            raise FileNotFoundError(f"PaddleDetection 模型目录缺少 infer_cfg.yml：{self.model_dir}")
        self.device = device.upper()
        self.threshold = threshold
        deploy_python = self.model_dir / "_paddledetection_deploy_python"
        # 支持通过环境变量指定 PaddleDetection 源码目录。
        source_root = os.environ.get("PADDLE_DETECTION_ROOT", "").strip()
        if source_root:
            deploy_python = Path(source_root).resolve() / "deploy" / "python"
        if not (deploy_python / "infer.py").is_file():
            raise FileNotFoundError(
                "找不到 PaddleDetection deploy/python/infer.py。"
                "请设置 PADDLE_DETECTION_ROOT 指向 PaddleDetection 源码目录。"
            )
        module = load_module_from_path("paddledetection_deploy_infer", deploy_python / "infer.py")
        # PP-Vehicle 2022 权重是 legacy model.pdmodel；Paddle 3.x 的部署脚本
        # 会误走 PIR 的 model.json 分支。部署 API 仍兼容旧格式，显式选择 legacy。
        import paddle
        if paddle.__version__.split(".")[0].isdigit() and int(paddle.__version__.split(".")[0]) >= 3:
            module.paddle.__version__ = "2.6.0"
        self.detector = module.Detector(
            model_dir=str(self.model_dir), device=self.device, batch_size=1,
            threshold=threshold,
        )
        labels = getattr(self.detector.pred_config, "labels", []) or []
        self.labels = [str(label).lower() for label in labels]

    def detect(self, image: Image.Image, min_score: float | None = None) -> list[dict[str, Any]]:
        import cv2

        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result = self.detector.predict_image([bgr], visual=False)
        boxes = result.get("boxes") if isinstance(result, dict) else None
        if boxes is None:
            return []
        count = int(result.get("boxes_num", [len(boxes)])[0])
        thresh = self.threshold if min_score is None else float(min_score)
        found: list[dict[str, Any]] = []
        for row in np.asarray(boxes)[:count]:
            if len(row) < 6:
                continue
            class_id, score, x1, y1, x2, y2 = row[:6]
            score = float(score)
            if score < thresh:
                continue
            class_id = int(class_id)
            label = self.labels[class_id] if class_id < len(self.labels) else str(class_id)
            found.append({"class_id": class_id, "label": label, "score": score,
                          "box": [float(x1), float(y1), float(x2), float(y2)]})
        return sorted(found, key=lambda item: item["score"], reverse=True)

    @staticmethod
    def score_candidate(
        det: dict[str, Any],
        width: int,
        height: int,
        vtype: str = "",
        stage: str = "",
        has_large: bool = True,
        anchor: tuple[float, float] | None = None,
        disable_tiny_penalty: bool = False,
        ref_height: int | None = None,
    ) -> float:
        """单个检测框的主车几何+属性综合得分（越高越像前景主车）。

        设计要点：
        - 置信度温和饱和（<=0.85 开方）：避免车尾/大角度货车（0.50~0.65）
          被远景停放小轿车（0.95）拉开近 2 倍差距；
        - 面积权重 0.45（原 0.25 偏平）：前景大货车相对背景小车优势更明确；
        - 中心锚点默认设在画幅中下偏中 (0.50, 0.55) 贴合地磅/车道位置；命中机位
          ROI 有效区规则时改用 ROI 中心，并免除 area < 2% 的 tiny_penalty；
        - 贴左右边缘的小框（面积 <8% 且触边 2%）降权，过滤场边停放车；
        - 过磅场景（入磅/出磅/质检）中，货车优先于小轿车/SUV（全帧仅有
          小轿车时相对顺序不变）。
        """
        import math

        x1, y1, x2, y2 = det["box"]
        bx, by = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        eff_h = ref_height if (ref_height and ref_height > 0) else height
        area = max(0.0, (x2 - x1) * (y2 - y1)) / float(max(1, width * eff_h))
        score_term = min(max(float(det.get("score", 0.0)), 0.1), 0.85) ** 0.5
        area_term = max(area, 1e-4) ** 0.45
        ax, ay = anchor if anchor is not None else (0.50, 0.55)
        dist = math.hypot((bx - width * ax) / max(1, width),
                          (by - eff_h * ay) / max(1, eff_h))
        center_term = (1.0 - min(dist, 0.75)) ** 1.25
        edge_penalty = (
            0.72 if (area < 0.08 and (x1 < width * 0.02 or x2 > width * 0.98))
            else 1.0
        )
        tiny_penalty = 1.0 if disable_tiny_penalty else (
            0.50 if (has_large and area < 0.02) else 1.0
        )
        type_mult = 1.0
        vt = (vtype or "").lower()
        if vt:
            if stage in ("入磅", "出磅", "质检"):
                if vt == "truck":
                    type_mult = 1.35
                elif vt in ("sedan", "suv", "hatchback", "mpv", "estate"):
                    type_mult = 0.85
            elif vt == "truck" and area >= 0.04:
                type_mult = 1.15
        return score_term * area_term * center_term * edge_penalty * tiny_penalty * type_mult

    @classmethod
    def choose_main(
        cls,
        detections: list[dict[str, Any]],
        width: int,
        height: int,
        attrs: list[dict[str, Any] | None] | None = None,
        stage: str = "",
        anchor: tuple[float, float] | None = None,
        disable_tiny_penalty: bool = False,
        ref_height: int | None = None,
    ) -> dict[str, Any]:
        """主体车辆选择：饱和置信度 × 面积^0.45 × 中心度 × 贴边过滤 × 过磅货车先验。"""
        eff_h = ref_height if (ref_height and ref_height > 0) else height
        has_large = any(
            max(0.0, (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
            >= width * eff_h * 0.02
            for d in detections
        )
        best, best_score = detections[0], -1.0
        for idx, det in enumerate(detections):
            vtype = ""
            if attrs and idx < len(attrs) and attrs[idx]:
                vtype = str(attrs[idx].get("type") or "")
            s = cls.score_candidate(
                det, width, height, vtype=vtype, stage=stage, has_large=has_large,
                anchor=anchor, disable_tiny_penalty=disable_tiny_penalty,
                ref_height=eff_h,
            )
            if s > best_score:
                best, best_score = det, s
        return best

    @staticmethod
    def crop(image: Image.Image, detection: dict[str, Any], margin: float = 0.08) -> tuple[Image.Image, list[int]]:
        x1, y1, x2, y2 = detection["box"]
        width, height = image.size
        box_width, box_height = max(1.0, x2 - x1), max(1.0, y2 - y1)
        left = max(0, int(x1 - box_width * margin))
        top = max(0, int(y1 - box_height * margin))
        right = min(width, int(x2 + box_width * margin))
        bottom = min(height, int(y2 + box_height * margin))
        return image.crop((left, top, right, bottom)), [left, top, right, bottom]


class VehicleAttrClassifier:
    """PP-Vehicle 车辆属性模型（PULC PPLCNet，来自 PaddleClas）。

    预处理必须与 PaddleClas 官方训练配置一致
    （ppcls/configs/PULC/vehicle_attribute/PPLCNet_x1_0.yaml）：
    - DecodeImage to_rgb=True：输入是 RGB 通道顺序。按 deploy 流程的 BGR
      惯例喂图会让红/蓝完全互换（红色货车被识别成 blue，实测复现）；
    - ResizeImage size=[256, 192]，即宽 256、高 192（对应导出模型
      infer_cfg.yml 的 target_size [192, 256] = [h, w]，deploy 的 Resize
      按 (w, h) 展开）。宽高写反会让特征进一步退化；
    - NormalizeImage：先乘 1/255，再减 mean [0.485,0.456,0.406]、除
      std [0.229,0.224,0.225]，HWC 转 CHW。
    输出 10 种颜色 + 9 种车型及其置信度，颜色/车型各自 argmax 过阈值。
    """

    COLOR_LIST = ("yellow", "orange", "green", "gray", "red", "blue",
                  "white", "golden", "brown", "black")
    TYPE_LIST = ("sedan", "suv", "van", "hatchback", "mpv", "pickup",
                 "bus", "truck", "estate")

    def __init__(self, model_dir: Path, device: str = "GPU",
                 color_threshold: float = 0.5, type_threshold: float = 0.5):
        self.model_dir = Path(model_dir).resolve()
        if not (self.model_dir / "infer_cfg.yml").is_file():
            raise FileNotFoundError(f"车辆属性模型目录缺少 infer_cfg.yml：{self.model_dir}")
        self.color_threshold = color_threshold
        self.type_threshold = type_threshold
        self.model_version = f"paddledet:{self.model_dir.name}"
        import paddle
        from paddle.inference import Config, create_predictor

        config = Config(
            str(self.model_dir / "model.pdmodel"),
            str(self.model_dir / "model.pdiparams"),
        )
        if device.upper() == "GPU":
            config.enable_use_gpu(200, 0)
        else:
            config.disable_gpu()
            config.enable_mkldnn()
        if hasattr(config, "enable_new_ir"):
            config.enable_new_ir(False)  # legacy model.pdmodel
        self.predictor = create_predictor(config)
        input_names = self.predictor.get_input_names()
        self.input_name = input_names[0]
        self.output_name = self.predictor.get_output_names()[0]

    def predict(self, image: Image.Image) -> dict[str, Any]:
        import cv2

        # PULC 训练用 to_rgb=True：保持 RGB 顺序，不要转 BGR。
        rgb = np.asarray(image.convert("RGB"))
        # 官方 Resize（keep_ratio=false）：target_size [h, w] = [192, 256]。
        resized = cv2.resize(rgb, (256, 192), interpolation=cv2.INTER_LINEAR)
        scaled = resized.astype("float32") / 255.0
        scaled -= np.array([0.485, 0.456, 0.406], dtype="float32")
        scaled /= np.array([0.229, 0.224, 0.225], dtype="float32")
        chw = scaled.transpose(2, 0, 1)[np.newaxis, ...]

        handle = self.predictor.get_input_handle(self.input_name)
        handle.copy_from_cpu(chw)
        self.predictor.run()
        scores = self.predictor.get_output_handle(self.output_name).copy_to_cpu()
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)

        color_idx = int(np.argmax(scores[:10]))
        type_idx = int(np.argmax(scores[10:]))
        color = self.COLOR_LIST[color_idx] if scores[color_idx] >= self.color_threshold else ""
        vehicle_type = (self.TYPE_LIST[type_idx]
                        if scores[type_idx + 10] >= self.type_threshold else "")
        return {
            "color": color,
            "color_conf": round(float(scores[color_idx]), 4),
            "type": vehicle_type,
            "type_conf": round(float(scores[type_idx + 10]), 4),
        }


def resolve_active_reid_weights(requested: Path) -> tuple[Path, str]:
    """解析实际启用的 FastReID 权重路径与版本标识。

    若命令行指向默认基线权重（veri_sbs_R50-ibn.pth），且同目录下存在由
    finetune_reid.py 验证并激活的 active_reid.json，则自动切换至微调权重。
    """
    req = Path(requested).resolve()
    active_meta = req.parent / "active_reid.json"
    if req.name == "veri_sbs_R50-ibn.pth" and active_meta.is_file():
        try:
            meta = json.loads(active_meta.read_text(encoding="utf-8"))
            cand = Path(meta.get("weights", ""))
            if not cand.is_absolute():
                cand = (req.parent / cand).resolve()
            if cand.is_file():
                ver = str(meta.get("model_version") or f"fastreid:{cand.name}")
                return cand, ver
        except Exception:
            pass
    return req, f"fastreid:{req.name}"


class FastReIDExtractor:
    """使用 FastReID DefaultPredictor 生成归一化 embedding。"""

    def __init__(self, config_file: Path, weights: Path, device: str = "cuda:0"):
        self.config_file = Path(config_file).resolve()
        self.weights, self.model_version = resolve_active_reid_weights(weights)
        if not self.config_file.is_file():
            raise FileNotFoundError(f"FastReID 配置不存在：{self.config_file}")
        if not self.weights.is_file():
            raise FileNotFoundError(f"FastReID 权重不存在：{self.weights}")
        if importlib.util.find_spec("fastreid") is None:
            raise RuntimeError(
                "未安装 fastreid。请将 PYTHONPATH 指向 third_party/fast-reid 后运行。"
            )
        from fastreid.config import get_cfg
        from fastreid.engine import DefaultPredictor

        cfg = get_cfg()
        cfg.merge_from_file(str(self.config_file))
        cfg.MODEL.WEIGHTS = str(self.weights)
        cfg.MODEL.DEVICE = device
        cfg.freeze()
        self.cfg = cfg
        self.predictor = DefaultPredictor(cfg)

    def extract(self, image: Image.Image) -> np.ndarray:
        import cv2
        import torch

        # FastReID 的 DefaultPredictor 文档示例仍写 BGR ndarray，但当前实现实际
        # 接收已经 resize 的 NCHW torch.Tensor；这里与官方 demo/predictor.py
        # 保持一致，并转换为模型训练使用的 RGB 顺序。
        rgb = np.asarray(image.convert("RGB"))
        test_height, test_width = self.cfg.INPUT.SIZE_TEST
        resized = cv2.resize(rgb, (test_width, test_height), interpolation=cv2.INTER_CUBIC)
        tensor = torch.as_tensor(
            resized.astype("float32").transpose(2, 0, 1)
        ).unsqueeze(0)
        output = self.predictor(tensor)
        if isinstance(output, dict):
            if "features" in output:
                output = output["features"]
            elif "embedding" in output:
                output = output["embedding"]
            else:
                output = next(iter(output.values()))
        if hasattr(output, "detach"):
            output = output.detach().cpu().numpy()
        feature = np.asarray(output, dtype=np.float32).reshape(-1)
        if not feature.size:
            raise RuntimeError("FastReID 没有返回 embedding")
        return feature / (np.linalg.norm(feature) + 1e-9)


def aggregate_order_attributes(db: sqlite3.Connection) -> int:
    """订单级属性多数投票：降噪用，写入 order_attributes，不覆盖单图证据。

    按 (park, order_id) 分组：不同园区可能使用同一套系统导致订单号撞号，
    投票只在园区内进行。表结构（含老表迁移）由 build_db.ensure_order_attributes_schema
    统一负责。
    """
    build_db.ensure_order_attributes_schema(db)
    rows = db.execute(
        """SELECT coalesce(park,'') AS park, order_id, vehicle_color, vehicle_color_conf,
                  vehicle_type, vehicle_type_conf
           FROM captures
           WHERE coalesce(order_id,'')!='' AND coalesce(capture_status,'vehicle')!='no_vehicle'
             AND (coalesce(vehicle_color,'')!='' OR coalesce(vehicle_type,'')!='')
             AND coalesce(park,'') NOT LIKE ?""",
        (build_db.QUARANTINE_PARK_LIKE,),
    ).fetchall()
    by_order: dict[tuple[str, str], list[tuple]] = {}
    for row in rows:
        by_order.setdefault((row[0], row[1]), []).append(row[2:])
    now = datetime.now().isoformat(timespec="seconds")
    updated = 0
    for (park, order_id), items in by_order.items():
        colors: dict[str, float] = {}
        types: dict[str, float] = {}
        for color, color_conf, vtype, type_conf in items:
            if color:
                colors[color] = colors.get(color, 0.0) + max(0.05, float(color_conf or 0))
            if vtype:
                types[vtype] = types.get(vtype, 0.0) + max(0.05, float(type_conf or 0))
        best_color = max(colors, key=lambda k: colors[k]) if colors else ""
        best_type = max(types, key=lambda k: types[k]) if types else ""
        color_conf = round(colors[best_color] / len(items), 4) if best_color else 0.0
        type_conf = round(types[best_type] / len(items), 4) if best_type else 0.0
        db.execute(
            """INSERT INTO order_attributes
                 (park, order_id, vehicle_color, vehicle_color_conf,
                  vehicle_type, vehicle_type_conf, sample_count, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(park, order_id) DO UPDATE SET
                 vehicle_color=excluded.vehicle_color,
                 vehicle_color_conf=excluded.vehicle_color_conf,
                 vehicle_type=excluded.vehicle_type,
                 vehicle_type_conf=excluded.vehicle_type_conf,
                 sample_count=excluded.sample_count,
                 updated_at=excluded.updated_at""",
            (park, order_id, best_color, color_conf, best_type, type_conf,
             len(items), now),
        )
        updated += 1
    db.commit()
    return updated


def video_frame_height(image: Image.Image) -> int:
    """剥离抓拍图底部纯黑 OSD 文字条，返回有效视频画面的像素高度。

    与 build_db._find_black_footer_y 同口径：若图像底部 30% 存在 >=60px 连续纯黑带
    （灰阶 <20 的像素占比 >=45%），返回其上边界行号；否则返回整图高度。
    """
    width, height = image.size
    if height < 120:
        return height
    y_start = int(height * 0.70)
    tail = np.asarray(image.crop((0, y_start, width, height)).convert("L"))
    black_frac = (tail < 20).mean(axis=1)
    y_rel = tail.shape[0]
    for row_idx in range(tail.shape[0] - 1, -1, -1):
        if black_frac[row_idx] >= 0.45:
            y_rel = row_idx
        else:
            break
    y_abs = y_start + y_rel
    return y_abs if (height - y_abs) >= 60 else height


def load_camera_roi_rules(db: sqlite3.Connection) -> list[dict[str, Any]]:
    """读取已启用的机位 ROI 规则（按 park/camera/stages 过滤主车或排除固定停车位）。"""
    try:
        rows = db.execute(
            """SELECT id, coalesce(park,'') AS park, camera, coalesce(stages,'') AS stages,
                      coalesce(mode,'include') AS mode, roi,
                      coalesce(min_area, 0.004) AS min_area,
                      coalesce(min_overlap, 0.82) AS min_overlap,
                      coalesce(note,'') AS note
               FROM camera_roi_rules WHERE coalesce(enabled, 1)=1 ORDER BY id"""
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    rules: list[dict[str, Any]] = []
    for r in rows:
        try:
            roi = [float(v) for v in json.loads(r["roi"])]
            if len(roi) != 4 or roi[2] <= roi[0] or roi[3] <= roi[1]:
                continue
        except (TypeError, ValueError):
            continue
        stage_set = {s.strip() for s in str(r["stages"] or "").split(",") if s.strip()}
        rules.append({
            "id": int(r["id"]),
            "park": str(r["park"] or ""),
            "camera": str(r["camera"] or ""),
            "stages": stage_set,
            "mode": str(r["mode"] or "include").lower(),
            "roi": roi,
            "min_area": float(r["min_area"]),
            "min_overlap": float(r["min_overlap"]),
            "note": str(r["note"] or ""),
        })
    return rules


def match_camera_roi_rules(
    rules: list[dict[str, Any]],
    park: str,
    osd_camera: str,
    stage: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按 (park, osd_camera, stage) 匹配生效的 (include_rules, exclude_rules)。

    同模式下若存在指定园区的规则，优先于通配园区（park=''）规则。
    """
    if not rules or not osd_camera:
        return [], []
    inc_exact, inc_any = [], []
    exc_exact, exc_any = [], []
    for r in rules:
        if r["camera"] != osd_camera:
            continue
        if r["stages"] and stage not in r["stages"]:
            continue
        if r["park"] and r["park"] != park:
            continue
        is_exact = bool(r["park"])
        if r["mode"] == "exclude":
            (exc_exact if is_exact else exc_any).append(r)
        else:
            (inc_exact if is_exact else inc_any).append(r)
    return (inc_exact or inc_any), (exc_exact or exc_any)


def filter_detections_by_camera_roi(
    detections: list[dict[str, Any]],
    width: int,
    video_h: int,
    include_rules: list[dict[str, Any]],
    exclude_rules: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按机位 ROI 规则过滤检测框（坐标系为剥离黑底 OSD 后的纯画面宽高）。

    - exclude：框中心落在排除区内且 重叠面积/框面积 >= min_overlap 时剔除（避免靠墙停放
      的无关车辆被选为主车，同时不误伤主体伸入车道的近景/行驶车辆）；
    - include：仅保留中心落在有效区内且纯画面面积占比 >= min_area 的目标（如远景地磅区）。
    """
    meta: dict[str, Any] = {
        "active_include": bool(include_rules),
        "active_exclude": bool(exclude_rules),
        "roi_anchor": None,
        "min_area": 0.02,
        "excluded_count": 0,
        "reject_reason": "",
    }
    if not detections or (not include_rules and not exclude_rules):
        return detections, meta
    w = float(max(1, width))
    h = float(max(1, video_h))

    kept: list[dict[str, Any]] = []
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        nx1, ny1, nx2, ny2 = x1 / w, y1 / h, x2 / w, y2 / h
        cx, cy = (nx1 + nx2) / 2.0, (ny1 + ny2) / 2.0
        narea = max(0.0, (nx2 - nx1) * (ny2 - ny1))
        is_excluded = False
        for rule in exclude_rules:
            rx1, ry1, rx2, ry2 = rule["roi"]
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                ix = max(0.0, min(nx2, rx2) - max(nx1, rx1))
                iy = max(0.0, min(ny2, ry2) - max(ny1, ry1))
                ioa = (ix * iy) / max(narea, 1e-9)
                if ioa >= rule["min_overlap"]:
                    is_excluded = True
                    break
        if is_excluded:
            meta["excluded_count"] += 1
            continue
        kept.append(det)

    if not kept:
        meta["reject_reason"] = "机位排除区内无关车辆，无有效主车"
        return [], meta

    if include_rules:
        in_roi: list[dict[str, Any]] = []
        matched_rule: dict[str, Any] | None = None
        for det in kept:
            x1, y1, x2, y2 = det["box"]
            nx1, ny1, nx2, ny2 = x1 / w, y1 / h, x2 / w, y2 / h
            cx, cy = (nx1 + nx2) / 2.0, (ny1 + ny2) / 2.0
            narea = max(0.0, (nx2 - nx1) * (ny2 - ny1))
            for rule in include_rules:
                rx1, ry1, rx2, ry2 = rule["roi"]
                if rx1 <= cx <= rx2 and ry1 <= cy <= ry2 and narea >= rule["min_area"]:
                    in_roi.append(det)
                    if matched_rule is None:
                        matched_rule = rule
                    break
        if not in_roi:
            meta["reject_reason"] = "机位ROI有效区内未检测到主车"
            return [], meta
        rx1, ry1, rx2, ry2 = matched_rule["roi"]
        meta["roi_anchor"] = ((rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0)
        meta["min_area"] = min(r["min_area"] for r in include_rules)
        return in_roi, meta

    return kept, meta


def reset_roi_affected_captures(
    db_path: Path,
    park: str = "",
    camera: str = "",
    stages: str = "",
) -> dict[str, int]:
    """按已启用的 camera_roi_rules 清空命中抓拍的检测/属性/车牌/特征，供增量局部重跑。

    保护人工框选（manual_box_edits）与隔离园区；人工已标车牌/颜色/车型仍由后续阶段保留。
    """
    db = sqlite3.connect(db_path, timeout=60)
    db.isolation_level = None
    db.row_factory = sqlite3.Row
    build_db.ensure_schema(db)
    rules = load_camera_roi_rules(db)
    stage_filter = {s.strip() for s in (stages or "").split(",") if s.strip()}
    if not rules:
        db.close()
        return {"rules": 0, "reset": 0}

    rows = db.execute(
        """SELECT id, coalesce(park,'') AS park, coalesce(osd_camera,'') AS osd_camera,
                  coalesce(stage,'') AS stage, coalesce(osd_plate,'') AS osd_plate
           FROM captures
           WHERE coalesce(osd_camera,'')!=''
             AND coalesce(park,'') NOT LIKE ?
             AND id NOT IN (SELECT capture_id FROM manual_box_edits)""",
        (build_db.QUARANTINE_PARK_LIKE,),
    ).fetchall()
    man_plates: dict[int, str] = {}
    try:
        for r in db.execute(
            "SELECT capture_id, corrected_plate FROM capture_annotations WHERE coalesce(corrected_plate,'')!=''"
        ):
            man_plates[int(r[0])] = str(r[1])
    except sqlite3.OperationalError:
        pass

    target_ids: list[tuple[int, str]] = []
    for r in rows:
        if park and r["park"] != park:
            continue
        if camera and r["osd_camera"] != camera:
            continue
        if stage_filter and r["stage"] not in stage_filter:
            continue
        inc, exc = match_camera_roi_rules(rules, r["park"], r["osd_camera"], r["stage"])
        if inc or exc:
            target_ids.append((int(r["id"]), str(r["osd_plate"] or "")))

    for cid, osd_plate in target_ids:
        db.execute("DELETE FROM vehicle_instances WHERE capture_id=?", (cid,))
        mp = man_plates.get(cid, "")
        if mp:
            pf, pconf, psrc = mp, 1.0, "人工标注"
        elif osd_plate:
            pf, pconf, psrc = osd_plate, 0.7, "摄像头OSD"
        else:
            pf, pconf, psrc = None, None, ""
        db.execute(
            """UPDATE captures SET
                 vehicle_crop_path=NULL, vehicle_box=NULL, crop_source=NULL,
                 vehicle_det_score=NULL, detection_count=NULL,
                 vehicle_color=NULL, vehicle_color_conf=NULL,
                 vehicle_type=NULL, vehicle_type_conf=NULL, attr_model_version=NULL,
                 lpr_plate=NULL, lpr_conf=NULL, lpr_attempted_at=NULL,
                 plate_final=?, plate_confidence=?, recognition_source=?,
                 reid_embedding=NULL, reid_source=NULL,
                 capture_status='vehicle', status_reason=NULL
               WHERE id=?""",
            (pf, pconf, psrc, cid),
        )
    db.close()
    return {"rules": len(rules), "reset": len(target_ids)}


def detect_pass(
    db_path: Path,
    output_dir: Path,
    detector: "PaddleVehicleCropper",
    attr: "VehicleAttrClassifier | None",
    limit: int = 0,
    force: bool = False,
) -> dict[str, int]:
    """阶段一（PaddleDetection）：检测、裁剪、车辆属性。

    与 FastReID 分进程运行：GPU 版 torch 与 paddlepaddle-gpu 各自捆绑不同
    小版本的 cuDNN DLL，同进程加载必然冲突（WinError 127），拆开后各自完整
    可用。本阶段不 import torch。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    # OCR/服务可能并发访问同一数据库：自动提交 + 放宽锁等待，避免长事务互顶。
    db = sqlite3.connect(db_path, timeout=60)
    db.isolation_level = None
    db.row_factory = sqlite3.Row
    # 新增列（如 vehicle_det_score）由 schema 迁移保证，不依赖手工执行 build_db。
    build_db.ensure_schema(db)
    if force:
        db.execute("DELETE FROM vehicle_instances")
    # 断点续跑：有 instance 记录的图片视为已处理（每车一条记录）；
    # 已被属性复核拆出/标记的帧也不再被检测重跑覆盖（复核结论优先）；
    # 人工框选修正过的帧永不重检（manual_box_edits，force 重跑也不覆盖）。
    # 隔离园区（共用大门去重落败副本）不再消耗 GPU。
    where = ("coalesce(capture_status,'vehicle')!='no_vehicle' "
             "AND (status_reason IS NULL OR status_reason NOT LIKE '%与订单主车不符%') "
             "AND id NOT IN (SELECT DISTINCT capture_id FROM vehicle_instances) "
             "AND id NOT IN (SELECT capture_id FROM manual_box_edits) "
             "AND coalesce(park,'') NOT LIKE ?")
    if not force:
        # 已有裁剪图的帧是早期版本的检测产物，不可能再产生实例记录；
        # 不排除会永久挂起在待处理队列里（每轮 GPU 都被重选又跳过）。
        where += " AND vehicle_crop_path IS NULL"
    sql = (f"SELECT id, filepath, coalesce(park,'') AS park, "
           f"coalesce(osd_camera,'') AS osd_camera, coalesce(stage,'') AS stage "
           f"FROM captures WHERE {where} "
           "ORDER BY date, order_id, stage_rank, filename")
    params: tuple[Any, ...] = (build_db.QUARANTINE_PARK_LIKE,)
    if limit:
        sql += " LIMIT ?"
        params = (build_db.QUARANTINE_PARK_LIKE, limit)
    roi_rules = load_camera_roi_rules(db)
    rows = db.execute(sql, params).fetchall()
    processed = no_vehicle = skipped = 0
    print(
        f"[detect] 开始处理 {len(rows)} 张抓拍（生效机位ROI规则 {len(roi_rules)} 条）："
        "PaddleDetection 检测/裁剪 -> 车辆属性；未检测到车辆的图片会标记 no_vehicle 并跳过。",
        flush=True,
    )
    for row in rows:
        capture_id = int(row["id"])
        source = build_db.resolve_stored_path(row["filepath"])
        if not source.is_file():
            # 原始照片缺失（归档清理/复制遗漏）是永久状态：标记后不再进入
            # 待处理队列，否则该帧每轮 GPU 都被选中又跳过，待处理数永不清零。
            db.execute(
                """UPDATE captures SET capture_status='no_vehicle',
                          status_reason='原始照片缺失，无法检测'
                   WHERE id=?""",
                (capture_id,),
            )
            skipped += 1
            continue
        try:
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            width, height = image.size
            stage = str(row["stage"] or "")
            detections = detector.detect(image)
            # 入磅/出磅俯拍满载粮车车尾得分常落在 0.20~0.34：常规阈值 0.35 漏检时
            # 降到 0.20 复检一次（仅保留面积 >=2% 的前景大框，防空磅误检）。
            if not detections and stage in ("入磅", "出磅") and detector.threshold > 0.20:
                low_dets = detector.detect(image, min_score=0.20)
                detections = [
                    d for d in low_dets
                    if max(0.0, (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
                    >= width * height * 0.02
                ]
            db.execute("UPDATE captures SET detection_count=? WHERE id=?",
                       (len(detections), capture_id))
            if not detections:
                db.execute(
                    """UPDATE captures SET capture_status='no_vehicle',
                              status_reason='PaddleDetection 未检测到车辆',
                              vehicle_crop_path=NULL, reid_embedding=NULL,
                              reid_source=NULL, crop_source=NULL,
                              vehicle_det_score=NULL
                       WHERE id=?""",
                    (capture_id,),
                )
                no_vehicle += 1
                continue
            park = str(row["park"] or "")
            osd_camera = str(row["osd_camera"] or "")
            inc_rules, exc_rules = match_camera_roi_rules(roi_rules, park, osd_camera, stage)
            video_h = video_frame_height(image) if (inc_rules or exc_rules) else height
            detections, roi_meta = filter_detections_by_camera_roi(
                detections, width, video_h, inc_rules, exc_rules
            )
            if not detections:
                db.execute(
                    """UPDATE captures SET capture_status='no_vehicle',
                              status_reason=?,
                              vehicle_crop_path=NULL, vehicle_box=NULL,
                              reid_embedding=NULL, reid_source=NULL,
                              crop_source=NULL, vehicle_det_score=NULL
                       WHERE id=?""",
                    (roi_meta["reject_reason"] or "机位ROI规则过滤后无有效车辆", capture_id),
                )
                no_vehicle += 1
                continue
            min_cand_area = roi_meta["min_area"] if roi_meta["active_include"] else 0.015
            min_inst_area = roi_meta["min_area"] if roi_meta["active_include"] else 0.02
            # 若存在多个候选框且启用属性模型：先对前 6 个有效框跑属性（后续建档直接复用，
            # 零额外推理开销），让 choose_main 在过磅场景优先选中前景货车而非场边小轿车。
            cand_cache: dict[int, tuple[Image.Image, list[int], dict[str, Any] | None]] = {}
            cand_attrs: list[dict[str, Any] | None] = [None] * len(detections)
            if attr is not None and len(detections) > 1:
                eval_count = 0
                for idx, det in enumerate(detections):
                    x1, y1, x2, y2 = det["box"]
                    if eval_count >= 6:
                        break
                    if idx > 0 and (det["score"] < 0.35 or (x2 - x1) * (y2 - y1) < width * video_h * min_cand_area):
                        continue
                    c_img, c_box = detector.crop(image, det)
                    c_attr = attr.predict(c_img)
                    cand_cache[idx] = (c_img, c_box, c_attr)
                    cand_attrs[idx] = c_attr
                    eval_count += 1
            chosen = detector.choose_main(
                detections, width, height, attrs=cand_attrs if cand_cache else None, stage=stage,
                anchor=roi_meta["roi_anchor"],
                disable_tiny_penalty=roi_meta["active_include"],
                ref_height=video_h,
            )
            chosen_idx = detections.index(chosen)
            if chosen_idx in cand_cache:
                crop, box, cached_attr = cand_cache[chosen_idx]
            else:
                crop, box = detector.crop(image, chosen)
                cached_attr = attr.predict(crop) if attr is not None else None
            crop_path = output_dir / f"{capture_id:08d}.jpg"
            crop.save(crop_path, "JPEG", quality=94, optimize=True)
            attr_values: list[Any] = [None, None, None, None, None]
            if cached_attr is not None and attr is not None:
                attr_values = [
                    cached_attr["color"] or None, cached_attr["color_conf"],
                    cached_attr["type"] or None, cached_attr["type_conf"],
                    attr.model_version,
                ]
            # 记录相对于数据库目录的路径，便于把 app 目录整体复制到甲方环境。
            stored_crop_path = Path(
                os.path.relpath(crop_path.resolve(), Path(db_path).resolve().parent)
            ).as_posix()
            db.execute(
                """UPDATE captures SET vehicle_crop_path=?, vehicle_box=?, crop_source=?,
                           vehicle_det_score=?, detection_count=detection_count,
                           vehicle_color=coalesce(?, vehicle_color),
                           vehicle_color_conf=coalesce(?, vehicle_color_conf),
                           vehicle_type=coalesce(?, vehicle_type),
                           vehicle_type_conf=coalesce(?, vehicle_type_conf),
                           attr_model_version=coalesce(?, attr_model_version),
                           capture_status='vehicle',
                           processed_at=?
                   WHERE id=?""",
                (stored_crop_path, json.dumps(box), "PaddleDetection",
                 float(chosen["score"]),
                 *attr_values,
                 datetime.now().isoformat(timespec="seconds"), capture_id),
            )
            # ---- 每车一条记录：同帧其余检测目标各自建档（无关车辆由此分开）。
            # 主体车辆为 instance_index=0，其余按分数取至多 5 个
            # （分数 >=0.5 且面积 >=min_inst_area，过滤边缘碎片框）。
            instance_index = 0
            db.execute(
                """INSERT INTO vehicle_instances
                     (capture_id, instance_index, crop_path, vehicle_box, vehicle_det_score,
                      vehicle_color, vehicle_color_conf, vehicle_type, vehicle_type_conf,
                      attr_model_version)
                   VALUES (?, 0, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (capture_id, stored_crop_path, json.dumps(box), float(chosen["score"]),
                 *attr_values),
            )
            for idx, det in enumerate(detections):
                if det is chosen:
                    continue
                if det["score"] < 0.5:
                    continue
                x1, y1, x2, y2 = det["box"]
                if (x2 - x1) * (y2 - y1) < width * video_h * min_inst_area:
                    continue
                if instance_index >= 5:
                    break
                instance_index += 1
                if idx in cand_cache:
                    inst_crop, inst_box, inst_cached = cand_cache[idx]
                else:
                    inst_crop, inst_box = detector.crop(image, det)
                    inst_cached = attr.predict(inst_crop) if attr is not None else None
                inst_path = output_dir / f"{capture_id}_{instance_index:02d}.jpg"
                inst_crop.save(inst_path, "JPEG", quality=94, optimize=True)
                inst_stored = Path(
                    os.path.relpath(inst_path.resolve(), Path(db_path).resolve().parent)
                ).as_posix()
                inst_attr: list[Any] = [None, None, None, None, None]
                if inst_cached is not None and attr is not None:
                    inst_attr = [
                        inst_cached["color"] or None, inst_cached["color_conf"],
                        inst_cached["type"] or None, inst_cached["type_conf"],
                        attr.model_version,
                    ]
                db.execute(
                    """INSERT INTO vehicle_instances
                         (capture_id, instance_index, crop_path, vehicle_box, vehicle_det_score,
                          vehicle_color, vehicle_color_conf, vehicle_type, vehicle_type_conf,
                          attr_model_version)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (capture_id, instance_index, inst_stored, json.dumps(inst_box),
                     float(det["score"]), *inst_attr),
                )
            processed += 1
            if processed % 50 == 0:
                db.commit()
                print(f"[detect] 已处理 {processed}/{len(rows)}", flush=True)
        except Exception as exc:  # 单张失败不影响断点续跑
            skipped += 1
            print(f"[detect] 跳过抓拍 #{capture_id}: {exc}", flush=True)
    db.commit()
    db.close()
    return {"selected": len(rows), "cropped": processed,
            "no_vehicle": no_vehicle, "skipped": skipped}


def attr_pass(
    db_path: Path,
    attr: "VehicleAttrClassifier",
    limit: int = 0,
    force: bool = False,
) -> dict[str, int]:
    """仅重算车辆属性：读取已生成的裁剪图，不重新检测。

    预处理规则变更（如 RGB/宽高修正）后用它快速刷新 4091 张已有裁剪，
    避免重跑耗时的 PaddleDetection 阶段；完成后重建订单级属性投票。
    """
    db = sqlite3.connect(db_path, timeout=60)
    db.isolation_level = None
    db.row_factory = sqlite3.Row
    where = ("c.vehicle_crop_path IS NOT NULL "
             "AND coalesce(c.capture_status,'vehicle')!='no_vehicle' "
             "AND coalesce(c.park,'') NOT LIKE :qpark")
    if not force:
        where += " AND c.attr_model_version IS NULL"
    sql = (f"SELECT c.id, c.vehicle_crop_path, "
           f"coalesce(ca.corrected_color,'') AS man_color, "
           f"coalesce(ca.corrected_type,'') AS man_type "
           f"FROM captures c "
           f"LEFT JOIN capture_annotations ca ON ca.capture_id=c.id "
           f"WHERE {where} "
           f"ORDER BY c.id")
    params: dict[str, Any] = {"qpark": build_db.QUARANTINE_PARK_LIKE}
    if limit:
        sql += " LIMIT :limit"
        params["limit"] = limit
    rows = db.execute(sql, params).fetchall()
    processed = skipped = 0
    print(f"[attr] 开始处理 {len(rows)} 张裁剪：车辆属性（颜色/车型+置信度）。", flush=True)
    for row in rows:
        capture_id = int(row["id"])
        crop_path = resolve_crop_path(db_path, row["vehicle_crop_path"])
        if not crop_path.is_file():
            skipped += 1
            continue
        try:
            with Image.open(crop_path) as opened:
                crop = ImageOps.exif_transpose(opened).convert("RGB")
            result = attr.predict(crop)
            # 人工已标的颜色/车型不被自动属性覆盖
            man_color = build_db.normalize_color(row["man_color"])
            man_type = build_db.normalize_type(row["man_type"])
            final_color = man_color or (result["color"] or None)
            final_color_conf = 1.0 if man_color else result["color_conf"]
            final_type = man_type or (result["type"] or None)
            final_type_conf = 1.0 if man_type else result["type_conf"]
            db.execute(
                """UPDATE captures SET vehicle_color=?, vehicle_color_conf=?,
                          vehicle_type=?, vehicle_type_conf=?, attr_model_version=?
                   WHERE id=?""",
                (final_color, final_color_conf,
                 final_type, final_type_conf,
                 attr.model_version, capture_id),
            )
            db.execute(
                """UPDATE vehicle_instances SET vehicle_color=?, vehicle_color_conf=?,
                          vehicle_type=?, vehicle_type_conf=?, attr_model_version=?
                   WHERE capture_id=? AND instance_index=0""",
                (final_color, final_color_conf,
                 final_type, final_type_conf,
                 attr.model_version, capture_id),
            )
            processed += 1
            if processed % 200 == 0:
                print(f"[attr] 已处理 {processed}/{len(rows)}", flush=True)
        except Exception as exc:
            skipped += 1
            print(f"[attr] 跳过抓拍 #{capture_id}: {exc}", flush=True)
    order_count = aggregate_order_attributes(db)
    db.close()
    print(f"订单级属性投票完成：{order_count} 个订单", flush=True)
    return {"selected": len(rows), "processed": processed, "skipped": skipped}


class PlateLPR:
    """PP-Vehicle 官方车牌识别（ch_PP-OCRv3_det + ch_PP-OCRv3_rec）。

    复用 third_party/PaddleDetection/deploy/pipeline/ppvehicle 的官方实现
    （vehicle_plate.PlateDetector/TextRecognizer、DB 后处理、透视裁剪），
    仅去掉命令行参数外壳。输入是第 8 步的车辆裁剪图（BGR ndarray），
    输出中文车牌文本与识别置信度（不做官方的省份转拼音前缀，便于入库比对）。
    """

    def __init__(self, det_model_dir: Path, rec_model_dir: Path,
                 word_dict_path: Path, device: str = "GPU"):
        self.det_model_dir = Path(det_model_dir).resolve()
        self.rec_model_dir = Path(rec_model_dir).resolve()
        for path in (self.det_model_dir, self.rec_model_dir):
            if not (path / "inference.pdmodel").is_file():
                raise FileNotFoundError(f"车牌模型缺少 inference.pdmodel：{path}")
        if not Path(word_dict_path).is_file():
            raise FileNotFoundError(f"车牌识别字典不存在：{word_dict_path}")
        self.model_version = "paddledet:ch_PP-OCRv3_plate"

        plate_root = Path(word_dict_path).resolve().parent
        deploy_root = plate_root.parent.parent  # deploy/pipeline/ppvehicle -> deploy
        import sys
        if str(deploy_root) not in sys.path:
            sys.path.insert(0, str(deploy_root))
        from pipeline.ppvehicle import vehicle_plate as vp

        args = argparse.Namespace(
            device=device.upper(), run_mode="paddle", trt_min_shape=1,
            trt_max_shape=1280, trt_opt_shape=640, trt_calib_mode=False,
            cpu_threads=1, enable_mkldnn=False,
        )
        cfg = {
            "det_model_dir": str(self.det_model_dir),
            "rec_model_dir": str(self.rec_model_dir),
            # 车牌裁剪图普遍较小（车牌仅20~40像素），官方默认 736/min 放大不足
            # 会大面积漏检；提到 1280 后小图放大更充分（limit_type=min 不缩大图）。
            "det_limit_side_len": 1280,
            "det_limit_type": "min",
            "rec_image_shape": [3, 48, 320],
            "rec_batch_num": 6,
            "word_dict_path": str(word_dict_path),
        }
        self.detector = vp.PlateDetector(args, cfg)
        self.recognizer = vp.TextRecognizer(args, cfg, use_gpu=device.upper() == "GPU")
        self._get_rotate_crop_image = vp.get_rotate_crop_image
        # 官方 2022 代码仍使用 np.int 别名（NumPy 1.24 起移除）。
        if not hasattr(np, "int"):
            np.int = int

    @staticmethod
    def _trim_osd_footer(bgr: "np.ndarray") -> "np.ndarray":
        """若车辆裁剪图底部带入了 NVR 纯黑 OSD 叠字条（如 00002721.jpg），先裁掉
        底条再做车牌检测，避免底条白字抢占检测框或被误识别成车牌。"""
        import cv2

        h = bgr.shape[0]
        if h < 120:
            return bgr
        y_start = int(h * 0.72)
        gray = cv2.cvtColor(bgr[y_start:, :], cv2.COLOR_BGR2GRAY)
        black_frac = (gray < 20).mean(axis=1)
        y_rel = gray.shape[0]
        for r in range(gray.shape[0] - 1, -1, -1):
            if black_frac[r] >= 0.45:
                y_rel = r
            else:
                break
        y_abs = y_start + y_rel
        # 底条高度 >=25px 且裁剪后剩余车身仍 >=60% 高度时裁掉
        if h - y_abs >= 25 and y_abs >= int(h * 0.60):
            return bgr[:y_abs, :]
        return bgr

    def recognize(self, bgr: "np.ndarray") -> dict[str, Any]:
        """识别一张车辆裁剪图中的车牌，返回最佳候选。"""
        clean_bgr = self._trim_osd_footer(bgr)
        boxes_batch, _ = self.detector.predict_image([clean_bgr])
        boxes = boxes_batch[0] if boxes_batch else []
        candidates: list[tuple[str, float]] = []
        for box in boxes:
            try:
                crop = self._get_rotate_crop_image(clean_bgr, box)
                rec_res, _ = self.recognizer.predict_text([crop])
                for text, conf in rec_res:
                    text, conf = str(text), float(conf)
                    if 3 <= len(text) <= 9 and conf > 0:
                        candidates.append((text, conf))
            except Exception:
                continue
        if not candidates:
            return {"plate": "", "conf": 0.0, "n_boxes": len(boxes)}
        # 优先完整合法车牌 -> 其次缺省份/少1位部分车牌 -> 其次长度与置信度，
        # 避免非车牌文字（厂标/残留叠字）抢占候选后在 normalize_plate 被清空。
        candidates.sort(
            key=lambda t: (
                bool(build_db.normalize_plate(t[0], allow_partial=False)),
                bool(build_db.normalize_plate(t[0], allow_partial=True)),
                len(t[0]) >= 7,
                t[1],
            ),
            reverse=True,
        )
        text, conf = candidates[0]
        return {"plate": text, "conf": round(conf, 4), "n_boxes": len(boxes)}


def strip_legacy_plate_suffixes(db_path: Path) -> dict[str, int]:
    """原地清理老库中已有车牌末尾的 挂/学/警/港/澳/使/领 尾字（纯 SQL，无需重跑模型）。"""
    import re as _re

    suffix_re = _re.compile(r"[挂学警港澳使领]+$")
    db = sqlite3.connect(db_path, timeout=60)
    cap_updated = inst_updated = 0
    for cid, lp, pf in db.execute(
        """SELECT id, coalesce(lpr_plate,''), coalesce(plate_final,'') FROM captures
           WHERE lpr_plate GLOB '*[挂学警港澳使领]' OR plate_final GLOB '*[挂学警港澳使领]'"""
    ).fetchall():
        new_lp = suffix_re.sub("", lp) if lp else ""
        new_pf = suffix_re.sub("", pf) if pf else ""
        if new_lp != lp or new_pf != pf:
            db.execute(
                "UPDATE captures SET lpr_plate=?, plate_final=? WHERE id=?",
                (new_lp or None, new_pf, cid),
            )
            cap_updated += 1
    for iid, lp in db.execute(
        "SELECT id, coalesce(lpr_plate,'') FROM vehicle_instances WHERE lpr_plate GLOB '*[挂学警港澳使领]'"
    ).fetchall():
        new_lp = suffix_re.sub("", lp)
        if new_lp != lp:
            db.execute("UPDATE vehicle_instances SET lpr_plate=? WHERE id=?", (new_lp or None, iid))
            inst_updated += 1
    db.commit()
    db.close()
    return {"captures_stripped": cap_updated, "instances_stripped": inst_updated}


def reset_unplated_for_retry(
    db_path: Path,
    mode: str = "strict",
    park: str = "",
    date_from: str = "",
) -> dict[str, int]:
    """按指定范围重置空车牌抓拍的 lpr_attempted_at（不按车型过滤，保护人工标注）。

    mode:
    - 'strict': lpr_plate 与 osd_plate 均为空的所有有裁剪图抓拍（正式订单 + 未关联图片，最优先）
    - 'all':    所有 lpr_plate 为空的有裁剪图抓拍（含已有 OSD 但图像模型未出牌者）
    - 'orders': 仅正式订单内 lpr_plate 为空的有裁剪图抓拍
    """
    stripped = strip_legacy_plate_suffixes(db_path)
    db = sqlite3.connect(db_path, timeout=60)
    where = [
        "vehicle_crop_path IS NOT NULL",
        "coalesce(capture_status,'vehicle')!='no_vehicle'",
        "coalesce(lpr_plate,'')=''",
        "coalesce(park,'') NOT LIKE ?",
        "NOT EXISTS (SELECT 1 FROM capture_annotations ca "
        "WHERE ca.capture_id=captures.id AND coalesce(ca.corrected_plate,'')!='')",
    ]
    params: list[Any] = [build_db.QUARANTINE_PARK_LIKE]
    if mode == "strict":
        where.append("coalesce(osd_plate,'')=''")
    elif mode == "orders":
        where.append("coalesce(order_id,'')!='' AND order_id!='未关联图片'")
    elif mode != "all":
        db.close()
        raise ValueError(f"未知的 retry_unplated 模式：{mode}")
    if park:
        where.append("coalesce(park,'')=?")
        params.append(park)
    if date_from:
        where.append("coalesce(date,'')>=?")
        params.append(date_from)
    sql = f"UPDATE captures SET lpr_attempted_at=NULL WHERE {' AND '.join(where)}"
    reset_count = db.execute(sql, params).rowcount
    # 同步重置同帧副车（instance_index>0）仍为空车牌的记录，确保补跑后能触发有牌副车自动设为主车
    inst_where = [
        "instance_index>0",
        "coalesce(lpr_plate,'')=''",
        "capture_id IN (SELECT id FROM captures WHERE coalesce(park,'') NOT LIKE ?"
        + (" AND coalesce(order_id,'')!='' AND order_id!='未关联图片'" if mode == "orders" else "")
        + (" AND coalesce(park,'')=?" if park else "")
        + (" AND coalesce(date,'')>=?" if date_from else "")
        + ")",
    ]
    inst_params: list[Any] = [build_db.QUARANTINE_PARK_LIKE]
    if park:
        inst_params.append(park)
    if date_from:
        inst_params.append(date_from)
    inst_reset = db.execute(
        f"UPDATE vehicle_instances SET lpr_attempted_at=NULL WHERE {' AND '.join(inst_where)}",
        inst_params,
    ).rowcount
    db.commit()
    db.close()
    return {"reset": reset_count, "instances_reset": inst_reset, **stripped}


def _apply_plate_result(
    db: sqlite3.Connection,
    capture_id: int,
    osd_plate: str,
    raw_plate: str,
    lpr_conf: float,
    now_ts: str,
) -> bool:
    """将单张车牌原始识别结果按 3 位起保留+去尾字规则写库，返回是否成功产出车牌。"""
    lpr_plate = build_db.normalize_plate(raw_plate, allow_partial=False)
    # 完整标准车牌置信度 >=0.55 即采用；残缺读数（>=3位主体，如去尾字后的 SY52）
    # 在较高置信度 (>=0.70) 下保留，不再因不足 5 位被丢弃。
    if lpr_plate:
        if len(lpr_plate) < 5 or lpr_conf < 0.55:
            lpr_plate, lpr_conf = "", 0.0
    elif lpr_conf >= 0.70:
        lpr_plate = build_db.normalize_plate(raw_plate, allow_partial=True)
        if len(build_db._plate_body(lpr_plate)) < 3:
            lpr_plate, lpr_conf = "", 0.0
    else:
        lpr_plate, lpr_conf = "", 0.0

    if lpr_plate:
        lpr_is_full = bool(build_db.normalize_plate(lpr_plate, allow_partial=False))
        osd_is_full = bool(build_db.normalize_plate(osd_plate, allow_partial=False))
        if osd_plate and build_db._plate_edit_distance(osd_plate, lpr_plate) <= 1.0:
            source = "OSD+车牌模型一致"
            lpr_conf = min(0.99, lpr_conf + 0.05)
            plate_final = osd_plate if (not lpr_is_full and osd_is_full) else lpr_plate
        elif osd_plate and (lpr_conf < 0.80 or (not lpr_is_full and osd_is_full)):
            source = "OSD文字"
            plate_final = osd_plate
        else:
            source = "车牌模型"
            plate_final = lpr_plate
    else:
        plate_final = osd_plate
        source = "OSD文字" if osd_plate else ""

    db.execute(
        """UPDATE captures SET lpr_plate=?, lpr_conf=?,
                  plate_final=?, plate_confidence=?,
                  lpr_attempted_at=?,
                  recognition_source=CASE
                    WHEN ?!='' THEN ? ELSE recognition_source END
           WHERE id=?""",
        (lpr_plate or None, lpr_conf, plate_final,
         lpr_conf if lpr_plate else None,
         now_ts,
         source, source, capture_id),
    )
    db.execute(
        """UPDATE vehicle_instances
           SET lpr_plate=?, lpr_conf=?, lpr_attempted_at=?
           WHERE capture_id=? AND instance_index=0""",
        (lpr_plate or None, lpr_conf, now_ts, capture_id),
    )
    return bool(lpr_plate)


def _plate_worker_main(
    tasks: list[tuple[int, str, str]],
    det_model_dir: str,
    rec_model_dir: str,
    word_dict_path: str,
    device: str,
    out_queue: Any,
) -> None:
    """多进程车牌推理子进程：只读图片做 PP-OCR 推理，结果回传主进程统一批量写库（无 SQLite 锁冲突）。"""
    import cv2

    try:
        lpr = PlateLPR(Path(det_model_dir), Path(rec_model_dir), Path(word_dict_path), device)
    except Exception as exc:
        out_queue.put(("__init_error__", str(exc)))
        return
    for capture_id, crop_str, osd_plate in tasks:
        crop_path = Path(crop_str)
        if not crop_path.is_file():
            out_queue.put((capture_id, osd_plate, "", 0.0, "missing"))
            continue
        try:
            data = np.fromfile(str(crop_path), dtype=np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                out_queue.put((capture_id, osd_plate, "", 0.0, "decode_err"))
                continue
            res = lpr.recognize(bgr)
            out_queue.put((capture_id, osd_plate, res["plate"], float(res["conf"]), "ok"))
        except Exception as exc:
            out_queue.put((capture_id, osd_plate, "", 0.0, f"err:{exc}"))
    out_queue.put(None)


def plate_pass(
    db_path: Path,
    lpr: PlateLPR | None,
    limit: int = 0,
    force: bool = False,
    workers: int = 1,
    det_model_dir: Path | None = None,
    rec_model_dir: Path | None = None,
    word_dict_path: Path | None = None,
    device: str = "GPU",
) -> dict[str, int]:
    """车牌识别阶段：对车辆裁剪图跑 PP-OCR det+rec，并与 OSD 参考值融合。

    支持：
    - 批量 SQLite 事务提交（每 50 条提交一次，消除逐张 autocommit 磁盘 fsync 瓶颈）；
    - 多进程并发推理（workers > 1，主进程唯一写库，单张 RTX 显卡可达 10~15 张/秒且零精度损失）；
    - 实时进度、速度与预计剩余时间日志输出。
    """
    import cv2

    db = sqlite3.connect(db_path, timeout=60)
    db.row_factory = sqlite3.Row
    where = "vehicle_crop_path IS NOT NULL"
    if not force:
        where += " AND lpr_attempted_at IS NULL"
    # 人工已标车牌的帧不被自动 LPR 覆盖（统一标注面板保护，force 也不覆盖）。
    where += (" AND NOT EXISTS (SELECT 1 FROM capture_annotations ca"
              " WHERE ca.capture_id=captures.id"
              " AND coalesce(ca.corrected_plate,'')!='')")
    where += " AND coalesce(park,'') NOT LIKE :qpark"
    sql = (f"SELECT id, vehicle_crop_path, coalesce(osd_plate,'') AS osd "
           f"FROM captures WHERE {where} ORDER BY id")
    params: dict[str, Any] = {"qpark": build_db.QUARANTINE_PARK_LIKE}
    if limit:
        sql += " LIMIT :limit"
        params["limit"] = limit
    rows = db.execute(sql, params).fetchall()
    total = len(rows)
    if total == 0:
        db.close()
        print("[plate] 无需处理的裁剪图（0 张）。", flush=True)
        return {"selected": 0, "processed": 0, "found": 0, "skipped": 0}

    eff_workers = max(1, int(workers or 1))
    use_mp = (
        eff_workers > 1
        and total >= eff_workers * 2
        and det_model_dir is not None
        and rec_model_dir is not None
        and word_dict_path is not None
    )
    print(
        f"[plate] 开始处理 {total} 张裁剪：PP-OCR 车牌检测+识别"
        f"（并发进程={eff_workers if use_mp else 1}，设备={device}）。",
        flush=True,
    )
    t_start = time.time()
    processed = found = skipped = pending_commit = 0
    log_every = 50 if total < 500 else 100

    def _log_progress(force_log: bool = False) -> None:
        done = processed + skipped
        if not force_log and (done == 0 or done % log_every != 0):
            return
        elapsed = max(0.001, time.time() - t_start)
        rate = done / elapsed
        eta_sec = max(0.0, (total - done) / rate) if rate > 0 else 0.0
        eta_str = f"{eta_sec / 60:.1f} 分钟" if eta_sec >= 60 else f"{eta_sec:.0f} 秒"
        print(
            f"[plate] 进度 {done}/{total} ({done * 100.0 / total:.1f}%) · "
            f"识别出车牌 {found} 张 · 速度 {rate:.2f} 张/秒 · 预计剩余 {eta_str}",
            flush=True,
        )

    if use_mp:
        tasks = [
            (int(r["id"]), str(resolve_crop_path(db_path, r["vehicle_crop_path"])), str(r["osd"] or ""))
            for r in rows
        ]
        ctx = multiprocessing.get_context("spawn")
        out_q = ctx.Queue(maxsize=eff_workers * 64)
        procs = []
        for idx in range(eff_workers):
            shard = tasks[idx::eff_workers]
            p = ctx.Process(
                target=_plate_worker_main,
                args=(shard, str(det_model_dir), str(rec_model_dir), str(word_dict_path), device, out_q),
            )
            p.start()
            procs.append(p)

        finished_workers = 0
        init_error = ""
        try:
            while finished_workers < eff_workers:
                item = out_q.get()
                if item is None:
                    finished_workers += 1
                    continue
                if item[0] == "__init_error__":
                    init_error = str(item[1])
                    finished_workers += 1
                    continue
                capture_id, osd_plate, raw_plate, lpr_conf, status = item
                now_ts = datetime.now().isoformat(timespec="seconds")
                if status in ("missing", "decode_err"):
                    db.execute("UPDATE captures SET lpr_attempted_at=? WHERE id=?", (now_ts, capture_id))
                    skipped += 1
                elif status != "ok":
                    skipped += 1
                    print(f"[plate] 跳过抓拍 #{capture_id}: {status}", flush=True)
                else:
                    if _apply_plate_result(db, capture_id, osd_plate, raw_plate, lpr_conf, now_ts):
                        found += 1
                    processed += 1
                pending_commit += 1
                if pending_commit >= 50:
                    db.commit()
                    pending_commit = 0
                _log_progress()
        finally:
            if pending_commit:
                db.commit()
            for p in procs:
                p.join(timeout=30)
                if p.is_alive():
                    p.terminate()
        if init_error:
            db.close()
            raise RuntimeError(f"车牌并发子进程初始化失败：{init_error}")
    else:
        if lpr is None:
            if det_model_dir is None or rec_model_dir is None or word_dict_path is None:
                db.close()
                raise ValueError("plate_pass 需要传入 lpr 实例或模型路径")
            lpr = PlateLPR(det_model_dir, rec_model_dir, word_dict_path, device)
        for row in rows:
            capture_id = int(row["id"])
            crop_path = resolve_crop_path(db_path, row["vehicle_crop_path"])
            now_ts = datetime.now().isoformat(timespec="seconds")
            if not crop_path.is_file():
                db.execute("UPDATE captures SET lpr_attempted_at=? WHERE id=?", (now_ts, capture_id))
                skipped += 1
                pending_commit += 1
                if pending_commit >= 50:
                    db.commit()
                    pending_commit = 0
                _log_progress()
                continue
            try:
                data = np.fromfile(str(crop_path), dtype=np.uint8)
                bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if bgr is None:
                    db.execute("UPDATE captures SET lpr_attempted_at=? WHERE id=?", (now_ts, capture_id))
                    skipped += 1
                else:
                    result = lpr.recognize(bgr)
                    if _apply_plate_result(
                        db, capture_id, str(row["osd"] or ""),
                        result["plate"], float(result["conf"]), now_ts,
                    ):
                        found += 1
                    processed += 1
            except Exception as exc:
                skipped += 1
                print(f"[plate] 跳过抓拍 #{capture_id}: {exc}", flush=True)
            pending_commit += 1
            if pending_commit >= 50:
                db.commit()
                pending_commit = 0
            _log_progress()
        if pending_commit:
            db.commit()

    _log_progress(force_log=True)
    db.close()
    elapsed = max(0.001, time.time() - t_start)
    return {
        "selected": total,
        "processed": processed,
        "found": found,
        "skipped": skipped,
        "elapsed_seconds": round(elapsed, 2),
        "speed_ips": round((processed + skipped) / elapsed, 2),
    }


def _box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _swap_crop_files(main_path: Path, inst_path: Path) -> None:
    """安全对调主车与实例的两张裁剪图，避免覆盖丢失原主车缩略图。"""
    import shutil

    main_path.parent.mkdir(parents=True, exist_ok=True)
    inst_path.parent.mkdir(parents=True, exist_ok=True)
    if main_path.resolve() == inst_path.resolve():
        return
    if main_path.is_file() and inst_path.is_file():
        tmp_path = main_path.with_suffix(".swap.tmp")
        shutil.copyfile(main_path, tmp_path)
        shutil.copyfile(inst_path, main_path)
        shutil.copyfile(tmp_path, inst_path)
        try:
            tmp_path.unlink()
        except OSError:
            pass
    elif inst_path.is_file():
        shutil.copyfile(inst_path, main_path)


def _promote_instance_in_db(
    db: sqlite3.Connection,
    db_path: Path,
    capture_id: int,
    inst_id: int,
    *,
    reason: str = "",
) -> bool:
    """将指定同帧实例提升为主车（instance_index=0），对调两张裁剪图并同步 captures 与 vehicle_instances。"""
    cap = db.execute(
        "SELECT id, filepath, vehicle_crop_path, coalesce(osd_plate,'') AS osd FROM captures WHERE id=?",
        (capture_id,),
    ).fetchone()
    main = db.execute(
        """SELECT id, crop_path, vehicle_box, vehicle_det_score, vehicle_color,
                  vehicle_color_conf, vehicle_type, vehicle_type_conf,
                  attr_model_version, lpr_plate, lpr_conf, lpr_attempted_at,
                  reid_embedding, reid_source, reid_model_version
           FROM vehicle_instances WHERE capture_id=? AND instance_index=0""",
        (capture_id,),
    ).fetchone()
    inst = db.execute(
        """SELECT id, instance_index, crop_path, vehicle_box, vehicle_det_score,
                  vehicle_color, vehicle_color_conf, vehicle_type, vehicle_type_conf,
                  attr_model_version, lpr_plate, lpr_conf, lpr_attempted_at,
                  reid_embedding, reid_source, reid_model_version
           FROM vehicle_instances WHERE id=? AND capture_id=?""",
        (inst_id, capture_id),
    ).fetchone()
    if not cap or not main or not inst or not inst["instance_index"]:
        return False
    main_rel = cap["vehicle_crop_path"] or main["crop_path"]
    inst_rel = inst["crop_path"]
    if not main_rel or not inst_rel:
        return False
    main_path = resolve_crop_path(db_path, main_rel)
    inst_path = resolve_crop_path(db_path, inst_rel)
    if not inst_path.is_file():
        return False
    _swap_crop_files(main_path, inst_path)

    # 保持各自的 crop_path 文件名不变（0000xxxx.jpg 始终属于主车，xxxx_0k.jpg 属于实例），
    # 仅对调两行除 crop_path 外的全部车辆字段（因为磁盘文件已对调）。
    cols = (
        "vehicle_box", "vehicle_det_score", "vehicle_color", "vehicle_color_conf",
        "vehicle_type", "vehicle_type_conf", "attr_model_version",
        "lpr_plate", "lpr_conf", "lpr_attempted_at",
        "reid_embedding", "reid_source", "reid_model_version",
    )
    set_sql = ", ".join(f"{c}=?" for c in cols)
    db.execute(
        f"UPDATE vehicle_instances SET crop_path=?, {set_sql} WHERE id=?",
        [main_rel, *[inst[c] for c in cols], main["id"]],
    )
    db.execute(
        f"UPDATE vehicle_instances SET crop_path=?, {set_sql}, vehicle_id=NULL WHERE id=?",
        [inst_rel, *[main[c] for c in cols], inst["id"]],
    )
    # 同步主记录 captures：融合新主车 lpr_plate 与 osd_plate
    lpr_plate = inst["lpr_plate"] or ""
    lpr_conf = float(inst["lpr_conf"] or 0.0)
    osd_plate = cap["osd"] or ""
    if lpr_plate:
        lp_full = bool(build_db.normalize_plate(lpr_plate, allow_partial=False))
        op_full = bool(build_db.normalize_plate(osd_plate, allow_partial=False))
        if osd_plate and build_db._plate_edit_distance(osd_plate, lpr_plate) <= 1.0:
            src = "OSD+车牌模型一致"
            pf = osd_plate if (not lp_full and op_full) else lpr_plate
        elif osd_plate and (lpr_conf < 0.80 or (not lp_full and op_full)):
            src = "OSD文字"
            pf = osd_plate
        else:
            src = "车牌模型"
            pf = lpr_plate
    else:
        pf = osd_plate
        src = "OSD文字" if osd_plate else ""
    db.execute(
        """UPDATE captures SET vehicle_crop_path=?, vehicle_box=?,
                  vehicle_det_score=?, vehicle_color=?, vehicle_color_conf=?,
                  vehicle_type=?, vehicle_type_conf=?, attr_model_version=?,
                  lpr_plate=?, lpr_conf=?, lpr_attempted_at=?,
                  plate_final=?, plate_confidence=?,
                  recognition_source=CASE WHEN ?!='' THEN ? ELSE recognition_source END,
                  reid_embedding=?, reid_source=?, reid_model_version=?,
                  status_reason=CASE
                    WHEN status_reason LIKE '%订单主车%' OR status_reason LIKE '%主体车型%'
                    THEN ? ELSE status_reason END
           WHERE id=?""",
        (
            main_rel, inst["vehicle_box"], inst["vehicle_det_score"],
            inst["vehicle_color"], inst["vehicle_color_conf"],
            inst["vehicle_type"], inst["vehicle_type_conf"], inst["attr_model_version"],
            inst["lpr_plate"], inst["lpr_conf"], inst["lpr_attempted_at"],
            pf, (lpr_conf if lpr_plate else None), src, src,
            inst["reid_embedding"], inst["reid_source"], inst["reid_model_version"],
            reason, capture_id,
        ),
    )
    return True


def promote_by_order_plate(db_path: Path) -> dict[str, int]:
    """自动主车切换（在 plate_pass + instance_plate_pass 之后执行）。

    按两级优先级处理同帧多车（跳过人工框选 manual_box_edits）：
    1) 订单主牌锚定：当前主车未命中订单共识车牌，而同帧候选实例（instance_index>0）
       高置信车牌与订单共识车牌一致（<=1.0）→ 提升为主车（高置信车牌优先于视觉车型）；
    2) 有车牌强制优先于无车牌：同帧检测到多辆车，若当前主车（instance_index=0）未识别出
       图像车牌（且无匹配订单主牌的 OSD），而同帧其他车辆识别出了有效车牌 → 强制把有车牌
       的那辆车（多辆有牌时优先完整标准牌、高置信、高检测分）提升为主车并安全对调裁剪图。
    """
    db = sqlite3.connect(db_path, timeout=60)
    db.isolation_level = None
    db.row_factory = sqlite3.Row

    order_plates: dict[tuple[str, str], Counter] = defaultdict(Counter)
    order_types: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for park, oid, pf, vt in db.execute(
        """SELECT coalesce(park,'') AS park, order_id, plate_final, vehicle_type
           FROM captures
           WHERE coalesce(order_id,'')!='' AND order_id!='未关联图片'
             AND coalesce(capture_status,'vehicle')!='no_vehicle'
             AND coalesce(park,'') NOT LIKE ?""",
        (build_db.QUARANTINE_PARK_LIKE,),
    ):
        if pf:
            order_plates[(park, oid)][pf] += 1
        if vt:
            order_types[(park, oid)][vt] += 1

    consensus_plate: dict[tuple[str, str], str] = {}
    consensus_type: dict[tuple[str, str], str] = {}
    for key, cnt in order_plates.items():
        cons, _ = build_db._order_plate_profile(cnt)
        if cons:
            consensus_plate[key] = cons
    for key, cnt in order_types.items():
        top_t, top_n = cnt.most_common(1)[0]
        if top_n >= 2:
            consensus_type[key] = top_t

    candidates = db.execute(
        """SELECT c.id, coalesce(c.park,'') AS park, coalesce(c.order_id,'') AS order_id,
                  coalesce(c.lpr_plate,'') AS cur_lpr, coalesce(c.plate_final,'') AS cur_pf,
                  coalesce(c.osd_plate,'') AS cur_osd
           FROM captures c
           WHERE coalesce(c.capture_status,'vehicle')!='no_vehicle'
             AND coalesce(c.park,'') NOT LIKE ?
             AND c.id NOT IN (SELECT capture_id FROM manual_box_edits)
             AND EXISTS (SELECT 1 FROM vehicle_instances vi
                         WHERE vi.capture_id=c.id AND vi.instance_index>0
                           AND coalesce(vi.lpr_plate,'')!='')
           ORDER BY c.id""",
        (build_db.QUARANTINE_PARK_LIKE,),
    ).fetchall()

    promoted = promoted_by_presence = 0
    for row in candidates:
        oid = row["order_id"]
        is_formal = bool(oid and oid != "未关联图片")
        key = (row["park"], oid)
        cons_p = consensus_plate.get(key) if is_formal else ""
        cons_t = consensus_type.get(key, "") if is_formal else ""
        cur_lpr = row["cur_lpr"]
        cur_pf = row["cur_pf"]
        cur_p = cur_lpr or cur_pf
        if cons_p and cur_p and build_db._plate_edit_distance(cur_p, cons_p) <= 1.0:
            continue  # 当前主车已命中订单主牌，无需切换

        insts = db.execute(
            """SELECT id, lpr_plate, coalesce(lpr_conf, 0.0) AS lpr_conf,
                      coalesce(vehicle_type,'') AS vt, coalesce(vehicle_det_score, 0.0) AS det_score
               FROM vehicle_instances
               WHERE capture_id=? AND instance_index>0 AND coalesce(lpr_plate,'')!=''
               ORDER BY instance_index""",
            (row["id"],),
        ).fetchall()
        if not insts:
            continue

        # 规则 1：优先选择命中订单共识车牌的实例
        best_inst = None
        best_rank = (99.0, 9, 0.0, 0.0)
        promo_tag = "订单主牌"
        if cons_p:
            for inst in insts:
                lpr_conf = float(inst["lpr_conf"])
                if lpr_conf < 0.75:
                    continue
                d = build_db._plate_edit_distance(inst["lpr_plate"], cons_p)
                if d > 1.0:
                    continue
                type_mismatch = 1 if (cons_t and inst["vt"] and inst["vt"] != cons_t) else 0
                if type_mismatch and lpr_conf < 0.85 and d > 0.0:
                    continue
                rank = (d, type_mismatch, -lpr_conf, -float(inst["det_score"]))
                if best_inst is None or rank < best_rank:
                    best_inst, best_rank = inst, rank

        # 规则 2：同帧多车且当前主车未识别出图像车牌 -> 强制把有车牌的实例设为主车
        # （优先完整标准车牌 -> 更高车牌置信度 -> 更高检测置信度）
        if best_inst is None and not cur_lpr:
            promo_tag = "有牌优先"
            best_p_rank = (9, 0.0, 0.0)
            for inst in insts:
                is_full = 0 if build_db.normalize_plate(inst["lpr_plate"], allow_partial=False) else 1
                p_rank = (is_full, -float(inst["lpr_conf"]), -float(inst["det_score"]))
                if best_inst is None or p_rank < best_p_rank:
                    best_inst, best_p_rank = inst, p_rank

        if best_inst is not None:
            if _promote_instance_in_db(db, db_path, int(row["id"]), int(best_inst["id"]), reason=""):
                promoted += 1
                if promo_tag == "有牌优先":
                    promoted_by_presence += 1
                print(
                    f"[plate-promote/{promo_tag}] 抓拍 #{row['id']} 订单{oid or '未关联'} 自动切换主车 -> "
                    f"实例#{best_inst['id']} ({best_inst['lpr_plate']}, conf={best_inst['lpr_conf']:.2f})",
                    flush=True,
                )
    if promoted:
        aggregate_order_attributes(db)
    db.close()
    return {"checked": len(candidates), "promoted": promoted, "promoted_by_presence": promoted_by_presence}


def correct_pass(
    db_path: Path,
    detector: "PaddleVehicleCropper",
    attr: "VehicleAttrClassifier",
    limit: int = 0,
) -> dict[str, int]:
    """属性一致性复核：用车辆组级颜色/车型共识回检可疑选框。

    共识取自车辆组（跨订单）内全部有效帧的多数投票——单订单投票会被
    混入帧稀释（10 帧里 5 红 3 黑 2 白 -> 置信度 0.4 被门槛挡住），而
    车辆组跨 12 个订单的投票（红 90/114）可靠得多。

    触发条件（组共识样本 >=2 且多数占比 >=0.5）：
    - 选框颜色与共识颜色冲突（如红色货车订单某帧选到蓝色三轮车）；
    - 或车型识别置信度 < 0.7（车型半信半疑说明选框可疑）。
    处理：以更低阈值（0.2）重检原图，对每个候选框跑属性模型，选与共识
    最匹配（颜色一致优先、其次车型一致）的框替换原裁剪；帧内确实没有
    主车、且当前选框车型也与共识不符的，拆出车辆轨迹待人工复核。
    替换后重置 lpr_plate 与 reid_embedding，由后续 plate/embed 阶段
    按断点续跑机制增量补算。
    """
    import cv2

    db = sqlite3.connect(db_path, timeout=60)
    db.isolation_level = None
    db.row_factory = sqlite3.Row
    build_db.ensure_schema(db)

    # 组级共识：车辆组内全部有效帧的多数颜色/车型（多数占比 >=0.5）
    consensuses: dict[int, dict] = {}
    votes = defaultdict(lambda: {"colors": Counter(), "types": Counter(), "n": 0})
    for vid, color, vtype in db.execute(
        """SELECT vehicle_id, vehicle_color, vehicle_type FROM captures
           WHERE vehicle_id IS NOT NULL
             AND coalesce(capture_status,'vehicle')!='no_vehicle'"""
    ):
        votes[vid]["n"] += 1
        if color:
            votes[vid]["colors"][color] += 1
        if vtype:
            votes[vid]["types"][vtype] += 1
    for vid, v in votes.items():
        if v["n"] < 2 or not v["types"]:
            continue
        dom_type, type_n = max(v["types"].items(), key=lambda kv: kv[1])
        dom_color = (max(v["colors"].items(), key=lambda kv: kv[1])[0]
                     if v["colors"] else "")
        if type_n / v["n"] < 0.5:
            continue
        consensuses[vid] = {"vehicle_type": dom_type,
                            "vehicle_type_conf": type_n / v["n"],
                            "vehicle_color": dom_color,
                            "sample_count": v["n"]}

    # 可疑帧：所属车辆组有共识，且（颜色与共识冲突 或 车型置信度 <0.7 且
    # 车型与共识不符）。注意不依赖 vehicle_id——被拆出的行（vehicle_id
    # 为空）同样要能被复核修正；组共识通过订单兄弟行回溯。
    # 订单->车辆组映射按 (park, order_id) 建键：不同园区可能撞号。
    order_group: dict[tuple[str, str], int] = {}
    for park, oid, vid in db.execute(
        """SELECT DISTINCT coalesce(park,'') AS park, order_id, vehicle_id FROM captures
           WHERE vehicle_id IS NOT NULL AND coalesce(order_id,'')!=''
             AND coalesce(park,'') NOT LIKE ?""",
        (build_db.QUARANTINE_PARK_LIKE,),
    ):
        order_group.setdefault((park, oid), vid)
    order_plate_votes: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for park, oid, pf in db.execute(
        """SELECT coalesce(park,'') AS park, order_id, plate_final FROM captures
           WHERE coalesce(order_id,'')!='' AND order_id!='未关联图片'
             AND coalesce(plate_final,'')!=''
             AND coalesce(capture_status,'vehicle')!='no_vehicle'
             AND coalesce(park,'') NOT LIKE ?""",
        (build_db.QUARANTINE_PARK_LIKE,),
    ):
        order_plate_votes[(park, oid)][pf] += 1
    order_cons_plate: dict[tuple[str, str], str] = {}
    for key, cnt in order_plate_votes.items():
        cons_p, _ = build_db._order_plate_profile(cnt)
        if cons_p:
            order_cons_plate[key] = cons_p
    roi_rules = load_camera_roi_rules(db)
    suspicious = []
    for row in db.execute(
        """SELECT id, filepath, coalesce(park,'') AS park, order_id, coalesce(stage,'') AS stage,
                  coalesce(osd_camera,'') AS osd_camera,
                  coalesce(lpr_plate,'') AS lpr_plate, coalesce(lpr_conf, 0.0) AS lpr_conf,
                  vehicle_crop_path, vehicle_box, vehicle_det_score,
                  vehicle_color, vehicle_type, vehicle_type_conf, vehicle_id, status_reason
           FROM captures
           WHERE vehicle_crop_path IS NOT NULL
             AND coalesce(capture_status,'vehicle')!='no_vehicle'
             AND coalesce(order_id,'')!='' AND order_id!='未关联图片'
             AND coalesce(park,'') NOT LIKE ?
             AND id NOT IN (SELECT capture_id FROM manual_box_edits)
             -- 人工已标颜色/车型的帧不被属性复核覆盖（统一标注面板保护）
             AND NOT EXISTS (SELECT 1 FROM capture_annotations ca
                             WHERE ca.capture_id=captures.id
                               AND (coalesce(ca.corrected_color,'')!=''
                                    OR coalesce(ca.corrected_type,'')!=''))
           ORDER BY id""",
        (build_db.QUARANTINE_PARK_LIKE,),
    ).fetchall():
        vid = order_group.get((row["park"], row["order_id"]))
        consensus = consensuses.get(vid) if vid else None
        if not consensus:
            continue
        cons_p = order_cons_plate.get((row["park"], row["order_id"]), "")
        row_lpr = str(row["lpr_plate"] or "")
        row_lpr_conf = float(row["lpr_conf"] or 0.0)
        if (cons_p and row_lpr and row_lpr_conf >= 0.85
                and build_db._plate_edit_distance(row_lpr, cons_p) <= 1.0):
            # 当前主车框图像车牌已高置信命中订单主牌：优先信任车牌，绝不因近景车头
            # 视觉车型/颜色误判而换回旁边的异牌车辆或拆出轨迹；若此前被误拆则恢复。
            sr = row["status_reason"] or ""
            if row["vehicle_id"] is None or "订单主车" in sr or "主体车型" in sr:
                db.execute(
                    "UPDATE captures SET vehicle_id=?, status_reason='' WHERE id=?",
                    (vid, int(row["id"])),
                )
            continue
        type_conflict = (bool(consensus["vehicle_type"])
                         and (not row["vehicle_type"] or row["vehicle_type"] != consensus["vehicle_type"]))
        type_suspect = (row["vehicle_type_conf"] is not None
                        and row["vehicle_type_conf"] < 0.7)
        color_conflict = (row["vehicle_color"] and consensus["vehicle_color"]
                          and row["vehicle_color"] != consensus["vehicle_color"])
        if type_conflict or type_suspect or color_conflict:
            suspicious.append(row)
    rows = suspicious[::] if not limit else suspicious[:limit]

    processed = replaced = flagged = unchanged = skipped = 0
    print(f"[correct] 属性复核 {len(rows)} 张可疑选框（重检阈值 0.2）。", flush=True)
    for row in rows:
        capture_id = int(row["id"])
        consensus = consensuses.get(order_group.get((row["park"], row["order_id"])))
        if not consensus:
            skipped += 1
            continue
        try:
            source = build_db.resolve_stored_path(row["filepath"])
            if not source.is_file():
                skipped += 1
                continue
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            width, height = image.size
            stage = str(row["stage"] or "")
            park = str(row["park"] or "")
            osd_camera = str(row["osd_camera"] or "")
            inc_rules, exc_rules = match_camera_roi_rules(roi_rules, park, osd_camera, stage)
            video_h = video_frame_height(image) if (inc_rules or exc_rules) else height
            current_box = json.loads(row["vehicle_box"]) if row["vehicle_box"] else None
            if not current_box or len(current_box) != 4:
                skipped += 1
                continue
            cur_area = max(0.0, (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])) / float(max(1, width * video_h))
            cur_det = {"box": current_box, "score": float(row["vehicle_det_score"] or 0.7)}
            detections = detector.detect(image)
            detections, roi_meta = filter_detections_by_camera_roi(
                detections, width, video_h, inc_rules, exc_rules
            )
            min_cand_area = roi_meta["min_area"] if roi_meta["active_include"] else 0.02
            cur_geom = PaddleVehicleCropper.score_candidate(
                cur_det, width, height, vtype=str(row["vehicle_type"] or ""), stage=stage,
                anchor=roi_meta["roi_anchor"], disable_tiny_penalty=roi_meta["active_include"],
                ref_height=video_h,
            )
            has_large = any(
                max(0.0, (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])) >= width * video_h * 0.02
                for d in detections
            )
            best, best_score = None, -1e9
            for det in detections[:6]:
                x1, y1, x2, y2 = det["box"]
                area = max(0.0, (x2 - x1) * (y2 - y1)) / float(max(1, width * video_h))
                if area < min_cand_area:
                    continue  # 过小的碎片框不参与
                crop_c, crop_box = detector.crop(image, det)
                a = attr.predict(crop_c)
                geom = PaddleVehicleCropper.score_candidate(
                    det, width, height, vtype=str(a["type"] or ""), stage=stage, has_large=has_large,
                    anchor=roi_meta["roi_anchor"], disable_tiny_penalty=roi_meta["active_include"],
                    ref_height=video_h,
                )
                # 评分口径：车型一致为主 (+4.0，车型冲突重罚 -4.0)，几何主车度次之 (+3.0*geom)，
                # 颜色仅作软加分 (+1.0)——绝不允许背景小轿车/SUV 靠颜色盖过地磅大货车。
                score = geom * 3.0 + a["type_conf"] * 0.25
                if consensus["vehicle_type"]:
                    if a["type"] == consensus["vehicle_type"]:
                        score += 4.0
                    elif a["type"]:
                        score -= 4.0
                if consensus["vehicle_color"] and a["color"] == consensus["vehicle_color"]:
                    score += 1.0
                if score > best_score:
                    best_score, best = score, (det, a, crop_c, crop_box, area, geom)
            if best is None:
                skipped += 1
                continue
            det, a, crop_c, crop_box, cand_area, cand_geom = best
            color_match = bool(consensus["vehicle_color"] and a["color"] == consensus["vehicle_color"])
            type_match = bool(consensus["vehicle_type"] and a["type"] == consensus["vehicle_type"])
            box_changed = _box_iou(current_box, crop_box) < 0.70
            # 拆出与替换均以车型为首要依据（货车货箱/车尾常呈白/灰色，与车头颜色不同）：
            # 1) 候选必须符合共识车型（共识有车型时，严禁换成异车型框如 SUV 替掉货车）；
            # 2) 若当前框已符合共识车型且置信度 >=0.70：仅当当前框偏小(<5%)且候选几何明显更优，
            #    或候选同色同型且尺度/中心度相当时才替换；绝不因颜色噪点丢弃前景大货车。
            current_type_matches = (
                bool(row["vehicle_type"])
                and bool(consensus["vehicle_type"])
                and consensus["vehicle_type"] == row["vehicle_type"]
            )
            current_type_strong = current_type_matches and float(row["vehicle_type_conf"] or 0.0) >= 0.70
            can_replace = False
            if box_changed and (type_match or (not consensus["vehicle_type"] and color_match)):
                if not current_type_strong:
                    can_replace = True
                elif cur_area < 0.05 and cand_geom >= cur_geom * 1.25:
                    can_replace = True
                elif color_match and cand_area >= cur_area * 0.65 and cand_geom >= cur_geom * 0.85:
                    can_replace = True

            if can_replace:
                # 更换选框：若候选与同帧某 instance_index>0 高度重合，安全对调文件与记录；
                # 否则同步写新裁剪并更新 captures + vehicle_instances(instance_index=0)，
                # 严禁只改 captures 而遗留旧 instance_0 造成缩略图与框选脱节。
                crop_path = resolve_crop_path(db_path, row["vehicle_crop_path"])
                matched_inst = None
                for inst_row in db.execute(
                    """SELECT id, vehicle_box FROM vehicle_instances
                       WHERE capture_id=? AND instance_index>0""",
                    (capture_id,),
                ).fetchall():
                    try:
                        ibox = json.loads(inst_row["vehicle_box"])
                    except (TypeError, ValueError):
                        continue
                    if len(ibox) == 4 and _box_iou(ibox, crop_box) >= 0.60:
                        matched_inst = int(inst_row["id"])
                        break
                sib = db.execute(
                    """SELECT vehicle_id FROM captures
                       WHERE coalesce(park,'')=? AND order_id=? AND vehicle_id IS NOT NULL
                       LIMIT 1""",
                    (row["park"], row["order_id"]),
                ).fetchone()
                sib_vid = sib["vehicle_id"] if sib else None
                if matched_inst is not None and _promote_instance_in_db(
                    db, db_path, capture_id, matched_inst, reason=""
                ):
                    db.execute("UPDATE captures SET vehicle_id=? WHERE id=?", (sib_vid, capture_id))
                else:
                    crop_c.save(crop_path, "JPEG", quality=94, optimize=True)
                    box_json = json.dumps(crop_box)
                    db.execute(
                        """UPDATE captures SET vehicle_box=?, vehicle_det_score=?,
                                  vehicle_color=?, vehicle_color_conf=?,
                                  vehicle_type=?, vehicle_type_conf=?,
                                  lpr_plate=NULL, lpr_conf=NULL, plate_final=NULL,
                                  plate_confidence=NULL, recognition_source='',
                                  lpr_attempted_at=NULL,
                                  reid_embedding=NULL, reid_source=NULL,
                                  vehicle_id=?,
                              status_reason=CASE WHEN status_reason LIKE '%订单主车%'
                                                      OR status_reason LIKE '%主体车型%'
                                                 THEN '' ELSE status_reason END
                           WHERE id=?""",
                        (box_json, float(det["score"]),
                         a["color"] or None, a["color_conf"],
                         a["type"] or None, a["type_conf"],
                         sib_vid, capture_id),
                    )
                    db.execute(
                        """UPDATE vehicle_instances SET vehicle_box=?, vehicle_det_score=?,
                                  vehicle_color=?, vehicle_color_conf=?,
                                  vehicle_type=?, vehicle_type_conf=?,
                                  lpr_plate=NULL, lpr_conf=NULL, lpr_attempted_at=NULL,
                                  reid_embedding=NULL, reid_source=NULL
                           WHERE capture_id=? AND instance_index=0""",
                        (box_json, float(det["score"]),
                         a["color"] or None, a["color_conf"],
                         a["type"] or None, a["type_conf"],
                         capture_id),
                    )
                replaced += 1
            elif current_type_matches:
                unchanged += 1  # 当前框车型与共识一致（如白色货箱车尾帧），保留
                # 此前被误拆/误标的帧：恢复订单车辆的归属并清除标记
                if row["vehicle_id"] is None or (row["status_reason"] or "").find("订单主车") >= 0:
                    sib = db.execute(
                        """SELECT vehicle_id FROM captures
                           WHERE coalesce(park,'')=? AND order_id=? AND vehicle_id IS NOT NULL
                           LIMIT 1""",
                        (row["park"], row["order_id"]),
                    ).fetchone()
                    db.execute(
                        """UPDATE captures SET vehicle_id=?, status_reason=''
                           WHERE id=?""",
                        (sib["vehicle_id"] if sib else None, capture_id),
                    )
            else:
                # 帧内没有订单主车（选到的是无关车辆）：拆出车辆轨迹，待人工复核。
                db.execute(
                    """UPDATE captures SET vehicle_id=NULL,
                              status_reason='帧内未检测到订单主车（画面为其他车辆），已拆出待人工复核'
                       WHERE id=?""",
                    (capture_id,),
                )
                flagged += 1
            processed += 1
            if processed % 100 == 0:
                print(f"[correct] 已处理 {processed}/{len(rows)}", flush=True)
        except Exception as exc:
            skipped += 1
            print(f"[correct] 跳过抓拍 #{capture_id}: {exc}", flush=True)
    aggregate_order_attributes(db)
    db.close()
    return {"selected": len(rows), "processed": processed, "replaced": replaced,
            "flagged": flagged, "unchanged": unchanged, "skipped": skipped}


def instance_plate_pass(db_path: Path, lpr: PlateLPR, limit: int = 0) -> dict[str, int]:
    """同帧其他车辆实例的车牌识别（vehicle_instances 表）。"""
    import cv2

    db = sqlite3.connect(db_path, timeout=60)
    db.isolation_level = None
    rows = db.execute(
        """SELECT id, crop_path FROM vehicle_instances
           WHERE (lpr_plate IS NULL OR lpr_plate='') AND lpr_attempted_at IS NULL
           ORDER BY id"""
        + (" LIMIT ?" if limit else ""),
        () if not limit else (limit,),
    ).fetchall()
    processed = skipped = 0
    if rows:
        print(f"[plate-inst] 同帧车辆实例车牌识别 {len(rows)} 条。", flush=True)
    for iid, crop_rel in rows:
        crop_path = resolve_crop_path(db_path, crop_rel)
        if not crop_path.is_file():
            db.execute("UPDATE vehicle_instances SET lpr_attempted_at=? WHERE id=?",
                       (datetime.now().isoformat(timespec="seconds"), iid))
            skipped += 1
            continue
        try:
            data = np.fromfile(str(crop_path), dtype=np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                db.execute("UPDATE vehicle_instances SET lpr_attempted_at=? WHERE id=?",
                           (datetime.now().isoformat(timespec="seconds"), iid))
                skipped += 1
                continue
            result = lpr.recognize(bgr)
            raw_plate = result["plate"]
            conf = result["conf"]
            plate = build_db.normalize_plate(raw_plate, allow_partial=False)
            if plate:
                if len(plate) < 5 or conf < 0.55:
                    plate, conf = "", 0.0
            elif conf >= 0.70:
                plate = build_db.normalize_plate(raw_plate, allow_partial=True)
                if len(build_db._plate_body(plate)) < 3:
                    plate, conf = "", 0.0
            else:
                plate, conf = "", 0.0
            db.execute(
                "UPDATE vehicle_instances SET lpr_plate=?, lpr_conf=?, lpr_attempted_at=? WHERE id=?",
                (plate or None, conf, datetime.now().isoformat(timespec="seconds"), iid),
            )
            processed += 1
        except Exception as exc:
            skipped += 1
            print(f"[plate-inst] 跳过实例 #{iid}: {exc}", flush=True)
    db.close()
    return {"selected": len(rows), "processed": processed, "skipped": skipped}


def embed_pass(
    db_path: Path,
    extractor: "FastReIDExtractor",
    limit: int = 0,
    force: bool = False,
    refresh_stale: bool = True,
) -> dict[str, int]:
    """阶段二（FastReID）：对已有裁剪图提取 embedding。本阶段不 import paddle。

    当激活了微调后的新权重（reid_model_version 变化）时，refresh_stale=True 会自动
    把旧版本特征一并升级到新模型特征。
    """
    db = sqlite3.connect(db_path, timeout=60)
    db.isolation_level = None
    db.row_factory = sqlite3.Row
    where = ("coalesce(capture_status,'vehicle')!='no_vehicle' "
             "AND vehicle_crop_path IS NOT NULL "
             "AND coalesce(park,'') NOT LIKE ?")
    params_list: list[Any] = [build_db.QUARANTINE_PARK_LIKE]
    if not force:
        if refresh_stale:
            where += " AND (reid_embedding IS NULL OR coalesce(reid_model_version,'')!=?)"
            params_list.append(extractor.model_version)
        else:
            where += " AND reid_embedding IS NULL"
    sql = f"SELECT id, vehicle_crop_path FROM captures WHERE {where} ORDER BY id"
    if limit:
        sql += " LIMIT ?"
        params_list.append(limit)
    rows = db.execute(sql, tuple(params_list)).fetchall()
    processed = skipped = 0
    print(f"[embed] 开始处理 {len(rows)} 张裁剪：FastReID ({extractor.model_version}) 提取归一化特征。", flush=True)
    for row in rows:
        capture_id = int(row["id"])
        crop_path = resolve_crop_path(db_path, row["vehicle_crop_path"])
        if not crop_path.is_file():
            skipped += 1
            continue
        try:
            with Image.open(crop_path) as opened:
                crop = ImageOps.exif_transpose(opened).convert("RGB")
            feature = extractor.extract(crop)
            db.execute(
                """UPDATE captures SET reid_embedding=?, reid_source=?, reid_model_version=?,
                          processed_at=?
                   WHERE id=?""",
                (feature.astype(np.float32).tobytes(), "FastReID", extractor.model_version,
                 datetime.now().isoformat(timespec="seconds"), capture_id),
            )
            processed += 1
            if processed % 100 == 0:
                db.commit()
                print(f"[embed] 已处理 {processed}/{len(rows)}", flush=True)
        except Exception as exc:
            skipped += 1
            print(f"[embed] 跳过抓拍 #{capture_id}: {exc}", flush=True)

    # ---- 同帧其他车辆实例的特征（每车一条记录）----
    if force:
        inst_cond = "1=1"
        inst_params: tuple[Any, ...] = (build_db.QUARANTINE_PARK_LIKE,)
    elif refresh_stale:
        inst_cond = "(reid_embedding IS NULL OR coalesce(reid_model_version,'')!=?)"
        inst_params = (extractor.model_version, build_db.QUARANTINE_PARK_LIKE)
    else:
        inst_cond = "reid_embedding IS NULL"
        inst_params = (build_db.QUARANTINE_PARK_LIKE,)
    inst_rows = db.execute(
        f"""SELECT id, crop_path FROM vehicle_instances
           WHERE {inst_cond}
             AND capture_id NOT IN (SELECT id FROM captures
                                    WHERE coalesce(park,'') LIKE ?)
           ORDER BY id""",
        inst_params,
    ).fetchall()
    inst_processed = 0
    if inst_rows:
        print(f"[embed-inst] 同帧车辆实例特征提取 {len(inst_rows)} 条。", flush=True)
    for iid, crop_rel in inst_rows:
        crop_path = resolve_crop_path(db_path, crop_rel)
        if not crop_path.is_file():
            continue
        try:
            with Image.open(crop_path) as opened:
                crop = ImageOps.exif_transpose(opened).convert("RGB")
            feature = extractor.extract(crop)
            db.execute(
                """UPDATE vehicle_instances
                   SET reid_embedding=?, reid_source=?, reid_model_version=?
                   WHERE id=?""",
                (feature.astype(np.float32).tobytes(), "FastReID",
                 extractor.model_version, iid),
            )
            inst_processed += 1
        except Exception as exc:
            print(f"[embed-inst] 跳过实例 #{iid}: {exc}", flush=True)
    db.commit()
    order_count = aggregate_order_attributes(db)
    db.close()
    print(f"订单级属性投票完成：{order_count} 个订单", flush=True)
    return {"selected": len(rows), "processed": processed,
            "instances": inst_processed, "skipped": skipped}


def resolve_crop_path(db_path: Path, stored: str) -> Path:
    path = Path(stored)
    if path.is_absolute():
        return path
    return (Path(db_path).resolve().parent / path)


def main() -> None:
    parser = argparse.ArgumentParser(description="PaddleDetection检测裁剪+车辆属性+FastReID特征")
    parser.add_argument("--db", type=Path, default=Path(__file__).with_name("granary.db"))
    parser.add_argument("--detector-model", type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / "models/paddledetection/mot_ppyoloe_l_36e_ppvehicle")
    parser.add_argument("--attr-model", type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / "models/paddledetection/vehicle_attribute")
    parser.add_argument("--fastreid-config", type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / "third_party/fast-reid/configs/VeRi/sbs_R50-ibn.yml")
    parser.add_argument("--fastreid-weights", type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / "models/fastreid/veri_sbs_R50-ibn.pth")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).with_name("reid_crops"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--paddle-device", default="GPU", choices=["CPU", "GPU"])
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-attr", action="store_true", help="跳过车辆属性模型")
    parser.add_argument("--stage",
                        choices=["detect", "attr", "plate", "correct", "embed", "all"],
                        default="all",
                        help="detect=PaddleDetection阶段；attr=仅重算车辆属性；"
                             "plate=车牌识别；correct=属性一致性复核；embed=FastReID阶段；"
                             "all=顺序执行各独立子进程")
    parser.add_argument("--plate-det-model", type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / "models/paddledetection/ch_PP-OCRv3_det_infer")
    parser.add_argument("--plate-rec-model", type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / "models/paddledetection/ch_PP-OCRv3_rec_infer")
    parser.add_argument("--reprocess-roi", action="store_true",
                        help="仅重置命中已启用 camera_roi_rules 的抓拍并局部重跑（跳过人工框选）")
    parser.add_argument("--roi-park", default="", help="配合 --reprocess-roi 限定园区")
    parser.add_argument("--roi-camera", default="", help="配合 --reprocess-roi 限定机位名")
    parser.add_argument("--roi-stages", default="", help="配合 --reprocess-roi 限定阶段（逗号分隔）")
    parser.add_argument("--plate-workers", type=int, default=1,
                        help="车牌识别并发进程数（GPU 建议 2~4，默认 1）")
    parser.add_argument("--retry-unplated", choices=["strict", "all", "orders"], default="",
                        help="按范围重置空车牌抓拍（不限车型）并原地去除老数据末尾挂字："
                             "strict=lpr与osd均空；all=全部lpr为空；orders=正式订单lpr为空")
    parser.add_argument("--retry-park", default="", help="配合 --retry-unplated 限定园区")
    parser.add_argument("--retry-date-from", default="", help="配合 --retry-unplated 仅重跑该日期起(YYYY-MM-DD)")
    args = parser.parse_args()

    if args.reprocess_roi:
        reset_info = reset_roi_affected_captures(
            args.db, park=args.roi_park, camera=args.roi_camera, stages=args.roi_stages
        )
        print(f"[roi-reset] 已重置命中机位ROI规则的抓拍：{reset_info}", flush=True)

    if args.retry_unplated:
        retry_info = reset_unplated_for_retry(
            args.db, mode=args.retry_unplated, park=args.retry_park, date_from=args.retry_date_from
        )
        print(f"[plate-retry] 模式={args.retry_unplated} 重置结果：{retry_info}", flush=True)

    if args.stage == "all":
        # GPU 版 torch 与 paddlepaddle-gpu 的 cuDNN DLL 不能同进程共存，
        # 各阶段分别以独立子进程运行（见 detect_pass 文档字符串）。
        import subprocess
        import sys

        skip_flags = (
            "--stage", "--reprocess-roi", "--roi-park", "--roi-camera", "--roi-stages",
            "--retry-unplated", "--retry-park", "--retry-date-from",
        )
        forward: list[str] = []
        i = 1
        while i < len(sys.argv):
            arg = sys.argv[i]
            if any(arg == f or arg.startswith(f + "=") for f in skip_flags):
                if arg in (
                    "--stage", "--roi-park", "--roi-camera", "--roi-stages",
                    "--retry-unplated", "--retry-park", "--retry-date-from",
                ) and i + 1 < len(sys.argv):
                    i += 2
                else:
                    i += 1
                continue
            forward.append(arg)
            i += 1
        stages = ["detect", "plate", "embed"]
        if not any(a == "--no-attr" for a in forward):
            # attr 增量补算人工重框后清空属性的帧（无待补帧时 0 耗时），再跑 correct 复核
            stages = ["detect", "attr", "correct", "plate", "embed"]
        for stage in stages:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--stage", stage, *forward],
            )
            if result.returncode != 0:
                raise SystemExit(f"阶段 {stage} 执行失败（退出码 {result.returncode}）")
        return

    if args.stage == "detect":
        cropper = PaddleVehicleCropper(args.detector_model, args.paddle_device, args.threshold)
        attr = None if args.no_attr else VehicleAttrClassifier(args.attr_model, args.paddle_device)
        result = detect_pass(args.db, args.output_dir, cropper, attr, args.limit, args.force)
    elif args.stage == "attr":
        attr = VehicleAttrClassifier(args.attr_model, args.paddle_device)
        result = attr_pass(args.db, attr, args.limit, args.force)
    elif args.stage == "plate":
        word_dict = (Path(__file__).resolve().parent.parent
                     / "third_party/PaddleDetection/deploy/pipeline/ppvehicle/rec_word_dict.txt")
        if args.plate_workers > 1:
            result = plate_pass(
                args.db, None, args.limit, args.force,
                workers=args.plate_workers,
                det_model_dir=args.plate_det_model,
                rec_model_dir=args.plate_rec_model,
                word_dict_path=word_dict,
                device=args.paddle_device,
            )
            # 仅当同帧其他车辆实例有待补算记录时才加载单实例 LPR，避免空转占显存
            chk = sqlite3.connect(args.db, timeout=60)
            pending_inst = chk.execute(
                "SELECT COUNT(*) FROM vehicle_instances "
                "WHERE (lpr_plate IS NULL OR lpr_plate='') AND lpr_attempted_at IS NULL"
            ).fetchone()[0]
            chk.close()
            if pending_inst > 0:
                lpr = PlateLPR(args.plate_det_model, args.plate_rec_model, word_dict, args.paddle_device)
                inst_result = instance_plate_pass(args.db, lpr, args.limit)
            else:
                inst_result = {"selected": 0, "processed": 0, "skipped": 0}
        else:
            lpr = PlateLPR(args.plate_det_model, args.plate_rec_model, word_dict, args.paddle_device)
            result = plate_pass(args.db, lpr, args.limit, args.force)
            inst_result = instance_plate_pass(args.db, lpr, args.limit)
        result["instances"] = inst_result
        result["plate_promote"] = promote_by_order_plate(args.db)
    elif args.stage == "correct":
        # 复核用更低阈值（0.2）重检原图，让被 0.35 挡掉的主体车辆有机会出现。
        detector = PaddleVehicleCropper(args.detector_model, args.paddle_device, 0.2)
        attr = VehicleAttrClassifier(args.attr_model, args.paddle_device)
        result = correct_pass(args.db, detector, attr, args.limit)
    else:
        extractor = FastReIDExtractor(args.fastreid_config, args.fastreid_weights, args.device)
        result = embed_pass(args.db, extractor, args.limit, args.force)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
