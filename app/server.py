# -*- coding: utf-8 -*-
"""园区车辆轨迹查询 Flask 后端。

查询维度（实施文档第 12 步）：车牌、车型、时段、订单号；订单号在园区内是
聚合唯一键（不同园区可能使用同一套系统撞号），跨日期文件夹的订单会聚合成
一条完整轨迹。向量检索只读 reid_embedding（FastReID 特征），候选重排用
属性/时间过滤，不读取任何旧分类模型特征。

园区隔离：captures.park 记录抓拍所属园区（来自 data/<园区>/ 目录结构）。
车辆身份（vehicle_id）聚类、以图搜车、人工移动/合并都在园区内进行，绝不
跨园区；查询接口普遍支持可选 park 参数（缺省=全部园区，订单轨迹在订单号
跨园区撞号时要求指定园区）。

对外开放接口见文件末尾 /api/open/ 段落：只读 + token 鉴权，
token 由环境变量 OPEN_API_TOKEN 配置（未配置则整组停用）。
"""
from __future__ import annotations

import io
import csv
import hmac
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path

import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file
from PIL import Image, ImageOps

import build_db
from build_db import ensure_schema

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("GRANARY_DB", APP_DIR / "granary.db"))
PLATE_CLEAN_RE = re.compile(r"[^\u4e00-\u9fffA-Z0-9挂学警港澳使领]")
app = Flask(__name__)
app.json.ensure_ascii = False
# 模板改动即时生效（Jinja 默认按进程缓存模板，改模板不重启看不到）。
app.config["TEMPLATES_AUTO_RELOAD"] = True


def normalize_plate(value: str) -> str:
    """宽松清洗：仅去除非法字符并大写，保留片段（搜索/标注用）。

    不要换成 build_db 的严格版：那里要求完整省份+字母+序号才能通过，
    会把“KDV691”这类车牌片段整体清空，导致搜索永远为空。
    """
    return PLATE_CLEAN_RE.sub("", (value or "").upper())[:10]


def _row_matches_plate(row: sqlite3.Row | dict, query: str) -> bool:
    """车牌模糊检索：无视首字省份 + 易混淆字符（0/O/D/Q、1/I/L/T、2/Z、5/S、8/B 等）
    + 少/多 1 位容错，同时匹配 plate_final、图像车牌 lpr_plate 与 OSD 车牌 osd_plate。"""
    if not query:
        return True
    keys = row.keys()
    for field in ("plate_final", "lpr_plate", "osd_plate"):
        if field in keys and row[field] and build_db.plate_matches_query(row[field], query):
            return True
    return False


def resolve_capture_path(stored_path: str) -> Path:
    """同时支持开发机绝对路径与便携包内相对路径。"""
    path = Path(stored_path)
    if path.is_absolute():
        return path
    candidates = [(APP_DIR / path).resolve(), (APP_DIR.parent / path).resolve()]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


_LABEL_SCHEMA_READY = False


def get_db() -> sqlite3.Connection:
    global _LABEL_SCHEMA_READY
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    ensure_schema(connection)
    if not _LABEL_SCHEMA_READY:
        ensure_label_tables(connection)   # 标注工作台表/列，进程内只执行一次
        _LABEL_SCHEMA_READY = True
    return connection


def positive_int(value: str, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def park_param() -> str:
    """园区过滤参数：空串=全部园区。"""
    return request.args.get("park", "").strip()


def park_where(value: str, column: str = "park") -> tuple[str, list]:
    """园区过滤 SQL 条件；value 为空表示不过滤（全部园区）。"""
    if not value:
        return "", []
    return f"coalesce({column},'')=?", [value]


def date_where(column: str = "date") -> tuple[list[str], list]:
    """从查询参数提取 date（单日）或 date_from/date_to（闭区间）SQL 条件。"""
    date = request.args.get("date", "").strip()
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    if date_from and date_to and date_from > date_to:
        date_from, date_to = date_to, date_from
    clauses: list[str] = []
    params: list = []
    if date:
        clauses.append(f"{column}=?")
        params.append(date)
    if date_from:
        clauses.append(f"{column}>=?")
        params.append(date_from)
    if date_to:
        clauses.append(f"{column}<=?")
        params.append(date_to)
    return clauses, params


# 共用大门去重的隔离园区（重复抓拍隔离-<原园区>）：判重落败的照片只进不出，
# 不属于任何真实园区。园区清单、跨园区统计、订单归属判定一律排除（按 id
# 取详情/裁剪图的查询不受影响，隔离照片仅不可见不失效）。
QUARANTINE_PARK_LIKE = "重复抓拍隔离%"
QUARANTINE_EXCLUDE = f"coalesce(park,'') NOT LIKE '{QUARANTINE_PARK_LIKE}'"
QUARANTINE_EXCLUDE_C = f"coalesce(c.park,'') NOT LIKE '{QUARANTINE_PARK_LIKE}'"


def blob_to_feature(blob: bytes) -> np.ndarray:
    feature = np.frombuffer(blob, dtype=np.float32)
    return feature / (np.linalg.norm(feature) + 1e-9)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    if left.size != right.size:
        return -1.0
    return float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-9))


CAPTURE_FIELDS = """
    id, filename, date, coalesce(park,'') AS park, order_id, stage, camera_key, resolution,
    capture_time, hour, ocr_status,
    osd_plate, osd_color, osd_type, osd_camera,
    plate_final, plate_observed, plate_confidence, recognition_source,
    lpr_plate, lpr_conf,
    vehicle_color, vehicle_color_conf, vehicle_type, vehicle_type_conf,
    attr_model_version,
    vehicle_crop_path, vehicle_box, crop_source, detection_count, vehicle_det_score,
    (SELECT COUNT(*) FROM vehicle_instances WHERE capture_id=captures.id
     AND instance_index>0) AS extra_vehicles,
    (SELECT GROUP_CONCAT(
       lpr_plate || CASE WHEN coalesce(lpr_conf,0)>0
         THEN '(' || CAST(ROUND(lpr_conf*100) AS INTEGER) || '%)' ELSE '' END,
       '、')
     FROM vehicle_instances
     WHERE capture_id=captures.id AND instance_index>0
       AND coalesce(lpr_plate,'')!='') AS extra_plates,
    reid_source, reid_model_version,
    quality_score, vehicle_id, capture_status, status_reason
"""

# 轨迹时间排序：未检测到车辆的图片沉底；有 OCR 时间按时间正序，OCR 失败的
# 记录排在其所在日期末尾，再按阶段顺序（入磅->质检->出磅，抓拍按 id）。
TRACK_ORDER = ("ORDER BY CASE WHEN capture_status='no_vehicle' THEN 1 ELSE 0 END ASC, "
               "coalesce(NULLIF(capture_time,''), date || ' 00:00:00') ASC, "
               "stage_rank ASC, id ASC")


@app.after_request
def disable_api_cache(response):
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/annotate")
def annotate():
    """旧 ReID 标注入口：已合并至统一标注工作台，直接进入「同车对比（ReID）」标签页。"""
    return render_template("label.html", initial_tab="reid")


@app.route("/api/health")
def health():
    """用于部署自检；不暴露本机绝对路径。"""
    try:
        with closing(get_db()) as db:
            db.execute("SELECT 1 FROM captures LIMIT 1").fetchone()
        database = "ok"
    except sqlite3.Error as exc:
        database = f"error: {exc}"
    return jsonify({"status": "ok" if database == "ok" else "degraded",
                    "database": database, "python": sys.version.split()[0]})


@app.route("/api/parks")
def parks():
    """园区清单及各园区的抓拍/订单/车辆数量，前端园区下拉与统计用。

    park 为空字符串表示未标注园区（老库数据，如项目根目录的 2026年8月份抓拍照片）。
    """
    with closing(get_db()) as db:
        rows = db.execute(
            """SELECT coalesce(park,'') AS park, COUNT(*) AS captures,
                      COUNT(DISTINCT CASE WHEN coalesce(order_id,'')!='' THEN
                           coalesce(park,'') || '|' || order_id END) AS orders,
                      COUNT(DISTINCT vehicle_id) AS vehicles,
                      MIN(date) AS first_date, MAX(date) AS last_date
               FROM captures WHERE """ + QUARANTINE_EXCLUDE +
            """ GROUP BY coalesce(park,'') ORDER BY captures DESC, park"""
        ).fetchall()
    return jsonify([dict(row) for row in rows])


@app.route("/api/dates")
def dates():
    park = park_param()
    where_sql, park_params = park_where(park)
    with closing(get_db()) as db:
        rows = db.execute(
            f"""SELECT date, COUNT(*) AS count FROM captures
                WHERE date!='' AND {QUARANTINE_EXCLUDE}
                {'AND ' + where_sql if where_sql else ''}
                GROUP BY date ORDER BY date""",
            park_params,
        ).fetchall()
    return jsonify([dict(row) for row in rows])


# 颜色/车型的人工可读映射（与 build_db 共用单一定义，接受中英文输入，落库一律英文标准码）
COLOR_CODES = build_db.COLOR_CODES
TYPE_CODES = build_db.TYPE_CODES


@app.route("/api/color_type_codes")
def color_type_codes():
    return jsonify({"colors": COLOR_CODES, "types": TYPE_CODES})


@app.route("/api/capture_update", methods=["POST"])
def capture_update():
    """人工复核编辑：修改单个截取车辆的车牌/颜色/车型/时间/订单归属。

    - 颜色/车型接受中文或英文代码（如"红色"或"red"），人工确认后置信度
      记 1.0、来源记"人工复核"；
    - 订单号变更即转移归属（车辆分组随订单重算）；
    - reviewed=true 或填写备注视为完成人工复核，清除"待人工复核"标记。
    """
    payload = request.get_json(silent=True) or {}
    capture_id = positive_int(str(payload.get("id", "")))
    if not capture_id:
        return jsonify({"error": "缺少有效图片ID"}), 400
    with closing(get_db()) as db:
        row = db.execute("SELECT id, order_id, capture_time, hour FROM captures WHERE id=?",
                         (capture_id,)).fetchone()
        if not row:
            return jsonify({"error": "抓拍不存在"}), 404

        def norm_color(v):
            v = (v or "").strip()
            if not v:
                return None
            v_low = v.lower()
            if v_low in COLOR_CODES:
                return v_low
            for code, cn in COLOR_CODES.items():
                if v == cn:
                    return code
            return None

        def norm_type(v):
            v = (v or "").strip()
            if not v:
                return None
            v_low = v.lower()
            if v_low in TYPE_CODES:
                return v_low
            for code, cn in TYPE_CODES.items():
                if v == cn:
                    return code
            return None

        sets, params, touched = [], [], []

        if "plate" in payload:
            plate = normalize_plate(str(payload.get("plate", "")))
            sets.append("plate_final=?, plate_observed=CASE WHEN plate_final!='' "
                        "THEN plate_final ELSE plate_observed END, plate_confidence=?, "
                        "recognition_source=?")
            params += [plate, 1.0 if plate else None, "人工复核" if plate else ""]
            touched.append("车牌")
        if "color" in payload:
            color = norm_color(payload.get("color"))
            sets.append("vehicle_color=?, vehicle_color_conf=?")
            params += [color, 1.0 if color else None]
            touched.append("颜色")
        if "type" in payload:
            vtype = norm_type(payload.get("type"))
            sets.append("vehicle_type=?, vehicle_type_conf=?")
            params += [vtype, 1.0 if vtype else None]
            touched.append("车型")
        if "capture_time" in payload:
            ct = str(payload.get("capture_time", "")).strip()
            m = re.match(r"^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})$", ct)
            if ct and not m:
                return jsonify({"error": "时间格式应为 YYYY-MM-DD HH:MM:SS"}), 400
            sets.append("capture_time=?, hour=?")
            params += [ct if ct else None, int(m.group(4)) if m else -1]
            touched.append("时间")
        if "order_id" in payload:
            new_order = str(payload.get("order_id", "")).strip()
            if new_order and new_order != row["order_id"]:
                sets.append("order_id=?, vehicle_id=NULL")
                params += [new_order]
                touched.append("订单")
        note = str(payload.get("note", "")).strip()[:200]
        reviewed = bool(payload.get("reviewed"))
        if reviewed or note:
            base = "人工复核确认"
            if note:
                base += "：" + note
            sets.append("status_reason=?")
            params.append(base)
            touched.append("复核标记")

        if not sets:
            return jsonify({"error": "没有需要修改的字段"}), 400
        params.append(capture_id)
        db.execute(f"UPDATE captures SET {', '.join(sets)} WHERE id=?", params)
        db.commit()
        updated = db.execute(
            """SELECT id, plate_final, vehicle_color, vehicle_color_conf, vehicle_type,
                      vehicle_type_conf, capture_time, hour, order_id, status_reason
               FROM captures WHERE id=?""",
            (capture_id,),
        ).fetchone()
    return jsonify({"ok": True, "touched": touched, "item": dict(updated)})


@app.route("/api/capture/<int:capture_id>")
def capture_single(capture_id: int):
    with closing(get_db()) as db:
        row = db.execute(
            f"SELECT {CAPTURE_FIELDS} FROM captures WHERE id=?", (capture_id,)
        ).fetchone()
    if not row:
        return jsonify({"error": "抓拍不存在"}), 404
    return jsonify(dict(row))


@app.route("/api/vehicle_move", methods=["POST"])
def vehicle_move():
    """人工移动：把抓拍（或整个订单）从当前车辆聚合中拆出为新车辆，
    或移动到目标车牌所在的车辆聚合。人工决定持久化存储，重跑聚类后自动重新应用。

    payload: {capture_id, target_plate(null=新开独立聚合), scope('capture'|'order')}
    """
    payload = request.get_json(silent=True) or {}
    capture_id = positive_int(str(payload.get("capture_id", "")))
    if not capture_id:
        return jsonify({"error": "缺少有效图片ID"}), 400
    scope = payload.get("scope", "capture")
    if scope not in ("capture", "order"):
        return jsonify({"error": "scope 无效"}), 400
    target_raw = str(payload.get("target_plate", "") or "").strip()
    target_plate = normalize_plate(target_raw)
    target_key = build_db._plate_body(target_plate)

    with closing(get_db()) as db:
        row = db.execute(
            "SELECT id, order_id, coalesce(park,'') AS park FROM captures WHERE id=?",
            (capture_id,),
        ).fetchone()
        if not row:
            return jsonify({"error": "抓拍不存在"}), 404
        order_id, capture_park = row["order_id"], row["park"]

        if target_key:
            # 园区隔离：目标车牌只在抓拍所属园区内查找，移动不跨园区。
            # 支持无视首字省份 + 易混淆字符 + 少/多 1 位容错（精确主体优先）。
            candidates = db.execute(
                """SELECT vehicle_id, plate_final FROM captures WHERE vehicle_id IS NOT NULL
                   AND coalesce(plate_final,'')!='' AND coalesce(park,'')=?""",
                (capture_park,),
            ).fetchall()
            best_vid = None
            best_dist = 99.0
            for cand in candidates:
                pf = cand["plate_final"] or ""
                if build_db._plate_body(pf) == target_key:
                    best_vid, best_dist = cand["vehicle_id"], 0.0
                    break
                d = build_db._plate_edit_distance(pf, target_plate)
                if d <= 1.0 and d < best_dist:
                    best_vid, best_dist = cand["vehicle_id"], d
            if best_vid is None:
                return jsonify({"error": f"未找到车牌含「{target_plate}」的车辆聚合"}), 404
            new_vid = best_vid
        else:
            new_vid = None  # 拆出为独立车辆

        now = datetime.now().isoformat(timespec="seconds")
        db.execute(
            """CREATE TABLE IF NOT EXISTS manual_vehicle_moves (
                 capture_id INTEGER PRIMARY KEY,
                 target_plate TEXT,
                 scope TEXT NOT NULL DEFAULT 'capture',
                 moved_at TEXT NOT NULL)"""
        )
        if scope == "order" and order_id:
            ids = [r[0] for r in db.execute(
                """SELECT id FROM captures WHERE order_id=? AND coalesce(park,'')=?
                   AND coalesce(capture_status,'vehicle')!='no_vehicle'""",
                (order_id, capture_park),
            ).fetchall()]
        else:
            ids = [capture_id]
        for cid in ids:
            db.execute(
                """INSERT INTO manual_vehicle_moves (capture_id, target_plate, scope, moved_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(capture_id) DO UPDATE SET
                     target_plate=excluded.target_plate,
                     scope=excluded.scope, moved_at=excluded.moved_at""",
                (cid, target_key or None, scope, now),
            )
            db.execute("UPDATE captures SET vehicle_id=? WHERE id=?", (new_vid, cid))
        db.commit()
    return jsonify({"ok": True, "moved": len(ids),
                    "target": target_plate or "新开独立聚合",
                    "scope": scope})


@app.route("/api/vehicle_move_delete", methods=["POST"])
def vehicle_move_delete():
    """撤销某抓拍的人工移动决定（恢复自动聚类归属）。"""
    payload = request.get_json(silent=True) or {}
    capture_id = positive_int(str(payload.get("capture_id", "")))
    if not capture_id:
        return jsonify({"error": "缺少有效图片ID"}), 400
    with closing(get_db()) as db:
        db.execute("DELETE FROM manual_vehicle_moves WHERE capture_id=?", (capture_id,))
        db.commit()
        build_db.associate_orders(db)
    return jsonify({"ok": True})


@app.route("/api/instances/<int:capture_id>")
def instances_of_capture(capture_id: int):
    """一张抓拍图里同帧检测到的其他车辆（每车一条记录）。"""
    with closing(get_db()) as db:
        rows = db.execute(
            """SELECT id, capture_id, instance_index, crop_path, vehicle_box,
                      vehicle_det_score, vehicle_color, vehicle_color_conf,
                      vehicle_type, vehicle_type_conf, lpr_plate, lpr_conf,
                      vehicle_id
               FROM vehicle_instances WHERE capture_id=? AND instance_index>0
               ORDER BY vehicle_det_score DESC""",
            (capture_id,),
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["crop_url"] = f"/api/instance_crop/{row['id']}"
        out.append(item)
    return jsonify(out)


@app.route("/api/instance_crop/<int:instance_id>")
def instance_crop(instance_id: int):
    with closing(get_db()) as db:
        row = db.execute(
            "SELECT crop_path FROM vehicle_instances WHERE id=?", (instance_id,)
        ).fetchone()
    if not row or not row["crop_path"]:
        return jsonify({"error": "实例裁剪不存在"}), 404
    path = resolve_capture_path(row["crop_path"])
    if not path.is_file():
        return jsonify({"error": "实例裁剪文件不存在"}), 404
    return send_file(path, conditional=True, max_age=3600)


@app.route("/api/stats")
def stats():
    park = park_param()
    where_sql, park_params = park_where(park)
    # 隔离园区不计入任何统计（含指定真实园区时也无害：真实园区名不会命中）
    base_filters = [QUARANTINE_EXCLUDE] + ([where_sql] if where_sql else [])
    base_where = " AND ".join(base_filters)
    with closing(get_db()) as db:
        totals = db.execute(
            f"""SELECT COUNT(*) AS total,
                      COUNT(DISTINCT date) AS dates,
                      COUNT(DISTINCT CASE WHEN coalesce(order_id,'')!='' THEN
                           coalesce(park,'') || '|' || order_id END) AS orders,
                      COUNT(DISTINCT camera_key) AS cameras,
                      COUNT(DISTINCT vehicle_id) AS vehicles,
                      SUM(CASE WHEN vehicle_id IS NOT NULL THEN 1 ELSE 0 END) AS linked,
                      SUM(CASE WHEN reid_embedding IS NOT NULL THEN 1 ELSE 0 END) AS processed,
                      SUM(CASE WHEN coalesce(vehicle_crop_path,'')!='' THEN 1 ELSE 0 END) AS cropped,
                      SUM(CASE WHEN coalesce(plate_final,'')!='' THEN 1 ELSE 0 END) AS with_plate,
                      SUM(CASE WHEN capture_status='no_vehicle' THEN 1 ELSE 0 END) AS no_vehicle,
                      SUM(CASE WHEN detection_count>1 THEN 1 ELSE 0 END) AS multi_vehicle,
                      SUM(CASE WHEN coalesce(ocr_status,'')='fallback' THEN 1 ELSE 0 END) AS ocr_fallback,
                      SUM(CASE WHEN coalesce(ocr_status,'')='conflict' THEN 1 ELSE 0 END) AS ocr_conflict
               FROM captures WHERE {base_where}""",
            park_params,
        ).fetchone()
        stage_rows = db.execute(
            f"""SELECT stage, COUNT(*) AS count FROM captures
                WHERE coalesce(stage,'')!='' AND {base_where}
                GROUP BY stage ORDER BY count DESC""",
            park_params,
        ).fetchall()
        camera_rows = db.execute(
            f"""SELECT camera_key, COUNT(*) AS count FROM captures
                WHERE coalesce(camera_key,'')!='' AND {base_where}
                GROUP BY camera_key ORDER BY camera_key""",
            park_params,
        ).fetchall()
        park_rows = db.execute(
            f"""SELECT coalesce(park,'') AS park, COUNT(*) AS count FROM captures
               WHERE {QUARANTINE_EXCLUDE}
               GROUP BY coalesce(park,'') ORDER BY park"""
        ).fetchall()
    result = dict(totals)
    for key in ("linked", "processed", "cropped", "with_plate", "no_vehicle",
                "multi_vehicle", "ocr_fallback", "ocr_conflict"):
        result[key] = result[key] or 0
    result["stage_items"] = [dict(row) for row in stage_rows]
    result["camera_items"] = [dict(row) for row in camera_rows]
    result["park_items"] = [dict(row) for row in park_rows]
    return jsonify(result)


@app.route("/api/stages")
def stages():
    park = park_param()
    where_sql, park_params = park_where(park)
    base_where = " AND ".join([QUARANTINE_EXCLUDE] + ([where_sql] if where_sql else []))
    with closing(get_db()) as db:
        rows = db.execute(
            f"""SELECT stage, COUNT(*) AS count FROM captures
                WHERE coalesce(stage,'')!='' AND {base_where}
                GROUP BY stage ORDER BY count DESC""",
            park_params,
        ).fetchall()
    return jsonify([dict(row) for row in rows])


def _order_main_plate_from_rows(rows: list[dict | sqlite3.Row]) -> str:
    """从订单抓拍行中按相似车牌归簇计票选出识别最多的主车牌，并尽可能补齐完整车牌。"""
    plate_votes: Counter = Counter()
    osd_hints: list[str] = []
    for r in rows:
        stage = (r["stage"] if "stage" in r.keys() else "") if isinstance(r, sqlite3.Row) else (r.get("stage") or "")
        if stage == "人脸":
            continue
        if isinstance(r, sqlite3.Row):
            pf = r["plate_final"] or ""
            lp = r["lpr_plate"] or "" if "lpr_plate" in r.keys() else ""
            lc = float(r["lpr_conf"] or 0.0) if "lpr_conf" in r.keys() else 0.0
            op = r["osd_plate"] or "" if "osd_plate" in r.keys() else ""
        else:
            pf = r.get("plate_final") or ""
            lp = r.get("lpr_plate") or ""
            lc = float(r.get("lpr_conf") or 0.0)
            op = r.get("osd_plate") or ""
        op_norm = build_db.normalize_plate(op, allow_partial=True) if op else ""
        if op_norm:
            osd_hints.append(op_norm)
        eff = pf or (lp if (lp and lc >= 0.70) else "") or op_norm
        if eff:
            plate_votes[eff] += 1
    return build_db.select_order_main_plate(plate_votes, extra_hints=osd_hints)


def order_summary(db: sqlite3.Connection, order_id: str, park: str) -> dict:
    """订单级汇总：每个订单确定一个大致发生时间和一个主车牌号。

    - order_time：订单内最早的有效抓拍时间（OCR 时间），粗略代表订单发生时刻；
    - plate：相似/残缺车牌先归簇合并计票（如 皖KM6606+皖KM6602、SY52+SY526），
      取识别最多的簇，并在该簇内尽可能补齐完整车牌；"未关联图片"桶不产出车牌。
    """
    if order_id == "未关联图片":
        row = db.execute(
            """SELECT MIN(capture_time) AS order_time FROM captures
               WHERE order_id=? AND coalesce(park,'')=? AND coalesce(capture_time,'')!=''""",
            (order_id, park)).fetchone()
        return {"order_time": row["order_time"] or "", "plate": ""}
    time_row = db.execute(
        """SELECT MIN(capture_time) AS order_time FROM captures
           WHERE order_id=? AND coalesce(park,'')=? AND coalesce(capture_time,'')!=''""",
        (order_id, park),
    ).fetchone()
    plate_rows = db.execute(
        """SELECT stage, coalesce(plate_final,'') AS plate_final,
                  coalesce(lpr_plate,'') AS lpr_plate, coalesce(lpr_conf, 0.0) AS lpr_conf,
                  coalesce(osd_plate,'') AS osd_plate
           FROM captures
           WHERE order_id=? AND coalesce(park,'')=?
             AND coalesce(stage,'')!='人脸'
             AND (coalesce(plate_final,'')!='' OR coalesce(lpr_plate,'')!=''
                  OR coalesce(osd_plate,'')!='')""",
        (order_id, park),
    ).fetchall()
    plate = _order_main_plate_from_rows(plate_rows)
    return {"order_time": (time_row["order_time"] or "") if time_row else "", "plate": plate}


# ---------------------------------------------------------------------------
# 订单进度状态（progress_status）：由订单事件流（有效抓拍的 stage+时间）推导，
# 描述"这辆车走到哪一步了"。不改表结构，查询时计算。
#
# 机位语义（granary 库实测）：抓拍=场院全景 NVR，车在园全程会出片（入磅前中位
# 2.1 分钟、出磅后中位 3.8 分钟，即大门进出时刻；入磅-出磅之间出片不回退状态）；
# 质检=扦样点，紧贴地磅（出现在入磅前约 0.3 分钟）；入磅→出磅 中位 108 分钟，
# 即卸货时段。现场没有卸货区/出磅队列的独立信号，故不区分"等待出磅"。
#
# 六个状态：
#   大门进   只有入磅前的事件（抓拍/质检），首个事件距今 ≤ GATE_IN（刚过大门）
#   等待入磅 同上但超过 GATE_IN（在场上排队/待检；进园锚点取首个事件，中途的
#            场院抓拍不重置，避免排队一动就变回"大门进"）
#   入磅中   最后事件为入磅，距今 ≤ WEIGH（称重进行中）
#   卸货     已入磅未出磅（超过 WEIGH 后的整个在卸时段）
#   出磅中   最后事件为出磅、其后无抓拍，距今 ≤ 出磅窗口（称重完至确认离场）
#   大门出   出磅后出现抓拍（确认）；或推定（见下，带 progress_assumed 标记）
#
# 两条自愈规则（漏拍流程不再永久卡死，均标"推定"）：
#   - 卸货/等待状态下，静默（距今最后一张有效抓拍）超过本园区"在场最长静默"
#     p97.5（压过隔夜停车本底）→ 推定大门出，说明"疑似漏拍出磅/流程照片缺失"；
#   - 出磅后超过本园区"出磅→离场抓拍"p95 仍无抓拍 → 推定大门出。
# 阈值自适应：exit/silence 两项按园区从存量订单自动拟合（flow_thresholds），
# 环境变量 STATUS_EXIT_ASSUME_MIN / STATUS_SILENCE_TAIL_MIN 显式设置时全园区强制；
# GATE_IN/WEIGH 仍为固定值（STATUS_GATE_IN_MIN / STATUS_WEIGH_MIN 可覆盖）。
# 照片经每 30 分钟的定时流水线入库，状态时效以此为准（约 30~60 分钟延迟）。
# ---------------------------------------------------------------------------

PROGRESS_GATE_IN = "大门进"
PROGRESS_WAIT_WEIGH = "等待入磅"
PROGRESS_WEIGHING = "入磅中"
PROGRESS_LOADING = "装卸中"
PROGRESS_UNLOADING = PROGRESS_LOADING  # 装货/卸货统一口径为「装卸中」（保留别名兼容旧引用）
PROGRESS_WEIGHOUT = "出磅中"
PROGRESS_GATE_OUT = "大门出"

PROGRESS_STATUSES = (PROGRESS_GATE_IN, PROGRESS_WAIT_WEIGH, PROGRESS_WEIGHING,
                     PROGRESS_LOADING, PROGRESS_WEIGHOUT, PROGRESS_GATE_OUT)

_LEGACY_PROGRESS_STATUS_MAP = {
    "卸货": PROGRESS_LOADING,
    "卸货中": PROGRESS_LOADING,
    "装货": PROGRESS_LOADING,
    "装货中": PROGRESS_LOADING,
}


def _normalize_progress_status(status: str) -> str:
    s = (status or "").strip()
    return _LEGACY_PROGRESS_STATUS_MAP.get(s, s)


def _env_minutes(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_minutes_opt(name: str):
    """环境变量未设置/非法时返回 None（表示交给按园区自适应阈值）。"""
    try:
        value = os.environ.get(name, "").strip()
        return float(value) if value else None
    except ValueError:
        return None


PROGRESS_GATE_IN_MIN = _env_minutes("STATUS_GATE_IN_MIN", 15)
PROGRESS_WEIGH_MIN = _env_minutes("STATUS_WEIGH_MIN", 10)
# 出磅推定窗口 / 静默自愈阈值：显式设置环境变量则全园区强制；否则按园区分位数自适应
PROGRESS_EXIT_ASSUME_ENV = _env_minutes_opt("STATUS_EXIT_ASSUME_MIN")
PROGRESS_SILENCE_TAIL_ENV = _env_minutes_opt("STATUS_SILENCE_TAIL_MIN")
PROGRESS_EXIT_ASSUME_FALLBACK = 60.0      # 样本不足时的出磅→离场窗口（分钟）
PROGRESS_SILENCE_TAIL_FALLBACK = 1080.0   # 样本不足时的静默自愈阈值（18 小时）
PROGRESS_MIN_SAMPLES = 10                 # 分位数拟合所需最小样本数

# 测试/无库上下文用的默认阈值（与原固定行为一致）
DEFAULT_PROGRESS_TH = {
    "gate_in_min": PROGRESS_GATE_IN_MIN,
    "weigh_min": PROGRESS_WEIGH_MIN,
    "exit_assume_min": PROGRESS_EXIT_ASSUME_ENV or PROGRESS_EXIT_ASSUME_FALLBACK,
    "silence_tail_min": PROGRESS_SILENCE_TAIL_ENV or PROGRESS_SILENCE_TAIL_FALLBACK,
}

# 事件流取数条件：有 OCR 时间且归属真实订单；排除人脸快照（司机身份照不参与车辆进度）；
# 检出车辆，或权威地磅/质检环节（入磅/出磅/质检即使俯拍或室内质检室未检出车框仍属权威事件），
# 或虽检测漏检但黑底 OSD 已实锤车牌+机位的抓拍
PROGRESS_EVENT_WHERE = (
    "capture_time!='' "
    "AND coalesce(stage,'')!='人脸' "
    "AND (coalesce(capture_status,'vehicle')!='no_vehicle' "
    "     OR stage IN ('入磅', '出磅', '质检') "
    "     OR (stage='抓拍' AND coalesce(osd_plate,'')!='' AND coalesce(osd_camera,'')!='')) "
    "AND order_id!='' AND order_id!='未关联图片'"
)


def _progress_state_at(weigh_t, out_t, snap_t, gate_out_t, gate_t, last_t, now, th,
                       unload_t=None, gate_in_t=None):
    """按已发生的累计事件时间，判定时刻 now 车辆所处的进度状态。

    weigh_t/out_t/snap_t 是至今最新的入磅/出磅/抓拍时间，gate_out_t 是最新
    "出方向"大门照片时间（OSD 设备名/背向翻转判定，如"大门抓拍出"），gate_in_t
    是最新"进方向"大门照片时间，unload_t 是最新仓库抓拍时间（CK*/卸货区机位），
    gate_t 是首个有效事件（进园锚点），last_t 是最新事件时间（静默计算基准）；
    全部应 <= now。
    返回 (状态, 是否推定, 推定说明, 状态锚点时间或None)。
    """
    silence = (now - last_t) if last_t else None
    silence_tail = timedelta(minutes=th["silence_tail_min"])
    # 出方向大门照片晚于全部过磅、仓库与进门事件：离场被照片直接确认（非推定），
    # 出磅照片漏拍也能凭它收尾；若其后有更新的「大门进」则不锁死在离场状态
    if (gate_out_t and (not weigh_t or gate_out_t > weigh_t)
            and (not out_t or gate_out_t > out_t)
            and (not unload_t or gate_out_t > unload_t)
            and (not gate_in_t or gate_out_t > gate_in_t)):
        return PROGRESS_GATE_OUT, False, "", None
    # 仓库抓拍（CK* / 卸货区）：晚于入磅且尚未出磅 -> 实锤「卸货」（不受 weigh_min 限制）
    if unload_t and (not out_t or unload_t > out_t):
        if silence and silence > silence_tail:
            return PROGRESS_GATE_OUT, True, "疑似漏拍出磅，按园区静默阈值推定已离场", None
        return PROGRESS_UNLOADING, False, "", unload_t
    if weigh_t and (not out_t or weigh_t > out_t):
        if silence and silence > silence_tail:
            # 卸货/复磅后长时间杳无音信：出磅照片大概率漏拍，保守推定离场
            return PROGRESS_GATE_OUT, True, "疑似漏拍出磅，按园区静默阈值推定已离场", None
        if now - weigh_t <= timedelta(minutes=th["weigh_min"]):
            return PROGRESS_WEIGHING, False, "", weigh_t
        return PROGRESS_UNLOADING, False, "", weigh_t
    if out_t:
        if snap_t and snap_t > out_t:
            return PROGRESS_GATE_OUT, False, "", None
        if now - out_t <= timedelta(minutes=th["exit_assume_min"]):
            return PROGRESS_WEIGHOUT, False, "", out_t
        return PROGRESS_GATE_OUT, True, "出磅后长时间无抓拍，推定已离场", None
    if gate_t:
        if silence and silence > silence_tail:
            return PROGRESS_GATE_OUT, True, "全流程照片缺失，按园区静默阈值推定已离场", None
        if now - gate_t <= timedelta(minutes=th["gate_in_min"]):
            return PROGRESS_GATE_IN, False, "", gate_t
        return PROGRESS_WAIT_WEIGH, False, "", gate_t
    return "", False, "", None


_FLOW_TH_CACHE: dict = {}


def flow_thresholds(db, park):
    """按园区从存量订单拟合状态推定阈值（进程内缓存，数据变化自动失效）。

    - exit_assume_min：出磅→离场确认抓拍间隔的 p95（等结算的车别急着标离场）
    - silence_tail_min：订单在场时段最长静默的 p97.5（压过隔夜停车本底，
      静默超过它即视为已离场证据，用于漏拍流程自愈）
    环境变量 STATUS_EXIT_ASSUME_MIN / STATUS_SILENCE_TAIL_MIN 显式设置时强制
    全园区覆盖；样本不足时退回兜底常量。返回阈值字典。
    """
    if PROGRESS_EXIT_ASSUME_ENV is not None and PROGRESS_SILENCE_TAIL_ENV is not None:
        return {"gate_in_min": PROGRESS_GATE_IN_MIN, "weigh_min": PROGRESS_WEIGH_MIN,
                "exit_assume_min": PROGRESS_EXIT_ASSUME_ENV,
                "silence_tail_min": PROGRESS_SILENCE_TAIL_ENV}
    version = db.execute("SELECT coalesce(MAX(rowid),0), COUNT(*) FROM captures").fetchone()
    version = (version[0], version[1])
    slot = _FLOW_TH_CACHE.get(park)
    if slot and slot[0] == version:
        return slot[1]
    exit_gaps, silences = [], []
    rows = db.execute(
        f"""SELECT order_id, capture_time, stage FROM captures
            WHERE {PROGRESS_EVENT_WHERE} AND coalesce(park,'')=?
            ORDER BY order_id, capture_time""",
        (park,),
    ).fetchall()
    by_order = defaultdict(list)
    for row in rows:
        by_order[row["order_id"]].append(
            (datetime.strptime(row["capture_time"], "%Y-%m-%d %H:%M:%S"), row["stage"]))
    for events in by_order.values():
        ts = [t for t, _ in events]
        if len(ts) >= 2:
            silences.append(max((b - a).total_seconds() / 60 for a, b in zip(ts, ts[1:])))
        out_times = [t for t, s in events if s == "出磅"]
        if out_times:
            post_snaps = [t for t, s in events if s == "抓拍" and t > max(out_times)]
            if post_snaps:
                exit_gaps.append((min(post_snaps) - max(out_times)).total_seconds() / 60)
    th = {
        "gate_in_min": PROGRESS_GATE_IN_MIN,
        "weigh_min": PROGRESS_WEIGH_MIN,
        "exit_assume_min": PROGRESS_EXIT_ASSUME_ENV or (
            _quantile(exit_gaps, 0.95) if len(exit_gaps) >= PROGRESS_MIN_SAMPLES
            else PROGRESS_EXIT_ASSUME_FALLBACK),
        "silence_tail_min": PROGRESS_SILENCE_TAIL_ENV or (
            _quantile(silences, 0.975) if len(silences) >= PROGRESS_MIN_SAMPLES
            else PROGRESS_SILENCE_TAIL_FALLBACK),
    }
    _FLOW_TH_CACHE[park] = (version, th)
    return th


def _quantile(values, q):
    vs = sorted(values)
    return vs[min(len(vs) - 1, int(len(vs) * q))]


def compute_progress_status(events, now=None, th=None):
    """events: [(capture_time, stage)]（已按上面的条件过滤）；返回状态字段组。

    含 progress_status / progress_assumed（是否推定）/ progress_note（推定
    说明）/ progress_minutes（当前状态已持续分钟数）与最后事件摘要。无有效
    事件时 progress_status 为空串。now 与 th 供测试注入。
    """
    parsed = []
    for event in events:
        time_text, stage = event[0], event[1]
        if stage == "人脸":
            continue
        direction = event[2] if len(event) > 2 else ""
        try:
            parsed.append((datetime.strptime(time_text, "%Y-%m-%d %H:%M:%S"), stage, direction))
        except ValueError:
            continue
    if not parsed:
        return {"progress_status": "", "progress_assumed": False, "progress_note": "",
                "last_stage": "", "last_event_time": ""}
    now = now or datetime.now()
    th = th or DEFAULT_PROGRESS_TH
    weigh_t = max((t for t, s, d in parsed if s == "入磅"), default=None)
    out_t = max((t for t, s, d in parsed if s == "出磅"), default=None)
    snap_t = max((t for t, s, d in parsed if s == "抓拍" and d not in ("in", "unload")), default=None)
    gate_in_t = max((t for t, s, d in parsed if s == "抓拍" and d == "in"), default=None)
    gate_out_t = max((t for t, s, d in parsed if s == "抓拍" and d == "out"), default=None)
    unload_t = max((t for t, s, d in parsed if s == "抓拍" and d == "unload"), default=None)
    gate_t = min(parsed)[0]
    last_time, last_stage, _ = max(parsed, key=lambda pair: pair[0])
    if out_t and snap_t and snap_t > out_t:
        last_time, last_stage = snap_t, "抓拍"
    status, assumed, note, anchor = _progress_state_at(
        weigh_t, out_t, snap_t, gate_out_t, gate_t, last_time, now, th,
        unload_t=unload_t, gate_in_t=gate_in_t)
    minutes = int((now - anchor).total_seconds() // 60) if anchor else None
    return {"progress_status": status, "progress_assumed": assumed, "progress_note": note,
            "progress_minutes": minutes, "last_stage": last_stage,
            "last_event_time": last_time.strftime("%Y-%m-%d %H:%M:%S")}


def compute_capture_statuses(captures, th=None):
    """给同一订单的一组抓拍逐张标注拍摄时刻的进度状态。

    推导规则与 compute_progress_status 同口径，判定时刻换成"该张照片的拍摄
    时间"：入磅照片本身标"入磅中"，仓库抓拍标"卸货"，出磅照片标"出磅中"，
    出磅后的抓拍标"大门出"；入磅前的抓拍/质检只记位置不刷新进园锚点。
    """
    th = th or DEFAULT_PROGRESS_TH
    states = [{} for _ in captures]
    order = sorted(
        range(len(captures)),
        key=lambda i: ((captures[i].get("capture_time") or ""),
                       captures[i].get("id") or 0))
    weigh_t = out_t = snap_t = gate_in_t = gate_out_t = unload_t = gate_t = last_t = None
    for i in order:
        capture = captures[i]
        stage = capture.get("stage") or ""
        # 人脸抓拍（司机身份快照）不参与车辆进度状态推导，也不更新订单事件锚点
        if stage == "人脸":
            states[i] = {"progress_status": "", "progress_assumed": False, "progress_note": ""}
            continue
        osd_cam = capture.get("osd_camera") or ""
        cam_key = capture.get("camera_key") or ""
        # 人工方向修正优先于 OSD 设备名（CK* / 仓库抓拍映射为 unload）
        direction = (capture.get("_dir_override")
                     or _event_direction(osd_cam)
                     or _event_direction(cam_key))
        oid = capture.get("order_id") or ""
        is_loose = (not oid or oid == "未关联图片")
        try:
            t = datetime.strptime(capture.get("capture_time") or "", "%Y-%m-%d %H:%M:%S")
        except ValueError:
            if stage == "入磅":
                states[i] = {"progress_status": PROGRESS_WEIGHING,
                             "progress_assumed": False, "progress_note": ""}
            elif stage == "出磅":
                states[i] = {"progress_status": PROGRESS_WEIGHOUT,
                             "progress_assumed": False, "progress_note": ""}
            elif stage == "质检":
                states[i] = {"progress_status": PROGRESS_WAIT_WEIGH,
                             "progress_assumed": False, "progress_note": ""}
            elif stage == "抓拍":
                if direction == "in":
                    states[i] = {"progress_status": PROGRESS_GATE_IN,
                                 "progress_assumed": False, "progress_note": ""}
                elif direction == "out":
                    states[i] = {"progress_status": PROGRESS_GATE_OUT,
                                 "progress_assumed": False, "progress_note": ""}
                elif direction == "unload" and is_loose:
                    states[i] = {"progress_status": PROGRESS_LOADING,
                                 "progress_assumed": False, "progress_note": ""}
            continue
        is_valid_event = (
            (capture.get("capture_status") or "") != "no_vehicle"
            or stage in ("入磅", "出磅", "质检")
            or bool(capture.get("_dir_override"))
            or (stage == "抓拍" and bool(capture.get("osd_plate")) and bool(osd_cam))
        )
        if is_valid_event:
            if stage == "入磅":
                weigh_t = t          # 先入账再判定：本张即"上磅"时刻
            elif stage == "出磅":
                out_t = t
            elif stage == "抓拍":
                if direction == "unload":
                    unload_t = t     # 仓库抓拍（CK）：订单内实锤卸货事件
                else:
                    if direction == "in":
                        gate_in_t = t
                    else:
                        snap_t = t
                    if direction == "out":
                        gate_out_t = t   # 出方向大门照片：离场实锤事件
            last_t = t
            if gate_t is None:
                gate_t = t           # 首个有效事件 = 进园锚点
        # 权威环节照片（入磅/出磅/质检）与明确带有底部 OSD/人工大门方向的抓拍，
        # 单张状态直接以本张权威语义为准，不因俯拍漏检(no_vehicle)或前序「大门出」错标成离场：
        # - 入磅 -> 入磅中；出磅 -> 出磅中；
        # - 质检（室内化验室/扦样点，天然无车）-> 园内环节（入磅前=等待入磅，入磅后=卸货/入磅中，
        #   出磅后=出磅中），绝不标成「大门出」或留空；
        # - 抓拍带明确大门方向 -> 大门进 / 大门出。
        if stage == "入磅":
            states[i] = {
                "progress_status": PROGRESS_WEIGHING,
                "progress_assumed": False,
                "progress_note": "",
                "progress_minutes": 0,
            }
            continue
        if stage == "出磅":
            states[i] = {
                "progress_status": PROGRESS_WEIGHOUT,
                "progress_assumed": False,
                "progress_note": "",
                "progress_minutes": 0,
            }
            continue
        if stage == "质检":
            if out_t and (not weigh_t or out_t >= weigh_t):
                qc_status, qc_anchor = PROGRESS_WEIGHOUT, out_t
            elif weigh_t:
                if t - weigh_t <= timedelta(minutes=th["weigh_min"]):
                    qc_status, qc_anchor = PROGRESS_WEIGHING, weigh_t
                else:
                    qc_status, qc_anchor = PROGRESS_UNLOADING, weigh_t
            else:
                qc_status, qc_anchor = PROGRESS_WAIT_WEIGH, gate_t or t
            info = {"progress_status": qc_status, "progress_assumed": False, "progress_note": ""}
            if qc_anchor:
                info["progress_minutes"] = max(0, int((t - qc_anchor).total_seconds() // 60))
            states[i] = info
            continue
        if stage == "抓拍" and direction in ("in", "out"):
            states[i] = {
                "progress_status": PROGRESS_GATE_IN if direction == "in" else PROGRESS_GATE_OUT,
                "progress_assumed": False,
                "progress_note": "",
            }
            continue
        # 仅未归入真实订单的 CK（仓库）图片直接标为「装卸中」；已在真实订单内的仍按订单状态机推导
        if direction == "unload" and is_loose:
            states[i] = {"progress_status": PROGRESS_LOADING,
                         "progress_assumed": False, "progress_note": ""}
            continue
        status, assumed, note, anchor = _progress_state_at(
            weigh_t, out_t, snap_t, gate_out_t, gate_t, last_t, t, th,
            unload_t=unload_t, gate_in_t=gate_in_t)
        info = {"progress_status": status, "progress_assumed": assumed, "progress_note": note}
        if anchor:
            info["progress_minutes"] = int((t - anchor).total_seconds() // 60)
        states[i] = info
    return states


def attach_capture_statuses(items, th_getter=None):
    """按 (park, order_id) 分组为每组抓拍附上逐张进度状态字段（就地修改）。

    th_getter(park) 返回该园区阈值字典；缺省用默认阈值。
    未关联图片（无订单号或 order_id='未关联图片'）不混入同一伪订单时间线，
    单张独立按底部 OSD/人工方向判定（大门进 / 大门出 / 装卸中）。
    """
    groups = {}
    loose_items = []
    for item in items:
        oid = item.get("order_id") or ""
        if oid and oid != "未关联图片":
            groups.setdefault((item.get("park") or "", oid), []).append(item)
        else:
            loose_items.append(item)
    for (park, _order_id), group in groups.items():
        th = th_getter(park) if th_getter else None
        for item, info in zip(group, compute_capture_statuses(group, th)):
            if info:
                item.update(info)
    for item in loose_items:
        stage = item.get("stage") or ""
        if stage == "人脸":
            item.update({"progress_status": "", "progress_assumed": False, "progress_note": ""})
            continue
        if stage == "入磅":
            item.update({"progress_status": PROGRESS_WEIGHING,
                         "progress_assumed": False, "progress_note": ""})
            continue
        if stage == "出磅":
            item.update({"progress_status": PROGRESS_WEIGHOUT,
                         "progress_assumed": False, "progress_note": ""})
            continue
        if stage == "质检":
            item.update({"progress_status": PROGRESS_WAIT_WEIGH,
                         "progress_assumed": False, "progress_note": ""})
            continue
        direction = (item.get("_dir_override")
                     or _event_direction(item.get("osd_camera") or "")
                     or _event_direction(item.get("camera_key") or ""))
        if direction == "in":
            item.update({"progress_status": PROGRESS_GATE_IN,
                         "progress_assumed": False, "progress_note": ""})
        elif direction == "out":
            item.update({"progress_status": PROGRESS_GATE_OUT,
                         "progress_assumed": False, "progress_note": ""})
        elif direction == "unload":
            item.update({"progress_status": PROGRESS_LOADING,
                         "progress_assumed": False, "progress_note": ""})
    return items


def fetch_progress_events(db, order_ids):
    """按订单号批量取事件流 {(park, order_id): [(capture_time, stage, direction)]}。

    人工优先：环节/方向修正（capture_annotations）联接覆盖自动值；订单锚点
    （manual_order_anchors 的 gate_in/gate_out/weigh_in）作为合成事件追加，
    保存即生效。无方向的场院抓拍 direction 为空串。
    """
    events = {}
    ids = sorted(set(order_ids))
    if not ids:
        return events
    placeholders = ",".join("?" * len(ids))
    # 读入设备机位字典（manual_device_registry），作为 OSD 正则之外的第二方向/卸货区来源
    dev_reg: dict[tuple[str, str], tuple[str, str]] = {}
    try:
        for dr in db.execute(
            "SELECT coalesce(park,'') AS park, device, location, coalesce(direction,'') AS direction "
            "FROM manual_device_registry"
        ).fetchall():
            dev_reg[(dr["park"], dr["device"])] = (dr["location"], dr["direction"])
    except sqlite3.OperationalError:
        pass
    rows = db.execute(
        f"""SELECT coalesce(c.park,'') AS park, c.order_id, c.capture_time,
                   coalesce(nullif(ca.corrected_stage,''), c.stage) AS stage,
                   coalesce(ca.corrected_direction,'') AS man_dir,
                   coalesce(c.osd_camera,'') AS osd_camera,
                   coalesce(c.camera_key,'') AS camera_key
            FROM captures c
            LEFT JOIN capture_annotations ca ON ca.capture_id=c.id
            WHERE c.capture_time!=''
              AND c.order_id!='' AND c.order_id!='未关联图片'
              AND c.order_id IN ({placeholders})
              AND coalesce(nullif(ca.corrected_stage,''), c.stage)!='人脸'
              AND (coalesce(c.capture_status,'vehicle')!='no_vehicle'
                   OR coalesce(nullif(ca.corrected_stage,''), c.stage) IN ('入磅', '出磅', '质检')
                   OR coalesce(ca.corrected_direction,'')!=''
                   OR (c.stage='抓拍' AND coalesce(c.osd_plate,'')!='' AND coalesce(c.osd_camera,'')!=''))""",
        ids,
    ).fetchall()
    for row in rows:
        direction = row["man_dir"]
        if not direction:
            reg = dev_reg.get((row["park"], row["osd_camera"])) or dev_reg.get((row["park"], row["camera_key"]))
            if reg:
                loc, d = reg
                direction = d if d else ("unload" if loc == "卸货区" else "")
        if not direction:
            direction = _event_direction(row["osd_camera"]) or _event_direction(row["camera_key"])
        events.setdefault((row["park"], row["order_id"]), []).append(
            (row["capture_time"], row["stage"], direction or ""))
    anchor_rows = db.execute(
        f"""SELECT park, order_id, kind, anchor_time FROM manual_order_anchors
            WHERE order_id IN ({placeholders})
              AND kind IN ('gate_in','gate_out','weigh_in','unload_done')""",
        ids,
    ).fetchall()
    anchor_stage = {"gate_out": ("抓拍", "out"), "gate_in": ("抓拍", "in"),
                    "weigh_in": ("入磅", ""), "unload_done": ("抓拍", "unload")}
    for row in anchor_rows:
        stage, direction = anchor_stage[row["kind"]]
        events.setdefault((row["park"] or "", row["order_id"]), []).append(
            (row["anchor_time"], stage, direction))
    return events


def _load_device_registry(db) -> dict[tuple[str, str], tuple[str, str]]:
    """读入人工登记的设备机位字典 {(park, device): (location, direction)}。"""
    dev_reg: dict[tuple[str, str], tuple[str, str]] = {}
    try:
        for dr in db.execute(
            "SELECT coalesce(park,'') AS park, device, location, coalesce(direction,'') AS direction "
            "FROM manual_device_registry"
        ).fetchall():
            dev_reg[(dr["park"], dr["device"])] = (dr["location"], dr["direction"])
    except sqlite3.OperationalError:
        pass
    return dev_reg


def _resolve_item_direction(item: dict, corr: dict, dev_reg: dict) -> str:
    """按 人工方向 > 设备字典(manual_device_registry) > OSD/camera_key 正则 依次解析方向。"""
    if corr.get("direction"):
        return corr["direction"]
    park = item.get("park") or ""
    reg = dev_reg.get((park, item.get("osd_camera") or "")) or dev_reg.get((park, item.get("camera_key") or ""))
    if reg:
        loc, d = reg
        if d:
            return d
        if loc == "卸货区":
            return "unload"
    return ""


def _enrich_items_with_annotations_and_status(db, items: list[dict]) -> tuple[dict[int, dict], dict]:
    """统一回填人工标注（环节/方向/车牌/颜色/车型/状态）与设备字典，再推导逐张进度状态。"""
    corrections = fetch_label_corrections(db, [it["id"] for it in items])
    dev_reg = _load_device_registry(db)
    for item in items:
        corr = corrections.get(item["id"]) or {}
        if "stage" in corr:
            item["stage"] = corr["stage"]
        if "plate" in corr and corr["plate"]:
            item["plate_final"] = corr["plate"]
        if "color" in corr and corr["color"]:
            item["vehicle_color"] = corr["color"]
        if "type" in corr and corr["type"]:
            item["vehicle_type"] = corr["type"]
        if "time" in corr and corr["time"] and item.get("date"):
            item["capture_time"] = f"{item['date']} {corr['time']}"
        dir_ov = _resolve_item_direction(item, corr, dev_reg)
        if dir_ov:
            item["_dir_override"] = dir_ov
    attach_capture_statuses(items, lambda p: flow_thresholds(db, p))
    for item in items:
        if item.get("stage") == "人脸":
            item["progress_status"] = ""
            item["progress_assumed"] = False
            item["progress_note"] = ""
            item["progress_source"] = "auto"
            continue
        corr = corrections.get(item["id"]) or {}
        if "status" in corr:
            item["progress_status"] = corr["status"]
            item["progress_source"] = "manual"
            item["progress_assumed"] = False
        else:
            item.setdefault("progress_source", "auto")
    attach_match_confidence(items, db, corrections=corrections)
    return corrections, dev_reg


def _parse_ts_opt(ts: str):
    if not ts:
        return None
    try:
        return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _build_order_confidence_contexts(
    db: sqlite3.Connection | None,
    items: list[dict],
) -> tuple[dict[tuple[str, str], dict], dict[int, np.ndarray]]:
    """批量构建各订单的主车共识、核心时段与 ReID 锚点，供综合归属可信度评分使用。"""
    order_keys: set[tuple[str, str]] = set()
    for it in items:
        oid = it.get("order_id") or ""
        if oid and oid != "未关联图片":
            order_keys.add((it.get("park") or "", oid))
    if not order_keys:
        return {}, {}

    rows_by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    attr_by_key: dict[tuple[str, str], dict] = {}
    emb_by_id: dict[int, np.ndarray] = {}
    parks_with_loose: set[str] | None = None
    loose_moved_ids: set[int] = set()

    if db is not None:
        oids = sorted({oid for _, oid in order_keys})
        parks_in_scope = sorted({p for p, _ in order_keys})
        ph = ",".join("?" * len(oids))
        p_ph = ",".join("?" * len(parks_in_scope))
        # 判断各园区是否存在（或曾存在）「未关联图片」文件夹：
        # 既查 captures.order_id='未关联图片'，也查 loose_assignments.from_order='未关联图片'
        parks_with_loose = {
            r[0] for r in db.execute(
                f"""SELECT DISTINCT coalesce(park,'') FROM captures
                    WHERE coalesce(park,'') IN ({p_ph})
                      AND order_id='未关联图片' AND {QUARANTINE_EXCLUDE}""",
                parks_in_scope,
            ).fetchall()
        }
        try:
            parks_with_loose |= {
                r[0] for r in db.execute(
                    f"""SELECT DISTINCT coalesce(park,'') FROM loose_assignments
                        WHERE coalesce(park,'') IN ({p_ph})
                          AND from_order='未关联图片'""",
                    parks_in_scope,
                ).fetchall()
            }
            loose_moved_ids = {
                int(r[0]) for r in db.execute(
                    f"""SELECT capture_id FROM loose_assignments
                        WHERE from_order='未关联图片' AND to_order IN ({ph})""",
                    oids,
                ).fetchall()
            }
        except sqlite3.OperationalError:
            pass
        for ar in db.execute(
            f"""SELECT coalesce(park,'') AS park, order_id,
                       coalesce(vehicle_color,'') AS vehicle_color,
                       coalesce(vehicle_color_conf, 0) AS vehicle_color_conf,
                       coalesce(vehicle_type,'') AS vehicle_type,
                       coalesce(vehicle_type_conf, 0) AS vehicle_type_conf
                FROM order_attributes WHERE order_id IN ({ph})""",
            oids,
        ).fetchall():
            k = (ar["park"], ar["order_id"])
            if k in order_keys:
                attr_by_key[k] = dict(ar)
        for r in db.execute(
            f"""SELECT id, coalesce(park,'') AS park, order_id, stage, capture_time,
                       coalesce(capture_status,'vehicle') AS capture_status,
                       coalesce(plate_final,'') AS plate_final,
                       coalesce(lpr_plate,'') AS lpr_plate,
                       coalesce(lpr_conf, 0.0) AS lpr_conf,
                       coalesce(osd_plate,'') AS osd_plate,
                       coalesce(osd_camera,'') AS osd_camera,
                       coalesce(camera_key,'') AS camera_key,
                       coalesce(vehicle_type,'') AS vehicle_type,
                       coalesce(vehicle_color,'') AS vehicle_color,
                       vehicle_color_conf, reid_embedding
                FROM captures
                WHERE order_id IN ({ph}) AND {QUARANTINE_EXCLUDE}""",
            oids,
        ).fetchall():
            k = (r["park"], r["order_id"])
            if k not in order_keys:
                continue
            d = dict(r)
            if r["reid_embedding"]:
                emb_by_id[int(r["id"])] = blob_to_feature(r["reid_embedding"])
            rows_by_key[k].append(d)
    else:
        for it in items:
            oid = it.get("order_id") or ""
            if oid and oid != "未关联图片":
                rows_by_key[(it.get("park") or "", oid)].append(it)

    contexts: dict[tuple[str, str], dict] = {}
    for k in order_keys:
        rows = rows_by_key.get(k, [])
        attr = attr_by_key.get(k, {})
        main_plate = _order_main_plate_from_rows(rows)
        main_type = attr.get("vehicle_type") or ""
        if not main_type:
            tv = Counter(
                r.get("vehicle_type") or ""
                for r in rows
                if (r.get("capture_status") or "vehicle") != "no_vehicle"
                and (r.get("vehicle_type") or "")
            )
            main_type = tv.most_common(1)[0][0] if tv else ""
        main_color = attr.get("vehicle_color") or ""
        main_color_conf = float(attr.get("vehicle_color_conf") or 0.0)
        if not main_color:
            cv = Counter(
                r.get("vehicle_color") or ""
                for r in rows
                if (r.get("capture_status") or "vehicle") != "no_vehicle"
                and (r.get("vehicle_color") or "")
            )
            if cv:
                main_color, top_cnt = cv.most_common(1)[0]
                main_color_conf = top_cnt / sum(cv.values())

        first_weigh_in = None
        last_weigh_out = None
        first_confirmed_in = None
        confirmed_gate_outs: list[datetime] = []
        core_times: list[datetime] = []
        core_embs: list[np.ndarray] = []

        for r in rows:
            st = r.get("stage") or ""
            if st == "人脸":
                continue
            dt = _parse_ts_opt(r.get("capture_time") or "")
            pf = r.get("plate_final") or r.get("lpr_plate") or ""
            op = r.get("osd_plate") or ""
            plate_ok = bool(
                main_plate and (
                    (pf and build_db._plate_edit_distance(pf, main_plate) <= 1.0)
                    or (not pf and op and build_db._plate_edit_distance(op, main_plate) <= 1.0)
                )
            )
            if st == "入磅" and dt:
                if first_weigh_in is None or dt < first_weigh_in:
                    first_weigh_in = dt
                core_times.append(dt)
            elif st == "出磅" and dt:
                if last_weigh_out is None or dt > last_weigh_out:
                    last_weigh_out = dt
                core_times.append(dt)
            elif st == "质检" and dt:
                core_times.append(dt)
            elif st == "抓拍" and dt and plate_ok:
                core_times.append(dt)
                d_str = _event_direction(r.get("osd_camera") or "") or _event_direction(r.get("camera_key") or "")
                if d_str == "in" and (first_confirmed_in is None or dt < first_confirmed_in):
                    first_confirmed_in = dt
                elif d_str == "out":
                    confirmed_gate_outs.append(dt)

            cid = int(r["id"]) if r.get("id") is not None else -1
            if cid in emb_by_id and (st in ("入磅", "出磅") or plate_ok):
                core_embs.append(emb_by_id[cid])

        # 免可信度屏蔽判定：
        # 1) 该园区整个园区不存在「未关联图片」文件夹；
        # 2) 该订单文件夹自带图片（排除从「未关联图片」自动归入的与人脸）<= 4 张。
        park_no_loose = (parks_with_loose is not None) and (k[0] not in parks_with_loose)
        native_count = sum(
            1 for r in rows
            if (r.get("stage") or "") != "人脸"
            and (r.get("id") is None or int(r["id"]) not in loose_moved_ids)
        )
        small_native_order = 0 < native_count <= 4
        exempt_order = park_no_loose or small_native_order
        exempt_reason = (
            "该园区无未关联图片目录，免置信度屏蔽" if park_no_loose
            else ("订单自带图片≤4张，免置信度屏蔽" if small_native_order else "")
        )

        contexts[k] = {
            "main_plate": main_plate,
            "main_type": main_type,
            "main_color": main_color,
            "main_color_conf": main_color_conf,
            "first_weigh_in": first_weigh_in,
            "last_weigh_out": last_weigh_out,
            "first_confirmed_in": first_confirmed_in,
            "confirmed_gate_outs": confirmed_gate_outs,
            "t_core_min": min(core_times) if core_times else None,
            "t_core_max": max(core_times) if core_times else None,
            "core_embs": core_embs,
            "exempt_order": exempt_order,
            "exempt_order_reason": exempt_reason,
            "order_total_count": len(rows),
        }
    return contexts, emb_by_id


def _score_item_match_confidence(
    item: dict,
    ctx: dict | None,
    emb: np.ndarray | None = None,
    corr: dict | None = None,
) -> tuple[float | None, str, bool]:
    """计算单张抓拍归属于当前订单的综合可信度 (0~1)，返回 (score, reason, exempt)。

    - 人脸照、与订单无关车辆（未关联图片）、所在园区无「未关联图片」目录、
      或订单自带图片 <=4 张：不参与综合可信度屏蔽，也不展示可信度标签（exempt=True, score=None）。
    - 同帧检测到两辆车及以上且主车、OSD 与同帧其他车辆均未识别出车牌：
      无论环节一律拉低综合可信度（0.30，exempt=False），默认阈值折叠隐藏。
    - 非人脸未检测到车辆（capture_status='no_vehicle'）：
      若未识别/OCR 出任何车牌（plate_final / 高置信 lpr_plate / 底部黑条 osd_plate 均为空），
      无论环节（含入磅/出磅/质检/抓拍）一律拉低综合可信度（0.10，exempt=False），默认阈值折叠隐藏；
      若抓拍环节车牌已明确匹配订单主牌，拉高至高可信（0.90~0.95）避免误拦截，不符则为 0.10。
    - 选框车型与车辆主体车型不符已拆出待人工复核（status_reason 含「选框车型(...)不符...已拆出待人工复核」）
      且未命中订单主牌：无论环节（含入磅/出磅/质检/抓拍）一律拉低综合可信度（0.25，exempt=False），默认折叠隐藏。
    - 过磅/质检人工环节（入磅/出磅/质检）：
      若明确识别出与订单主车牌不同的车牌（如挂车尾 SY52 / 旁车异牌），拉低综合可信度
      （0.20，exempt=False），确保可被可信度筛选折叠隐藏；其余（检测到单车或漏检但有匹配车牌）
      免置信度（exempt=True）始终保留。
    - 车牌匹配主牌的抓拍：高可信（>=0.85~0.95），避免低检测分或车型误判导致误杀。
    - 明确识别出与主车牌不同的抓拍：拉低至 0.15~0.50，默认折叠隐藏。
    - 无车牌抓拍：综合检测置信度、外观 ReID 相似度、方向时序一致性、车型/颜色冲突评分，
      方向硬矛盾（如进园前大门出）或属性冲突的自然落到 <0.70 被默认过滤。
    """
    stage = item.get("stage") or ""
    if stage == "人脸":
        return None, "人脸抓拍，始终保留", True

    corr = corr or {}
    ctx = ctx or {}
    oid = item.get("order_id") or ""
    if oid == "未关联图片" and item.get("similarity") is None:
        return None, "与订单无关车辆，免置信度屏蔽", True
    if ctx.get("exempt_order"):
        return None, ctx.get("exempt_order_reason") or "免综合可信度屏蔽", True
    main_plate = ctx.get("main_plate") or item.get("order_main_plate") or ""
    main_type = ctx.get("main_type") or item.get("order_main_type") or ""
    main_color = ctx.get("main_color") or ""
    main_color_conf = float(ctx.get("main_color_conf") or 0.0)

    # 人工明确归并/复核确认的抓拍优先视为高可信
    pm_reason = item.get("plate_match_reason") or ""
    if pm_reason in ("人工合并", "人工配对同车") or (
        corr.get("plate") and main_plate
        and build_db._plate_edit_distance(corr["plate"], main_plate) <= 1.0
    ):
        if stage in ("入磅", "出磅", "质检"):
            return None, "过磅/质检人工环节，免置信度", True
        return 0.98, "人工已确认", False

    pf = (item.get("plate_final") or "").strip()
    if not pf:
        cand_lpr = (item.get("lpr_plate") or "").strip()
        # 与 reid_pipeline 写入阈值（完整车牌 >=0.55、残缺 >=0.70）对齐，避免像
        # #71920（出磅 皖K01253 58%，plate_final 被判误读清空）那样前端展示异牌却因 <0.70 被当无牌放行。
        if cand_lpr and float(item.get("lpr_conf") or 0.0) >= 0.55:
            pf = cand_lpr
    op = (item.get("osd_plate") or "").strip()
    pf_dist = (build_db._plate_edit_distance(pf, main_plate)
               if (pf and main_plate) else None)
    op_dist = (build_db._plate_edit_distance(op, main_plate)
               if (op and main_plate) else None)
    vt = item.get("vehicle_type") or ""
    type_conflict = bool(vt and main_type and vt != main_type)

    # 同帧存在两辆及以上有效车辆（以过滤后的 vehicle_instances 为准，即 extra_vehicles>=1，
    # 避免把原始检测器的低分/极小背景碎片框 detection_count 误当成两辆车），
    # 且主车、OSD 与同帧其他车辆均未识别出车牌：一律拉低综合可信度（允许默认阈值折叠）。
    extra_plates = (item.get("extra_plates") or "").strip()
    has_multi_vehicles = int(item.get("extra_vehicles") or 0) >= 1
    if (
        (item.get("capture_status") or "vehicle") != "no_vehicle"
        and has_multi_vehicles
        and not pf
        and not op
        and not extra_plates
    ):
        return 0.30, "同帧多车且均未识别出车牌", False

    # 非人脸且未检测到车辆，同时也没有识别/OCR 出车牌（主车牌与底部黑条 OSD 均为空）：
    # 无论环节（含入磅/出磅/质检/抓拍）一律拉低综合可信度，允许默认阈值折叠隐藏。
    if (
        (item.get("capture_status") or "vehicle") == "no_vehicle"
        and not pf
        and not op
    ):
        return 0.10, "未检测到车辆且未识别出车牌", False

    # 聚类阶段已因「选框车型(...)与车辆主体车型(...)不符，已拆出待人工复核」拆出轨迹，
    # 且本帧未命中订单主牌：无论环节（含入磅/出磅/质检/抓拍）一律拉低综合可信度（0.25），默认折叠隐藏。
    status_reason = (item.get("status_reason") or "").strip()
    plate_matched_main = (
        (pf_dist is not None and pf_dist <= 1.0)
        or (not pf and op_dist is not None and op_dist <= 1.0)
    )
    if (
        "选框车型(" in status_reason
        and "不符" in status_reason
        and "已拆出待人工复核" in status_reason
        and not plate_matched_main
    ):
        return 0.25, status_reason, False

    if stage in ("入磅", "出磅", "质检"):
        # 明确识别出与订单主牌不同的车牌（如 109012612140006 中主牌 皖KM6606 下的 SY52/SY526/SY527）：
        # 拉低综合可信度，使其能被可信度阈值折叠隐藏。
        if pf_dist is not None and pf_dist > 1.0:
            score = 0.20 if pf_dist >= 2.0 else 0.55
            return score, f"识别车牌({pf})与订单主牌({main_plate})不符", False
        if not pf and op_dist is not None and op_dist > 1.0:
            score = 0.20 if op_dist >= 2.0 else 0.55
            return score, f"OSD车牌({op})与订单主牌({main_plate})不符", False
        return None, "过磅/质检人工环节，免置信度", True

    if (item.get("capture_status") or "vehicle") == "no_vehicle":
        # 检测框漏检但车牌已明确命中订单主牌（例如大门出抓拍 OSD/车牌=鲁WYL887）：
        # 拉高综合可信度，避免真实进出场记录被 0% 误拦截。
        if (pf_dist is not None and pf_dist <= 1.0) or (
            not pf and op_dist is not None and op_dist <= 1.0
        ):
            osd_only = pf_dist is None
            score = 0.90 if osd_only else (0.95 if pf_dist == 0.0 else 0.92)
            reason = ("OSD车牌与主牌一致（检测框漏检）" if osd_only
                      else "车牌与订单主牌一致（检测框漏检）")
            return score, reason, False
        return 0.10, "未检测到车辆", False

    # 未关联图片（无订单上下文）
    oid = item.get("order_id") or ""
    if not oid or oid == "未关联图片":
        if item.get("similarity") is not None:
            sim = float(item["similarity"])
            return round(max(0.0, min(1.0, sim)), 2), f"外观相似度 {round(sim * 100)}%", False
        det = item.get("vehicle_det_score")
        if det is None:
            return 0.0, "未检测到车辆", False
        det_f = max(0.0, min(1.0, float(det)))
        return round(det_f, 2), f"未归单抓拍（检测置信度 {round(det_f * 100)}%）", False

    # 方向与订单核心时序检查
    t = _parse_ts_opt(item.get("capture_time") or "")
    direction = (item.get("_dir_override")
                 or _event_direction(item.get("osd_camera") or "")
                 or _event_direction(item.get("camera_key") or ""))
    t_first_weigh = ctx.get("first_weigh_in")
    t_last_out = ctx.get("last_weigh_out")
    t_first_in = ctx.get("first_confirmed_in")
    dir_penalty = 0.0
    dir_reason = ""
    if t is not None:
        if direction == "out":
            if (t_first_weigh and t < t_first_weigh - timedelta(minutes=10)) or (
                t_first_in and t < t_first_in - timedelta(minutes=2)
            ):
                dir_penalty, dir_reason = 0.45, "入场前出现大门出"
            elif t_last_out and t < t_last_out - timedelta(minutes=10):
                dir_penalty, dir_reason = 0.25, "出磅前出现大门出"
        elif direction == "in":
            if t_last_out and t > t_last_out + timedelta(minutes=5):
                dir_penalty, dir_reason = 0.45, "出磅后出现大门进"
            elif t_first_weigh and t > t_first_weigh + timedelta(minutes=15):
                dir_penalty, dir_reason = 0.20, "入磅后出现大门进"
        elif direction == "unload":
            starts = [x for x in (t_first_in, t_first_weigh) if x]
            t_start_bound = min(starts) if starts else None
            if (t_start_bound and t < t_start_bound - timedelta(minutes=15)) or (
                t_last_out and t > t_last_out + timedelta(minutes=15)
            ):
                dir_penalty, dir_reason = 0.30, "非在场时段出现仓库抓拍"
        else:
            t_min = ctx.get("t_core_min")
            t_max = ctx.get("t_core_max")
            if t_min and t < t_min - timedelta(minutes=45):
                dir_penalty, dir_reason = 0.20, "显著早于订单核心时段"
            elif t_max and t > t_max + timedelta(minutes=45):
                dir_penalty, dir_reason = 0.20, "显著晚于订单核心时段"

    # 外观 ReID 相似度（相对订单核心锚点帧）
    reid_sim = None
    core_embs = ctx.get("core_embs") or []
    if emb is not None and core_embs:
        reid_sim = max(float(np.dot(emb, a)) for a in core_embs)

    # 1) 车牌匹配订单主牌
    if (pf_dist is not None and pf_dist <= 1.0) or (
        not pf and op_dist is not None and op_dist <= 1.0
    ):
        osd_only = pf_dist is None
        score = 0.90 if osd_only else (0.95 if pf_dist == 0.0 else 0.92)
        reasons = ["OSD车牌与主牌一致" if osd_only else "车牌与订单主牌一致"]
        if osd_only and type_conflict:
            score -= 0.05
            reasons.append("车型识别存疑")
        if osd_only and dir_penalty >= 0.45:
            score -= 0.25
            reasons.append(dir_reason)
        return round(max(0.05, min(0.99, score)), 2), "；".join(reasons), False

    # 2) 车牌与订单主牌不符
    if pf_dist is not None and pf_dist > 1.0:
        if pf_dist >= 2.0:
            return 0.15, f"识别车牌({pf})与订单主牌({main_plate})明显不符", False
        score = 0.50
        reasons = [f"识别车牌({pf})与主牌存在差异"]
        if reid_sim is not None and reid_sim >= 0.72:
            score += 0.10
        if type_conflict:
            score -= 0.20
            reasons.append("车型不符")
        if dir_penalty >= 0.45:
            score -= 0.20
            reasons.append(dir_reason)
        return round(max(0.05, min(0.75, score)), 2), "；".join(reasons), False

    # 3) 无车牌抓拍：综合检测置信度、外观相似度、方向时序、车型/颜色冲突
    det = float(item["vehicle_det_score"]) if item.get("vehicle_det_score") is not None else 0.50
    score = 0.50 + 0.30 * min(1.0, max(0.0, det) / 0.85)
    reasons: list[str] = []
    if det < 0.50:
        score -= 0.10
        reasons.append(f"检测置信度偏低({round(det * 100)}%)")
    if reid_sim is not None:
        if reid_sim >= 0.75:
            score += 0.10
            reasons.append(f"外观高度相似({round(reid_sim * 100)}%)")
        elif reid_sim >= 0.62:
            score += 0.03
        elif reid_sim < 0.50:
            score -= 0.18
            reasons.append(f"外观相似度低({round(reid_sim * 100)}%)")
        else:
            # 无车牌且外观相似度 < 62%（不够高）：扣分使其默认落到 80% 阈值以下折叠
            score -= 0.08
            reasons.append(f"外观相似度偏低({round(reid_sim * 100)}%)")
    if dir_penalty > 0:
        score -= dir_penalty
        reasons.append(dir_reason)
    # 订单已有车牌实锤匹配的大门出时，间隔 >30 秒（非同车正/背向连拍）的重复无牌大门出扣分
    if t is not None and direction == "out":
        confirmed_outs = ctx.get("confirmed_gate_outs") or []
        if confirmed_outs and all(abs((t - ct).total_seconds()) > 30 for ct in confirmed_outs):
            score -= 0.25
            reasons.append("订单已有同牌大门出，重复无牌出门")
    # 大门进/出无车牌抓拍若检测框面积占比 <1.5%（如远景地磅/背景车被当主车），降权防误放行
    if direction in ("in", "out"):
        area_ratio = build_db._box_area_ratio(item.get("vehicle_box"), item.get("resolution"))
        if area_ratio is not None and area_ratio < build_db.GATE_TINY_BOX_MIN_AREA:
            score -= 0.15
            reasons.append(f"检测框过小({area_ratio * 100:.1f}%)，疑似远景背景车")
    if type_conflict:
        score -= 0.40
        reasons.append("车型与订单主车不符")
    vc = item.get("vehicle_color") or ""
    vc_conf = float(item.get("vehicle_color_conf") or 0.0)
    if vc and main_color and vc != main_color and vc_conf >= 0.65 and main_color_conf >= 0.60:
        score -= 0.20
        reasons.append("颜色与订单主车不符")
    if not reasons:
        reasons.append("无车牌，综合检测与外观评估")
    return round(max(0.05, min(0.95, score)), 2), "；".join(reasons), False


def attach_match_confidence(
    items: list[dict],
    db: sqlite3.Connection | None = None,
    corrections: dict[int, dict] | None = None,
) -> list[dict]:
    """给抓拍列表附上综合归属可信度字段（match_confidence / match_confidence_reason / match_confidence_exempt）。"""
    if not items:
        return items
    contexts, emb_by_id = _build_order_confidence_contexts(db, items)
    corrections = corrections or {}
    for item in items:
        oid = item.get("order_id") or ""
        ctx = contexts.get((item.get("park") or "", oid)) if (oid and oid != "未关联图片") else None
        cid = int(item["id"]) if item.get("id") is not None else -1
        score, reason, exempt = _score_item_match_confidence(
            item, ctx, emb=emb_by_id.get(cid), corr=corrections.get(cid)
        )
        item["match_confidence"] = score
        item["match_confidence_reason"] = reason
        item["match_confidence_exempt"] = exempt

    # 同订单若出现多张无车牌大门出（间隔 >30s，非同车正/背向连拍），保留综合可信度最高的，
    # 其余重复无牌出门扣分（-0.20）折叠，避免把后续其他无牌车辆的离场照一并展出。
    unplated_outs_by_order: dict[tuple[str, str], list[tuple[dict, datetime]]] = defaultdict(list)
    for item in items:
        if item.get("match_confidence_exempt"):
            continue
        score = item.get("match_confidence")
        if score is None or score < 0.60:
            continue
        if (item.get("stage") or "") != "抓拍":
            continue
        if (item.get("capture_status") or "vehicle") == "no_vehicle":
            continue
        pf = (item.get("plate_final") or "").strip()
        if not pf:
            cand_lpr = (item.get("lpr_plate") or "").strip()
            if cand_lpr and float(item.get("lpr_conf") or 0.0) >= 0.55:
                pf = cand_lpr
        op = (item.get("osd_plate") or "").strip()
        if pf or op:
            continue
        d_str = (
            item.get("_dir_override")
            or _event_direction(item.get("osd_camera") or "")
            or _event_direction(item.get("camera_key") or "")
        )
        if d_str != "out":
            continue
        t = _parse_ts_opt(item.get("capture_time") or "")
        oid = item.get("order_id") or ""
        if t is None or not oid or oid == "未关联图片":
            continue
        unplated_outs_by_order[(item.get("park") or "", oid)].append((item, t))

    for k, group in unplated_outs_by_order.items():
        if len(group) < 2:
            continue
        ctx = contexts.get(k) or {}
        t_out = ctx.get("last_weigh_out")
        winner_item, winner_t = max(
            group,
            key=lambda pair: (
                float(pair[0]["match_confidence"]),
                float(pair[0].get("vehicle_det_score") or 0.0),
                -abs((pair[1] - t_out).total_seconds()) if t_out else 0.0,
                -int(pair[0].get("id") or 0),
            ),
        )
        for item, t in group:
            if item is winner_item:
                continue
            if abs((t - winner_t).total_seconds()) <= 30:
                continue
            new_score = round(max(0.05, float(item["match_confidence"]) - 0.20), 2)
            item["match_confidence"] = new_score
            old_reason = item.get("match_confidence_reason") or ""
            extra = "存在更高可信度的大门出，重复无牌出门"
            item["match_confidence_reason"] = f"{old_reason}；{extra}" if old_reason else extra

    # 订单保底展示规则：若某个正式订单按默认综合可信度阈值（>=0.80）过滤后展示不足 3 张，
    # 则从被过滤的照片里按综合可信度从高到低补足至 3 张；补足展示的照片免屏蔽且不标红色低可信标签。
    by_order: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in items:
        oid = item.get("order_id") or ""
        if oid and oid != "未关联图片":
            by_order[(item.get("park") or "", oid)].append(item)

    min_order_shown = 3
    conf_threshold = 0.80
    for k, group in by_order.items():
        ctx = contexts.get(k) or {}
        if ctx.get("exempt_order"):
            continue
        # 仅在完整订单视图（或无 DB 单测）上触发保底，避免 /api/search 等局部检索结果误放行
        order_total = int(ctx.get("order_total_count") or 0)
        if db is not None and order_total > 0 and len(group) < order_total:
            continue
        passed: list[dict] = []
        hidden: list[dict] = []
        for item in group:
            if item.get("match_confidence_exempt") or (item.get("stage") or "") == "人脸":
                passed.append(item)
                continue
            sc = item.get("match_confidence")
            if sc is not None and float(sc) + 1e-9 >= conf_threshold:
                passed.append(item)
            else:
                hidden.append(item)
        need = min_order_shown - len(passed)
        if need <= 0 or not hidden:
            continue
        hidden.sort(
            key=lambda it: (
                float(it.get("match_confidence") if it.get("match_confidence") is not None else -1.0),
                1 if (it.get("capture_status") or "vehicle") != "no_vehicle" else 0,
                float(it.get("vehicle_det_score") or 0.0),
                -int(it.get("id") or 0),
            ),
            reverse=True,
        )
        for item in hidden[:need]:
            item["match_confidence_exempt"] = True
            item["match_confidence"] = None
            item["match_confidence_reason"] = "订单过滤后不足3张，按综合可信度从高到低保底展示"
    return items


def fetch_label_corrections(db, capture_ids) -> dict[int, dict]:
    """人工修正映射 {capture_id: {'stage'/'direction'/'status'/'plate'/'color'/'type'/'time': 值}}。"""
    ids = sorted({int(i) for i in capture_ids if i})
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    rows = db.execute(
        f"""SELECT capture_id, corrected_stage, corrected_direction,
                   corrected_status, corrected_plate, corrected_color,
                   corrected_type, corrected_time
            FROM capture_annotations WHERE capture_id IN ({placeholders})""",
        ids,
    ).fetchall()
    out: dict[int, dict] = {}
    for row in rows:
        item = {}
        if (row["corrected_stage"] or ""):
            item["stage"] = row["corrected_stage"]
        if (row["corrected_direction"] or ""):
            item["direction"] = row["corrected_direction"]
        if (row["corrected_status"] or ""):
            item["status"] = _normalize_progress_status(row["corrected_status"])
        if (row["corrected_plate"] or ""):
            item["plate"] = row["corrected_plate"]
        if (row["corrected_color"] or ""):
            item["color"] = row["corrected_color"]
        if (row["corrected_type"] or ""):
            item["type"] = row["corrected_type"]
        if (row["corrected_time"] or ""):
            item["time"] = row["corrected_time"]
        if item:
            out[int(row["capture_id"])] = item
    return out


def apply_status_overrides(db, items) -> list[dict]:
    """把人工进度状态覆盖进逐张列表（就地修改并返回）。"""
    overrides = fetch_status_overrides(db, [it["id"] for it in items])
    for item in items:
        override = overrides.get(item["id"])
        if override:
            item["progress_status"] = override
            item["progress_source"] = "manual"
            item["progress_assumed"] = False
        else:
            item.setdefault("progress_source", "auto")
    return items


@app.route("/api/orders")
def orders():
    """订单列表：订单号在园区内是聚合唯一键（不同园区可能撞号），
    同一订单跨日期文件夹只出现一行。

    rep_id 是该订单的一张已裁剪抓拍（优先），供列表缩略图使用；
    order_time / plate 是订单级汇总（大致发生时间 + 唯一车牌号）。
    """
    stage = request.args.get("stage", "").strip()
    search = request.args.get("q", "").strip()
    park = park_param()
    limit = min(1000, positive_int(request.args.get("limit", "200"), 200))
    where, parameters = ["1=1", QUARANTINE_EXCLUDE_C], []
    date_clauses, date_params = date_where("c.date")
    where.extend(date_clauses)
    parameters.extend(date_params)
    if stage:
        where.append("c.id IN (SELECT id FROM captures WHERE stage=?)")
        parameters.append(stage)
    if search:
        where.append("c.order_id LIKE ?")
        parameters.append(f"%{search}%")
    if park:
        where.append("coalesce(c.park,'')=?")
        parameters.append(park)
    sql = f"""
        SELECT c.park, c.order_id, COUNT(*) AS count,
               COUNT(DISTINCT c.date) AS date_span,
               GROUP_CONCAT(DISTINCT c.date) AS dates,
               MIN(c.capture_time) AS first_seen, MAX(c.capture_time) AS last_seen,
               SUM(CASE WHEN coalesce(c.vehicle_crop_path,'')!='' THEN 1 ELSE 0 END) AS cropped,
               SUM(CASE WHEN c.capture_status='no_vehicle' THEN 1 ELSE 0 END) AS no_vehicle,
               MAX(c.vehicle_color) AS vehicle_color, MAX(c.vehicle_type) AS vehicle_type,
               MIN(CASE WHEN coalesce(c.vehicle_crop_path,'')!='' THEN c.id END) AS rep_id,
               MAX(oa.vehicle_color_conf) AS attr_color_conf,
               MAX(oa.vehicle_type_conf) AS attr_type_conf
        FROM captures c LEFT JOIN order_attributes oa
          ON oa.order_id=c.order_id AND coalesce(oa.park,'')=coalesce(c.park,'')
        WHERE {' AND '.join(where)}
        GROUP BY coalesce(c.park,''), c.order_id
        -- 订单列表按发生时间倒序排列（最新订单排最前，未关联图片桶置底）；
        -- 无有效抓拍时间时回退订单最大日期，同时间按订单号倒序兜底。
        ORDER BY
          CASE WHEN c.order_id='未关联图片' THEN 1 ELSE 0 END ASC,
          COALESCE(MIN(NULLIF(c.capture_time, '')), MAX(c.date) || ' 00:00:00') DESC,
          c.order_id DESC LIMIT ?
    """
    parameters.append(limit)
    with closing(get_db()) as db:
        rows = [dict(row) for row in db.execute(sql, parameters).fetchall()]
        progress_events = fetch_progress_events(db, [row["order_id"] for row in rows])
        for row in rows:
            attrs = db.execute(
                """SELECT vehicle_color, vehicle_color_conf, vehicle_type, vehicle_type_conf
                   FROM order_attributes WHERE order_id=? AND coalesce(park,'')=?""",
                (row["order_id"], row["park"] or ""),
            ).fetchone()
            if attrs:
                row["vehicle_color"] = attrs["vehicle_color"] or row["vehicle_color"]
                row["vehicle_type"] = attrs["vehicle_type"] or row["vehicle_type"]
                row["attr_conf"] = {"color": attrs["vehicle_color_conf"],
                                    "type": attrs["vehicle_type_conf"]}
            row.update(order_summary(db, row["order_id"], row["park"] or ""))
            row.update(compute_progress_status(
                progress_events.get((row["park"] or "", row["order_id"]), []),
                th=flow_thresholds(db, row["park"] or "")))
    return jsonify(rows)


@app.route("/api/order/<order_id>")
def order_detail(order_id: str):
    """订单内完整轨迹：跨日期文件夹自动聚合，按时间+阶段顺序展示。

    订单号在园区内唯一：不带 park 参数且该订单号只存在于一个园区时直接
    返回；撞号（存在于多个园区）时返回 400 并列出园区，调用方需指定 park。
    """
    park = park_param()
    with closing(get_db()) as db:
        park_rows = db.execute(
            """SELECT DISTINCT coalesce(park,'') FROM captures WHERE order_id=?
               AND """ + QUARANTINE_EXCLUDE,
            (order_id,),
        ).fetchall()
        parks = [row[0] for row in park_rows]
        if not parks:
            return jsonify({"error": "订单不存在", "items": []}), 404
        if not park and len(parks) > 1:
            return jsonify({"error": f"订单号 {order_id} 在多个园区存在，请指定 park 参数",
                            "parks": parks}), 400
        if park and park not in parks:
            return jsonify({"error": f"订单不存在（园区 {park}）", "items": []}), 404
        park_clause, park_params = park_where(park)
        rows = db.execute(
            f"""SELECT {CAPTURE_FIELDS} FROM captures
                WHERE order_id=?{( ' AND ' + park_clause) if park_clause else ''}
                {TRACK_ORDER}""",
            [order_id, *park_params],
        ).fetchall()
        attrs = db.execute(
            """SELECT * FROM order_attributes WHERE order_id=? AND coalesce(park,'')=?""",
            (order_id, park if park else parks[0]),
        ).fetchone()
        summary = order_summary(db, order_id, park if park else parks[0])
        items = annotate_order_plates([dict(row) for row in rows], db)
        # 人工修正与设备字典优先：统一回填环节/方向/属性 → 逐张推导 → 状态 override
        _enrich_items_with_annotations_and_status(db, items)
        target_park = park if park else parks[0]
        events = fetch_progress_events(db, [order_id]).get((target_park, order_id), [])
        th = flow_thresholds(db, target_park)
    if not rows:
        return jsonify({"error": "订单不存在", "items": []}), 404
    response = {"order_id": order_id, "park": target_park,
                "order_time": summary["order_time"], "plate": summary["plate"],
                "attributes": dict(attrs) if attrs else None,
                "items": items}
    response.update(compute_progress_status(events, th=th))
    return jsonify(response)


@app.route("/api/search")
def search():
    """综合查询：车牌（无视首字省份+形近归一+少/多1位容错，覆盖 plate_final/lpr_plate/osd_plate）、
    车型、时段、订单号。"""
    plate = normalize_plate(request.args.get("plate", ""))
    vehicle_type = request.args.get("vehicle_type", "").strip()
    start_hour = request.args.get("start_hour", "").strip()
    end_hour = request.args.get("end_hour", "").strip()
    order_id = request.args.get("order_id", "").strip()
    park = park_param()
    limit = min(2000, positive_int(request.args.get("limit", "500"), 500))
    # 隔离园区照片（共用大门去重落败副本）不参与检索
    where, parameters = [QUARANTINE_EXCLUDE], []
    if plate:
        where.append("(coalesce(plate_final,'')!='' "
                     "OR coalesce(lpr_plate,'')!='' "
                     "OR coalesce(osd_plate,'')!='')")
    if vehicle_type:
        where.append("vehicle_type=?")
        parameters.append(vehicle_type)
    if start_hour != "":
        where.append("hour>=?")
        parameters.append(positive_int(start_hour))
    if end_hour != "":
        where.append("hour<=?")
        parameters.append(positive_int(end_hour, 23))
    if order_id:
        where.append("order_id LIKE ?")
        parameters.append(f"%{order_id}%")
    date_clauses, date_params = date_where("date")
    where.extend(date_clauses)
    parameters.extend(date_params)
    park_clause, park_params = park_where(park)
    if park_clause:
        where.append(park_clause)
        parameters.extend(park_params)
    if not where:
        return jsonify({"error": "至少提供一个查询条件", "items": []}), 400
    with closing(get_db()) as db:
        if plate:
            rows = db.execute(
                f"""SELECT {CAPTURE_FIELDS} FROM captures
                    WHERE {' AND '.join(where)}
                    ORDER BY date DESC, capture_time DESC, id DESC""",
                parameters,
            ).fetchall()
            rows = [r for r in rows if _row_matches_plate(r, plate)][:limit]
        else:
            parameters.append(limit)
            rows = db.execute(
                f"""SELECT {CAPTURE_FIELDS} FROM captures
                    WHERE {' AND '.join(where)}
                    ORDER BY date DESC, capture_time DESC, id DESC LIMIT ?""",
                parameters,
            ).fetchall()
        items = [dict(row) for row in rows]
        _enrich_items_with_annotations_and_status(db, items)
    return jsonify(items)


@app.route("/api/facets")
def facets():
    """轻量枚举值：车型、颜色（属性模型产出），供前端下拉框。"""
    park = park_param()
    where_sql, park_params = park_where(park)
    base_filters = [QUARANTINE_EXCLUDE] + ([where_sql] if where_sql else [])
    and_filters = " AND ".join(base_filters)
    with closing(get_db()) as db:
        types = [row[0] for row in db.execute(
            f"""SELECT DISTINCT vehicle_type FROM captures
               WHERE coalesce(vehicle_type,'')!='' AND {and_filters} ORDER BY vehicle_type""",
            park_params)]
        colors = [row[0] for row in db.execute(
            f"""SELECT DISTINCT vehicle_color FROM captures
               WHERE coalesce(vehicle_color,'')!='' AND {and_filters} ORDER BY vehicle_color""",
            park_params)]
    return jsonify({"types": types, "colors": colors})


@app.route("/api/captures")
def captures():
    """按日期/阶段/订单浏览原始抓拍，便于检查分类和识别质量。"""
    stage = request.args.get("stage", "").strip()
    order_id = request.args.get("order_id", "").strip()
    park = park_param()
    limit = min(500, positive_int(request.args.get("limit", "200"), 200))
    offset = positive_int(request.args.get("offset", "0"))
    where, parameters = ["1=1", QUARANTINE_EXCLUDE], []
    date_clauses, date_params = date_where("date")
    where.extend(date_clauses)
    parameters.extend(date_params)
    if stage:
        where.append("stage=?")
        parameters.append(stage)
    if order_id:
        where.append("order_id=?")
        parameters.append(order_id)
    park_clause, park_params = park_where(park)
    if park_clause:
        where.append(park_clause)
        parameters.extend(park_params)
    parameters.extend([limit, offset])
    with closing(get_db()) as db:
        rows = db.execute(
            f"SELECT {CAPTURE_FIELDS} FROM captures WHERE {' AND '.join(where)} "
            "ORDER BY date, capture_time, id LIMIT ? OFFSET ?", parameters
        ).fetchall()
    return jsonify([dict(row) for row in rows])


@app.route("/api/vehicles")
def vehicles():
    """车辆分组列表（左侧竖栏）：date 缺省时聚合全部日期。

    vehicle_id 聚类按园区隔离，因此每辆车只属于一个园区；可选 park 参数
    用于只看某个园区。
    """
    stage = request.args.get("stage", "").strip()
    park = park_param()
    where, parameters = date_where("date")
    if stage:
        where.append("stage=?")
        parameters.append(stage)
    park_clause, park_params = park_where(park)
    if park_clause:
        where.append(park_clause)
        parameters.extend(park_params)
    if where:
        where.append("vehicle_id IS NOT NULL")
    else:
        where = ["vehicle_id IS NOT NULL"]
    where_sql = " AND ".join(where)
    sql = f"""
        WITH filtered AS (
          SELECT * FROM captures WHERE {where_sql}
        ), ranked AS (
          SELECT id, vehicle_id,
                 ROW_NUMBER() OVER (
                   PARTITION BY vehicle_id
                   ORDER BY coalesce(quality_score,0) DESC,
                            coalesce(plate_confidence,0) DESC, id
                 ) AS rank_no
          FROM filtered
        )
        SELECT f.vehicle_id, r.id AS rep_id, COUNT(*) AS count,
               MIN(coalesce(f.park,'')) AS park,
               GROUP_CONCAT(DISTINCT f.order_id) AS order_ids,
               (SELECT c2.plate_final FROM captures c2
                WHERE c2.vehicle_id=f.vehicle_id AND coalesce(c2.plate_final,'')!=''
                GROUP BY c2.plate_final ORDER BY COUNT(*) DESC, c2.plate_final LIMIT 1) AS plate,
               MAX(coalesce(f.plate_confidence,0)) AS plate_confidence,
               MAX(f.vehicle_color) AS color, MAX(f.vehicle_type) AS vehicle_type,
               COUNT(DISTINCT f.camera_key) AS camera_count,
               MIN(f.capture_time) AS first_seen, MAX(f.capture_time) AS last_seen
        FROM filtered f
        JOIN ranked r ON r.vehicle_id=f.vehicle_id AND r.rank_no=1
        GROUP BY f.vehicle_id, r.id
        ORDER BY count DESC, first_seen
    """
    with closing(get_db()) as db:
        rows = [dict(row) for row in db.execute(sql, parameters).fetchall()]
    return jsonify(rows)


def _order_identity(db: sqlite3.Connection, order_id: str, park: str) -> tuple[str, str]:
    """订单主车主牌（多数票）与主车型（order_attributes 优先，
    缺失回退订单内抓拍多数票）。"""
    plate = order_summary(db, order_id, park)["plate"]
    attrs = db.execute(
        """SELECT vehicle_type FROM order_attributes
           WHERE order_id=? AND coalesce(park,'')=?""", (order_id, park)).fetchone()
    main_type = (attrs["vehicle_type"] or "") if attrs else ""
    if not main_type:
        types = Counter(r[0] for r in db.execute(
            """SELECT vehicle_type FROM captures
               WHERE order_id=? AND coalesce(park,'')=?
                 AND coalesce(capture_status,'vehicle')!='no_vehicle'
                 AND coalesce(vehicle_type,'')!=''""",
            (order_id, park)).fetchall())
        main_type = types.most_common(1)[0][0] if types else ""
    return plate, main_type


def _photo_suspect(item: dict, main_plate: str, main_type: str) -> bool:
    """可疑照片判定（2026-09 现场规则）：车型与订单主车不一致，或系统
    识别车牌与主车车牌"完全不一样"——同长度去省份逐字符差 >=5（差 1~4
    位视为同牌 OCR 误差；颜色读取噪声太大不参与判定，OSD 参考车牌也
    不参与：主车自己的大门照片 OSD 常读到后面排队的车）。"""
    vt = item.get("vehicle_type") or ""
    if main_type and vt and vt != main_type:
        return True
    pf = item.get("plate_final") or ""
    if main_plate and pf and len(pf) == len(main_plate):
        return sum(1 for x, y in zip(pf[1:], main_plate[1:]) if x != y) >= 5
    return False


def annotate_order_plates(items: list[dict], db: sqlite3.Connection) -> list[dict]:
    """给抓拍行补订单主车信息（order_main_plate/type）与可疑标记（suspect）。"""
    cache: dict[tuple[str, str], tuple[str, str]] = {}
    for item in items:
        oid = item.get("order_id") or ""
        if not oid or oid == "未关联图片":
            item["suspect"] = False
            continue
        key = (item.get("park") or "", oid)
        if key not in cache:
            cache[key] = _order_identity(db, oid, key[0])
        main_plate, main_type = cache[key]
        item["order_main_plate"] = main_plate
        item["order_main_type"] = main_type
        item["suspect"] = _photo_suspect(item, main_plate, main_type)
    return items


@app.route("/api/track")
def track():
    vehicle_id = positive_int(request.args.get("vid", ""))
    plate = normalize_plate(request.args.get("plate", ""))
    park = park_param()
    with closing(get_db()) as db:
        if vehicle_id:
            # 车辆身份按园区隔离：vehicle_id 本身不会跨园区。
            rows = db.execute(
                f"SELECT {CAPTURE_FIELDS} FROM captures WHERE vehicle_id=? {TRACK_ORDER}",
                (vehicle_id,),
            ).fetchall()
        elif plate:
            # 支持无视首字省份 + 形近字符 + 少/多 1 位容错 + 片段查询；
            # 同时命中 plate_final、图像车牌 lpr_plate 与摄像头 OSD 参考值。
            # 同牌车可能出现在多个园区（身份独立），可选 park 参数只看一个园区。
            where = [QUARANTINE_EXCLUDE,
                     "coalesce(capture_status,'vehicle')!='no_vehicle'",
                     "(coalesce(plate_final,'')!='' "
                     "OR coalesce(lpr_plate,'')!='' "
                     "OR coalesce(osd_plate,'')!='')"]
            parameters: list[object] = []
            date_clauses, date_params = date_where("date")
            where.extend(date_clauses)
            parameters.extend(date_params)
            park_clause, park_params = park_where(park)
            if park_clause:
                where.append(park_clause)
                parameters.extend(park_params)
            rows = db.execute(
                f"SELECT {CAPTURE_FIELDS} FROM captures WHERE {' AND '.join(where)} "
                f"{TRACK_ORDER}", parameters
            ).fetchall()
            rows = [r for r in rows if _row_matches_plate(r, plate)]
        else:
            return jsonify([])
        items = annotate_order_plates([dict(row) for row in rows], db)
        _enrich_items_with_annotations_and_status(db, items)
    return jsonify(items)


@app.route("/api/track_by_img")
def track_by_img():
    """以指定抓拍的 FastReID 特征为 query，同园区内余弦检索 + 属性重排。

    园区隔离：候选只在抓拍所属园区内检索，不跨园区匹配。
    """
    capture_id = positive_int(request.args.get("id", ""))
    if not capture_id:
        return jsonify({"error": "缺少有效图片ID", "items": []}), 400
    with closing(get_db()) as db:
        query = db.execute(
            """SELECT reid_embedding, date, camera_key, vehicle_id, vehicle_color, vehicle_type,
                      coalesce(park,'') AS park,
                      coalesce(capture_status,'vehicle') AS capture_status,
                      coalesce(plate_final,'') AS plate_final
               FROM captures WHERE id=?""",
            (capture_id,),
        ).fetchone()
        if not query:
            return jsonify({"error": "图片不存在", "items": []}), 404
        if query["capture_status"] == "no_vehicle":
            rows = db.execute(
                f"""SELECT {CAPTURE_FIELDS} FROM captures
                    WHERE order_id=(SELECT order_id FROM captures WHERE id=?)
                      AND coalesce(park,'')=(SELECT coalesce(park,'') FROM captures WHERE id=?)
                      AND capture_status='no_vehicle' {TRACK_ORDER}""",
                (capture_id, capture_id),
            ).fetchall()
            res_items = [dict(row) for row in rows]
            _enrich_items_with_annotations_and_status(db, res_items)
            return jsonify({"method": "未识别到车辆", "vehicle_id": None,
                            "items": res_items})
        if query["vehicle_id"]:
            rows = db.execute(
                f"SELECT {CAPTURE_FIELDS} FROM captures WHERE vehicle_id=? {TRACK_ORDER}",
                (query["vehicle_id"],),
            ).fetchall()
            res_items = annotate_order_plates([dict(row) for row in rows], db)
            _enrich_items_with_annotations_and_status(db, res_items)
            return jsonify({"method": "关联车辆", "vehicle_id": query["vehicle_id"],
                            "items": res_items})
        if not query["reid_embedding"]:
            return jsonify({"error": "该图片尚未提取外观特征", "items": []}), 422

        query_feature = blob_to_feature(query["reid_embedding"])
        candidates = db.execute(
            f"""SELECT {CAPTURE_FIELDS}, reid_embedding AS feature FROM captures
                WHERE reid_embedding IS NOT NULL
                  AND coalesce(park,'')=?
                  AND coalesce(capture_status,'vehicle')!='no_vehicle'""",
            (query["park"],),
        ).fetchall()

    items = []
    for row in candidates:
        similarity = cosine(query_feature, blob_to_feature(row["feature"]))
        # 属性重排：车型冲突是“不同车”的强证据，直接剔除；颜色只是软证据。
        type_conflict = (query["vehicle_type"] and row["vehicle_type"]
                         and query["vehicle_type"] != row["vehicle_type"])
        if type_conflict:
            continue
        same_plate = bool(
            query["plate_final"] and row["plate_final"]
            and build_db._plate_edit_distance(query["plate_final"], row["plate_final"]) <= 1.0
        )
        same_color = (query["vehicle_color"] and row["vehicle_color"]
                      and query["vehicle_color"] == row["vehicle_color"])
        threshold = 0.84 if same_plate else 0.90
        if same_color and similarity >= threshold - 0.02:
            threshold -= 0.02  # 颜色一致放宽阈值
        if similarity >= threshold:
            item = {key: row[key] for key in row.keys() if key != "feature"}
            item["similarity"] = round(similarity, 3)
            items.append(item)
    items.sort(key=lambda item: item["similarity"], reverse=True)
    for item in items:
        item["match_confidence"] = round(float(item["similarity"]), 2)
        item["match_confidence_reason"] = f"外观相似度 {round(float(item['similarity']) * 100)}%"
        item["match_confidence_exempt"] = False
    return jsonify({"method": "外观相似度", "items": items})


@app.route("/api/thumb/<int:capture_id>")
def thumbnail(capture_id: int):
    with closing(get_db()) as db:
        row = db.execute("SELECT filepath FROM captures WHERE id=?", (capture_id,)).fetchone()
    if not row:
        return "not found", 404
    path = resolve_capture_path(row["filepath"])
    if not path.is_file():
        return "not found", 404
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((480, 320))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=86, optimize=True)
        buffer.seek(0)
        return send_file(buffer, mimetype="image/jpeg", max_age=3600)
    except (OSError, ValueError):
        return "invalid image", 422


@app.route("/api/image/<int:capture_id>")
def full_image(capture_id: int):
    with closing(get_db()) as db:
        row = db.execute("SELECT filepath FROM captures WHERE id=?", (capture_id,)).fetchone()
    if not row or not resolve_capture_path(row["filepath"]).is_file():
        return "not found", 404
    return send_file(resolve_capture_path(row["filepath"]), conditional=True, max_age=3600)


@app.route("/api/crop/<int:capture_id>")
def vehicle_crop(capture_id: int):
    """返回 PaddleDetection 生成的整车裁剪；未运行裁剪流水线时返回明确状态。"""
    with closing(get_db()) as db:
        row = db.execute(
            "SELECT vehicle_crop_path FROM captures WHERE id=?", (capture_id,)
        ).fetchone()
    if not row or not row["vehicle_crop_path"]:
        return jsonify({"error": "该抓拍尚未生成 PaddleDetection 车辆裁剪"}), 404
    path = resolve_capture_path(row["vehicle_crop_path"])
    if not path.is_file():
        return jsonify({"error": "车辆裁剪文件不存在，请重新运行裁剪流水线"}), 404
    return send_file(path, conditional=True, max_age=3600)


# ---------------------------------------------------------------------------
# 人工框选修正（缩略图手动改框 / 同帧多车切换主车）
#
# 与流水线的约定：
#   - 决定记入 manual_box_edits（build_db.ensure_schema 建表），
#     detect_pass / correct_pass 跳过这些抓拍，重跑不再覆盖人工修正；
#   - 裁剪矩形 [l,t,r,b] 与 detect_pass 同一坐标系（原图 EXIF 转正后像素）；
#   - 框变更后车牌/特征按断点续跑规则清空（lpr_attempted_at、reid_embedding），
#     下轮 plate/embed 阶段增量补算；本服务进程不加载 paddle/torch 模型，
#     属性(颜色/车型)由 attr_pass/correct 阶段在流水线里刷新。
# ---------------------------------------------------------------------------

def _default_crop_relpath(capture_id: int) -> str:
    """主车裁剪的规范相对路径（与 detect_pass 命名一致，相对库文件目录）。"""
    return f"reid_crops/{capture_id:08d}.jpg"


def _clamp_box(box, width: int, height: int) -> list[int]:
    """把 [l,t,r,b] 收拢到图幅内并保证 l<r、t<b；非法数值抛 ValueError。"""
    l, t, r, b = (int(round(float(v))) for v in box)
    l, t = max(0, min(l, width - 1)), max(0, min(t, height - 1))
    r, b = max(l + 1, min(r, width)), max(t + 1, min(b, height))
    return [l, t, r, b]


@app.route("/api/boxedit/<int:capture_id>")
def boxedit_context(capture_id: int):
    """框选编辑器上下文：原图尺寸、当前主车框、同帧检测实例（含主车）。

    instances 含 instance_index=0（主车，镜像 captures 行）；老库没有实例
    记录时为空数组，前端只提供手动画框（识别实例是切换的前提）。
    """
    with closing(get_db()) as db:
        row = db.execute(
            """SELECT id, filename, date, coalesce(park,'') AS park, order_id, stage,
                      capture_time, filepath, capture_status, status_reason,
                      vehicle_crop_path, vehicle_box, crop_source, detection_count,
                      vehicle_det_score, vehicle_id, plate_final,
                      vehicle_color, vehicle_type
               FROM captures WHERE id=?""", (capture_id,)).fetchone()
        if not row:
            return jsonify({"error": "抓拍不存在"}), 404
        capture = dict(row)
        capture["box"] = json.loads(capture.pop("vehicle_box")) \
            if capture["vehicle_box"] else None
        edit = db.execute(
            "SELECT box, source, edited_at FROM manual_box_edits WHERE capture_id=?",
            (capture_id,)).fetchone()
        instances = []
        for inst in db.execute(
                """SELECT id, instance_index, crop_path, vehicle_box, vehicle_det_score,
                          vehicle_color, vehicle_color_conf, vehicle_type,
                          vehicle_type_conf, lpr_plate, vehicle_id
                   FROM vehicle_instances WHERE capture_id=? ORDER BY instance_index""",
                (capture_id,)).fetchall():
            item = dict(inst)
            item["box"] = json.loads(item.pop("vehicle_box")) if item["vehicle_box"] else None
            if item["instance_index"] == 0:
                # 兜底防脱节：主车条目始终与 captures 实时框/属性对齐，避免主卡与框选列表矛盾
                if capture["box"] and item["box"] != capture["box"]:
                    item["box"] = capture["box"]
                    item["vehicle_det_score"] = capture.get("vehicle_det_score")
                    item["vehicle_color"] = capture.get("vehicle_color")
                    item["vehicle_type"] = capture.get("vehicle_type")
                    item["lpr_plate"] = capture.get("plate_final") or item.get("lpr_plate")
                item["crop_url"] = f"/api/crop/{capture_id}"
            else:
                item["crop_url"] = f"/api/instance_crop/{item['id']}"
            instances.append(item)
    source = resolve_capture_path(capture.pop("filepath"))
    if not source.is_file():
        return jsonify({"error": "原图文件不存在（可能已归档清理），无法框选编辑"}), 422
    try:
        with Image.open(source) as opened:
            size = ImageOps.exif_transpose(opened).size
    except (OSError, ValueError):
        return jsonify({"error": "原图无法读取"}), 422
    return jsonify({"capture": capture,
                    "image_url": f"/api/image/{capture_id}",
                    "image_size": list(size),
                    "crop_url": f"/api/crop/{capture_id}"
                                if capture["vehicle_crop_path"] else None,
                    "manual_edit": dict(edit) if edit else None,
                    "instances": instances})


@app.route("/api/boxedit/save", methods=["POST"])
def boxedit_save():
    """保存人工框选：按手绘矩形从原图重新裁剪主车缩略图。

    - box 为原图像素坐标 [l,t,r,b]，自动收拢到图幅内，最小 24×24；
    - 裁剪覆盖主车文件（无裁剪的老数据/无车帧按规范路径新建，
      capture_status 复位为 vehicle）；
    - 车牌与外观特征清空，等下轮 plate/embed 阶段补算。
    """
    payload = request.get_json(silent=True) or {}
    capture_id = positive_int(str(payload.get("capture_id", "")))
    box_raw = payload.get("box")
    if not capture_id:
        return jsonify({"error": "缺少有效图片ID"}), 400
    if not isinstance(box_raw, (list, tuple)) or len(box_raw) != 4:
        return jsonify({"error": "box 应为 [l,t,r,b] 四个数字"}), 400
    with closing(get_db()) as db:
        row = db.execute(
            "SELECT id, filepath, vehicle_crop_path FROM captures WHERE id=?",
            (capture_id,)).fetchone()
        if not row:
            return jsonify({"error": "抓拍不存在"}), 404
        source = resolve_capture_path(row["filepath"])
        if not source.is_file():
            return jsonify({"error": "原图文件不存在，无法重新裁剪"}), 422
        try:
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except (OSError, ValueError):
            return jsonify({"error": "原图无法读取"}), 422
        try:
            box = _clamp_box(box_raw, *image.size)
        except (TypeError, ValueError):
            return jsonify({"error": "box 应为 4 个数字"}), 400
        if box[2] - box[0] < 24 or box[3] - box[1] < 24:
            return jsonify({"error": "框太小（至少 24×24 像素），请重新框选"}), 400
        crop_rel = row["vehicle_crop_path"] or _default_crop_relpath(capture_id)
        crop_path = resolve_capture_path(crop_rel)
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        image.crop(tuple(box)).save(crop_path, "JPEG", quality=94, optimize=True)
        now = datetime.now().isoformat(timespec="seconds")
        db.execute(
            """UPDATE captures SET vehicle_crop_path=?, vehicle_box=?, crop_source='人工框选',
                      vehicle_det_score=NULL, capture_status='vehicle',
                      status_reason='人工框选修正',
                      vehicle_color=NULL, vehicle_color_conf=NULL,
                      vehicle_type=NULL, vehicle_type_conf=NULL,
                      attr_model_version=NULL,
                      lpr_plate=NULL, lpr_conf=NULL, lpr_attempted_at=NULL,
                      plate_final=NULL, plate_confidence=NULL, recognition_source='',
                      reid_embedding=NULL, reid_source=NULL, processed_at=?
               WHERE id=?""",
            (crop_rel, json.dumps(box), now, capture_id))
        # 同步实例表：instance_index=0 与 captures 行一致（老库无实例记录时补建）。
        if db.execute("SELECT 1 FROM vehicle_instances WHERE capture_id=? AND instance_index=0",
                      (capture_id,)).fetchone():
            db.execute(
                """UPDATE vehicle_instances SET crop_path=?, vehicle_box=?,
                          vehicle_det_score=NULL,
                          vehicle_color=NULL, vehicle_color_conf=NULL,
                          vehicle_type=NULL, vehicle_type_conf=NULL,
                          attr_model_version=NULL,
                          lpr_plate=NULL, lpr_conf=NULL,
                          lpr_attempted_at=NULL, reid_embedding=NULL, reid_source=NULL
                   WHERE capture_id=? AND instance_index=0""",
                (crop_rel, json.dumps(box), capture_id))
        else:
            db.execute(
                """INSERT INTO vehicle_instances
                     (capture_id, instance_index, crop_path, vehicle_box)
                   VALUES (?, 0, ?, ?)""", (capture_id, crop_rel, json.dumps(box)))
        db.execute(
            """INSERT INTO manual_box_edits (capture_id, box, source, edited_at)
               VALUES (?, ?, 'manual_box', ?)
               ON CONFLICT(capture_id) DO UPDATE SET box=excluded.box,
                 source='manual_box', edited_at=excluded.edited_at""",
            (capture_id, json.dumps(box), now))
        # 框选清空了旧车牌/属性：若该帧已有人工标注车牌或颜色/车型，立即回填。
        ensure_label_tables(db)
        manual_ann = db.execute(
            """SELECT corrected_plate, corrected_color, corrected_type
               FROM capture_annotations WHERE capture_id=?""",
            (capture_id,)).fetchone()
        manual_plate = manual_ann["corrected_plate"] if (manual_ann and manual_ann["corrected_plate"]) else ""
        if manual_ann:
            rb_sets, rb_params = [], []
            if manual_plate:
                rb_sets += ["plate_final=?", "plate_confidence=1.0", "recognition_source='人工标注'"]
                rb_params.append(manual_plate)
            man_color = build_db.normalize_color(manual_ann["corrected_color"])
            if man_color:
                rb_sets += ["vehicle_color=?", "vehicle_color_conf=1.0"]
                rb_params.append(man_color)
            man_type = build_db.normalize_type(manual_ann["corrected_type"])
            if man_type:
                rb_sets += ["vehicle_type=?", "vehicle_type_conf=1.0"]
                rb_params.append(man_type)
            if rb_sets:
                db.execute(f"UPDATE captures SET {', '.join(rb_sets)} WHERE id=?",
                           [*rb_params, capture_id])
        db.commit()
    return jsonify({"ok": True, "box": box, "crop_url": f"/api/crop/{capture_id}",
                    "message": "已按新框重新裁剪；车牌/属性/外观特征将在下轮流水线补算"
                               + ("（人工牌已回填）" if manual_plate else "")})


@app.route("/api/boxedit/promote", methods=["POST"])
def boxedit_promote():
    """同帧多车切换：把某个检测实例提升为主车（缩略图随其裁剪更换）。

    实例内容与 instance_index=0 记录整体对调（0 号始终镜像 captures 行），
    外观特征直接复用实例已提取的 embedding；captures 的车辆归属清空后
    立即重聚类，由订单/车牌/外观证据重新归组（同 vehicle_move 的重放
    语义：聚类重跑后按新裁剪重新落位）。
    """
    payload = request.get_json(silent=True) or {}
    capture_id = positive_int(str(payload.get("capture_id", "")))
    instance_id = positive_int(str(payload.get("instance_id", "")))
    if not capture_id or not instance_id:
        return jsonify({"error": "缺少有效图片ID或实例ID"}), 400
    with closing(get_db()) as db:
        row = db.execute(
            "SELECT id, filepath, vehicle_crop_path FROM captures WHERE id=?",
            (capture_id,)).fetchone()
        if not row:
            return jsonify({"error": "抓拍不存在"}), 404
        inst = db.execute(
            """SELECT id, instance_index, crop_path, vehicle_box, vehicle_det_score,
                      vehicle_color, vehicle_color_conf, vehicle_type, vehicle_type_conf,
                      attr_model_version, lpr_plate, lpr_conf, lpr_attempted_at,
                      reid_embedding, reid_source, reid_model_version
               FROM vehicle_instances WHERE id=? AND capture_id=?""",
            (instance_id, capture_id)).fetchone()
        if not inst or not inst["instance_index"]:
            return jsonify({"error": "实例不存在或已是主车"}), 404
        main = db.execute(
            """SELECT id, crop_path, vehicle_box, vehicle_det_score, vehicle_color,
                      vehicle_color_conf, vehicle_type, vehicle_type_conf,
                      attr_model_version, lpr_plate, lpr_conf, lpr_attempted_at,
                      reid_embedding, reid_source, reid_model_version
               FROM vehicle_instances WHERE capture_id=? AND instance_index=0""",
            (capture_id,)).fetchone()
        if not main:
            return jsonify({"error": "主车实例记录缺失，请先重跑检测阶段"}), 422
        # 安全对调主车与实例裁剪图（避免先覆盖 crop_path 导致旧主车缩略图永久丢失、两行显示同一张图）。
        crop_rel = row["vehicle_crop_path"] or _default_crop_relpath(capture_id)
        crop_path = resolve_capture_path(crop_rel)
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        inst_box = json.loads(inst["vehicle_box"]) if inst["vehicle_box"] else None
        inst_rel = inst["crop_path"]
        inst_file = resolve_capture_path(inst_rel) if inst_rel else None
        if inst_file and inst_file.is_file():
            if crop_path.is_file() and crop_path.resolve() != inst_file.resolve():
                tmp_swap = crop_path.with_suffix(".swap.tmp")
                shutil.copyfile(crop_path, tmp_swap)
                shutil.copyfile(inst_file, crop_path)
                shutil.copyfile(tmp_swap, inst_file)
                try:
                    tmp_swap.unlink()
                except OSError:
                    pass
            else:
                shutil.copyfile(inst_file, crop_path)
        elif inst_box:
            source = resolve_capture_path(row["filepath"])
            if not source.is_file():
                return jsonify({"error": "实例裁剪文件缺失且原图不存在，无法切换"}), 422
            try:
                with Image.open(source) as opened:
                    image = ImageOps.exif_transpose(opened).convert("RGB")
            except (OSError, ValueError):
                return jsonify({"error": "原图无法读取"}), 422
            if inst_file and crop_path.is_file() and crop_path.resolve() != inst_file.resolve():
                inst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(crop_path, inst_file)
            image.crop(tuple(_clamp_box(inst_box, *image.size))).save(
                crop_path, "JPEG", quality=94, optimize=True)
        else:
            return jsonify({"error": "实例裁剪文件缺失且无可用框，无法切换"}), 422
        # 行内容对调（crop_path 固定随槽位：main 用 crop_rel，inst 用 inst_rel，磁盘文件已对调）。
        cols = ("vehicle_box", "vehicle_det_score", "vehicle_color",
                "vehicle_color_conf", "vehicle_type", "vehicle_type_conf",
                "attr_model_version", "lpr_plate", "lpr_conf", "lpr_attempted_at",
                "reid_embedding", "reid_source", "reid_model_version")

        def norm_row(row: sqlite3.Row) -> list:
            vals = [row[name] for name in cols]
            box_at = cols.index("vehicle_box")
            try:
                vals[box_at] = json.dumps(json.loads(vals[box_at]))
            except (TypeError, ValueError):
                pass
            return vals

        set_sql = ", ".join(f"{name}=?" for name in cols)
        db.execute(f"UPDATE vehicle_instances SET crop_path=?, {set_sql} WHERE id=?",
                   [crop_rel, *norm_row(inst), main["id"]])
        db.execute(f"UPDATE vehicle_instances SET crop_path=?, {set_sql}, vehicle_id=NULL WHERE id=?",
                   [inst_rel or main["crop_path"], *norm_row(main), inst["id"]])
        now = datetime.now().isoformat(timespec="seconds")
        box_json = json.dumps(inst_box) if inst_box else (inst["vehicle_box"] or "[]")
        inst_plate = inst["lpr_plate"] or ""
        inst_lpr_conf = inst["lpr_conf"]
        db.execute(
            """UPDATE captures SET vehicle_crop_path=?, vehicle_box=?, crop_source='人工切换',
                      vehicle_det_score=?, vehicle_color=?, vehicle_color_conf=?,
                      vehicle_type=?, vehicle_type_conf=?, attr_model_version=?,
                      lpr_plate=?, lpr_conf=?, lpr_attempted_at=?,
                      plate_final=?, plate_confidence=?,
                      recognition_source=?,
                      reid_embedding=?, reid_source=?, reid_model_version=?,
                      vehicle_id=NULL, status_reason='人工切换主车', processed_at=?
               WHERE id=?""",
            [crop_rel, box_json, inst["vehicle_det_score"],
             inst["vehicle_color"], inst["vehicle_color_conf"],
             inst["vehicle_type"], inst["vehicle_type_conf"], inst["attr_model_version"],
             inst["lpr_plate"], inst_lpr_conf, inst["lpr_attempted_at"],
             (inst_plate or None), (inst_lpr_conf if inst_plate else None),
             ("车牌模型" if inst_plate else ""),
             inst["reid_embedding"], inst["reid_source"], inst["reid_model_version"],
             now, capture_id])
        db.execute(
            """INSERT INTO manual_box_edits (capture_id, box, source, edited_at)
               VALUES (?, ?, 'manual_promote', ?)
               ON CONFLICT(capture_id) DO UPDATE SET box=excluded.box,
                 source='manual_promote', edited_at=excluded.edited_at""",
            (capture_id, box_json, now))
        db.commit()
        build_db.associate_orders(db)
        new_vid = db.execute("SELECT vehicle_id FROM captures WHERE id=?",
                             (capture_id,)).fetchone()["vehicle_id"]
    return jsonify({"ok": True, "vehicle_id": new_vid,
                    "crop_url": f"/api/crop/{capture_id}",
                    "message": "已切换主车并重新归组；车牌将在下轮流水线补算"})


@app.route("/api/boxedit/reset", methods=["POST"])
def boxedit_reset():
    """撤销人工框选标记（不立即改图）：下次 detect --force 重跑时恢复自动检测。"""
    payload = request.get_json(silent=True) or {}
    capture_id = positive_int(str(payload.get("capture_id", "")))
    if not capture_id:
        return jsonify({"error": "缺少有效图片ID"}), 400
    with closing(get_db()) as db:
        removed = db.execute("DELETE FROM manual_box_edits WHERE capture_id=?",
                             (capture_id,)).rowcount
        db.commit()
    return jsonify({"ok": True, "removed": removed})


# ---------------------------------------------------------------------------
# 人工标注（判定规则的复核入口）
# ---------------------------------------------------------------------------

def ensure_annotation_tables(db: sqlite3.Connection) -> None:
    """创建独立的人工真值表；不改写算法产生的 vehicle_id。"""
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS annotation_identities (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          display_name TEXT NOT NULL DEFAULT '',
          confirmed_plate TEXT NOT NULL DEFAULT '',
          notes TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS capture_annotations (
          capture_id INTEGER PRIMARY KEY,
          identity_id INTEGER,
          usability TEXT NOT NULL DEFAULT 'valid'
            CHECK (usability IN ('valid','invalid','uncertain')),
          corrected_plate TEXT NOT NULL DEFAULT '',
          notes TEXT NOT NULL DEFAULT '',
          annotator TEXT NOT NULL DEFAULT '',
          updated_at TEXT NOT NULL,
          FOREIGN KEY (capture_id) REFERENCES captures(id),
          FOREIGN KEY (identity_id) REFERENCES annotation_identities(id)
        );
        CREATE TABLE IF NOT EXISTS pair_annotations (
          left_capture_id INTEGER NOT NULL,
          right_capture_id INTEGER NOT NULL,
          relation TEXT NOT NULL CHECK (relation IN ('same','different','uncertain')),
          notes TEXT NOT NULL DEFAULT '',
          annotator TEXT NOT NULL DEFAULT '',
          updated_at TEXT NOT NULL,
          PRIMARY KEY (left_capture_id, right_capture_id),
          CHECK (left_capture_id < right_capture_id),
          FOREIGN KEY (left_capture_id) REFERENCES captures(id),
          FOREIGN KEY (right_capture_id) REFERENCES captures(id)
        );
        CREATE TABLE IF NOT EXISTS annotation_audit (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          action TEXT NOT NULL,
          capture_id INTEGER,
          related_capture_id INTEGER,
          identity_id INTEGER,
          details TEXT NOT NULL DEFAULT '',
          annotator TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_capture_annotation_identity
          ON capture_annotations(identity_id);
        CREATE INDEX IF NOT EXISTS idx_capture_annotation_usability
          ON capture_annotations(usability);
        """
    )


def annotation_capture(db: sqlite3.Connection, capture_id: int) -> sqlite3.Row | None:
    return db.execute(
        f"""SELECT c.*, ca.identity_id, ca.usability,
                   ca.corrected_plate, ca.notes AS annotation_notes,
                   ca.annotator, ca.updated_at AS annotation_updated_at,
                   ai.display_name AS identity_name,
                   ai.confirmed_plate AS identity_plate,
                   (SELECT COUNT(*) FROM capture_annotations members
                    WHERE members.identity_id=ca.identity_id) AS identity_size
            FROM (SELECT {CAPTURE_FIELDS} FROM captures WHERE id=?) c
            LEFT JOIN capture_annotations ca ON ca.capture_id=c.id
            LEFT JOIN annotation_identities ai ON ai.id=ca.identity_id
            """,
        (capture_id,),
    ).fetchone()


def upsert_capture_annotation(
    db: sqlite3.Connection,
    capture_id: int,
    identity_id: int | None,
    usability: str,
    annotator: str,
    corrected_plate: str = "",
    notes: str = "",
) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    db.execute(
        """INSERT INTO capture_annotations
             (capture_id, identity_id, usability, corrected_plate, notes, annotator, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(capture_id) DO UPDATE SET
             identity_id=excluded.identity_id,
             usability=excluded.usability,
             corrected_plate=CASE WHEN excluded.corrected_plate!=''
                                  THEN excluded.corrected_plate
                                  ELSE capture_annotations.corrected_plate END,
             notes=CASE WHEN excluded.notes!='' THEN excluded.notes ELSE capture_annotations.notes END,
             annotator=excluded.annotator, updated_at=excluded.updated_at""",
        (capture_id, identity_id, usability, normalize_plate(corrected_plate),
         notes.strip()[:500], annotator[:80], now),
    )


def parse_vehicle_id_list(value: object) -> list[int]:
    if isinstance(value, (list, tuple)):
        values = value
    else:
        values = re.split(r"[,，;；\s]+", str(value or ""))
    result: list[int] = []
    for item in values:
        try:
            vehicle_id = int(item)
        except (TypeError, ValueError):
            continue
        if vehicle_id > 0 and vehicle_id not in result:
            result.append(vehicle_id)
    return result


@app.route("/api/annotations/stats")
def annotation_stats():
    with closing(get_db()) as db:
        ensure_annotation_tables(db)
        row = db.execute(
            """SELECT
                 (SELECT COUNT(*) FROM captures
                  WHERE coalesce(capture_status,'vehicle')!='no_vehicle') AS total,
                 (SELECT COUNT(*) FROM capture_annotations) AS reviewed,
                 (SELECT COUNT(*) FROM capture_annotations
                  WHERE identity_id IS NOT NULL AND usability='valid') AS assigned,
                 (SELECT COUNT(*) FROM capture_annotations
                  WHERE usability='invalid') AS invalid,
                 (SELECT COUNT(*) FROM capture_annotations
                  WHERE usability='uncertain') AS uncertain,
                 (SELECT COUNT(DISTINCT identity_id) FROM capture_annotations
                  WHERE identity_id IS NOT NULL) AS identities,
                 (SELECT COUNT(*) FROM pair_annotations WHERE relation='same') AS same_pairs,
                 (SELECT COUNT(*) FROM pair_annotations WHERE relation='different') AS different_pairs"""
        ).fetchone()
        db.commit()
    result = dict(row)
    result["remaining"] = max(0, result["total"] - result["reviewed"])
    return jsonify(result)


@app.route("/api/annotations/queue")
def annotation_queue():
    stage = request.args.get("stage", "").strip()
    state = request.args.get("state", "unlabeled").strip()
    park = park_param()
    limit = min(1000, positive_int(request.args.get("limit", "500"), 500))
    where = ["coalesce(c.capture_status,'vehicle')!='no_vehicle'",
             QUARANTINE_EXCLUDE_C]
    parameters: list[object] = []
    date_clauses, date_params = date_where("c.date")
    where.extend(date_clauses)
    parameters.extend(date_params)
    if stage:
        where.append("c.stage=?")
        parameters.append(stage)
    park_clause, park_params = park_where(park, column="c.park")
    if park_clause:
        where.append(park_clause)
        parameters.extend(park_params)
    if state == "unlabeled":
        where.append("ca.capture_id IS NULL")
    elif state == "assigned":
        where.append("ca.identity_id IS NOT NULL AND ca.usability='valid'")
    elif state in {"invalid", "uncertain"}:
        where.append("ca.usability=?")
        parameters.append(state)
    elif state == "reviewed":
        where.append("ca.capture_id IS NOT NULL")
    parameters.append(limit)
    with closing(get_db()) as db:
        ensure_annotation_tables(db)
        rows = db.execute(
            f"""SELECT c.id, c.capture_time, c.stage, c.order_id, c.filename,
                       c.plate_final, c.vehicle_color, c.vehicle_type,
                       c.quality_score, c.vehicle_id,
                       c.vehicle_crop_path, c.crop_source, c.reid_source,
                       ca.identity_id, ca.usability, ca.corrected_plate,
                       ai.display_name AS identity_name,
                       (SELECT COUNT(*) FROM capture_annotations members
                        WHERE members.identity_id=ca.identity_id) AS identity_size
                FROM captures c
                LEFT JOIN capture_annotations ca ON ca.capture_id=c.id
                LEFT JOIN annotation_identities ai ON ai.id=ca.identity_id
                WHERE {' AND '.join(where)}
                ORDER BY CASE WHEN ca.capture_id IS NULL THEN 0 ELSE 1 END,
                         c.capture_time, c.id LIMIT ?""",
            parameters,
        ).fetchall()
        db.commit()
    return jsonify([dict(row) for row in rows])


@app.route("/api/annotations/item/<int:capture_id>")
def annotation_item(capture_id: int):
    candidate_limit = min(60, positive_int(request.args.get("limit", "24"), 24))
    with closing(get_db()) as db:
        ensure_annotation_tables(db)
        target = annotation_capture(db, capture_id)
        if not target:
            return jsonify({"error": "抓拍不存在"}), 404
        target_feature_row = db.execute(
            "SELECT reid_embedding AS feature, coalesce(park,'') AS park "
            "FROM captures WHERE id=?", (capture_id,)
        ).fetchone()
        target_feature = (blob_to_feature(target_feature_row["feature"])
                          if target_feature_row and target_feature_row["feature"] else None)
        candidates: list[tuple[float, float, int]] = []
        if target_feature is not None:
            # 候选只在同园区内找：外观相似不代表可以跨园区关联。
            rows = db.execute(
                """SELECT id, reid_embedding AS feature, plate_final, vehicle_id FROM captures
                   WHERE id!=? AND reid_embedding IS NOT NULL
                     AND coalesce(park,'')=?
                     AND coalesce(capture_status,'vehicle')!='no_vehicle'""",
                (capture_id, target_feature_row["park"]),
            ).fetchall()
            target_plate = normalize_plate(target["plate_final"] or "")
            for row in rows:
                similarity = cosine(target_feature, blob_to_feature(row["feature"]))
                rank_score = similarity
                candidate_plate = normalize_plate(row["plate_final"] or "")
                if target_plate and candidate_plate == target_plate:
                    rank_score += 0.05
                if target["vehicle_id"] and row["vehicle_id"] == target["vehicle_id"]:
                    rank_score += 0.03
                candidates.append((rank_score, similarity, int(row["id"])))
        candidate_rows = []
        for rank_score, similarity, candidate_id in sorted(candidates, reverse=True)[:candidate_limit]:
            candidate = annotation_capture(db, candidate_id)
            if not candidate:
                continue
            left_id, right_id = sorted((capture_id, candidate_id))
            relation = db.execute(
                """SELECT relation FROM pair_annotations
                   WHERE left_capture_id=? AND right_capture_id=?""",
                (left_id, right_id),
            ).fetchone()
            item = dict(candidate)
            item["similarity"] = round(similarity, 4)
            item["pair_relation"] = relation["relation"] if relation else ""
            candidate_rows.append(item)
        db.commit()
    return jsonify({"item": dict(target), "candidates": candidate_rows})


@app.route("/api/annotations/capture", methods=["POST"])
def save_capture_annotation():
    payload = request.get_json(silent=True) or {}
    capture_id = positive_int(str(payload.get("capture_id", "")))
    action = str(payload.get("action", "update"))
    usability = str(payload.get("usability", "valid"))
    if not capture_id or usability not in {"valid", "invalid", "uncertain"}:
        return jsonify({"error": "抓拍编号或可用状态无效"}), 400
    annotator = str(payload.get("annotator", "")).strip()[:80]
    with closing(get_db()) as db:
        ensure_annotation_tables(db)
        capture = db.execute(
            "SELECT id FROM captures WHERE id=? AND coalesce(capture_status,'vehicle')!='no_vehicle'",
            (capture_id,),
        ).fetchone()
        if not capture:
            return jsonify({"error": "抓拍不存在或没有有效车辆"}), 404
        existing = db.execute(
            "SELECT identity_id FROM capture_annotations WHERE capture_id=?", (capture_id,)
        ).fetchone()
        identity_id = int(existing["identity_id"]) if existing and existing["identity_id"] else None
        now = datetime.now().isoformat(timespec="seconds")
        if action == "new_identity":
            cursor = db.execute(
                """INSERT INTO annotation_identities
                     (display_name, confirmed_plate, notes, created_at, updated_at)
                   VALUES ('', ?, '', ?, ?)""",
                (normalize_plate(str(payload.get("corrected_plate", ""))), now, now),
            )
            identity_id = int(cursor.lastrowid)
        elif action == "assign_identity":
            identity_id = positive_int(str(payload.get("identity_id", ""))) or None
            if identity_id and not db.execute(
                "SELECT 1 FROM annotation_identities WHERE id=?", (identity_id,)
            ).fetchone():
                return jsonify({"error": "目标真值车辆不存在"}), 404
        elif action == "clear_identity":
            identity_id = None
        corrected_plate = normalize_plate(str(payload.get("corrected_plate", "")))
        upsert_capture_annotation(
            db, capture_id, identity_id, usability, annotator,
            corrected_plate, str(payload.get("notes", "")),
        )
        # 人工确认车牌同步写回 captures.plate_final（与 /api/label/capture 保持一致，避免断链）
        if corrected_plate:
            db.execute(
                """UPDATE captures SET plate_final=?, plate_confidence=1.0,
                          recognition_source='人工标注' WHERE id=?""",
                (corrected_plate, capture_id),
            )
        db.execute(
            """INSERT INTO annotation_audit
                 (action, capture_id, identity_id, details, annotator, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (action, capture_id, identity_id, usability, annotator, now),
        )
        db.commit()
        result = annotation_capture(db, capture_id)
    return jsonify({"ok": True, "item": dict(result)})


@app.route("/api/annotations/pair", methods=["POST"])
def save_pair_annotation():
    payload = request.get_json(silent=True) or {}
    first_id = positive_int(str(payload.get("capture_id", "")))
    second_id = positive_int(str(payload.get("candidate_id", "")))
    relation = str(payload.get("relation", ""))
    annotator = str(payload.get("annotator", "")).strip()[:80]
    if not first_id or not second_id or first_id == second_id:
        return jsonify({"error": "需要两张不同的有效抓拍"}), 400
    if relation not in {"same", "different", "uncertain"}:
        return jsonify({"error": "关系必须是同车、不同车或不确定"}), 400
    left_id, right_id = sorted((first_id, second_id))
    now = datetime.now().isoformat(timespec="seconds")
    with closing(get_db()) as db:
        ensure_annotation_tables(db)
        found = db.execute(
            """SELECT id FROM captures WHERE id IN (?, ?)
               AND coalesce(capture_status,'vehicle')!='no_vehicle'""",
            (left_id, right_id),
        ).fetchall()
        if len(found) != 2:
            return jsonify({"error": "候选抓拍不存在或没有有效车辆"}), 404
        annotations = {
            int(row["capture_id"]): row["identity_id"]
            for row in db.execute(
                "SELECT capture_id, identity_id FROM capture_annotations WHERE capture_id IN (?, ?)",
                (left_id, right_id),
            ).fetchall()
        }
        first_identity = annotations.get(first_id)
        second_identity = annotations.get(second_id)
        merged_identity = None
        message = ""
        if relation == "same":
            identity_ids = {int(value) for value in (first_identity, second_identity) if value}
            if len(identity_ids) > 1 and not bool(payload.get("confirm_merge")):
                return jsonify({"error": "两张抓拍已属于不同真值车辆，确认后才能合并",
                                "requires_confirmation": True,
                                "identity_ids": sorted(identity_ids)}), 409
            if not identity_ids:
                cursor = db.execute(
                    """INSERT INTO annotation_identities
                         (display_name, confirmed_plate, notes, created_at, updated_at)
                       VALUES ('', '', '', ?, ?)""", (now, now)
                )
                merged_identity = int(cursor.lastrowid)
            elif len(identity_ids) == 1:
                merged_identity = next(iter(identity_ids))
            else:
                counts = {
                    identity_id: db.execute(
                        "SELECT COUNT(*) FROM capture_annotations WHERE identity_id=?",
                        (identity_id,),
                    ).fetchone()[0]
                    for identity_id in identity_ids
                }
                merged_identity = sorted(identity_ids, key=lambda value: (-counts[value], value))[0]
                sources = [value for value in identity_ids if value != merged_identity]
                for source in sources:
                    db.execute(
                        "UPDATE capture_annotations SET identity_id=?, annotator=?, updated_at=? WHERE identity_id=?",
                        (merged_identity, annotator, now, source),
                    )
                message = "已合并两个真值车辆组"
            upsert_capture_annotation(db, first_id, merged_identity, "valid", annotator)
            upsert_capture_annotation(db, second_id, merged_identity, "valid", annotator)
        elif relation == "different" and first_identity and first_identity == second_identity:
            cursor = db.execute(
                """INSERT INTO annotation_identities
                     (display_name, confirmed_plate, notes, created_at, updated_at)
                   VALUES ('', '', '', ?, ?)""", (now, now)
            )
            new_identity = int(cursor.lastrowid)
            upsert_capture_annotation(db, second_id, new_identity, "valid", annotator)
            message = "候选已从原真值车辆组拆出"
        db.execute(
            """INSERT INTO pair_annotations
                 (left_capture_id, right_capture_id, relation, notes, annotator, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(left_capture_id, right_capture_id) DO UPDATE SET
                 relation=excluded.relation, notes=excluded.notes,
                 annotator=excluded.annotator, updated_at=excluded.updated_at""",
            (left_id, right_id, relation, str(payload.get("notes", ""))[:500], annotator, now),
        )
        # 实时同步车辆聚类（默认开启；pair_annotations 已落库，重跑 associate_orders 也会自动重放）
        cluster_synced = False
        if payload.get("sync_cluster", True) and relation in {"same", "different"}:
            c1 = db.execute(
                "SELECT vehicle_id, coalesce(park,'') AS park FROM captures WHERE id=?",
                (first_id,),
            ).fetchone()
            c2 = db.execute(
                "SELECT vehicle_id, coalesce(park,'') AS park FROM captures WHERE id=?",
                (second_id,),
            ).fetchone()
            if c1 and c2 and c1["park"] == c2["park"]:
                v1, v2 = c1["vehicle_id"], c2["vehicle_id"]
                if relation == "same":
                    if v1 is not None and v2 is not None and v1 != v2:
                        keep_v, drop_v = sorted((int(v1), int(v2)))
                        db.execute(
                            "UPDATE captures SET vehicle_id=?, plate_match_reason='人工配对同车' WHERE vehicle_id=?",
                            (keep_v, drop_v),
                        )
                        db.execute(
                            """UPDATE vehicle_instances SET vehicle_id=?
                               WHERE capture_id IN (SELECT id FROM captures WHERE vehicle_id=?)""",
                            (keep_v, keep_v),
                        )
                        cluster_synced = True
                    elif v1 is not None and v2 is None:
                        db.execute(
                            "UPDATE captures SET vehicle_id=?, plate_match_reason='人工配对同车' WHERE id=?",
                            (v1, second_id),
                        )
                        cluster_synced = True
                    elif v2 is not None and v1 is None:
                        db.execute(
                            "UPDATE captures SET vehicle_id=?, plate_match_reason='人工配对同车' WHERE id=?",
                            (v2, first_id),
                        )
                        cluster_synced = True
                elif relation == "different" and v1 is not None and v1 == v2:
                    new_vid = int(db.execute("SELECT coalesce(MAX(vehicle_id),0) FROM captures").fetchone()[0]) + 1
                    db.execute(
                        "UPDATE captures SET vehicle_id=?, plate_match_reason='人工标记不同车已拆出' WHERE id=?",
                        (new_vid, second_id),
                    )
                    db.execute(
                        "UPDATE vehicle_instances SET vehicle_id=? WHERE capture_id=? AND instance_index=0",
                        (new_vid, second_id),
                    )
                    cluster_synced = True
        db.execute(
            """INSERT INTO annotation_audit
                 (action, capture_id, related_capture_id, identity_id, details, annotator, created_at)
               VALUES ('pair', ?, ?, ?, ?, ?, ?)""",
            (first_id, second_id, merged_identity, relation, annotator, now),
        )
        db.commit()
        first = annotation_capture(db, first_id)
    return jsonify({"ok": True, "relation": relation, "message": message,
                    "cluster_synced": cluster_synced, "item": dict(first)})


@app.route("/api/annotations/export.csv")
def export_annotations():
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow(["image_path", "pid", "camid", "capture_id", "capture_time",
                     "plate", "quality_score", "annotator"])
    with closing(get_db()) as db:
        ensure_annotation_tables(db)
        rows = db.execute(
            """SELECT c.filepath, ca.identity_id, c.camera_key, c.id, c.capture_time,
                      coalesce(nullif(ca.corrected_plate,''), c.plate_final, '') AS plate,
                      c.quality_score, ca.annotator
               FROM capture_annotations ca JOIN captures c ON c.id=ca.capture_id
               WHERE ca.identity_id IS NOT NULL AND ca.usability='valid'
               ORDER BY ca.identity_id, c.date, c.capture_time, c.id"""
        ).fetchall()
        db.commit()
    writer.writerows(rows)
    return Response(output.getvalue(), mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition":
                             "attachment; filename=reid_annotations.csv"})


@app.route("/api/vehicle-merge", methods=["POST"])
def merge_vehicles():
    """人工确认多个车辆编号属于同一辆车，并保留指定的主编号。"""
    payload = request.get_json(silent=True) or {}
    vehicle_ids = parse_vehicle_id_list(payload.get("vehicle_ids"))
    if len(vehicle_ids) < 2:
        return jsonify({"error": "至少输入两个不同的车辆编号，例如：184,185,186,203"}), 400
    target_id = positive_int(str(payload.get("target_vehicle_id", "")), vehicle_ids[0])
    if target_id not in vehicle_ids:
        return jsonify({"error": "保留的主车辆编号必须包含在待合并编号中"}), 400

    with closing(get_db()) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS manual_vehicle_merges (
                 source_vehicle_id INTEGER PRIMARY KEY,
                 target_vehicle_id INTEGER NOT NULL,
                 created_at TEXT NOT NULL
               )"""
        )
        placeholders = ",".join("?" for _ in vehicle_ids)
        existing = db.execute(
            f"SELECT vehicle_id, COUNT(*) AS count FROM captures "
            f"WHERE vehicle_id IN ({placeholders}) GROUP BY vehicle_id",
            vehicle_ids,
        ).fetchall()
        found = {int(row["vehicle_id"]): int(row["count"]) for row in existing}
        missing = [vehicle_id for vehicle_id in vehicle_ids if vehicle_id not in found]
        if missing:
            return jsonify({"error": f"车辆编号不存在或已被合并：{', '.join(map(str, missing))}"}), 404
        # 园区隔离：车辆身份按园区独立，禁止跨园区人工合并。
        vehicle_parks = [row[0] for row in db.execute(
            f"SELECT DISTINCT coalesce(park,'') FROM captures "
            f"WHERE vehicle_id IN ({placeholders})", vehicle_ids)]
        if len(vehicle_parks) > 1:
            return jsonify({
                "error": f"待合并车辆分属不同园区（{'、'.join(vehicle_parks)}），"
                         "车辆身份按园区隔离，不允许跨园区合并",
                "parks": sorted(vehicle_parks)}), 400

        # 将旧映射中指向本次参与合并的车辆一并转到新主编号，避免形成映射链。
        mappings = {
            int(row["source_vehicle_id"]): int(row["target_vehicle_id"])
            for row in db.execute(
                "SELECT source_vehicle_id, target_vehicle_id FROM manual_vehicle_merges"
            ).fetchall()
        }
        for source_id in list(mappings):
            if mappings[source_id] in vehicle_ids:
                mappings[source_id] = target_id
        for vehicle_id in vehicle_ids:
            mappings.pop(vehicle_id, None)
        for vehicle_id in vehicle_ids:
            if vehicle_id != target_id:
                mappings[vehicle_id] = target_id

        db.execute("DELETE FROM manual_vehicle_merges")
        created_at = datetime.now().isoformat(timespec="seconds")
        db.executemany(
            "INSERT INTO manual_vehicle_merges "
            "(source_vehicle_id, target_vehicle_id, created_at) VALUES (?, ?, ?)",
            [(source_id, mapped_target, created_at) for source_id, mapped_target in mappings.items()],
        )
        source_ids = [vehicle_id for vehicle_id in vehicle_ids if vehicle_id != target_id]
        source_placeholders = ",".join("?" for _ in source_ids)
        # 可靠重放：记录本次被并入主车的所有来源抓拍。capture_id 永不变化，
        # associate_orders 重聚类后按这些锚定对重放人工合并，不受车辆编号重排影响。
        source_capture_ids = [row[0] for row in db.execute(
            f"SELECT id FROM captures WHERE vehicle_id IN ({source_placeholders})",
            source_ids)]
        db.execute(
            f"UPDATE captures SET vehicle_id=?, plate_match_reason='人工合并' "
            f"WHERE vehicle_id IN ({source_placeholders})",
            [target_id, *source_ids],
        )
        # 同时应用已有映射中被转向本次主编号的来源车辆。
        redirected = [source_id for source_id, mapped_target in mappings.items()
                      if mapped_target == target_id and source_id not in source_ids]
        if redirected:
            redirected_placeholders = ",".join("?" for _ in redirected)
            db.execute(
                f"UPDATE captures SET vehicle_id=?, plate_match_reason='人工合并' "
                f"WHERE vehicle_id IN ({redirected_placeholders})",
                [target_id, *redirected],
            )
        # 写入可靠重放记录：每个来源抓拍 -> 主车代表抓拍（组内最小 id）。
        anchor_row = db.execute(
            "SELECT id FROM captures WHERE vehicle_id=? ORDER BY id LIMIT 1",
            (target_id,)).fetchone()
        if anchor_row and source_capture_ids:
            db.execute(
                """CREATE TABLE IF NOT EXISTS manual_vehicle_merge_pairs (
                     capture_id INTEGER PRIMARY KEY,
                     anchor_capture_id INTEGER NOT NULL,
                     park TEXT NOT NULL DEFAULT '',
                     created_at TEXT NOT NULL)"""
            )
            pair_park = vehicle_parks[0] if vehicle_parks else ""
            pair_now = datetime.now().isoformat(timespec="seconds")
            db.executemany(
                """INSERT OR REPLACE INTO manual_vehicle_merge_pairs
                   (capture_id, anchor_capture_id, park, created_at)
                   VALUES (?, ?, ?, ?)""",
                [(cid, anchor_row["id"], pair_park, pair_now)
                 for cid in source_capture_ids])
        db.commit()
        capture_count = sum(found.values())
    return jsonify({"ok": True, "target_vehicle_id": target_id,
                    "merged_vehicle_ids": vehicle_ids,
                    "capture_count": capture_count})


# ---------------------------------------------------------------------------
# 标注工作台（/label 页后端）：全维度人工标注 + 消费链路
# 字段生效方式（见 人工标注界面实施方案.md 消费地图）：
#   事实字段（环节/方向/颜色/车型/时间/有无车/车牌）保存即写回 captures，
#   派生字段（进度状态）走 capture_annotations.corrected_status 联接替换；
#   ocr_status='manual' 标记人工改过时间的帧，OCR 重跑自动排除。
# ---------------------------------------------------------------------------

LABEL_ANCHOR_KINDS = ("gate_in", "weigh_in", "unload_done", "gate_out", "reviewed")
LABEL_LOCATIONS = ("大门", "入磅地磅", "出磅地磅", "卸货区", "场院", "其他")

# 照片级标注队列：每类挑出最值得人工看一眼的照片（自动修正过的自动排除）
PHOTO_QUEUE_TYPES = {
    "cluster_split": ("聚类冲突/待人工归组（被车牌或车型拆分，需纠偏框选/车牌/归属）",
                      "(vehicle_id IS NULL OR coalesce(status_reason,'') LIKE '%待人工%'"
                      " OR coalesce(plate_match_reason,'') LIKE '%待人工归组%')"),
    "loose": ("未关联散图（补车牌或切到同车对比并入对应车辆）",
              "order_id='未关联图片'"),
    "time_missing": ("时间缺失/OCR不确定（顺手补抓拍时刻）",
                     "coalesce(capture_time,'')='' OR ocr_status IN ('fallback','conflict')"),
    "plate_missing": ("车牌未识别（读得出就补车牌）",
                      "coalesce(plate_final,'')='' AND vehicle_crop_path IS NOT NULL"),
    "attr_low": ("颜色/车型低置信（<70%）",
                 "((vehicle_color_conf IS NOT NULL AND vehicle_color_conf<0.7) OR "
                 "(vehicle_type_conf IS NOT NULL AND vehicle_type_conf<0.7))"),
    "attr_review": ("属性冲突待复核", "status_reason LIKE '%待人工复核%'"),
    "direction_unknown": ("大门方向未知（画面是大门口就标 进大门/出大门）",
                          "stage='抓拍' AND (osd_camera IS NULL OR (osd_camera NOT LIKE '%进%'"
                          " AND osd_camera NOT LIKE '%出%'))"),
}
# 各队列排除人工已标注同字段的帧（标过的不再重复出现）
PHOTO_QUEUE_MANUAL_EXCLUDE = {
    "cluster_split": ("NOT EXISTS (SELECT 1 FROM manual_vehicle_moves m WHERE m.capture_id=captures.id)"
                      " AND NOT EXISTS (SELECT 1 FROM capture_annotations ca"
                      " WHERE ca.capture_id=captures.id AND (ca.identity_id IS NOT NULL"
                      " OR coalesce(ca.corrected_plate,'')!='' OR ca.no_vehicle_manual=1))"),
    "loose": ("NOT EXISTS (SELECT 1 FROM capture_annotations ca"
              " WHERE ca.capture_id=captures.id AND (ca.identity_id IS NOT NULL"
              " OR coalesce(ca.corrected_plate,'')!='' OR ca.no_vehicle_manual=1))"),
    "time_missing": "coalesce(ocr_status,'')!='manual'",
    "plate_missing": ("NOT EXISTS (SELECT 1 FROM capture_annotations ca"
                      " WHERE ca.capture_id=captures.id AND coalesce(ca.corrected_plate,'')!='')"),
    "attr_low": ("NOT EXISTS (SELECT 1 FROM capture_annotations ca"
                 " WHERE ca.capture_id=captures.id AND (coalesce(ca.corrected_color,'')!=''"
                 " OR coalesce(ca.corrected_type,'')!=''))"),
    "attr_review": ("NOT EXISTS (SELECT 1 FROM capture_annotations ca"
                    " WHERE ca.capture_id=captures.id AND (coalesce(ca.corrected_color,'')!=''"
                    " OR coalesce(ca.corrected_type,'')!=''))"),
    "direction_unknown": ("NOT EXISTS (SELECT 1 FROM capture_annotations ca"
                          " WHERE ca.capture_id=captures.id AND coalesce(ca.corrected_direction,'')!='')"),
}


def _photo_queue_items(db, queue_type, park, limit, offset):
    """照片级队列：按类型挑照片，返回 (items, total)。"""
    title, extra = PHOTO_QUEUE_TYPES[queue_type]
    order_filter = (
        "coalesce(order_id,'')!=''"
        if queue_type == "loose"
        else "coalesce(order_id,'')!='' AND order_id!='未关联图片'"
    )
    where = (f"{order_filter} "
             f"AND coalesce(capture_status,'vehicle')!='no_vehicle' "
             f"AND {QUARANTINE_EXCLUDE} AND ({extra}) "
             f"AND {PHOTO_QUEUE_MANUAL_EXCLUDE[queue_type]}")
    parameters: list = []
    if park:
        where += " AND coalesce(park,'')=?"
        parameters.append(park)
    total = db.execute(f"SELECT COUNT(*) FROM captures WHERE {where}", parameters).fetchone()[0]
    rows = db.execute(
        f"""SELECT id, date, capture_time, stage, order_id, coalesce(park,'') AS park,
                   plate_final, vehicle_color, vehicle_type, status_reason,
                   vehicle_crop_path IS NOT NULL AS has_crop
            FROM captures WHERE {where}
            ORDER BY date DESC, id DESC LIMIT ? OFFSET ?""",
        [*parameters, limit, offset],
    ).fetchall()
    items = []
    for row in rows:
        items.append({
            "capture_id": row["id"], "park": row["park"], "order_id": row["order_id"],
            "capture_time": row["capture_time"], "date": row["date"], "stage": row["stage"],
            "plate": row["plate_final"] or "", "vehicle_color": row["vehicle_color"] or "",
            "vehicle_type": row["vehicle_type"] or "",
            "has_crop": bool(row["has_crop"]), "reason": title, "level": "photo",
        })
    return items, total


def ensure_label_tables(db: sqlite3.Connection) -> None:
    """统一标注面板所需的表与列（幂等，可重复执行）。DDL 收编在
    build_db.ensure_label_schema，避免两处漂移。"""
    ensure_annotation_tables(db)
    build_db.ensure_label_schema(db)


def _event_direction(camera: str) -> str:
    cam = camera or ""
    if "仓库" in cam or re.search(r"(?:^|[^A-Za-z])CK[0O0-9Q]{1,3}(?:$|[^A-Za-z0-9])", cam, re.IGNORECASE):
        return "unload"
    if "进" in cam:
        return "in"
    if "出" in cam:
        return "out"
    return ""


def fetch_status_overrides(db: sqlite3.Connection, capture_ids) -> dict[int, str]:
    """人工进度状态覆盖：{capture_id: corrected_status}（空串不返回）。"""
    ids = sorted({int(i) for i in capture_ids if i})
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    rows = db.execute(
        f"""SELECT capture_id, corrected_status FROM capture_annotations
            WHERE capture_id IN ({placeholders})
              AND coalesce(corrected_status,'')!=''""",
        ids,
    ).fetchall()
    return {int(r["capture_id"]): _normalize_progress_status(r["corrected_status"]) for r in rows}


def _capture_label_state(db: sqlite3.Connection, capture_id: int) -> dict | None:
    """标注面板回显：人工字段当前值 + captures 关键字段 + 车辆聚类与同帧多车信息。"""
    row = db.execute(
        """SELECT c.id, c.capture_time, c.date, c.hour, c.stage, c.order_id,
                  coalesce(c.park,'') AS park, c.plate_final, c.vehicle_color,
                  c.vehicle_type, c.capture_status, c.osd_camera, c.camera_key,
                  c.ocr_status, c.vehicle_crop_path, c.vehicle_box,
                  c.vehicle_id, c.status_reason, c.plate_match_reason,
                  c.recognition_source,
                  ca.usability, ca.corrected_plate, ca.corrected_color,
                  ca.corrected_type, ca.corrected_status, ca.corrected_stage,
                  ca.corrected_direction, ca.corrected_time,
                  ca.no_vehicle_manual, ca.notes, ca.annotator,
                  ca.identity_id,
                  ca.updated_at AS annotation_updated_at
           FROM captures c
           LEFT JOIN capture_annotations ca ON ca.capture_id=c.id
           WHERE c.id=?""",
        (capture_id,),
    ).fetchone()
    if not row:
        return None
    item = dict(row)
    item["osd_direction"] = _event_direction(item.get("osd_camera") or "") or _event_direction(item.get("camera_key") or "")
    item["progress_minutes"] = None
    info = compute_capture_statuses([item], None)[0] or {"progress_status": ""}
    item["progress_status"] = info.get("progress_status", "")
    item["progress_assumed"] = bool(info.get("progress_assumed"))
    vid = item.get("vehicle_id")
    item["vehicle_size"] = (
        int(db.execute("SELECT COUNT(*) FROM captures WHERE vehicle_id=?", (vid,)).fetchone()[0])
        if vid else 0
    )
    return item


@app.route("/label")
def label_workspace():
    """统一标注工作台（合并订单/照片标注、ReID 同车对比、训练与微调闭环）。"""
    initial_tab = request.args.get("tab", "order").strip()
    if initial_tab not in {"order", "reid", "train"}:
        initial_tab = "order"
    return render_template("label.html", initial_tab=initial_tab)


@app.route("/api/label/capture")
def label_capture_state():
    capture_id = positive_int(request.args.get("capture_id", ""))
    if not capture_id:
        return jsonify({"error": "缺少有效图片ID"}), 400
    with closing(get_db()) as db:
        ensure_label_tables(db)
        state = _capture_label_state(db, capture_id)
        if not state:
            return jsonify({"error": "抓拍不存在"}), 404
        anchors = [dict(r) for r in db.execute(
            """SELECT id, kind, anchor_time, annotator, note
               FROM manual_order_anchors WHERE park=? AND order_id=?
               ORDER BY anchor_time""",
            (state["park"], state["order_id"] or ""),
        ).fetchall()]
        devices = [dict(r) for r in db.execute(
            """SELECT device, location, direction FROM manual_device_registry
               WHERE park=?""", (state["park"],)).fetchall()]
        instances = [dict(r) for r in db.execute(
            """SELECT id, instance_index, vehicle_color, vehicle_type,
                      lpr_plate, lpr_conf, vehicle_det_score
               FROM vehicle_instances WHERE capture_id=? ORDER BY instance_index""",
            (capture_id,),
        ).fetchall()]
    return jsonify({"item": state, "anchors": anchors, "devices": devices, "instances": instances})


@app.route("/api/label/capture", methods=["POST"])
def label_capture_save():
    """统一标注保存：人工字段 upsert + 事实字段写回 captures（颜色/车型统一英文标准码）+ 即时重聚 + 审计。"""
    payload = request.get_json(silent=True) or {}
    capture_id = positive_int(str(payload.get("capture_id", "")))
    annotator = str(payload.get("annotator", "")).strip()[:80]
    fields = payload.get("fields") or {}
    if not capture_id:
        return jsonify({"error": "缺少有效图片ID"}), 400
    if not annotator:
        return jsonify({"error": "请填写标注人"}), 400

    def field(name):
        value = fields.get(name)
        return "" if value is None else str(value).strip()

    status = _normalize_progress_status(field("corrected_status"))
    stage_sent = "corrected_stage" in fields
    stage = field("corrected_stage")
    direction_sent = "corrected_direction" in fields
    direction = field("corrected_direction")
    raw_color = field("corrected_color")
    raw_vtype = field("corrected_type")
    color = build_db.normalize_color(raw_color) if raw_color else ""
    vtype = build_db.normalize_type(raw_vtype) if raw_vtype else ""
    if raw_color and not color:
        return jsonify({"error": f"未知车辆颜色: {raw_color}"}), 400
    if raw_vtype and not vtype:
        return jsonify({"error": f"未知车辆类型: {raw_vtype}"}), 400
    time_only = field("corrected_time")
    plate = normalize_plate(field("corrected_plate"))
    usability = field("usability") or "valid"
    notes_text = str(fields.get("notes") if fields.get("notes") is not None else (payload.get("notes") or "")).strip()[:500]
    if status and status not in PROGRESS_STATUSES:
        return jsonify({"error": f"未知状态: {status}"}), 400
    # "进大门/出大门"是环节下拉里的方向标注选项：映射为方向修正，环节本身不变
    stage_keep_existing = False
    if stage in ("进大门", "出大门"):
        direction = "in" if stage == "进大门" else "out"
        direction_sent = True
        stage_keep_existing = True
    elif stage and stage not in build_db.STAGE_RANK:
        return jsonify({"error": f"未知环节: {stage}"}), 400
    if direction and direction not in {"in", "out"}:
        return jsonify({"error": "方向只能是 in/out"}), 400
    if usability not in {"valid", "invalid", "uncertain"}:
        return jsonify({"error": "usability 非法"}), 400
    if time_only and not re.match(r"^\d{2}:\d{2}:\d{2}$", time_only):
        return jsonify({"error": "时间格式应为 HH:MM:SS"}), 400
    no_vehicle_manual = fields.get("no_vehicle_manual")
    if no_vehicle_manual is not None:
        no_vehicle_manual = 1 if no_vehicle_manual in (True, 1, "1", "true") else 0

    with closing(get_db()) as db:
        ensure_label_tables(db)
        row = db.execute(
            """SELECT id, date, capture_time, ocr_status, plate_final,
                      vehicle_type, capture_status FROM captures WHERE id=?""",
            (capture_id,),
        ).fetchone()
        if not row:
            return jsonify({"error": "抓拍不存在"}), 404
        existing = db.execute(
            "SELECT * FROM capture_annotations WHERE capture_id=?", (capture_id,)
        ).fetchone()
        existing_stage = (existing["corrected_stage"] or "") if existing else ""
        existing_direction = (existing["corrected_direction"] or "") if existing else ""
        now = datetime.now().isoformat(timespec="seconds")

        # 1) 人工字段留档（颜色/车型统一存标准英文码，与 captures 及属性模型对齐）
        db.execute(
            """INSERT INTO capture_annotations
                 (capture_id, usability, corrected_plate, corrected_color,
                  corrected_type, corrected_status, corrected_stage,
                  corrected_direction, corrected_time, no_vehicle_manual,
                  notes, annotator, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(capture_id) DO UPDATE SET
                 usability=excluded.usability,
                 corrected_plate=excluded.corrected_plate,
                 corrected_color=excluded.corrected_color,
                 corrected_type=excluded.corrected_type,
                 corrected_status=excluded.corrected_status,
                 corrected_stage=excluded.corrected_stage,
                 corrected_direction=excluded.corrected_direction,
                 corrected_time=excluded.corrected_time,
                 no_vehicle_manual=excluded.no_vehicle_manual,
                 notes=CASE WHEN excluded.notes!='' THEN excluded.notes
                            ELSE capture_annotations.notes END,
                 annotator=excluded.annotator, updated_at=excluded.updated_at""",
            (capture_id, usability, plate, color, vtype, status,
             (existing_stage if stage_keep_existing or not stage_sent else stage),
             (existing_direction if not direction_sent else direction), time_only,
             0 if no_vehicle_manual is None else no_vehicle_manual,
             notes_text, annotator, now),
        )

        # 2) 事实字段写回 captures（车牌同步写置信度 1.0 + 来源 '人工标注'，防聚类第 6 步误清；
        #    颜色/车型写标准英文码 + 置信度 1.0，防聚类第 7 步中英不符误拆）
        write_backs, write_params = [], []
        cluster_dirty = False
        if stage and not stage_keep_existing:
            write_backs += ["stage=?", "stage_rank=?"]
            write_params += [stage, build_db.STAGE_RANK.get(stage, -1)]
        if direction_sent and direction in ("in", "out"):
            write_backs.append("osd_camera=?")
            write_params.append("大门抓拍出" if direction == "out" else "大门抓拍进")
        if color:
            write_backs += ["vehicle_color=?", "vehicle_color_conf=1.0"]
            write_params.append(color)
        if vtype:
            write_backs += ["vehicle_type=?", "vehicle_type_conf=1.0"]
            write_params.append(vtype)
            if vtype != (row["vehicle_type"] or ""):
                cluster_dirty = True
        if plate:
            write_backs += ["plate_final=?", "plate_confidence=1.0", "recognition_source='人工标注'"]
            write_params.append(plate)
            if plate != (row["plate_final"] or ""):
                cluster_dirty = True
        if time_only:
            write_backs += ["capture_time=?", "hour=?", "ocr_status='manual'"]
            write_params += [f"{row['date']} {time_only}", int(time_only[:2])]
        if no_vehicle_manual is not None:
            new_cs = "no_vehicle" if no_vehicle_manual else "vehicle"
            write_backs.append("capture_status=?")
            write_params.append(new_cs)
            if new_cs != (row["capture_status"] or "vehicle"):
                cluster_dirty = True
        if write_backs:
            db.execute(
                f"UPDATE captures SET {', '.join(write_backs)} WHERE id=?",
                [*write_params, capture_id],
            )
            # 同步主车实例颜色/车型，避免实例视图脱节
            if color or vtype:
                vi_sets, vi_params = [], []
                if color:
                    vi_sets += ["vehicle_color=?", "vehicle_color_conf=1.0"]
                    vi_params.append(color)
                if vtype:
                    vi_sets += ["vehicle_type=?", "vehicle_type_conf=1.0"]
                    vi_params.append(vtype)
                db.execute(
                    f"UPDATE vehicle_instances SET {', '.join(vi_sets)} WHERE capture_id=? AND instance_index=0",
                    [*vi_params, capture_id],
                )

        db.execute(
            """INSERT INTO annotation_audit
                 (action, capture_id, details, annotator, created_at)
               VALUES ('label_capture', ?, ?, ?, ?)""",
            (capture_id, json.dumps({"fields": fields}, ensure_ascii=False)[:800],
             annotator, now),
        )
        db.commit()
        reclustered = False
        if cluster_dirty and not payload.get("skip_recluster"):
            build_db.associate_orders(db)
            reclustered = True
        state = _capture_label_state(db, capture_id)
    return jsonify({
        "ok": True, "item": state, "reclustered": reclustered,
        "message": "已保存并写回" + ("，并已即时重聚车辆轨迹" if reclustered else "；改动已实时生效"),
    })


@app.route("/api/label/anchor", methods=["POST"])
def label_anchor_save():
    payload = request.get_json(silent=True) or {}
    park = str(payload.get("park", "")).strip()
    order_id = str(payload.get("order_id", "")).strip()
    kind = str(payload.get("kind", "")).strip()
    anchor_time = str(payload.get("anchor_time", "")).strip()
    annotator = str(payload.get("annotator", "")).strip()[:80]
    note = str(payload.get("note", "")).strip()[:300]
    if not order_id or kind not in LABEL_ANCHOR_KINDS or not annotator:
        return jsonify({"error": "order_id/kind/annotator 必填，kind 非法"}), 400
    try:
        datetime.strptime(anchor_time, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return jsonify({"error": "时刻格式应为 YYYY-MM-DD HH:MM:SS"}), 400
    with closing(get_db()) as db:
        ensure_label_tables(db)
        db.execute(
            """INSERT INTO manual_order_anchors
                 (park, order_id, kind, anchor_time, annotator, note)
               VALUES (?,?,?,?,?,?)""",
            (park, order_id, kind, anchor_time, annotator, note),
        )
        db.commit()
    return jsonify({"ok": True, "message": "锚点已记录；整单状态将按新事件重算"})


@app.route("/api/label/anchor/<int:anchor_id>", methods=["DELETE"])
def label_anchor_delete(anchor_id: int):
    annotator = str((request.get_json(silent=True) or {}).get("annotator", "")).strip()[:80]
    with closing(get_db()) as db:
        ensure_label_tables(db)
        db.execute("DELETE FROM manual_order_anchors WHERE id=?", (anchor_id,))
        db.execute(
            """INSERT INTO annotation_audit (action, details, annotator, created_at)
               VALUES ('label_anchor_delete', ?, ?, datetime('localtime'))""",
            (f"anchor_id={anchor_id}", annotator),
        )
        db.commit()
    return jsonify({"ok": True})


@app.route("/api/label/device", methods=["POST"])
def label_device_save():
    payload = request.get_json(silent=True) or {}
    park = str(payload.get("park", "")).strip()
    device = str(payload.get("device", "")).strip()
    location = str(payload.get("location", "")).strip()
    direction = str(payload.get("direction", "")).strip()
    annotator = str(payload.get("annotator", "")).strip()[:80]
    if not park or not device or location not in LABEL_LOCATIONS or not annotator:
        return jsonify({"error": "park/device/location/annotator 必填，location 非法"}), 400
    if direction and direction not in {"in", "out"}:
        return jsonify({"error": "方向只能是 in/out"}), 400
    with closing(get_db()) as db:
        ensure_label_tables(db)
        db.execute(
            """INSERT INTO manual_device_registry
                 (park, device, location, direction, annotator)
               VALUES (?,?,?,?,?)
               ON CONFLICT(park, device) DO UPDATE SET
                 location=excluded.location, direction=excluded.direction,
                 annotator=excluded.annotator""",
            (park, device, location, direction, annotator),
        )
        db.commit()
    return jsonify({"ok": True})


@app.route("/api/label/queue")
def label_queue():
    """批量作业队列：订单级（推定/无状态/全部/已复核）+ 照片级（时间/车牌/
    属性/方向等按缺陷挑照片）。照片级返回 level='photo'，订单级 level='order'。

    复核标记 = manual_order_anchors.kind='reviewed'；queue=reviewed 反向只看已复核。
    """
    queue_type = request.args.get("type", "assumed").strip()
    park = park_param()
    limit = min(500, positive_int(request.args.get("limit", "200"), 200))
    offset = positive_int(request.args.get("offset", "0"), 0)
    with closing(get_db()) as db:
        ensure_label_tables(db)
        if queue_type in PHOTO_QUEUE_TYPES:
            items, total = _photo_queue_items(db, queue_type, park, limit, offset)
            return jsonify({"level": "photo", "total": total, "items": items})
        ids = [r[0] for r in db.execute(
            """SELECT DISTINCT order_id FROM captures
               WHERE order_id!='' AND order_id!='未关联图片'""").fetchall()]
        events = fetch_progress_events(db, ids)
        reviewed = {(r["park"], r["order_id"]) for r in db.execute(
            """SELECT park, order_id FROM manual_order_anchors
               WHERE kind='reviewed'""").fetchall()}
        anchors_by_order = {}
        for r in db.execute(
            """SELECT park, order_id, kind, anchor_time, annotator, note, id
               FROM manual_order_anchors ORDER BY anchor_time""").fetchall():
            anchors_by_order.setdefault((r["park"], r["order_id"]), []).append(dict(r))
        items = []
        for (opark, oid), ev in events.items():
            if park and opark != park:
                continue
            info = compute_progress_status(ev, th=flow_thresholds(db, opark))
            is_reviewed = (opark, oid) in reviewed
            if queue_type == "reviewed":
                if not is_reviewed:
                    continue
            elif is_reviewed:
                continue
            reason = ""
            if info["progress_assumed"]:
                reason = "推定:" + info["progress_status"]
            elif not info["progress_status"]:
                reason = "无有效事件"
            elif queue_type == "all":
                reason = info["progress_status"]
            if queue_type == "assumed" and not info["progress_assumed"]:
                continue
            if queue_type == "empty" and info["progress_status"]:
                continue
            summary = order_summary(db, oid, opark)
            if queue_type == "no_plate_order":
                if summary["plate"]:
                    continue
                reason = "无车牌（无法跨单自动合并）"
            if queue_type not in {"all", "reviewed", "no_plate_order"} and not reason:
                continue
            items.append({
                "park": opark, "order_id": oid, "reason": reason,
                "progress_status": info["progress_status"],
                "progress_assumed": info["progress_assumed"],
                "progress_note": info["progress_note"],
                "last_event_time": info["last_event_time"],
                "plate": summary["plate"], "reviewed": is_reviewed,
                "anchors": anchors_by_order.get((opark, oid), []),
                "capture_count": len(ev),
            })
        items.sort(key=lambda x: x["last_event_time"], reverse=True)
        total = len(items)
        items = items[offset:offset + limit]
    return jsonify({"level": "order", "total": total, "items": items})


@app.route("/api/label/order")
def label_order_detail():
    """标注工作台的单订单视图：轨迹 + 逐张人工字段 + 锚点。"""
    order_id = request.args.get("order_id", "").strip()
    park = request.args.get("park", "").strip()
    if not order_id:
        return jsonify({"error": "缺少订单号"}), 400
    with closing(get_db()) as db:
        ensure_label_tables(db)
        parks = [r[0] for r in db.execute(
            "SELECT DISTINCT coalesce(park,'') FROM captures WHERE order_id=?",
            (order_id,)).fetchall()]
        if not parks:
            return jsonify({"error": "订单不存在"}), 404
        if not park:
            park = parks[0]
        park_clause, park_params = park_where(park)
        focus_cid = positive_int(request.args.get("capture_id", ""))
        if order_id == "未关联图片" and focus_cid:
            # 未关联图片桶可能含数百张散图：仅返回当前抓拍及前后各 20 张，避免卡顿
            rows = db.execute(
                f"""SELECT {CAPTURE_FIELDS} FROM captures
                    WHERE order_id=?{(' AND ' + park_clause) if park_clause else ''}
                      AND id BETWEEN ? AND ?
                    {TRACK_ORDER} LIMIT 45""",
                [order_id, *park_params, max(1, focus_cid - 200), focus_cid + 200],
            ).fetchall()
            if not any(int(r["id"]) == focus_cid for r in rows):
                rows = db.execute(
                    f"SELECT {CAPTURE_FIELDS} FROM captures WHERE id=?", (focus_cid,)
                ).fetchall()
        else:
            rows = db.execute(
                f"""SELECT {CAPTURE_FIELDS} FROM captures
                    WHERE order_id=?{(' AND ' + park_clause) if park_clause else ''}
                    {TRACK_ORDER}""",
                [order_id, *park_params],
            ).fetchall()
        items = annotate_order_plates([dict(r) for r in rows], db)
        _enrich_items_with_annotations_and_status(db, items)
        overrides = fetch_status_overrides(db, [it["id"] for it in items])
        annotations = {}
        if items:
            all_ids = [it["id"] for it in items]
            placeholders = ",".join("?" * len(all_ids))
            for r in db.execute(
                f"""SELECT capture_id, corrected_status, corrected_stage,
                           corrected_direction, corrected_color, corrected_type,
                           corrected_time, no_vehicle_manual, corrected_plate,
                           usability, notes, annotator
                    FROM capture_annotations WHERE capture_id IN ({placeholders})""",
                all_ids,
            ).fetchall():
                annotations[r["capture_id"]] = dict(r)
        anchors = [dict(r) for r in db.execute(
            """SELECT id, kind, anchor_time, annotator, note
               FROM manual_order_anchors WHERE park=? AND order_id=?
               ORDER BY anchor_time""", (park, order_id)).fetchall()]
        devices = [dict(r) for r in db.execute(
            "SELECT device, location, direction FROM manual_device_registry WHERE park=?",
            (park,)).fetchall()]
        th = flow_thresholds(db, park)
        events = fetch_progress_events(db, [order_id]).get((park, order_id), [])
    data = {"order_id": order_id, "park": park, "parks": parks,
            "items": items, "annotations": annotations,
            "anchors": anchors, "devices": devices,
            "flow_thresholds": {k: round(v, 1) for k, v in th.items()}}
    data.update(compute_progress_status(events, th=th))
    return jsonify(data)


@app.route("/api/label/records")
def label_records():
    """全部人工标注记录（照片修正/订单锚点/框选/机位字典，最新在前）。"""
    annotator = request.args.get("annotator", "").strip()
    limit = min(1000, positive_int(request.args.get("limit", "300"), 300))
    offset = positive_int(request.args.get("offset", "0"), 0)
    with closing(get_db()) as db:
        ensure_label_tables(db)
        cond, params = [], []
        if annotator:
            cond.append("annotator=?")
            params.append(annotator)
        where = (" WHERE " + " AND ".join(cond)) if cond else ""
        cap_rows = db.execute(
            f"""SELECT ca.capture_id, ca.usability, ca.corrected_plate,
                       ca.corrected_color, ca.corrected_type, ca.corrected_status,
                       ca.corrected_stage, ca.corrected_direction, ca.corrected_time,
                       ca.no_vehicle_manual, ca.notes, ca.annotator, ca.updated_at,
                       c.order_id, coalesce(c.park,'') AS park,
                       c.capture_time AS auto_time, c.stage AS auto_stage
                FROM capture_annotations ca
                LEFT JOIN captures c ON c.id=ca.capture_id
                {where} ORDER BY ca.updated_at DESC LIMIT ? OFFSET ?""",
            [*params, limit, offset],
        ).fetchall()
        cap_total = db.execute(
            f"SELECT COUNT(*) FROM capture_annotations ca {where}", params).fetchone()[0]
        anchor_rows = db.execute(
            f"""SELECT id, park, order_id, kind, anchor_time, annotator, note, created_at
                FROM manual_order_anchors {where}
                ORDER BY created_at DESC LIMIT {max(limit, 200)}""", params).fetchall()
        box_rows = db.execute(
            f"""SELECT b.capture_id, b.box, b.source, b.edited_at,
                       c.order_id, coalesce(c.park,'') AS park
                FROM manual_box_edits b
                LEFT JOIN captures c ON c.id=b.capture_id
                ORDER BY b.edited_at DESC LIMIT {max(limit, 200)}""",
        ).fetchall()
        device_rows = db.execute(
            f"""SELECT park, device, location, direction, annotator, created_at
                FROM manual_device_registry {where}
                ORDER BY created_at DESC LIMIT {max(limit, 200)}""", params).fetchall()
    return jsonify({
        "capture_records": [dict(r) for r in cap_rows], "capture_total": cap_total,
        "anchors": [dict(r) for r in anchor_rows],
        "box_edits": [dict(r) for r in box_rows],
        "devices": [dict(r) for r in device_rows],
    })


@app.route("/api/label/records.csv")
def label_records_csv():
    """人工标注记录导出（CSV，四类合并，kind 列区分）。"""
    annotator = request.args.get("annotator", "").strip()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["类型", "对象", "园区", "订单号", "内容", "标注人", "时间"])
    with closing(get_db()) as db:
        ensure_label_tables(db)
        cond = " WHERE annotator=?" if annotator else ""
        cparams = [annotator] if annotator else []
        for r in db.execute(
            f"""SELECT ca.*, c.order_id, coalesce(c.park,'') AS park
                FROM capture_annotations ca
                LEFT JOIN captures c ON c.id=ca.capture_id
                {cond} ORDER BY ca.updated_at DESC""", cparams).fetchall():
            content = {}
            for key in ("usability", "corrected_plate", "corrected_color", "corrected_type",
                        "corrected_status", "corrected_stage", "corrected_direction",
                        "corrected_time"):
                if r[key]:
                    content[key] = r[key]
            if r["no_vehicle_manual"]:
                content["no_vehicle_manual"] = "误检"
            if r["notes"]:
                content["notes"] = r["notes"]
            writer.writerow(["照片标注", f"#{r['capture_id']}", r["park"], r["order_id"] or "",
                             json.dumps(content, ensure_ascii=False), r["annotator"], r["updated_at"]])
        for r in db.execute(
            f"""SELECT park, order_id, kind, anchor_time, note, annotator, created_at
                FROM manual_order_anchors {cond} ORDER BY created_at DESC""", cparams).fetchall():
            writer.writerow(["订单锚点", r["kind"], r["park"], r["order_id"],
                             r["anchor_time"] + (f"（{r['note']}）" if r["note"] else ""),
                             r["annotator"], r["created_at"]])
        for r in db.execute(
            f"""SELECT b.capture_id, b.box, b.edited_at, c.order_id,
                       coalesce(c.park,'') AS park
                FROM manual_box_edits b
                LEFT JOIN captures c ON c.id=b.capture_id
                ORDER BY b.edited_at DESC""").fetchall():
            writer.writerow(["位置框选", f"#{r['capture_id']}", r["park"], r["order_id"] or "",
                             str(r["box"]), "", r["edited_at"]])
        for r in db.execute(
            f"""SELECT park, device, location, direction, annotator, created_at
                FROM manual_device_registry {cond} ORDER BY created_at DESC""", cparams).fetchall():
            writer.writerow(["机位字典", r["device"], r["park"], "",
                             f"{r['location']}" + (f"（{r['direction']}）" if r["direction"] else ""),
                             r["annotator"], r["created_at"]])
    return Response(
        output.getvalue().encode("utf-8-sig"),  # BOM 便于 Excel 直开
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=label_records.csv"})


# ---------------------------------------------------------------------------
# 训练数据导出与 FastReID 微调闭环（统一标注工作台「训练与微调」标签页）
# ---------------------------------------------------------------------------

_TRAINING_LOCK = threading.Lock()
_TRAINING_JOB: dict[str, object] = {
    "status": "idle",        # idle | running | done | error
    "mode": "",
    "started_at": "",
    "finished_at": "",
    "returncode": None,
    "logs": [],
}


def _reid_python_executable() -> str:
    """优先寻找带 torch/FastReID 的 .venv-reid 解释器，找不到则回退当前 sys.executable。"""
    root = APP_DIR.parent
    for cand in (root / ".venv-reid" / "Scripts" / "python.exe",
                 root / ".venv-reid" / "bin" / "python"):
        if cand.is_file():
            return str(cand)
    return sys.executable


@app.route("/api/label/recluster", methods=["POST"])
def label_recluster():
    """手动触发一次全库车辆重聚（立即按最新人工标注/车牌/配对约束刷新 vehicle_id）。"""
    with closing(get_db()) as db:
        ensure_label_tables(db)
        stats = build_db.associate_orders(db)
    return jsonify({"ok": True, "stats": stats})


@app.route("/api/training/summary")
def training_summary():
    """返回各类训练素材就绪度、当前激活 ReID 模型、最近微调报告与后台任务状态。"""
    import finetune_reid

    with closing(get_db()) as db:
        data = finetune_reid.summarize_training_readiness(db)
    with _TRAINING_LOCK:
        data["job"] = {
            "status": _TRAINING_JOB["status"],
            "mode": _TRAINING_JOB["mode"],
            "started_at": _TRAINING_JOB["started_at"],
            "finished_at": _TRAINING_JOB["finished_at"],
            "returncode": _TRAINING_JOB["returncode"],
            "logs": list(_TRAINING_JOB["logs"][-40:]),
        }
    return jsonify(data)


@app.route("/api/training/export", methods=["POST"])
def training_export():
    """将当前人工标注表导出为标准训练数据集（reid / detection / attr / lpr / all）。"""
    payload = request.get_json(silent=True) or {}
    kind = str(payload.get("kind", "all")).strip()
    if kind not in {"all", "reid", "detection", "attr", "lpr"}:
        return jsonify({"error": f"未知数据集类型: {kind}"}), 400
    manual_only = bool(payload.get("manual_only", False))
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = APP_DIR.parent / "datasets" / f"export_{kind}_{tag}"
    with closing(get_db()) as db:
        summary = build_db.export_training_datasets(
            db, DB_PATH, out_dir, kind=kind, include_verified_plates=not manual_only
        )
    return jsonify({"ok": True, "summary": summary})


@app.route("/api/training/finetune", methods=["POST"])
def training_finetune_start():
    """在后台子进程中启动 FastReID 微调/留出评估（不阻塞 Flask，也不与主进程争夺显存）。"""
    payload = request.get_json(silent=True) or {}
    eval_only = bool(payload.get("eval_only", False))
    manual_only = bool(payload.get("manual_only", False))
    reembed = bool(payload.get("reembed", False))
    force_activate = bool(payload.get("force_activate", False))
    epochs = max(1, min(60, positive_int(str(payload.get("epochs", "10")), 10)))

    with _TRAINING_LOCK:
        if _TRAINING_JOB["status"] == "running":
            return jsonify({"error": "已有微调/评估任务正在运行，请等待完成"}), 409
        _TRAINING_JOB.update({
            "status": "running",
            "mode": "eval_only" if eval_only else "finetune",
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "finished_at": "",
            "returncode": None,
            "logs": ["任务已启动，正在初始化 PyTorch / FastReID..."],
        })

    cmd = [
        _reid_python_executable(),
        str(APP_DIR / "finetune_reid.py"),
        "--db", str(DB_PATH),
        "--epochs", str(epochs),
    ]
    if eval_only:
        cmd.append("--eval-only")
    if manual_only:
        cmd.append("--manual-only")
    if reembed:
        cmd.append("--reembed")
    if force_activate:
        cmd.append("--force-activate")

    def _runner():
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(APP_DIR.parent),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                text = line.rstrip()
                if not text:
                    continue
                with _TRAINING_LOCK:
                    logs = _TRAINING_JOB["logs"]
                    logs.append(text)
                    if len(logs) > 200:
                        del logs[:-200]
            rc = proc.wait()
            with _TRAINING_LOCK:
                _TRAINING_JOB["returncode"] = rc
                _TRAINING_JOB["finished_at"] = datetime.now().isoformat(timespec="seconds")
                _TRAINING_JOB["status"] = "done" if rc == 0 else "error"
        except Exception as exc:
            with _TRAINING_LOCK:
                _TRAINING_JOB["logs"].append(f"[ERROR] {exc}")
                _TRAINING_JOB["returncode"] = -1
                _TRAINING_JOB["finished_at"] = datetime.now().isoformat(timespec="seconds")
                _TRAINING_JOB["status"] = "error"

    threading.Thread(target=_runner, daemon=True).start()
    return jsonify({"ok": True, "mode": _TRAINING_JOB["mode"], "command": " ".join(cmd)})


@app.route("/api/training/rollback", methods=["POST"])
def training_rollback():
    """回退到基线预训练 FastReID 权重（删除 active_reid.json 指针，保留权重文件备查）。"""
    import finetune_reid

    removed = False
    if finetune_reid.ACTIVE_META_PATH.is_file():
        finetune_reid.ACTIVE_META_PATH.unlink()
        removed = True
    return jsonify({"ok": True, "rolled_back": removed,
                    "message": "已回退至基线权重 veri_sbs_R50-ibn.pth" if removed else "当前已是基线权重"})


# ---------------------------------------------------------------------------
# 对外开放接口（/api/open/ 前缀，只读，供第三方系统对接）
#
# 与内部页面接口（无鉴权、裸数组）刻意分开：
#   - 统一响应包装：列表 {"code":0,"message":"ok","total":N,"page":p,"page_size":s,"items":[...]}，
#     单对象 {"code":0,"message":"ok","data":{...}}，错误 {"code":<HTTP状态码>,"message":"..."}；
#   - 日期过滤：date（单日）、date_from/date_to（区间，闭区间）三种参数可单独或组合使用；
#   - 分页：page 从 1 开始，page_size 默认 50、上限 500；
#   - 鉴权：请求头 X-API-Token（图片类接口也支持 ?token= 查询参数，便于嵌入 <img>），
#     token 由环境变量 OPEN_API_TOKEN 配置；未配置时整组接口直接停用（fail closed）。
# ---------------------------------------------------------------------------

OPEN_API_TOKEN = os.environ.get("OPEN_API_TOKEN", "")


def _open_ok(payload: dict):
    body = {"code": 0, "message": "ok"}
    body.update(payload)
    return jsonify(body)


def _open_error(status: int, message: str):
    return jsonify({"code": status, "message": message}), status


def open_api(func):
    """token 校验装饰器；只挂载在 /api/open/ 路由上，不影响内部页面接口。"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not OPEN_API_TOKEN:
            return _open_error(503, "开放接口未启用：服务端未配置 OPEN_API_TOKEN 环境变量")
        provided = request.headers.get("X-API-Token", "") or request.args.get("token", "")
        if not hmac.compare_digest(provided.encode("utf-8"), OPEN_API_TOKEN.encode("utf-8")):
            return _open_error(401, "token 无效或缺失（请求头 X-API-Token）")
        return func(*args, **kwargs)
    return wrapper


def open_date_filters(prefix: str = ""):
    """date / date_from / date_to 查询参数 → SQL 条件；日期非法时返回错误信息。"""
    column = f"{prefix}.date" if prefix else "date"
    where, parameters = [], []
    for name in ("date", "date_from", "date_to"):
        value = request.args.get(name, "").strip()
        if not value:
            continue
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            return [], [], f"日期参数 {name} 格式错误，应为 YYYY-MM-DD：{value}"
        if name == "date":
            where.append(f"{column}=?")
            parameters.append(value)
        elif name == "date_from":
            where.append(f"{column}>=?")
            parameters.append(value)
        else:
            where.append(f"{column}<=?")
            parameters.append(value)
    return where, parameters, None


def open_pagination(default_size: int = 50, max_size: int = 500):
    page = max(1, positive_int(request.args.get("page", "1"), 1))
    page_size = min(max_size, max(1, positive_int(request.args.get("page_size", str(default_size)), default_size)))
    return page, page_size, (page - 1) * page_size


def open_park_filter() -> tuple[str, list]:
    """可选 park 查询参数 → SQL 条件；空=全部园区。"""
    return park_where(request.args.get("park", "").strip())


@app.route("/api/open/ping")
@open_api
def open_ping():
    """连通性与 token 自检；对接方接入前先用它验证 token 是否有效。"""
    return _open_ok({"service": "car-trace",
                     "time": datetime.now().isoformat(timespec="seconds")})


@app.route("/api/open/parks")
@open_api
def open_parks():
    """园区清单：对接方做园区筛选下拉或分园区同步时使用。

    park 为空字符串表示未标注园区（老库数据）。车辆身份（vehicle_id）按
    园区隔离，跨园区查询同一车牌会得到相互独立的轨迹段。
    """
    with closing(get_db()) as db:
        rows = db.execute(
            """SELECT coalesce(park,'') AS park, COUNT(*) AS capture_count,
                      COUNT(DISTINCT CASE WHEN coalesce(order_id,'')!='' THEN
                           coalesce(park,'') || '|' || order_id END) AS order_count,
                      COUNT(DISTINCT vehicle_id) AS vehicle_count,
                      MIN(date) AS first_date, MAX(date) AS last_date
               FROM captures WHERE """ + QUARANTINE_EXCLUDE +
            """ GROUP BY coalesce(park,'') ORDER BY capture_count DESC, park"""
        ).fetchall()
    return _open_ok({"items": [dict(row) for row in rows]})


@app.route("/api/open/dates")
@open_api
def open_dates():
    """有数据的日期清单及每日抓拍/订单数，供对接方做日期下拉或同步计划。"""
    park_clause, park_params = open_park_filter()
    with closing(get_db()) as db:
        rows = db.execute(
            f"""SELECT date, COUNT(*) AS capture_count,
                      COUNT(DISTINCT coalesce(park,'') || '|' || order_id) AS order_count
               FROM captures WHERE date!='' AND {QUARANTINE_EXCLUDE}
               {('AND ' + park_clause) if park_clause else ''}
               GROUP BY date ORDER BY date""",
            park_params,
        ).fetchall()
    return _open_ok({"items": [dict(row) for row in rows]})


@app.route("/api/open/orders")
@open_api
def open_orders():
    """订单列表（对外）：订单号在园区内聚合，跨日期只出一行；
    date/date_from/date_to/park 过滤。"""
    where, parameters, error = open_date_filters("c")
    if error:
        return _open_error(400, error)
    where.append(QUARANTINE_EXCLUDE_C)
    park_clause, park_params = open_park_filter()
    if park_clause:
        where.append("coalesce(c.park,'')=?")
        parameters.extend(park_params)
    order_like = request.args.get("order_id", "").strip()
    if order_like:
        where.append("c.order_id LIKE ?")
        parameters.append(f"%{order_like}%")
    stage = request.args.get("stage", "").strip()
    if stage:
        where.append("c.stage=?")
        parameters.append(stage)
    where_sql = " AND ".join(where) if where else "1=1"
    page, page_size, offset = open_pagination()
    with closing(get_db()) as db:
        total = db.execute(
            f"""SELECT COUNT(*) FROM (
                  SELECT DISTINCT coalesce(c.park,''), c.order_id
                  FROM captures c WHERE {where_sql})""",
            parameters,
        ).fetchone()[0]
        rows = db.execute(
            f"""SELECT coalesce(c.park,'') AS park, c.order_id, COUNT(*) AS capture_count,
                       COUNT(DISTINCT c.date) AS date_span,
                       GROUP_CONCAT(DISTINCT c.date) AS dates,
                       MIN(c.capture_time) AS first_seen, MAX(c.capture_time) AS last_seen,
                       SUM(CASE WHEN coalesce(c.vehicle_crop_path,'')!='' THEN 1 ELSE 0 END) AS cropped,
                       SUM(CASE WHEN c.capture_status='no_vehicle' THEN 1 ELSE 0 END) AS no_vehicle,
                       MAX(c.vehicle_color) AS vehicle_color, MAX(c.vehicle_type) AS vehicle_type,
                       MIN(CASE WHEN coalesce(c.vehicle_crop_path,'')!='' THEN c.id END) AS rep_id,
                       MAX(oa.vehicle_color_conf) AS attr_color_conf,
                       MAX(oa.vehicle_type_conf) AS attr_type_conf
                FROM captures c LEFT JOIN order_attributes oa
                  ON oa.order_id=c.order_id AND coalesce(oa.park,'')=coalesce(c.park,'')
                WHERE {where_sql}
                GROUP BY coalesce(c.park,''), c.order_id
                ORDER BY c.order_id
                LIMIT ? OFFSET ?""",
            [*parameters, page_size, offset],
        ).fetchall()
        progress_events = fetch_progress_events(db, [row["order_id"] for row in rows])
        items = []
        for row in rows:
            item = dict(row)
            attrs = db.execute(
                """SELECT vehicle_color, vehicle_color_conf, vehicle_type, vehicle_type_conf
                   FROM order_attributes WHERE order_id=? AND coalesce(park,'')=?""",
                (row["order_id"], row["park"]),
            ).fetchone()
            if attrs:
                item["vehicle_color"] = attrs["vehicle_color"] or item["vehicle_color"]
                item["vehicle_type"] = attrs["vehicle_type"] or item["vehicle_type"]
                item["attr_conf"] = {"color": attrs["vehicle_color_conf"],
                                     "type": attrs["vehicle_type_conf"]}
            item.update(order_summary(db, item["order_id"], item["park"]))
            item.update(compute_progress_status(
                progress_events.get((item["park"], item["order_id"]), []),
                th=flow_thresholds(db, item["park"])))
            items.append(item)
    return _open_ok({"total": total, "page": page, "page_size": page_size, "items": items})


@app.route("/api/open/order/<order_id>")
@open_api
def open_order_detail(order_id: str):
    """单个订单完整轨迹（对外）：跨日期聚合，按时间+阶段排序。

    订单号在园区内唯一：不带 park 参数且订单号只在单一园区时直接返回；
    撞号时返回 400 并列出园区，需带 park 参数重试。
    """
    park = request.args.get("park", "").strip()
    with closing(get_db()) as db:
        parks = [row[0] for row in db.execute(
            "SELECT DISTINCT coalesce(park,'') FROM captures WHERE order_id=?"
            " AND " + QUARANTINE_EXCLUDE,
            (order_id,))]
        if not parks:
            return _open_error(404, "订单不存在")
        if not park and len(parks) > 1:
            return _open_error(400, f"订单号 {order_id} 在多个园区存在，请指定 park 参数；"
                                    f"可选值：{'、'.join(parks)}")
        if park and park not in parks:
            return _open_error(404, f"订单不存在（园区 {park}）")
        park_clause, park_params = park_where(park)
        rows = db.execute(
            f"""SELECT {CAPTURE_FIELDS} FROM captures
                WHERE order_id=?{( ' AND ' + park_clause) if park_clause else ''}
                {TRACK_ORDER}""",
            [order_id, *park_params],
        ).fetchall()
        attrs = db.execute(
            """SELECT * FROM order_attributes WHERE order_id=? AND coalesce(park,'')=?""",
            (order_id, park if park else parks[0]),
        ).fetchone()
        summary = order_summary(db, order_id, park if park else parks[0])
        target_park = park if park else parks[0]
        th = flow_thresholds(db, target_park)
        items = [dict(row) for row in rows]
        _enrich_items_with_annotations_and_status(db, items)
        events = fetch_progress_events(db, [order_id]).get((target_park, order_id), [])
    data = {"order_id": order_id, "park": target_park,
            "order_time": summary["order_time"], "plate": summary["plate"],
            "attributes": dict(attrs) if attrs else None,
            "items": items}
    data.update(compute_progress_status(events, th=th))
    return _open_ok({"data": data})


@app.route("/api/open/vehicles")
@open_api
def open_vehicles():
    """车辆列表（对外）：vehicle_id 聚合（按园区隔离），代表图取质量分最高的一帧；
    date/date_from/date_to/park 过滤。"""
    where, parameters, error = open_date_filters()
    if error:
        return _open_error(400, error)
    park_clause, park_params = open_park_filter()
    if park_clause:
        where.append(park_clause)
        parameters.extend(park_params)
    where.append("vehicle_id IS NOT NULL")
    where_sql = " AND ".join(where)
    page, page_size, offset = open_pagination()
    with closing(get_db()) as db:
        total = db.execute(
            f"SELECT COUNT(DISTINCT vehicle_id) FROM captures WHERE {where_sql}",
            parameters,
        ).fetchone()[0]
        rows = db.execute(
            f"""WITH filtered AS (SELECT * FROM captures WHERE {where_sql}), ranked AS (
                  SELECT id, vehicle_id, ROW_NUMBER() OVER (
                    PARTITION BY vehicle_id
                    ORDER BY coalesce(quality_score,0) DESC, coalesce(plate_confidence,0) DESC, id
                  ) AS rank_no
                  FROM filtered
                )
                SELECT f.vehicle_id, r.id AS rep_id, COUNT(*) AS capture_count,
                       MIN(coalesce(f.park,'')) AS park,
                       GROUP_CONCAT(DISTINCT f.order_id) AS order_ids,
                       (SELECT c2.plate_final FROM captures c2
                        WHERE c2.vehicle_id=f.vehicle_id AND coalesce(c2.plate_final,'')!=''
                        GROUP BY c2.plate_final ORDER BY COUNT(*) DESC, c2.plate_final LIMIT 1) AS plate,
                       MAX(coalesce(f.plate_confidence,0)) AS plate_confidence,
                       MAX(f.vehicle_color) AS color, MAX(f.vehicle_type) AS vehicle_type,
                       COUNT(DISTINCT f.camera_key) AS camera_count,
                       MIN(f.capture_time) AS first_seen, MAX(f.capture_time) AS last_seen
                FROM filtered f
                JOIN ranked r ON r.vehicle_id=f.vehicle_id AND r.rank_no=1
                GROUP BY f.vehicle_id, r.id
                ORDER BY capture_count DESC, first_seen
                LIMIT ? OFFSET ?""",
            [*parameters, page_size, offset],
        ).fetchall()
    return _open_ok({"total": total, "page": page, "page_size": page_size,
                     "items": [dict(row) for row in rows]})


@app.route("/api/open/vehicle/<int:vehicle_id>")
@open_api
def open_vehicle_detail(vehicle_id: int):
    """单车完整轨迹（对外）：按时间+阶段排序。"""
    with closing(get_db()) as db:
        rows = db.execute(
            f"SELECT {CAPTURE_FIELDS} FROM captures WHERE vehicle_id=? {TRACK_ORDER}",
            (vehicle_id,),
        ).fetchall()
    if not rows:
        return _open_error(404, "车辆不存在")
    return _open_ok({"data": {"vehicle_id": vehicle_id,
                              "items": [dict(row) for row in rows]}})


@app.route("/api/open/yard")
@open_api
def open_yard():
    """在园车辆（对外）：近期有有效抓拍、且进度状态未到"大门出"的订单。

    供在园状态看板轮询：先取 active_hours 小时内出现过有效抓拍的订单
    （默认 24，可用参数调大以覆盖在园多日的车），再对这些订单取**完整**
    事件流算状态——否则窗口外的出磅照片缺失会把在卸车误判成等待入磅。
    照片经每 30 分钟定时流水线入库，状态时效以此为上限。
    """
    park_clause, park_params = open_park_filter()
    active_hours = min(24 * 30, positive_int(request.args.get("active_hours", "24"), 24))
    cutoff = (datetime.now() - timedelta(hours=active_hours)).strftime("%Y-%m-%d %H:%M:%S")
    where = ["capture_time>=?", PROGRESS_EVENT_WHERE, QUARANTINE_EXCLUDE]
    parameters = [cutoff]
    if park_clause:
        where.append(park_clause)
        parameters.extend(park_params)
    page, page_size, offset = open_pagination()
    with closing(get_db()) as db:
        recent_pairs = {(row["park"], row["order_id"]) for row in db.execute(
            f"""SELECT DISTINCT coalesce(park,'') AS park, order_id
                FROM captures WHERE {' AND '.join(where)}""",
            parameters,
        ).fetchall()}
        progress_events = {key: events
                           for key, events in fetch_progress_events(
                               db, [order_id for _, order_id in recent_pairs]).items()
                           if key in recent_pairs}
        enriched = []
        for (park, order_id), events in progress_events.items():
            info = compute_progress_status(events, th=flow_thresholds(db, park))
            if info["progress_status"] == PROGRESS_GATE_OUT:
                continue  # 已离场不算在园（含静默推定离场）
            enriched.append((info["last_event_time"], park, order_id, events, info))
        enriched.sort(key=lambda entry: entry[0], reverse=True)
        total = len(enriched)
        items = []
        for _last_time, park, order_id, events, info in enriched[offset:offset + page_size]:
            item = {"park": park, "order_id": order_id,
                    "capture_count": len(events), **info}
            item.update(order_summary(db, order_id, park))
            items.append(item)
    return _open_ok({"total": total, "page": page, "page_size": page_size, "items": items})


@app.route("/api/open/captures")
@open_api
def open_captures():
    """抓拍明细（对外）：日期区间 + 订单号（精确）+ 车牌片段 + 车型 + 时段，任意组合。"""
    where, parameters, error = open_date_filters()
    if error:
        return _open_error(400, error)
    where.append(QUARANTINE_EXCLUDE)
    order_id = request.args.get("order_id", "").strip()
    if order_id:
        where.append("order_id=?")
        parameters.append(order_id)
    park_clause, park_params = open_park_filter()
    if park_clause:
        where.append(park_clause)
        parameters.extend(park_params)
    plate = normalize_plate(request.args.get("plate", ""))
    if plate:
        where.append("(coalesce(plate_final,'')!='' "
                     "OR coalesce(lpr_plate,'')!='' "
                     "OR coalesce(osd_plate,'')!='')")
    vehicle_type = request.args.get("vehicle_type", "").strip()
    if vehicle_type:
        where.append("vehicle_type=?")
        parameters.append(vehicle_type)
    start_hour = request.args.get("start_hour", "").strip()
    if start_hour != "":
        where.append("hour>=?")
        parameters.append(positive_int(start_hour))
    end_hour = request.args.get("end_hour", "").strip()
    if end_hour != "":
        where.append("hour<=?")
        parameters.append(positive_int(end_hour, 23))
    where_sql = " AND ".join(where) if where else "1=1"
    page, page_size, offset = open_pagination()
    with closing(get_db()) as db:
        if plate:
            all_rows = db.execute(
                f"""SELECT {CAPTURE_FIELDS} FROM captures WHERE {where_sql}
                    ORDER BY date, capture_time, id""",
                parameters,
            ).fetchall()
            matched = [r for r in all_rows if _row_matches_plate(r, plate)]
            total = len(matched)
            rows = matched[offset:offset + page_size]
        else:
            total = db.execute(
                f"SELECT COUNT(*) FROM captures WHERE {where_sql}", parameters
            ).fetchone()[0]
            rows = db.execute(
                f"""SELECT {CAPTURE_FIELDS} FROM captures WHERE {where_sql}
                    ORDER BY date, capture_time, id LIMIT ? OFFSET ?""",
                [*parameters, page_size, offset],
            ).fetchall()
    return _open_ok({"total": total, "page": page, "page_size": page_size,
                     "items": [dict(row) for row in rows]})


@app.route("/api/open/crop/<int:capture_id>")
@open_api
def open_crop(capture_id: int):
    """车辆裁剪图（对外）。支持 ?token= 查询参数鉴权，便于第三方系统直接嵌入 <img> 标签。"""
    with closing(get_db()) as db:
        row = db.execute(
            "SELECT vehicle_crop_path FROM captures WHERE id=?", (capture_id,)
        ).fetchone()
    if not row or not row["vehicle_crop_path"]:
        return _open_error(404, "该抓拍尚未生成车辆裁剪")
    path = resolve_capture_path(row["vehicle_crop_path"])
    if not path.is_file():
        return _open_error(404, "车辆裁剪文件不存在")
    return send_file(path, conditional=True, max_age=3600)


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"),
            port=int(os.environ.get("PORT", "5000")),
            debug=os.environ.get("FLASK_DEBUG") == "1")
