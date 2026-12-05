# -*- coding: utf-8 -*-
"""
B52 MD5 Predictor API v5 (BMA + Kiểm định) — Chạy trên Render
Endpoints:
  - GET       /             : thông tin API & danh sách endpoint
  - GET       /api/history  : lấy lịch sử phiên từ API gốc
  - GET/POST  /api/md5      : dự đoán phiên kế tiếp (thuật toán v5)
  - GET/POST  /api/thongke  : thống kê đúng / sai & danh sách phiên
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from flask import Flask, Response, jsonify, request

from thuattoanv2 import (
    MoHinh,
    T,
    X,
    chuan_hoa,
    doc_phien,
    parse_chuoi,
)

# ═══════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════
UPSTREAM_URL = os.environ.get(
    "B52_MD5_UPSTREAM",
    os.environ.get(
        "TX_UPSTREAM",
        "https://julian-obtain-deleted-chair.trycloudflare.com/b52/his/md5",
    ),
)
BEARER_TOKEN = os.environ.get("BEARER_TOKEN", "").strip()
TARGET_SESSIONS = max(20, min(int(os.environ.get("TX_TARGET_SESSIONS", "400")), 2000))
CACHE_TTL = float(os.environ.get("TX_CACHE_TTL", "5"))
HTTP_TIMEOUT = float(os.environ.get("TX_HTTP_TIMEOUT", "20"))
HTTP_RETRIES = int(os.environ.get("TX_HTTP_RETRIES", "2"))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

# ═══════════════════════════════════════════════════════
# LOGGING & APP
# ═══════════════════════════════════════════════════════
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("b52-md5-v5")

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False


@app.after_request
def add_cors_and_headers(resp: Response) -> Response:
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Cache-Control"] = "no-transform, no-cache"
    return resp


@app.route("/<path:_>", methods=["OPTIONS"])
def cors_preflight(_: Any = None):
    return ("", 204)


@app.errorhandler(404)
def handle_404(_: Exception):
    return _json_response(
        {
            "success": False,
            "error": "Not Found",
            "endpoints": ["/", "/api/history", "/api/md5", "/api/thongke"],
        },
        status=404,
    )


@app.errorhandler(Exception)
def handle_error(e: Exception):
    code = getattr(e, "code", 500)
    if not isinstance(code, int):
        code = 500
    log.exception("Unhandled error: %s", e)
    return _json_response({"success": False, "error": str(e), "code": code}, status=code)


def _json_response(data: Any, status: int = 200) -> Response:
    return Response(
        json.dumps(data, ensure_ascii=False, indent=2),
        status=status,
        mimetype="application/json; charset=utf-8",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-transform, no-cache",
        },
    )


# ═══════════════════════════════════════════════════════
# PARSE & FETCH UPSTREAM
# ═══════════════════════════════════════════════════════
_cache: Dict[str, Any] = {"rows": None, "ts": 0.0}

PHIEN_KEYS = ("phien", "session", "sessionId", "session_id", "id", "round", "ky", "issue", "stt")
DICE_ARR_KEYS = ("xuc_xac", "xucxac", "dice", "dices", "xx", "dices_result", "values")
TOTAL_KEYS = ("tong", "total", "diem", "point", "sum", "score", "tongdiem")
RESULT_KEYS = ("ket_qua", "ketqua", "result", "kq", "tx", "taixiu", "tai_xiu", "side")
TIME_KEYS = ("thoi_gian", "thoigian", "time", "created_at", "timestamp", "date")
MD5_KEYS = ("md5", "hash", "code_md5", "md5_hash")


def _pick_key(obj: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    low = {str(k).lower(): v for k, v in obj.items()}
    for k in keys:
        kl = k.lower()
        if kl in low and low[kl] not in (None, "", []):
            return low[kl]
    return None


def _parse_phien_num(raw_id: Any, fallback_idx: int) -> Any:
    if raw_id is None:
        return fallback_idx + 1
    s = str(raw_id).strip()
    m = re.search(r"\d+", s)
    if m:
        return int(m.group(0))
    return s or (fallback_idx + 1)


def _extract_dice(item: Dict[str, Any]) -> Tuple[List[int], Optional[int]]:
    low = {str(k).lower(): v for k, v in item.items()}
    dices: List[int] = []

    for prefix in ("xuc_xac", "xucxac", "dice", "xx"):
        vals: List[int] = []
        for i in (1, 2, 3):
            v = low.get(f"{prefix}{i}") if f"{prefix}{i}" in low else low.get(f"{prefix}_{i}")
            if v is not None:
                try:
                    iv = int(v)
                    if 1 <= iv <= 6:
                        vals.append(iv)
                except Exception:
                    pass
        if len(vals) == 3:
            dices = vals
            break

    if not dices:
        raw_dice = _pick_key(item, DICE_ARR_KEYS)
        if isinstance(raw_dice, (list, tuple)):
            for x in raw_dice[:3]:
                try:
                    iv = int(x)
                    if 1 <= iv <= 6:
                        dices.append(iv)
                except Exception:
                    pass
        elif isinstance(raw_dice, str):
            nums = [int(n) for n in re.findall(r"\d+", raw_dice)]
            if len(nums) >= 3 and all(1 <= n <= 6 for n in nums[:3]):
                dices = nums[:3]

    raw_tot = _pick_key(item, TOTAL_KEYS)
    tot: Optional[int] = None
    if raw_tot is not None:
        try:
            tot = int(raw_tot)
        except Exception:
            tot = None
    if tot is None and len(dices) == 3:
        tot = sum(dices)

    return dices, tot


def _format_ket_qua_label(tx_char: str, raw_res: Any = None) -> str:
    if isinstance(raw_res, str) and raw_res.strip():
        s = raw_res.strip().lower()
        if s in ("tài", "tai", "t", "big", "b", "1"):
            return "Tài"
        if s in ("xỉu", "xiu", "x", "small", "s", "0"):
            return "Xỉu"
        return raw_res.strip()
    return "Tài" if tx_char == T else "Xỉu"


def _extract_upstream_rows(payload: Any) -> List[Dict[str, Any]]:
    records = doc_phien(payload)
    raw_items: List[Dict[str, Any]] = []

    def _collect_dicts(o: Any):
        if isinstance(o, dict):
            raw_items.append(o)
            for v in o.values():
                _collect_dicts(v)
        elif isinstance(o, list):
            for v in o:
                _collect_dicts(v)

    _collect_dicts(payload)

    meta_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(raw_items):
        pid = _parse_phien_num(_pick_key(item, PHIEN_KEYS), idx)
        dices, tot = _extract_dice(item)
        raw_res = _pick_key(item, RESULT_KEYS)
        tx = chuan_hoa(raw_res)
        if tx is None and tot is not None:
            tx = T if tot >= 11 else X
        if tx not in (T, X):
            continue
        if tot is None and len(dices) == 3:
            tot = sum(dices)
        d1 = dices[0] if len(dices) >= 1 else None
        d2 = dices[1] if len(dices) >= 2 else None
        d3 = dices[2] if len(dices) >= 3 else None
        chi_tiet_str = f"{d1}-{d2}-{d3}" if (d1 is not None and d2 is not None and d3 is not None) else ""
        thoi_gian = str(_pick_key(item, TIME_KEYS) or "")
        md5_val = _pick_key(item, MD5_KEYS)
        meta_by_id[str(pid)] = {
            "phien": pid,
            "xuc_xac": dices,
            "xuc_xac1": d1,
            "xuc_xac2": d2,
            "xuc_xac3": d3,
            "tong": tot,
            "ket_qua": _format_ket_qua_label(tx, raw_res),
            "thoi_gian": thoi_gian,
            "tx": tx,
            "chi_tiet_str": chi_tiet_str,
            "xx_tuple": tuple(dices) if len(dices) == 3 else None,
            **({"md5": str(md5_val)} if md5_val else {}),
        }

    parsed: List[Dict[str, Any]] = []
    if records:
        for idx, r in enumerate(records):
            pid = _parse_phien_num(r.get("id"), idx)
            m = meta_by_id.get(str(pid))
            if m:
                parsed.append(dict(m))
            else:
                tx = r["kq"]
                xx = r.get("xx")
                tot = r.get("tong")
                dices = list(xx) if xx and len(xx) == 3 else []
                if tot is None and len(dices) == 3:
                    tot = sum(dices)
                d1 = dices[0] if len(dices) >= 1 else None
                d2 = dices[1] if len(dices) >= 2 else None
                d3 = dices[2] if len(dices) >= 3 else None
                parsed.append({
                    "phien": pid,
                    "xuc_xac": dices,
                    "xuc_xac1": d1,
                    "xuc_xac2": d2,
                    "xuc_xac3": d3,
                    "tong": tot,
                    "ket_qua": _format_ket_qua_label(tx),
                    "thoi_gian": "",
                    "tx": tx,
                    "chi_tiet_str": f"{d1}-{d2}-{d3}" if len(dices) == 3 else "",
                    "xx_tuple": tuple(dices) if len(dices) == 3 else None,
                })
    else:
        parsed = list(meta_by_id.values())

    if parsed and all(isinstance(r["phien"], int) for r in parsed):
        parsed.sort(key=lambda r: r["phien"])

    seen = set()
    uniq: List[Dict[str, Any]] = []
    for r in parsed:
        key = str(r["phien"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)

    return uniq


def _fetch_history(force: bool = False) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    now = time.time()
    if not force and _cache["rows"] is not None and (now - _cache["ts"]) < CACHE_TTL:
        return _cache["rows"], "cache"

    if not UPSTREAM_URL:
        return None, "error: B52_MD5_UPSTREAM chưa được cấu hình"

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json, text/plain, */*",
    }
    if BEARER_TOKEN:
        headers["Authorization"] = (
            BEARER_TOKEN if BEARER_TOKEN.lower().startswith("bearer ") else f"Bearer {BEARER_TOKEN}"
        )

    last_err = None
    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            resp = requests.get(UPSTREAM_URL, headers=headers, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            payload = resp.json()
            rows = _extract_upstream_rows(payload)
            if not rows:
                last_err = "Không trích xuất được dữ liệu phiên hợp lệ từ JSON upstream"
                break

            if len(rows) > TARGET_SESSIONS:
                rows = rows[-TARGET_SESSIONS:]

            _cache["rows"] = rows
            _cache["ts"] = now
            return rows, "fresh"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            log.warning("Fetch attempt %d/%d failed: %s", attempt, HTTP_RETRIES, last_err)
            if attempt < HTTP_RETRIES:
                time.sleep(0.5 * attempt)

    if _cache["rows"] is not None:
        return _cache["rows"], "stale"

    return None, f"error: {last_err}"


# ═══════════════════════════════════════════════════════
# DỰ ĐOÁN & THỐNG KÊ (THUẬT TOÁN v5)
# ═══════════════════════════════════════════════════════
def _next_phien(last_phien: Any) -> Any:
    if isinstance(last_phien, int):
        return last_phien + 1
    m = re.search(r"\d+", str(last_phien or ""))
    if m:
        return int(m.group(0)) + 1
    return None


def _fit_v5(rows: List[Dict[str, Any]]) -> MoHinh:
    labels = [r["tx"] for r in rows]
    tongs = [r.get("tong") for r in rows]
    xx = [r.get("xx_tuple") for r in rows]
    m = MoHinh()
    m.hoc_day_du(labels, tongs, xx, 0, danh_gia=True)
    return m


def _build_md5_payload(rows: List[Dict[str, Any]], model: Optional[MoHinh] = None) -> Dict[str, Any]:
    last_row = rows[-1]
    seq = [r["tx"] for r in rows]
    m = model if model is not None else _fit_v5(rows)
    kq = m.du_doan()

    du_doan_str = "TAI" if kq["nhan"] == T else "XIU"
    conf_pct = round(float(kq["tin_cay"]) * 100.0 + 50.0, 1) if kq["tin_cay"] > 0 else round(float(kq["p"]) * 100.0, 1)
    ket_qua_upper = "TÀI" if last_row["tx"] == T else "XỈU"
    cau_str = "".join(seq[-15:])

    return {
        "phien": last_row["phien"],
        "ket_qua": ket_qua_upper,
        "chi_tiet": last_row["chi_tiet_str"],
        "tong": last_row["tong"],
        "phien du doan": _next_phien(last_row["phien"]),
        "du_doan": du_doan_str,
        "ti_le": conf_pct,
        "cau": cau_str,
    }


def _build_thongke_payload(rows: List[Dict[str, Any]], md5_payload: Dict[str, Any]) -> Dict[str, Any]:
    seq = [r["tx"] for r in rows]
    tongs = [r.get("tong") for r in rows]
    xx = [r.get("xx_tuple") for r in rows]

    m = MoHinh()
    correct = 0
    wrong = 0
    history_evals: List[Dict[str, Any]] = []

    for i, r in enumerate(rows):
        actual = r["tx"]
        if i >= 15:
            kq = m.du_doan()
            pred_side = kq["nhan"]
            pred_label = "TAI" if pred_side == T else "XIU"
            actual_label = "TAI" if actual == T else "XIU"
            is_hit = pred_side == actual
            if is_hit:
                correct += 1
            else:
                wrong += 1

            ti_le = round(max(50.0, min(99.0, float(kq["tin_cay"]) * 100.0 + 50.0)), 1)
            history_evals.append({
                "phien du doan": r["phien"],
                "du_doan": pred_label,
                "ti_le": ti_le,
                "kết quả": f"{actual_label} {'✅️' if is_hit else '❌️'}",
            })

        m.hoc_day_du([actual], [tongs[i]], [xx[i]], danh_gia_tu=0, danh_gia=(i >= 15))

    danh_sach: List[Dict[str, Any]] = []
    if md5_payload.get("phien du doan") is not None:
        danh_sach.append({
            "phien du doan": md5_payload["phien du doan"],
            "du_doan": md5_payload["du_doan"],
            "ti_le": md5_payload["ti_le"],
            "kết quả": "Đang chờ ⏳",
        })

    for item in reversed(history_evals[-30:]):
        danh_sach.append(item)

    total_evaluated = correct + wrong
    ty_le_dung = round((correct / total_evaluated) * 100.0, 1) if total_evaluated > 0 else 0.0

    return {
        "tong_phien": len(rows),
        "dung": correct,
        "sai": wrong,
        "ty_le_dung": ty_le_dung,
        "danh_sach": danh_sach,
    }


def _rows_from_post_body(body: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_hist = body.get("history") or body.get("result") or body.get("seq") or ""
    seq = parse_chuoi(raw_hist) if not isinstance(raw_hist, list) else [
        c for x in raw_hist for c in ([chuan_hoa(x)] if chuan_hoa(x) else [])
    ]
    if not seq and isinstance(raw_hist, str):
        seq = [c for c in (chuan_hoa(tok) for tok in raw_hist.split()) if c]
    if not seq:
        return []
    return [
        {
            "phien": body.get("phien", i + 1),
            "xuc_xac": [],
            "xuc_xac1": None,
            "xuc_xac2": None,
            "xuc_xac3": None,
            "tong": body.get("tong"),
            "ket_qua": _format_ket_qua_label(ch),
            "thoi_gian": "",
            "tx": ch,
            "chi_tiet_str": str(body.get("chi_tiet") or ""),
            "xx_tuple": None,
        }
        for i, ch in enumerate(seq)
    ]


# ═══════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════
@app.route("/", methods=["GET"])
def home():
    return _json_response(
        {
            "status": "online",
            "algorithm": "v5-bma-kiem-dinh",
            "upstream": UPSTREAM_URL,
            "endpoints": {
                "history": "/api/history",
                "md5": "/api/md5",
                "thongke": "/api/thongke",
            },
        }
    )


@app.route("/api/history", methods=["GET"])
def api_history():
    force = request.args.get("force") == "1"
    rows, src = _fetch_history(force=force)
    if rows is None:
        return _json_response({"success": False, "error": src}, status=502)

    limit_q = request.args.get("limit")
    view_rows = rows
    if limit_q:
        try:
            view_rows = rows[-max(1, int(limit_q)):]
        except ValueError:
            pass

    out = []
    for r in reversed(view_rows):
        entry: Dict[str, Any] = {
            "phien": str(r["phien"]),
            "xuc_xac": r["xuc_xac"],
            "xuc_xac1": r["xuc_xac1"],
            "xuc_xac2": r["xuc_xac2"],
            "xuc_xac3": r["xuc_xac3"],
            "tong": r["tong"],
            "ket_qua": r["ket_qua"],
            "thoi_gian": r["thoi_gian"],
        }
        if "md5" in r:
            entry["md5"] = r["md5"]
        out.append(entry)

    return _json_response(out)


@app.route("/api/md5", methods=["GET", "POST"])
def api_md5():
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        rows = _rows_from_post_body(body)
        if not rows:
            return _json_response({"success": False, "error": "Thiếu hoặc sai dữ liệu 'history'"}, status=400)
        return _json_response(_build_md5_payload(rows))

    force = request.args.get("force") == "1"
    rows, src = _fetch_history(force=force)
    if rows is None:
        return _json_response({"success": False, "error": src}, status=502)

    return _json_response(_build_md5_payload(rows))


@app.route("/api/thongke", methods=["GET", "POST"])
def api_thongke():
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        rows = _rows_from_post_body(body)
        if not rows:
            return _json_response({"success": False, "error": "Thiếu hoặc sai dữ liệu 'history'"}, status=400)
        md5_res = _build_md5_payload(rows)
        return _json_response(_build_thongke_payload(rows, md5_res))

    force = request.args.get("force") == "1"
    rows, src = _fetch_history(force=force)
    if rows is None:
        return _json_response({"success": False, "error": src}, status=502)

    md5_res = _build_md5_payload(rows)
    return _json_response(_build_thongke_payload(rows, md5_res))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting B52 MD5 v5 API on port %d (upstream=%s)", port, UPSTREAM_URL)
    app.run(host="0.0.0.0", port=port, debug=False)
