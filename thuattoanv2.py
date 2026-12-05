#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=====================================================================
   THUẬT TOÁN DỰ ĐOÁN BY JOYBOY        -  v5  "BMA + KIỂM ĐỊNH"
=====================================================================

Khác hẳn bản cũ ở 4 điểm (đây là lý do bản cũ "lỏ"):

  1) Bản cũ ĐOÁN MỌI PHIÊN. Sai là mất. Bản này được phép BỎ PHIÊN.
     Chỉ đánh khi mức tin cậy đó đã từng thắng thật > 53% trong quá khứ.
  2) Bản cũ tin mù vào bộ đoán. Bản này chia trọng số theo LOG-LOSS
     (chứ không theo % đúng, vì % đúng không phân biệt được 50% và 50%).
     Bộ nào tệ hơn đồng xu thì bị đá ra khỏi phiếu (trọng số = 0).
  3) Bản cũ không có kiểm định. Bản này có: chạy 20 lần xáo trộn dữ liệu
     để xem 60% đó là thật hay chỉ là ăn may (permutation test).
  4) Bản cũ in ra con số vô nghĩa kiểu (0.14). Bản này in:
     TÀI 64.2% | tin cậy 28.4% | mức này trong quá khứ thắng 57.1% (n=182) | ĐÁNH mức 2

Có 24 bộ đoán chạy song song: bệt, nguy cơ gãy (survival), nhịp 1-1..6-6,
chu kỳ tự tìm 1-20, Markov bậc 1-4, Markov nội suy, khớp đuôi 4-16 phiên,
khớp đuôi đa tầng, bẻ cầu (nghịch bệt), tần suất 10/20/50/100/toàn bộ,
tần suất có trọng số thời gian, theo tổng xúc xắc (chính xác / nhóm / chẵn lẻ /
hướng tăng giảm / tổng + kết quả / bộ ba xúc xắc).

CÁCH DÙNG (Termux, Python 3.7+, không cần cài gì):

  # 1. Treo bám API, gom phiên, rồi tự xuất file thuật toán
  python3 THUAT_TOAN_DU_DOAN_BY_JOYBOY.py --api "https://.../api/tx"

  # 2. Tự kiểm tra engine (tôi đã chạy, ông chạy lại để tự xem)
  python3 THUAT_TOAN_DU_DOAN_BY_JOYBOY.py --test

  # 3. Kiểm định xem dữ liệu site có cầu thật hay không
  python3 THUAT_TOAN_DU_DOAN_BY_JOYBOY.py --kiem-dinh

  # 4. Học từ lịch sử có sẵn
  python3 THUAT_TOAN_DU_DOAN_BY_JOYBOY.py --history "T X T T X X T T T X"

Không tham số -> chạy wizard hỏi từng bước.

=====================================================================
"""

from __future__ import print_function

import argparse
import base64
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
import zlib

# =====================================================================
# ==================== ENGINE-CORE-BEGIN ==============================
# =====================================================================
T = "T"
X = "X"
TEN_NHAN = {"T": "TÀI", "X": "XỈU"}

# Khối này được chép nguyên văn vào file thuật toán xuất ra.
# Chỉ dùng: math, random, json

def chuan_hoa(v):
    """Chuẩn hoá mọi kiểu dữ liệu về 'T' hoặc 'X'. Không nhận ra -> None."""
    if v is None:
        return None
    if isinstance(v, bool):
        return T if v else X
    if isinstance(v, (int, float)):
        try:
            n = int(v)
        except Exception:
            return None
        if n == 1:
            return T
        if n == 0:
            return X
        return None
    s = str(v).strip().upper()
    if not s:
        return None
    s2 = s.replace("À", "A").replace("Ỉ", "I").replace("Ị", "I").replace("Ì", "I")
    if s2 in ("T", "TAI", "BIG", "1", "TRUE", "TAI.", "TAIXIU"):
        return T
    if s2 in ("X", "XIU", "SMALL", "0", "FALSE", "X."):
        return X
    if "TAI" in s2 and "XIU" not in s2:
        return T
    if "XIU" in s2:
        return X
    return None


def _lap(c, a=1.0):
    """Laplace: (đúng + a) / (tổng + 2a) - kéo về 0.5 khi ít mẫu."""
    n = c[0] + c[1]
    if n <= 0:
        return 0.5
    return (c[0] + a) / (n + 2.0 * a)


def _chuan_p(p):
    if p < 0.02:
        return 0.02
    if p > 0.98:
        return 0.98
    return p


class Bo(object):
    """Bộ đoán cơ sở."""

    ten = "?"

    def __init__(self):
        self.n = 0        # số phiên đã thấy
        self.lan = 0      # số lần được chấm điểm
        self.dung = 0     # số lần đoán đúng
        self.ll = 0.6931471805599453   # EWMA log-loss

    def cap_nhat(self, lab, tong):
        self.n += 1

    def doan(self):
        """Trả về (p_T, so_mau) hoặc None nếu chưa đủ căn cứ."""
        return None


# ---------------------------------------------------------------- bệt
class BoBet(Bo):
    ten = "bệt (theo độ dài chuỗi)"

    def __init__(self):
        Bo.__init__(self)
        self.d = {}
        self.g = [0.0, 0.0]
        self.run = 0
        self.last = None

    def cap_nhat(self, lab, tong):
        if self.last is not None:
            k = self.run if self.run < 20 else 20
            c = self.d.get(k)
            if c is None:
                c = self.d[k] = [0.0, 0.0]
            c[0 if lab == T else 1] += 1.0
            self.g[0 if lab == T else 1] += 1.0
        if lab == self.last:
            self.run += 1
        else:
            self.last = lab
            self.run = 1
        self.n += 1

    def doan(self):
        if self.last is None or self.n < 12:
            return None
        k = self.run if self.run < 20 else 20
        c = self.d.get(k)
        if c is None or c[0] + c[1] < 4:
            return (_lap(self.g), self.g[0] + self.g[1])
        return (_lap(c), c[0] + c[1])


class BoDao(Bo):
    """Bẻ cầu: đánh ngược lại bệt (dùng khi site hay bẻ)."""

    ten = "bẻ cầu (nghịch bệt)"

    def __init__(self):
        Bo.__init__(self)
        self.b = BoBet()

    def cap_nhat(self, lab, tong):
        self.b.cap_nhat(lab, tong)
        self.n += 1

    def doan(self):
        r = self.b.doan()
        if r is None:
            return None
        return (1.0 - r[0], r[1])


# ------------------------------------------------------- survival / nguy cơ
class BoHazard(Bo):
    ten = "nguy cơ gãy bệt (survival)"

    def __init__(self):
        Bo.__init__(self)
        self.dem = {}
        self.run = 0
        self.last = None

    def cap_nhat(self, lab, tong):
        if self.last is None:
            self.last = lab
            self.run = 1
        elif lab == self.last:
            self.run += 1
        else:
            L = self.run if self.run < 15 else 15
            self.dem[L] = self.dem.get(L, 0) + 1
            self.last = lab
            self.run = 1
        self.n += 1

    def doan(self):
        if self.last is None or self.n < 30:
            return None
        L = self.run if self.run < 15 else 15
        ge = 0.0
        gt = 0.0
        for l, c in self.dem.items():
            if l >= L:
                ge += c
            if l >= L + 1:
                gt += c
        if ge < 6:
            return None
        pc = (gt + 0.7) / (ge + 1.4)
        pc = _chuan_p(pc)
        p = pc if self.last == T else 1.0 - pc
        return (p, ge)


# ------------------------------------------------------------------ nhịp
class BoNhip(Bo):
    ten = "nhịp đảo 1-1..6-6"

    def __init__(self):
        Bo.__init__(self)
        self.h = []

    def cap_nhat(self, lab, tong):
        self.h.append(lab)
        if len(self.h) > 90:
            self.h.pop(0)
        self.n += 1

    def doan(self):
        h = self.h
        if len(h) < 14:
            return None
        best = (0.0, 0, 0)
        for k in range(1, 7):
            w = 4 * k
            if len(h) < w + 1:
                continue
            seg = h[-w:]
            dau = seg[0]
            ok = 0
            for i in range(w):
                j = i // k
                mong = dau if (j % 2 == 0) else (X if dau == T else T)
                if seg[i] == mong:
                    ok += 1
            sc = ok / float(w)
            if sc > best[0]:
                best = (sc, k, w)
        sc, k, w = best
        if k == 0 or sc < 0.85:
            return None
        dau = h[-w]
        j = w // k
        nxt = dau if (j % 2 == 0) else (X if dau == T else T)
        p = 0.5 + (sc - 0.5) * 1.05
        if p > 0.97:
            p = 0.97
        return (p if nxt == T else 1.0 - p, w)


class BoChuKy(Bo):
    ten = "chu kỳ tự tìm (1..20)"

    def __init__(self):
        Bo.__init__(self)
        self.h = []

    def cap_nhat(self, lab, tong):
        self.h.append(lab)
        if len(self.h) > 320:
            self.h.pop(0)
        self.n += 1

    def doan(self):
        h = self.h
        m = len(h)
        if m < 30:
            return None
        best = (0.0, 0, 0)
        for q in range(1, 21):
            w = min(m, max(3 * q + 6, 4 * q))
            if w - q < 8:
                continue
            seg = h[-w:]
            ok = 0
            for i in range(q, w):
                if seg[i] == seg[i - q]:
                    ok += 1
            sc = ok / float(w - q)
            if sc > best[0]:
                best = (sc, q, w - q)
        sc, q, cnt = best
        if q == 0 or sc < 0.72 or cnt < 10:
            return None
        nxt = h[-q]
        p = 0.5 + (sc - 0.5)
        if p > 0.96:
            p = 0.96
        if p < 0.54:
            return None
        return (p if nxt == T else 1.0 - p, cnt)


# --------------------------------------------------------------- markov
class BoMarkov(Bo):
    def __init__(self, bac):
        Bo.__init__(self)
        self.bac = bac
        self.ten = "markov bậc %d" % bac
        self.d = {}
        self.g = [0.0, 0.0]
        self.h = []

    def cap_nhat(self, lab, tong):
        self.g[0 if lab == T else 1] += 1.0
        self.h.append(lab)
        if len(self.h) > self.bac + 1:
            key = tuple(self.h[-self.bac - 1:-1])
            c = self.d.get(key)
            if c is None:
                c = self.d[key] = [0.0, 0.0]
            c[0 if lab == T else 1] += 1.0
        if len(self.h) > 400:
            self.h.pop(0)
        self.n += 1

    def doan(self):
        if len(self.h) < self.bac:
            return None
        key = tuple(self.h[-self.bac:])
        c = self.d.get(key)
        if c is None or (c[0] + c[1]) < 3.0:
            return (_lap(self.g), self.g[0] + self.g[1])
        return (_lap(c), c[0] + c[1])


class BoMarkovNoi(Bo):
    """Nội suy bậc 1..4, bậc cao ít mẫu thì tự lùi về bậc thấp."""

    ten = "markov nội suy 1-4"

    def __init__(self):
        Bo.__init__(self)
        self.d = [None, {}, {}, {}, {}]
        self.h = []

    def cap_nhat(self, lab, tong):
        self.h.append(lab)
        m = len(self.h)
        for k in range(1, 5):
            if m >= k + 1:
                key = tuple(self.h[m - k - 1:m - 1])
                c = self.d[k].get(key)
                if c is None:
                    c = self.d[k][key] = [0.0, 0.0]
                c[0 if lab == T else 1] += 1.0
        if m > 400:
            self.h.pop(0)
        self.n += 1

    def doan(self):
        m = len(self.h)
        if m < 6:
            return None
        p = 0.5
        wsum = 0.0
        for k in range(1, 5):
            if m < k:
                continue
            key = tuple(self.h[m - k:])
            c = self.d[k].get(key)
            if not c:
                continue
            n = c[0] + c[1]
            if n < 2:
                continue
            w = (n ** 0.85) * (1.6 ** k)
            p = (p * wsum + _lap(c) * w) / (wsum + w)
            wsum += w
        if wsum <= 0:
            return None
        return (p, wsum)


# ----------------------------------------------------- khớp đuôi chuỗi
class BoDuoiChuoi(Bo):
    ten = "khớp đuôi chuỗi 4-16"

    KMAX = 16

    def __init__(self):
        Bo.__init__(self)
        self.bang = [None] + [dict() for _ in range(self.KMAX)]
        self.h = []
        self.g = [0.0, 0.0]

    def cap_nhat(self, lab, tong):
        self.h.append(lab)
        m = len(self.h)
        self.g[0 if lab == T else 1] += 1.0
        for k in range(3, min(self.KMAX, m - 1) + 1):
            key = tuple(self.h[m - k - 1:m - 1])
            c = self.bang[k].get(key)
            if c is None:
                c = self.bang[k][key] = [0.0, 0.0]
            c[0 if lab == T else 1] += 1.0
        if m > 1200:
            self.h.pop(0)
        self.n += 1

    def doan(self):
        m = len(self.h)
        if m < 6:
            return None
        for k in range(min(self.KMAX, m), 3, -1):
            key = tuple(self.h[m - k:])
            c = self.bang[k].get(key)
            if c is not None and (c[0] + c[1]) >= 2.0:
                return (_lap(c), c[0] + c[1])
        return (_lap(self.g), self.g[0] + self.g[1])


class BoMauLap(Bo):
    ten = "khớp đuôi đa tầng 2-9"

    def __init__(self):
        Bo.__init__(self)
        self.d = [None, None] + [dict() for _ in range(2, 10)]
        self.h = []
        self.g = [0.0, 0.0]

    def cap_nhat(self, lab, tong):
        self.h.append(lab)
        m = len(self.h)
        self.g[0 if lab == T else 1] += 1.0
        for k in range(2, 10):
            if m >= k + 1:
                key = tuple(self.h[m - k - 1:m - 1])
                c = self.d[k].get(key)
                if c is None:
                    c = self.d[k][key] = [0.0, 0.0]
                c[0 if lab == T else 1] += 1.0
        if m > 800:
            self.h.pop(0)
        self.n += 1

    def doan(self):
        m = len(self.h)
        if m < 8:
            return None
        t = 0.0
        x = 0.0
        wsum = 0.0
        for k in range(2, 10):
            if m < k:
                continue
            key = tuple(self.h[m - k:])
            c = self.d[k].get(key)
            if not c:
                continue
            n = c[0] + c[1]
            if n < 2:
                continue
            w = (n ** 0.5) * (1.25 ** k)
            t += w * _lap(c)
            x += w
            wsum += w
        if wsum <= 0:
            return (0.5, 0)
        return (t / wsum, wsum)


# ------------------------------------------------------------- tần suất
class BoTanSuat(Bo):
    def __init__(self, cua_so=None):
        Bo.__init__(self)
        self.w = cua_so
        self.ten = "tần suất %s" % ("toàn bộ" if cua_so is None else str(cua_so) + " phiên")
        self.h = []
        self.g = [0.0, 0.0]

    def cap_nhat(self, lab, tong):
        self.h.append(lab)
        self.g[0 if lab == T else 1] += 1.0
        if self.w is not None and len(self.h) > self.w:
            self.h.pop(0)
        self.n += 1

    def doan(self):
        if self.w is None:
            if self.n < 25:
                return None
            return (_lap(self.g), self.g[0] + self.g[1])
        if len(self.h) < max(8, self.w // 2):
            return None
        c = [0.0, 0.0]
        for lab in self.h:
            c[0 if lab == T else 1] += 1.0
        return (_lap(c), c[0] + c[1])


class BoThoiGian(Bo):
    ten = "tần suất có trọng số thời gian"

    def __init__(self, alpha=0.03):
        Bo.__init__(self)
        self.a = alpha
        self.c = [1.0, 1.0]

    def cap_nhat(self, lab, tong):
        self.c[0] *= (1.0 - self.a)
        self.c[1] *= (1.0 - self.a)
        self.c[0 if lab == T else 1] += 1.0
        self.n += 1

    def doan(self):
        if self.n < 25:
            return None
        return (_lap(self.c), self.c[0] + self.c[1])


# ------------------------------------------------------- theo xúc xắc
class BoTong(Bo):
    ten = "theo tổng xúc xắc (chính xác)"

    def __init__(self):
        Bo.__init__(self)
        self.d = {}
        self.last = None

    def cap_nhat(self, lab, tong):
        if self.last is not None:
            c = self.d.get(self.last)
            if c is None:
                c = self.d[self.last] = [0.0, 0.0]
            c[0 if lab == T else 1] += 1.0
        self.last = tong if tong is not None else None
        self.n += 1

    def doan(self):
        if self.last is None:
            return None
        c = self.d.get(self.last)
        if c is None or (c[0] + c[1]) < 4.0:
            return None
        return (_lap(c), c[0] + c[1])


class BoTongNhom(Bo):
    ten = "theo nhóm tổng (3-7 / 8-13 / 14-18)"

    def __init__(self):
        Bo.__init__(self)
        self.d = {}
        self.last = None

    @staticmethod
    def nhom(t):
        if t is None:
            return None
        if t <= 7:
            return 0
        if t <= 13:
            return 1
        return 2

    def cap_nhat(self, lab, tong):
        if self.last is not None:
            c = self.d.get(self.last)
            if c is None:
                c = self.d[self.last] = [0.0, 0.0]
            c[0 if lab == T else 1] += 1.0
        self.last = self.nhom(tong)
        self.n += 1

    def doan(self):
        if self.last is None:
            return None
        c = self.d.get(self.last)
        if c is None or (c[0] + c[1]) < 4.0:
            return None
        return (_lap(c), c[0] + c[1])


class BoChanLe(Bo):
    ten = "theo tổng chẵn / lẻ"

    def __init__(self):
        Bo.__init__(self)
        self.d = {}
        self.last = None

    def cap_nhat(self, lab, tong):
        if self.last is not None:
            c = self.d.get(self.last)
            if c is None:
                c = self.d[self.last] = [0.0, 0.0]
            c[0 if lab == T else 1] += 1.0
        self.last = None if tong is None else (tong % 2)
        self.n += 1

    def doan(self):
        if self.last is None:
            return None
        c = self.d.get(self.last)
        if c is None or (c[0] + c[1]) < 6.0:
            return None
        return (_lap(c), c[0] + c[1])


class BoTongHuong(Bo):
    ten = "theo hướng tăng / giảm của tổng"

    def __init__(self):
        Bo.__init__(self)
        self.d = {}
        self.truoc = None
        self.last = None

    def cap_nhat(self, lab, tong):
        if self.last is not None:
            c = self.d.get(self.last)
            if c is None:
                c = self.d[self.last] = [0.0, 0.0]
            c[0 if lab == T else 1] += 1.0
        if tong is None or self.truoc is None:
            self.last = None
        else:
            self.last = 1 if tong > self.truoc else (0 if tong < self.truoc else 2)
        self.truoc = tong
        self.n += 1

    def doan(self):
        if self.last is None:
            return None
        c = self.d.get(self.last)
        if c is None or (c[0] + c[1]) < 6.0:
            return None
        return (_lap(c), c[0] + c[1])


class BoKetHop(Bo):
    ten = "kết quả trước + nhóm tổng"

    def __init__(self):
        Bo.__init__(self)
        self.d = {}
        self.last = None
        self.ket = None

    def cap_nhat(self, lab, tong):
        if self.last is not None:
            c = self.d.get(self.last)
            if c is None:
                c = self.d[self.last] = [0.0, 0.0]
            c[0 if lab == T else 1] += 1.0
        nhom = BoTongNhom.nhom(tong)
        self.last = None if nhom is None else (lab, nhom)
        self.n += 1

    def doan(self):
        if self.last is None:
            return None
        c = self.d.get(self.last)
        if c is None or (c[0] + c[1]) < 5.0:
            return None
        return (_lap(c), c[0] + c[1])


class BoBaXucXac(Bo):
    """Nhìn bộ ba xúc xắc: có bão / có đôi / toàn khác -> phiên sau ra gì."""

    ten = "bộ ba xúc xắc (bão / đôi / khác)"

    def __init__(self):
        Bo.__init__(self)
        self.d = {}
        self.last = None

    @staticmethod
    def loai(x1, x2, x3):
        if x1 is None or x2 is None or x3 is None:
            return None
        s = set((x1, x2, x3))
        if len(s) == 1:
            return 0
        if len(s) == 2:
            return 1
        return 2

    def cap_nhat(self, lab, tong, xx=None):
        if self.last is not None:
            c = self.d.get(self.last)
            if c is None:
                c = self.d[self.last] = [0.0, 0.0]
            c[0 if lab == T else 1] += 1.0
        if xx is not None:
            self.last = self.loai(xx[0], xx[1], xx[2])
        else:
            self.last = None
        self.n += 1

    def doan(self):
        if self.last is None:
            return None
        c = self.d.get(self.last)
        if c is None or (c[0] + c[1]) < 6.0:
            return None
        return (_lap(c), c[0] + c[1])


# =============================================================== MÔ HÌNH
class MoHinh(object):
    """Trung bình hoá mô hình theo trọng số log-loss (BMA)."""

    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.boa = [
            BoBet(), BoDao(), BoHazard(), BoNhip(), BoChuKy(),
            BoMarkov(1), BoMarkov(2), BoMarkov(3), BoMarkov(4), BoMarkovNoi(),
            BoDuoiChuoi(), BoMauLap(),
            BoTanSuat(10), BoTanSuat(20), BoTanSuat(50), BoTanSuat(100),
            BoTanSuat(None), BoThoiGian(),
            BoTong(), BoTongNhom(), BoChanLe(), BoTongHuong(), BoKetHop(),
            BoBaXucXac(),
        ]
        self.lan = 0
        self.dung = 0
        self.buckets = {}
        self.lich_su = []
        self.tong = []
        self.xx = []
        self.ds_cuoi = []
        self.p_cuoi = 0.5

    # -------------------------------------------------- lấy phiếu các bộ
    def _thu(self):
        out = []
        for b in self.boa:
            r = b.doan()
            if r is None:
                continue
            p, n = r
            if n is None or n < 3:
                continue
            out.append((b, _chuan_p(p), n))
        return out

    def _trong_so(self, b):
        """Bộ nào tệ hơn đồng xu -> 0 phiếu. Tốt hơn -> nặng theo bình phương."""
        if b.lan < 8:
            return 0.0
        e = 0.6931471805599453 - b.ll
        if e <= 0.0005:
            return 0.0
        sh = b.lan / (b.lan + 25.0)
        return sh * (e ** 1.5)

    def _hop(self, ds):
        """Gộp phiếu trong không gian log-odds: bộ tự tin + giỏi thì át bộ yếu."""
        if not ds:
            return 0.5, []
        chi_tiet = []
        for b, p, n in ds:
            w = self._trong_so(b)
            chi_tiet.append({
                "ten": b.ten, "p": p, "n": n, "w": w,
                "lan": b.lan,
                "acc": (b.dung / float(b.lan)) if b.lan else 0.0,
            })
        wmax = 0.0
        for d in chi_tiet:
            if d["w"] > wmax:
                wmax = d["w"]
        if wmax <= 1e-12:
            return 0.5, chi_tiet
        nguong = 0.08 * wmax
        tongw = 0.0
        tongl = 0.0
        for d in chi_tiet:
            if d["w"] < nguong:
                continue
            pt = d["p"]
            if pt < 0.02:
                pt = 0.02
            if pt > 0.98:
                pt = 0.98
            lo = math.log(pt / (1.0 - pt))
            if lo > 3.6:
                lo = 3.6
            if lo < -3.6:
                lo = -3.6
            tongl += d["w"] * lo
            tongw += d["w"]
        if tongw <= 1e-12:
            return 0.5, chi_tiet
        lo = tongl / tongw
        lo = lo * 0.90
        p = 1.0 / (1.0 + math.exp(-lo))
        return _chuan_p(p), chi_tiet

    def _cham_tap_the(self, p, lab):
        if abs(p - 0.5) <= 1e-9:
            return
        self.lan += 1
        hit = 1 if ((p >= 0.5) == (lab == T)) else 0
        self.dung += hit
        bk = int(abs(p - 0.5) * 2.0 * 10.0)
        if bk > 9:
            bk = 9
        e = self.buckets.get(bk)
        if e is None:
            e = self.buckets[bk] = [0, 0]
        e[0] += hit
        e[1] += 1

    # ----------------------------------------------------------- học
    def hoc(self, labels, tongs=None, xx=None, danh_gia_tu=0, danh_gia=True):
        return self.hoc_day_du(labels, tongs, xx, danh_gia_tu, danh_gia)

    def hoc_day_du(self, labels, tongs=None, xx=None, danh_gia_tu=0, danh_gia=True):
        labels = [l for l in labels if l == T or l == X]
        n = len(labels)
        if tongs is None:
            tongs = [None] * n
        tongs = list(tongs) + [None] * max(0, n - len(tongs))
        xx = list(xx) if xx else [None] * n
        xx = xx + [None] * max(0, n - len(xx))

        for i, lab in enumerate(labels):
            ds = self._thu() if i >= 12 else []
            # chấm điểm TỪNG bộ đoán (độc lập với quyết định của tập thể)
            if danh_gia and i > danh_gia_tu + 12:
                # (1) DỰ ĐOÁN TRƯỚC - bằng trọng số học từ quá khứ
                p, _ = self._hop(ds)
                # (2) rồi mới chấm điểm
                self._cham_tap_the(p, lab)
                for bb, pv, nv in ds:
                    if nv < 6:
                        continue
                    ok = (pv >= 0.5) == (lab == T)
                    bb.lan += 1
                    if ok:
                        bb.dung += 1
                    l = -math.log(pv if lab == T else (1.0 - pv))
                    if l > 4.5:
                        l = 4.5
                    bb.ll += self.alpha * (l - bb.ll)
            for bb in self.boa:
                if isinstance(bb, BoBaXucXac):
                    bb.cap_nhat(lab, tongs[i], xx[i])
                else:
                    bb.cap_nhat(lab, tongs[i])

        self.lich_su = labels
        self.tong = tongs
        self.xx = xx
        return self

    # ------------------------------------------------------ độ tin cậy
    def do_tin_cay(self, conf):
        """Mức tin cậy này trong quá khứ thắng thật bao nhiêu %.
        Trả về (tỷ lệ, số mẫu, có_phải_ước_lượng_thô)."""
        bk = int(conf * 10.0)
        if bk > 9:
            bk = 9
        for rong in (1, 2, 3, 5, 9):
            hit = 0
            tong = 0
            for k in range(max(0, bk - rong), min(9, bk + rong) + 1):
                e = self.buckets.get(k)
                if e:
                    hit += e[0]
                    tong += e[1]
            if tong >= 40:
                return (hit / float(tong), tong, False)
        if tong >= 30:
            return (hit / float(tong), tong, False)
        if self.lan >= 25:
            return (self.dung / float(self.lan), self.lan, True)
        return (None, tong, False)

    # ----------------------------------------------------------- đoán
    def du_doan(self):
        ds = self._thu()
        p, chi_tiet = self._hop(ds)
        chi_tiet.sort(key=lambda d: -d["w"])
        conf = abs(p - 0.5) * 2.0
        ty_le, n_bucket, tho = self.do_tin_cay(conf)

        trang_thai = "bo"
        if conf < 0.06:
            quyet = "BỎ  (chưa bộ nào có lợi thế so với đồng xu)"
            muc = 0
            trang_thai = "bo"
        elif ty_le is None:
            quyet = "CHƯA ĐỦ DỮ LIỆU - dự đoán chỉ để tham khảo, đừng đánh"
            muc = 0
            trang_thai = "thieu"
        else:
            nguong = 0.550 if tho else 0.530
            if ty_le < nguong:
                quyet = "BỎ  (mức tin cậy này thực tế chỉ thắng %.1f%% - không đủ bù phí)" % (ty_le * 100.0)
                muc = 0
                trang_thai = "bo"
            else:
                muc = 1
                if ty_le >= 0.560:
                    muc = 2
                if ty_le >= 0.600:
                    muc = 3
                if ty_le >= 0.650:
                    muc = 4
                trang_thai = "danh"
                if tho:
                    quyet = "ĐÁNH mức %d  (ước lượng thô từ %d lần đoán)" % (muc, n_bucket)
                else:
                    quyet = "ĐÁNH mức %d" % muc

        self.ds_cuoi = chi_tiet
        self.p_cuoi = p
        return {
            "p": p,
            "nhan": T if p >= 0.5 else X,
            "tin_cay": conf,
            "ty_le_that": ty_le,
            "n_bucket": n_bucket,
            "quyet_dinh": quyet,
            "muc": muc,
            "trang_thai": trang_thai,
            "chi_tiet": chi_tiet,
        }

    def bang_bo(self):
        rows = []
        for b in self.boa:
            rows.append({
                "ten": b.ten,
                "lan": b.lan,
                "acc": (b.dung / float(b.lan)) if b.lan else 0.0,
                "ll": b.ll,
                "w": self._trong_so(b),
            })
        rows.sort(key=lambda r: (-r["w"], -r["acc"]))
        return rows

    def ty_le(self):
        if not self.lan:
            return None
        return self.dung / float(self.lan)
# =====================================================================
# ===================== ENGINE-CORE-END ===============================
# =====================================================================


# ---------------------------------------------------------------- HTTP
def http_json(url, headers=None, timeout=20, thu_lai=2):
    hd = {
        "User-Agent": "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120 Mobile Safari/537.36",
        "Accept": "application/json, text/plain, */*",
    }
    if headers:
        hd.update(headers)
    loi = None
    for _ in range(thu_lai + 1):
        try:
            req = urllib.request.Request(url, headers=hd)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8", "replace")
            return json.loads(raw), raw
        except Exception as e:
            loi = e
            time.sleep(1.5)
    raise loi if loi else RuntimeError("khong goi duoc API")


def _khoa(s):
    return "".join(ch for ch in str(s).lower().replace("_", "").replace("-", "").replace(" ", "").replace(".", ""))


KHOA_KQ = ("ketqua", "ketqua1", "result", "kq", "taixiu", "tx", "outcome", "label", "giatri", "value", "kqphien")
KHOA_TONG = ("tong", "sum", "total", "tongdiem", "diem", "score", "tongxucxac", "totalpoint")
KHOA_ID = ("phien", "id", "session", "sessionid", "maphien", "issue", "ky", "qihao", "period", "roundid")


def _walk(o):
    yield o
    if isinstance(o, dict):
        for v in o.values():
            for z in _walk(v):
                yield z
    elif isinstance(o, list):
        for v in o:
            for z in _walk(v):
                yield z


def doc_phien(obj):
    """Bóc mọi phiên có thể có trong JSON trả về. Trả list dict {id,kq,tong,xx}."""
    ra = []
    for node in _walk(obj):
        if not isinstance(node, dict):
            continue
        m = {}
        for k, v in node.items():
            m[_khoa(k)] = v
        kq = None
        for key in KHOA_KQ:
            if key in m:
                kq = chuan_hoa(m[key])
                if kq:
                    break
        if kq is None:
            continue
        tong = None
        for key in KHOA_TONG:
            if key in m:
                try:
                    tong = int(float(m[key]))
                    break
                except Exception:
                    pass
        pid = None
        for key in KHOA_ID:
            if key in m:
                pid = m[key]
                break
        xx = []
        for kk in ("xucxac1", "xucxac2", "xucxac3", "dice1", "dice2", "dice3", "x1", "x2", "x3"):
            if kk in m:
                try:
                    xx.append(int(float(m[kk])))
                except Exception:
                    pass
        if tong is None and len(xx) == 3:
            tong = sum(xx)
        ra.append({"id": pid, "kq": kq, "tong": tong, "xx": xx if len(xx) == 3 else None})
    # bỏ trùng liên tiếp
    out = []
    for r in ra:
        if out and out[-1]["id"] is not None and r["id"] == out[-1]["id"]:
            continue
        if out and out[-1]["id"] is None and r["id"] is None and out[-1]["kq"] == r["kq"] and out[-1]["tong"] == r["tong"]:
            continue
        out.append(r)
    return out


def doc_cau(obj, kq_hien_tai=None):
    """Bóc field 'cau' (chuỗi 15 phiên gần nhất) -> list nhãn cũ->mới."""
    for node in _walk(obj):
        if not isinstance(node, dict):
            continue
        for k, v in node.items():
            if _khoa(k) in ("cau", "pattern", "history", "lichsu", "chuoi"):
                if isinstance(v, str) and len(v) >= 10:
                    ds = parse_chuoi(v)
                    if len(ds) < 5:
                        continue
                    if kq_hien_tai and ds[-1] != kq_hien_tai and ds[0] == kq_hien_tai:
                        ds.reverse()
                    return ds
    return None


def parse_chuoi(s):
    """'T X T T X' hoặc 'TXTTX' -> ['T','T','X','T','T']"""
    out = []
    for ch in str(s).upper():
        if ch == "T":
            out.append(T)
        elif ch == "X":
            out.append(X)
    return out


# --------------------------------------------------------------- CACHE
def doc_cache(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            kq = chuan_hoa(d.get("kq"))
            if kq:
                rows.append({"id": d.get("id"), "kq": kq, "tong": d.get("tong"), "xx": d.get("xx")})
    return rows


def ghi_cache(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# ------------------------------------------------------------- IN ẤN
def in_du_doan(kq, n_phien, oos=None, ins=None):
    print("")
    print("=" * 58)
    print("  THUẬT TOÁN DỰ ĐOÁN BY JOYBOY  -  %d phiên đã học" % n_phien)
    print("=" * 58)
    if ins is not None:
        print("  Backtest walk-forward (toàn bộ) : %.1f%%  (%d lần đoán)" % (ins[0] * 100, ins[1]))
    if oos is not None:
        print("  Kiểm tra ngoài mẫu (30%% cuối)  : %.1f%%  (%d lần đoán)" % (oos[0] * 100, oos[1]))
        if oos[0] < 0.55:
            print("  -> Dữ liệu này KHÔNG có cầu rõ. Đánh là mất về lâu dài.")
    print("")
    print("  PHIÊN TIẾP THEO : %s   (%.1f%%)" % (
        TEN_NHAN[kq["nhan"]], max(kq["p"], 1 - kq["p"]) * 100))
    print("  Tin cậy         : %.1f%%" % (kq["tin_cay"] * 100))
    if kq["ty_le_that"] is not None:
        print("  Mức này thực tế : thắng %.1f%% trong %d lần có cùng mức tin cậy" % (
            kq["ty_le_that"] * 100, kq["n_bucket"]))
    print("  Quyết định      : %s" % kq["quyet_dinh"])
    print("")
    print("  -- Bộ đoán đóng góp (top 8) --")
    print("  %-34s %6s %7s %8s" % ("bộ đoán", "phiếu", "đúng%", "mẫu"))
    for d in kq["chi_tiet"][:8]:
        if d["w"] <= 0:
            continue
        print("  %-34s %6.2f %6.1f%% %8d" % (d["ten"][:34], d["w"], d["acc"] * 100, d["lan"]))
    if not any(d["w"] > 0 for d in kq["chi_tiet"]):
        print("  (không bộ nào có lợi thế -> bỏ phiên là đúng)")
    print("=" * 58)


# --------------------------------------------------------- XUẤT FILE
def doc_core():
    src = os.path.abspath(__file__)
    with open(src, "r", encoding="utf-8") as f:
        txt = f.read()
    a = txt.index("# ==================== ENGINE-CORE-BEGIN")
    b = txt.index("# ===================== ENGINE-CORE-END")
    b = txt.index("\n", b)
    return txt[a:b]


MAU = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=====================================================================
   THUẬT TOÁN DỰ ĐOÁN BY JOYBOY      (file độc lập - chạy một mình)
=====================================================================
Tạo ngày      : @@NGAY@@
Nguồn API     : @@API@@
Đã học        : @@NPHIEN@@ phiên
Backtest      : @@INS@@
Ngoài mẫu     : @@OOS@@

CÁCH DÙNG
  python3 @@TENFILE@@
      -> in dự đoán phiên tiếp theo từ dữ liệu đã học sẵn

  python3 @@TENFILE@@ --api "https://.../api/tx"
      -> kéo phiên mới nhất từ API, thêm vào, đoán lại

  python3 @@TENFILE@@ --them T
      -> tự thêm một phiên (T hoặc X) vào lịch sử rồi đoán
      (thêm --luu để ghi lại, lần sau vẫn còn)

  Trong code:
      from @@MODULE@@ import predict
      predict(["T","X","T","T"])          -> "T" hoặc "X"
      predict(["T","X","T"], chi_tiet=True) -> dict đầy đủ

LƯU Ý THẬT: file này KHÔNG bịa ra cầu. Nếu in ra "BỎ" thì nghĩa là
dữ liệu hiện tại không có lợi thế - bỏ phiên đó, đừng đánh.
=====================================================================
"""
import argparse
import base64
import json
import math
import os
import random
import sys
import zlib
import urllib.request
import urllib.error

DU_LIEU_NEN = (
@@DU_LIEU@@
)

_D = json.loads(zlib.decompress(base64.b64decode(DU_LIEU_NEN)).decode("utf-8"))
LICH_SU = _D["labels"]
TONG = _D["tongs"]
XX = _D.get("xx") or [None] * len(LICH_SU)

@@CORE@@

SIDECAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "@@SIDECAR@@")


def _nap_sidecar():
    if not os.path.exists(SIDECAR):
        return
    try:
        with open(SIDECAR, "r", encoding="utf-8") as f:
            d = json.load(f)
        lb = d.get("labels") or []
        if lb:
            del LICH_SU[:]
            LICH_SU.extend(lb)
            del TONG[:]
            TONG.extend(d.get("tongs") or [None] * len(lb))
            del XX[:]
            XX.extend(d.get("xx") or [None] * len(lb))
    except Exception:
        pass


def _luu_sidecar():
    try:
        with open(SIDECAR, "w", encoding="utf-8") as f:
            json.dump({"labels": LICH_SU, "tongs": TONG, "xx": XX}, f)
    except Exception:
        pass


def _model():
    m = MoHinh()
    m.hoc_day_du(LICH_SU, TONG, XX, 0)
    return m


def predict(labels, tongs=None, chi_tiet=False):
    m = MoHinh()
    m.hoc_day_du(labels, tongs, None, 0)
    kq = m.du_doan()
    if chi_tiet:
        return kq
    return kq["nhan"]


def main():
    _nap_sidecar()
    ap = argparse.ArgumentParser(description="THUAT TOAN DU DOAN BY JOYBOY")
    ap.add_argument("--api", help="link API lay phien hien tai")
    ap.add_argument("--them", help="them mot phien T hoac X")
    ap.add_argument("--luu", action="store_true", help="luu lich su lai")
    ap.add_argument("--json", action="store_true", help="in ket qua dang JSON")
    a = ap.parse_args()

    if a.them:
        lb = chuan_hoa(a.them)
        if not lb:
            print("Chi nhan T hoac X")
            return
        LICH_SU.append(lb)
        TONG.append(None)
        XX.append(None)
        if a.luu:
            _luu_sidecar()
        print("Da them phien: %s (tong %d phien)" % (TEN_NHAN[lb], len(LICH_SU)))

    if a.api:
        try:
            req = urllib.request.Request(a.api, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                obj = json.loads(r.read().decode("utf-8", "replace"))
            ds = doc_phien(obj)
            if ds:
                r0 = ds[-1]
                if not LICH_SU or LICH_SU[-1] != r0["kq"] or (TONG and TONG[-1] != r0["tong"]):
                    LICH_SU.append(r0["kq"])
                    TONG.append(r0["tong"])
                    XX.append(r0["xx"])
                    print("API: them phien moi -> %s (tong %d)" % (TEN_NHAN[r0["kq"]], len(LICH_SU)))
                    if a.luu:
                        _luu_sidecar()
                else:
                    print("API: phien nay da co trong lich su")
        except Exception as e:
            print("Khong goi duoc API: %s" % e)

    if len(LICH_SU) < 20:
        print("Can it nhat 20 phien moi doan duoc. Dang co %d." % len(LICH_SU))
        return

    m = _model()
    kq = m.du_doan()
    if a.json:
        out = dict(kq)
        out["chi_tiet"] = out.get("chi_tiet", [])[:8]
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    print("")
    print("THUAT TOAN DU DOAN BY JOYBOY")
    print("-" * 52)
    print("Da hoc: %d phien" % len(LICH_SU))
    print("Phien tiep theo: %s  (%.1f%%)" % (TEN_NHAN[kq["nhan"]], kq["p"] * 100))
    print("Tin cay: %.1f%%" % (kq["tin_cay"] * 100))
    if kq["ty_le_that"] is not None:
        print("Muc nay thuc te thang: %.1f%% (%d lan)" % (kq["ty_le_that"] * 100, kq["n_bucket"]))
    print("Quyet dinh: %s" % kq["quyet_dinh"])
    print("-" * 52)
    for d in kq["chi_tiet"][:8]:
        if d["w"] > 0:
            print("  %-30s dung %.1f%% (%d mau)" % (d["ten"][:30], d["acc"] * 100, d["lan"]))


if __name__ == "__main__":
    main()
'''


def tao_file_thuat_toan(ten, rows, nguon_api, ins, oos, thu_muc="thuat_toan"):
    os.makedirs(thu_muc, exist_ok=True)
    ten_an_toan = "".join(c for c in ten if c.isalnum() or c in "_-") or "thuat_toan"
    labels = [r["kq"] for r in rows]
    tongs = [r.get("tong") for r in rows]
    xx = [r.get("xx") for r in rows]
    raw = json.dumps({"labels": labels, "tongs": tongs, "xx": xx},
                     ensure_ascii=False, separators=(",", ":"))
    b64 = base64.b64encode(zlib.compress(raw.encode("utf-8"), 9)).decode("ascii")
    dong = []
    for i in range(0, len(b64), 76):
        dong.append('    "%s"' % b64[i:i + 76])
    noi_dung = MAU
    noi_dung = noi_dung.replace("@@CORE@@", doc_core())
    noi_dung = noi_dung.replace("@@DU_LIEU@@", "\n".join(dong))
    noi_dung = noi_dung.replace("@@NGAY@@", time.strftime("%d/%m/%Y %H:%M"))
    noi_dung = noi_dung.replace("@@API@@", nguon_api or "(khong ro)")
    noi_dung = noi_dung.replace("@@NPHIEN@@", str(len(rows)))
    noi_dung = noi_dung.replace("@@INS@@", "%.1f%%" % (ins[0] * 100) if ins else "n/a")
    noi_dung = noi_dung.replace("@@OOS@@", "%.1f%%" % (oos[0] * 100) if oos else "n/a")
    noi_dung = noi_dung.replace("@@TENFILE@@", ten_an_toan + ".py")
    noi_dung = noi_dung.replace("@@MODULE@@", ten_an_toan)
    noi_dung = noi_dung.replace("@@SIDECAR@@", ten_an_toan + "_lich_su.json")
    path = os.path.join(thu_muc, ten_an_toan + ".py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(noi_dung)
    return path


# --------------------------------------------------------- ĐÁNH GIÁ
def danh_gia(labels, tongs=None, xx=None, ti_le_train=0.7, ten="du lieu"):
    n = len(labels)
    cut = int(n * ti_le_train)
    m1 = MoHinh()
    m1.hoc_day_du(labels, tongs, xx, 0)
    ins = (m1.ty_le(), m1.lan) if m1.lan else None
    m2 = MoHinh()
    m2.hoc_day_du(labels, tongs, xx, cut)
    oos = (m2.ty_le(), m2.lan) if m2.lan else None
    return m1, ins, oos


# --------------------------------------------------------- KIỂM ĐỊNH
def kiem_dinh(labels, tongs=None, so_lan=20, im_lang=False):
    """Permutation test: xáo trộn dữ liệu, xem mô hình có ăn may không."""
    n = len(labels)
    cut = int(n * 0.7)
    m = MoHinh()
    m.hoc_day_du(labels, tongs, None, cut)
    thuc = m.dung / float(m.lan) if m.lan else 0.5
    moc = []
    lb = list(labels)
    for _ in range(so_lan):
        random.shuffle(lb)
        mm = MoHinh()
        mm.hoc_day_du(lb, tongs, None, cut)
        moc.append(mm.dung / float(mm.lan) if mm.lan else 0.5)
    moc.sort()
    hon = sum(1 for v in moc if v >= thuc)
    p_value = (hon + 1.0) / (len(moc) + 1.0)
    if not im_lang:
        print("")
        print("KIEM DINH (permutation test, %d lan xao tron)" % so_lan)
        print("-" * 52)
        print("  Mo hinh that      : %.1f%%" % (thuc * 100))
        print("  Xao tron: cao nhat %.1f%% | trung vi %.1f%%" % (moc[-1] * 100, moc[len(moc) // 2] * 100))
        print("  p-value           : %.3f" % p_value)
        if p_value > 0.20:
            print("  -> KHONG co loi the that. %0.1f%% do an may." % (thuc * 100))
        elif p_value > 0.05:
            print("  -> Chua ket luan duoc, can them du lieu.")
        else:
            print("  -> Co dau hieu cau that (p < 0.05).")
    return p_value


# -------------------------------------------------------------- TEST
def _sim_ngau_nhien(n=1200):
    return [T if random.random() < 0.5 else X for _ in range(n)]


def _sim_nhip(k, nhieu=0.05, n=1200):
    ra = []
    i = 0
    mau = T
    while len(ra) < n:
        for _ in range(k):
            if len(ra) >= n:
                break
            lb = mau
            if random.random() < nhieu:
                lb = X if lb == T else T
            ra.append(lb)
        mau = X if mau == T else T
        i += 1
    return ra


def _sim_chu_ky(pat, nhieu=0.05, n=1200):
    ra = []
    i = 0
    while len(ra) < n:
        lb = pat[i % len(pat)]
        if random.random() < nhieu:
            lb = X if lb == T else T
        ra.append(lb)
        i += 1
    return ra


def _sim_dinh(p=0.72, n=1200):
    ra = [T if random.random() < 0.5 else X]
    for _ in range(n - 1):
        if random.random() < p:
            ra.append(ra[-1])
        else:
            ra.append(X if ra[-1] == T else T)
    return ra


def _sim_markov2(n=1200):
    # cầu dựa trên 2 phiên trước
    ra = [T, X]
    while len(ra) < n:
        a, b = ra[-2], ra[-1]
        if a == T and b == T:
            p = 0.30
        elif a == T and b == X:
            p = 0.55
        elif a == X and b == T:
            p = 0.45
        else:
            p = 0.70
        ra.append(T if random.random() < p else X)
    return ra


def _sim_bet_ngau_nhien(n=1200):
    ra = []
    mau = T
    while len(ra) < n:
        L = random.randint(2, 5)
        for _ in range(L):
            if len(ra) >= n:
                break
            ra.append(mau)
        mau = X if mau == T else T
    return ra


def _sim_tong(n=1200):
    """Tổng 3 xúc xắc thật, nhưng kết quả lệch theo tổng phiên trước."""
    ra = []
    xx = []
    for _ in range(n):
        d = [random.randint(1, 6) for _ in range(3)]
        s = sum(d)
        xx.append(d)
        if ra and ra[-1] == T:
            lb = T if s >= 10 else X
        else:
            lb = T if s >= 12 else X
        ra.append(lb)
    return ra, xx


def tu_kiem_tra():
    print("=" * 60)
    print(" TU KIEM TRA ENGINE - THUAT TOAN DU DOAN BY JOYBOY")
    print(" (hoc 70% dau, do 30% cuoi - khong nhin trom)")
    print("=" * 60)
    random.seed(7)

    cases = [
        ("1. Random 100% (khong co cau)", _sim_ngau_nhien(), None, None),
        ("2. Nhip 1-1 (5% nhieu)", _sim_nhip(1), None, None),
        ("3. Nhip 2-2 (5% nhieu)", _sim_nhip(2), None, None),
        ("4. Chu ky T-T-X (5% nhieu)", _sim_chu_ky([T, T, X]), None, None),
        ("5. Dinh 72% (cau bet dai)", _sim_dinh(0.72), None, None),
        ("6. Markov bac 2 (cau roi)", _sim_markov2(), None, None),
        ("7. Bet ngau nhien 2-5 phien", _sim_bet_ngau_nhien(), None, None),
    ]
    for ten, lb, tg, xx in cases:
        m, ins, oos = danh_gia(lb, tg, xx)
        print("")
        print("  %-34s" % ten)
        print("     trong mau : %5.1f%%  (%d lan doan)" % (ins[0] * 100, ins[1]) if ins else "     trong mau : n/a")
        if oos:
            co = ""
            if oos[0] < 0.55 and "Random" in ten:
                co = "  <- dung: khong bia ra cau"
            elif oos[0] >= 0.65:
                co = "  <- hoc duoc cau that"
            print("     ngoai mau : %5.1f%%  (%d lan doan)%s" % (oos[0] * 100, oos[1], co))
        else:
            print("     ngoai mau : n/a")

    lb, xx = _sim_tong()
    m, ins, oos = danh_gia(lb, None, xx)
    print("")
    print("  %-34s" % "8. Cau theo tong xuc xac")
    if ins:
        print("     trong mau : %5.1f%%  (%d lan doan)" % (ins[0] * 100, ins[1]))
    if oos:
        print("     ngoai mau : %5.1f%%  (%d lan doan)" % (oos[0] * 100, oos[1]))
    print("")
    print("=" * 60)
    print(" Doc ket qua: ~50% = du lieu khong co cau, danh la mat.")
    print(" Tu 58% tro len moi goi la co loi the that.")
    print("=" * 60)


# ------------------------------------------------------------ COLLECT
def thu_thap(api, target, interval, cache_path, headers):
    rows = doc_cache(cache_path)
    print("Da co %d phien trong cache." % len(rows))
    if rows:
        print("Phien cuoi: %s" % TEN_NHAN[rows[-1]["kq"]])
    dem_loi = 0
    dem_trang = 0
    t0 = time.time()
    try:
        while len(rows) < target:
            try:
                obj, _ = http_json(api, headers)
                ds = doc_phien(obj)
                dem_loi = 0
            except Exception:
                dem_loi += 1
                print("  loi mang (%d/4)..." % dem_loi)
                if dem_loi >= 4:
                    print("Server loi 4 lan lien tiep - dung.")
                    break
                time.sleep(3)
                continue
            if not rows and ds:
                cau = doc_cau(obj, ds[-1]["kq"])
                if cau:
                    cau = cau[:-1]
                    for lb in cau:
                        rows.append({"id": None, "kq": lb, "tong": None, "xx": None})
                    ghi_cache(cache_path, rows)
                    print("  Nap tu field 'cau': %d phien cu" % len(cau))
            if not ds:
                dem_trang += 1
                if dem_trang >= 6:
                    print("6 lan khong thay phien moi - dung.")
                    break
            else:
                dem_trang = 0
                for r in ds:
                    moi = True
                    if rows and rows[-1]["id"] is not None and r["id"] is not None:
                        moi = r["id"] != rows[-1]["id"]
                    elif rows:
                        moi = not (rows[-1]["kq"] == r["kq"] and rows[-1]["tong"] == r["tong"] and rows[-1]["id"] == r["id"])
                    if moi:
                        rows.append(r)
                        with open(cache_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        print("  [%d/%d] %s  (id=%s, tong=%s)" % (
                            len(rows), target, TEN_NHAN[r["kq"]], r["id"], r["tong"]))
                        break
            con = target - len(rows)
            if con <= 0:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        print("")
        print("Dung tay. Giữ lai %d phien da gom." % len(rows))
    dt = time.time() - t0
    print("")
    print("Xong: %d phien trong %.0f giay." % (len(rows), dt))
    return rows


# --------------------------------------------------------------- LIVE
def _dinh_dang(kq):
    return "%s %5.1f%%" % (TEN_NHAN[kq["nhan"]], kq["p"] * 100)


def che_do_live(api, interval, headers, cache_path, ten_export, so_phien_toi_da=0):
    """Chạy live: đoán phiên kế tiếp -> chờ kết quả -> đối chiếu ĐÚNG/SAI."""
    rows = doc_cache(cache_path)
    print("=" * 58)
    print(" THUAT TOAN DU DOAN BY JOYBOY  -  CHE DO LIVE")
    print("=" * 58)
    print(" API: %s" % api)
    print(" Lich su dang co: %d phien" % len(rows))
    print(" Ctrl+C de dung (van xuat file thuat toan)")
    print("=" * 58)

    def them(r):
        if rows and rows[-1]["id"] is not None and r["id"] is not None:
            if rows[-1]["id"] == r["id"]:
                return False
        elif rows and rows[-1]["kq"] == r["kq"] and rows[-1]["tong"] == r["tong"]:
            return False
        rows.append(r)
        with open(cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return True

    tong = 0
    dung = 0
    bo = 0
    bo_dung = 0
    thieu = 0
    thieu_dung = 0
    sai_lien = 0
    sai_lien_nhat = 0
    da_doan = 0
    pending = None
    last_key = None
    lan_loi = 0

    try:
        while True:
            try:
                obj, _ = http_json(api, headers)
                ds = doc_phien(obj)
                lan_loi = 0
            except Exception:
                lan_loi += 1
                print("   ... loi mang (%d/5), thu lai sau 3s" % lan_loi)
                if lan_loi >= 5:
                    print("   Server loi 5 lan lien tiep - dung.")
                    break
                time.sleep(3)
                continue

            if not ds:
                time.sleep(interval)
                continue

            r = ds[-1]
            key = (r["id"], r["kq"], r["tong"])
            if key == last_key:
                time.sleep(interval)
                continue

            # ---- có phiên mới: nếu đang chờ thì đối chiếu
            if pending is not None:
                that = r["kq"]
                if pending.get("trang_thai") == "thieu":
                    thieu += 1
                    if that == pending["nhan"]:
                        thieu_dung += 1
                    dau = "❔ THAM KHẢO"
                elif pending["muc"] > 0:
                    tong += 1
                    if that == pending["nhan"]:
                        dung += 1
                        sai_lien = 0
                        dau = "✅ ĐÚNG"
                    else:
                        sai_lien += 1
                        if sai_lien > sai_lien_nhat:
                            sai_lien_nhat = sai_lien
                        dau = "❌ SAI "
                else:
                    bo += 1
                    if that == pending["nhan"]:
                        bo_dung += 1
                    dau = "⏭️ BỎ  "
                acc = (dung / float(tong) * 100.0) if tong else 0.0
                print("  %-9s | DĐ: %-4s | KQ: %-4s | %s | %s" % (
                    str(r["id"]), TEN_NHAN[pending["nhan"]], TEN_NHAN[that],
                    dau, time.strftime("%H:%M:%S")))
                print("  📊 Tổng: %d | Đúng: %d | Acc: %.1f%% | Chuỗi sai: %d | Bỏ: %d (bỏ mà đúng: %d)" % (
                    tong, dung, acc, sai_lien, bo, bo_dung))
                if thieu:
                    print("  ❔ Chưa đủ dữ liệu (không tính): %d (đoán đúng %d)" % (thieu, thieu_dung))
                print("")
                pending = None

            them(r)
            last_key = key
            if len(rows) < 20:
                print("  ... moi co %d phien, can 20 moi doan duoc" % len(rows))
                time.sleep(interval)
                continue

            # ---- học lại từ toàn bộ lịch sử rồi đoán phiên kế tiếp
            labels = [x["kq"] for x in rows]
            tongs = [x.get("tong") for x in rows]
            xx = [x.get("xx") for x in rows]
            mm = MoHinh()
            mm.hoc_day_du(labels, tongs, xx, 0)
            kq = mm.du_doan()
            pending = {"nhan": kq["nhan"], "muc": kq["muc"], "p": kq["p"],
                       "trang_thai": kq["trang_thai"]}
            da_doan += 1

            moc = ""
            if kq["ty_le_that"] is not None:
                moc = " | muc nay thuc thang %.1f%% (n=%d)" % (kq["ty_le_that"] * 100, kq["n_bucket"])
            print("  👋 Sau phiên %s -> dự đoán: %s" % (r["id"], _dinh_dang(kq)))
            print("     %s%s" % (kq["quyet_dinh"], moc))
            print("     ⏳ Đang chờ kết quả...")
            sys.stdout.flush()

            if so_phien_toi_da and da_doan >= so_phien_toi_da:
                print("")
                print("  Da du %d phien doan - dung theo yeu cau." % so_phien_toi_da)
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        print("")
        print("  Dung tay.")

    print("")
    print("=" * 58)
    if tong:
        print("  KET QUA: %d/%d đúng = %.1f%%" % (dung, tong, dung / float(tong) * 100))
    print("  Bỏ phiên: %d (trong đó bỏ mà lại đúng: %d)" % (bo, bo_dung))
    print("  Chưa đủ dữ liệu (không tính): %d (đoán đúng %d)" % (thieu, thieu_dung))
    print("  Chuỗi sai dài nhất: %d" % sai_lien_nhat)
    print("=" * 58)
    if rows and len(rows) >= 20:
        labels = [x["kq"] for x in rows]
        tongs = [x.get("tong") for x in rows]
        xx = [x.get("xx") for x in rows]
        m1, ins, oos = danh_gia(labels, tongs, xx)
        if ten_export:
            path = tao_file_thuat_toan(ten_export, rows, api, ins, oos)
            print("Da xuat file thuat toan: %s" % path)
    return rows


# ------------------------------------------------------------- WIZARD
def wizard():
    print("=" * 58)
    print(" THUAT TOAN DU DOAN BY JOYBOY  -  v5")
    print("=" * 58)
    print("")
    api = input("1. Link API (Enter = link cu, de trong = khong dung): ").strip()
    if not api:
        api = "https://julian-obtain-deleted-chair.trycloudflare.com/lc79/api/tx"
    try:
        target = int(input("2. Gom bao nhieu phien? (Enter = 1000): ").strip() or "1000")
    except Exception:
        target = 1000
    try:
        interval = float(input("3. Nghi giua cac lan goi, giay (Enter = 2): ").strip() or "2")
    except Exception:
        interval = 2.0
    ten = input("4. Ten file thuat toan (Enter = THUAT_TOAN_BY_JOYBOY): ").strip()
    if not ten:
        ten = "THUAT_TOAN_BY_JOYBOY"

    cache = "cau_cache.jsonl"
    print("")
    rows = thu_thap(api, target, interval, cache, None)
    if len(rows) < 20:
        print("Chua du du lieu (can >= 20 phien). Chay lai sau.")
        return
    labels = [r["kq"] for r in rows]
    tongs = [r.get("tong") for r in rows]
    xx = [r.get("xx") for r in rows]
    m, ins, oos = danh_gia(labels, tongs, xx)
    kq = m.du_doan()
    in_du_doan(kq, len(rows), oos, ins)
    path = tao_file_thuat_toan(ten, rows, api, ins, oos)
    print("")
    print("Da xuat file thuat toan: %s" % path)
    print("Chay: python3 %s" % path)


# --------------------------------------------------------------- MAIN
def main():
    ap = argparse.ArgumentParser(
        description="THUAT TOAN DU DOAN BY JOYBOY - engine da bo doan + kiem dinh")
    ap.add_argument("--api", help="link API tra ve phien hien tai")
    ap.add_argument("--target", type=int, default=1000, help="so phien muon gom")
    ap.add_argument("--interval", type=float, default=2.0, help="giay nghi giua cac lan goi")
    ap.add_argument("--history", help='chuoi lich su, vd "T X T T X"')
    ap.add_argument("--file", help="file json/jsonl chua lich su")
    ap.add_argument("--cache", default="cau_cache.jsonl", help="file cache")
    ap.add_argument("--export", help="ten file thuat toan xuat ra")
    ap.add_argument("--test", action="store_true", help="tu kiem tra engine")
    ap.add_argument("--kiem-dinh", action="store_true", help="permutation test")
    ap.add_argument("--live", action="store_true", help="chay live: doan -> cho ket qua -> doi chieu dung/sai")
    ap.add_argument("--so-phien", type=int, default=0, help="live: dung sau bao nhieu phien da doan")
    ap.add_argument("--so-lan-xao", type=int, default=20, help="so lan xao tron khi kiem dinh")
    ap.add_argument("--header", action="append", default=[], help="them header: 'Key: Value'")
    a = ap.parse_args()

    if a.test:
        tu_kiem_tra()
        return

    headers = {}
    for h in a.header:
        if ":" in h:
            k, v = h.split(":", 1)
            headers[k.strip()] = v.strip()

    if a.live:
        if not a.api:
            print("Can --api de chay live.")
            return
        che_do_live(a.api, a.interval, headers or None, a.cache,
                    a.export or "THUAT_TOAN_BY_JOYBOY", a.so_phien)
        return

    rows = []
    if a.history:
        labels = parse_chuoi(a.history)
        rows = [{"id": None, "kq": l, "tong": None, "xx": None} for l in labels]
    elif a.file:
        with open(a.file, "r", encoding="utf-8") as f:
            txt = f.read()
        try:
            obj = json.loads(txt)
            rows = doc_phien(obj)
        except Exception:
            rows = []
            for line in txt.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                kq = chuan_hoa(d.get("kq") or d.get("ket_qua"))
                if kq:
                    rows.append({"id": d.get("id"), "kq": kq, "tong": d.get("tong"), "xx": d.get("xx")})
    elif a.api:
        rows = thu_thap(a.api, a.target, a.interval, a.cache, headers or None)
    else:
        rows = doc_cache(a.cache)
        if len(rows) < 20:
            wizard()
            return
        print("Dung %d phien trong cache (%s)." % (len(rows), a.cache))

    if len(rows) < 20:
        print("Can it nhat 20 phien. Dang co %d." % len(rows))
        return

    labels = [r["kq"] for r in rows]
    tongs = [r.get("tong") for r in rows]
    xx = [r.get("xx") for r in rows]

    if a.kiem_dinh:
        kiem_dinh(labels, tongs, a.so_lan_xao)
        return

    m, ins, oos = danh_gia(labels, tongs, xx)
    kq = m.du_doan()
    in_du_doan(kq, len(rows), oos, ins)

    if a.export:
        path = tao_file_thuat_toan(a.export, rows, a.api, ins, oos)
        print("")
        print("Da xuat: %s" % path)


if __name__ == "__main__":
    main()
