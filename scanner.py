"""Polymarket Pro Wallet Finder v9.0 — Selective Upgrade (v8.3 Core + v10.3 CLOB/Event-Z/Cursor/Fee-Adjusted LogG).

Giữ nguyên từ v8.3:
- Kiến trúc Phễu 3 Tầng Fail-Fast + SQLite Compressed Disk Cache (TTL 12h).
- 4 Lưới độc lập chống Overfit + Xếp hạng theo Deflated Z (EVT).
- Ngưỡng Size 30d tách biệt Weather vs Other; 2 chân Lưới 2 (Zero-Sell% VÀ REDEEM PnL%).
- Nhãn độ dày lịch sử (Mature / Growing / Rising).

Nâng cấp chọn lọc từ v10.3 & Extractor v2.3:
- Chuẩn Data API v2: thêm MERGEABLE, dedup thuần theo token_id (ưu tiên trạng thái đóng), tính total_pnl = realized_pnl + unrealized_pnl.
- Tối ưu API: truyền start_cursor từ Tầng 2 -> Tầng 3, hỗ trợ Cửa sổ thời gian (90/180/365/All), xử lý HTTP 429 theo Retry-After.
- Event-level Z-score (gom cụm theo event_id / event_slug / condition_id) chống thổi phồng đa ô.
- CLOB Transferability Probe (/prices-history 1m) chạy riêng cho nhóm đạt 3/4 - 4/4 Lưới để nhận diện Slow Alpha / Maker / Latency Sniper.
- Shrunk LogG (+60s + Phí Taker thực tế theo từng danh mục) & Walk-Forward 3 lát 30 ngày.
- UX nâng cao: Deep-link sang App Backtest Extractor, @st.fragment chọn dòng, xuất JSON & danh sách 0x.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import sqlite3
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st

VERSION = "9.0"
st.set_page_config(
    page_title=f"Polymarket Pro Wallet Finder v{VERSION}",
    page_icon="⚡",
    layout="wide",
)

# ======================== FIXED STRATEGY CONSTANTS ========================
BASE_V2_URL = "https://data-api.polymarket.com/v2"
LEADERBOARD_URL = f"{BASE_V2_URL}/leaderboard"
POSITIONS_URL = f"{BASE_V2_URL}/positions"
ACTIVITY_URL = f"{BASE_V2_URL}/activity"
CLOB_HIST_URL = "https://clob.polymarket.com/prices-history"

SETTLED_STATUSES = ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST", "MERGEABLE")
STATUS_PRIORITY = {"CLOSED": 5, "REDEEMABLE_LOST": 4, "REDEEMABLE": 3, "MERGEABLE": 2, "OPEN": 1}
CURSOR_ANCHORS = (
    "user", "status", "category", "time_period", "order_by",
    "sort_by", "sort_direction", "type", "side", "start",
)

CACHE_DB_PATH = "wallet_finder_v9_cache.sqlite"
CACHE_TTL_SEC = 12 * 3600  # 12 giờ
DEFAULT_WORKERS = 24
VN_TZ = timezone(timedelta(hours=7))
EVM_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+|```|</?[a-zA-Z_][a-zA-Z0-9_-]*[^>]*>")

_THREAD_LOCAL = threading.local()
_FRAGMENT = getattr(st, "fragment", lambda fn: fn)
_HAS_BORDER = "border" in inspect.signature(st.metric).parameters

CATEGORY_OPTIONS: dict[str, str] = {
    "Weather (Thời tiết & Nhiệt độ)": "WEATHER",
    "Esports (CS2, Dota 2, LoL...)": "ESPORTS",
    "Sports (NBA, Tennis, Bóng đá...)": "SPORTS",
    "Finance (Chỉ số, Cổ phiếu, Vàng)": "FINANCE",
    "Economics (Fed, CPI, GDP)": "ECONOMICS",
    "Politics (Chính trị & Bầu cử)": "POLITICS",
    "Crypto (Tiền mã hóa)": "CRYPTO",
    "Culture (Văn hóa & Giải trí)": "CULTURE",
    "Mentions (Từ khóa & Phát ngôn)": "MENTIONS",
    "Tech (Công nghệ & AI)": "TECH",
    "All Categories (Toàn sàn)": "OVERALL",
}

# Hệ số phí Taker Polymarket theo công thức: fee_per_share = r * p * (1 - p)
# Weather=1%, Sports/Esports/Finance/Tech=5%, Politics/Mentions=1% (Elections=5%), mặc định bảo thủ=2%.
CATEGORY_TAKER_FEE_RATE: dict[str, float] = {
    "WEATHER": 0.01,
    "ESPORTS": 0.05,
    "SPORTS": 0.05,
    "FINANCE": 0.05,
    "TECH": 0.05,
    "POLITICS": 0.01,
    "MENTIONS": 0.01,
    "ECONOMICS": 0.02,
    "CRYPTO": 0.02,
    "CULTURE": 0.02,
    "OVERALL": 0.02,
}

RANGE_OPTIONS: dict[str, str] = {
    "Gộp chéo (Month + All)": "CROSS_MA",
    "Monthly (30d)": "MONTH",
    "All Time": "ALL",
    "Weekly (7d)": "WEEK",
}

# Khóa cứng bậc tự do tham số chống p-hacking
STRATEGY_PRESETS: dict[str, dict[str, Any]] = {
    "Chuẩn Copy-Trade (4/4)": {
        "min_net_pnl": 800.0,
        "min_pv_pct": 3.0,
        "min_markets": 60,
        "max_markets": 5000,
        "max_inactive_days": 10.0,
        "min_med_pos_weather": 40.0,
        "min_med_pos_other": 250.0,
        "min_hold_hours": 3.0,
        "live_cutoff_hours": 1.5,
        "max_live_cap_pct": 20.0,
        "min_act_matched": 25,
        "min_hold_redeem": 78.0,
        "min_zero_sell_pct": 75.0,
        "min_true_roi": 4.5,
        "min_cap_edge": 2.5,
        "z_strict": True,
        "max_w_entry": 78.0,
        "min_core_band": 70.0,
        "max_high_fav": 15.0,
        "max_hedged_pct": 10.0,
        "require_ex_top5": True,
        "require_open_net_positive": True,
        "max_act_pages": 6,
        "max_clob_drift_c": 2.5,
        "min_clob_kill_samples": 5,
    },
    "Nới lỏng Săn Gem (3/4+)": {
        "min_net_pnl": 500.0,
        "min_pv_pct": 2.5,
        "min_markets": 40,
        "max_markets": 5000,
        "max_inactive_days": 14.0,
        "min_med_pos_weather": 25.0,
        "min_med_pos_other": 150.0,
        "min_hold_hours": 2.5,
        "live_cutoff_hours": 1.5,
        "max_live_cap_pct": 25.0,
        "min_act_matched": 20,
        "min_hold_redeem": 72.0,
        "min_zero_sell_pct": 68.0,
        "min_true_roi": 3.5,
        "min_cap_edge": 2.0,
        "z_strict": False,
        "max_w_entry": 80.0,
        "min_core_band": 65.0,
        "max_high_fav": 20.0,
        "max_hedged_pct": 12.0,
        "require_ex_top5": True,
        "require_open_net_positive": True,
        "max_act_pages": 6,
        "max_clob_drift_c": 3.0,
        "min_clob_kill_samples": 5,
    },
}


# ======================== HELPERS & HTTP SESSION ========================
def get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.headers.update({"Accept": "application/json", "User-Agent": f"Polymarket-Wallet-Finder/{VERSION}"})
        _THREAD_LOCAL.session = sess
    return sess


def sf(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, (dict, list, bool)):
            return default
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return default


def clean_text(val: Any, n: int = 64) -> str:
    s = re.sub(r"\s+", " ", _CTRL_RE.sub(" ", str(val or ""))).strip()
    return (s[: n - 1].rstrip() + "…") if len(s) > n else s


def to_epoch(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    f = sf(val, -1.0)
    if f > 0:
        return f / 1000.0 if f > 1e11 else f
    s = str(val).strip()
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        dt = pd.to_datetime(s, utc=True, errors="coerce")
        return None if pd.isna(dt) else float(dt.timestamp())


def to_epoch_series(s: pd.Series) -> pd.Series:
    if s.empty:
        return pd.Series(dtype="float64", index=s.index)
    num = pd.to_numeric(s, errors="coerce").where(lambda x: x > 0, np.nan)
    out = pd.Series(np.where(num > 1e11, num / 1000.0, num), index=s.index, dtype="float64")
    need = out.isna() & s.notna() & (s.astype(str).str.strip() != "")
    if need.any():
        dt = pd.to_datetime(s[need], format="mixed", utc=True, errors="coerce")
        ok = dt.notna()
        if ok.any():
            out.loc[dt[ok].index] = (dt[ok] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy("float64")
    return out


def calc_evt_max_z(n_scanned: int) -> float:
    """Nhiễu cực đại kỳ vọng E[max Z | H0] theo Extreme Value Theory."""
    n = max(int(n_scanned), 2)
    a = math.sqrt(2.0 * math.log(n))
    return max(0.0, a - (math.log(max(math.log(n), 1.0001)) + math.log(4.0 * math.pi)) / (2.0 * a))


def calc_dynamic_z_min(n_scanned: int, strict: bool = True) -> tuple[float, float]:
    em = calc_evt_max_z(n_scanned)
    z_req = max(1.65, round(0.75 * em, 2)) if strict else max(1.45, round(0.65 * em, 2))
    return z_req, round(em, 2)


# ======================== SQLITE COMPRESSED DISK CACHE ========================
class DiskCache:
    """Cache cục bộ nén zlib (TTL 12h) trên main thread."""

    def __init__(self, db_path: str = CACHE_DB_PATH, ttl_sec: int = CACHE_TTL_SEC):
        self.db_path = db_path
        self.ttl_sec = ttl_sec
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=15)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_cache (
                    cache_key TEXT PRIMARY KEY,
                    updated_at REAL NOT NULL,
                    payload BLOB NOT NULL
                )
                """
            )

    def get(self, key: str) -> Any | None:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT updated_at, payload FROM api_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        if not row or (now - float(row[0]) > self.ttl_sec):
            return None
        try:
            return json.loads(zlib.decompress(row[1]).decode("utf-8"))
        except Exception:
            return None

    def set_many(self, items: list[tuple[str, Any]]) -> None:
        if not items:
            return
        now = time.time()
        rows = [
            (k, now, zlib.compress(json.dumps(v, separators=(",", ":")).encode("utf-8"), level=5))
            for k, v in items
        ]
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO api_cache (cache_key, updated_at, payload) VALUES (?, ?, ?)",
                rows,
            )

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM api_cache").fetchone()
        return int(row[0]) if row else 0

    def clear(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute("DELETE FROM api_cache")
            conn.isolation_level = None
            conn.execute("VACUUM")
        finally:
            conn.close()


# ======================== DATA API V2 CURSOR FETCHER ========================
def fetch_json(
    url: str,
    params: dict[str, Any],
    stats: dict[str, int] | None = None,
    lock: threading.Lock | None = None,
    attempts: int = 3,
) -> Any:
    sess = get_http_session()
    for i in range(attempts):
        try:
            r = sess.get(url, params=params, timeout=(8.0, 18.0))
        except requests.RequestException:
            time.sleep(0.35 * (i + 1))
            continue
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                return None
        if r.status_code == 429:
            if stats is not None and lock is not None:
                with lock:
                    stats["429"] = stats.get("429", 0) + 1
            time.sleep(min(6.0, sf(r.headers.get("Retry-After"), 1.0 * (i + 1))))
        elif r.status_code >= 500:
            time.sleep(0.45 * (i + 1))
        else:
            return None
    return None


def fetch_v2_cursor(
    endpoint: str,
    base_params: dict[str, Any],
    max_pages: int = 10,
    stop_ts: float | None = None,
    ts_keys: tuple[str, ...] = ("last_event_at", "timestamp", "updated_at", "created_at"),
    start_cursor: str | None = None,
    min_pnl_stop: float | None = None,
    stats: dict[str, int] | None = None,
    lock: threading.Lock | None = None,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Kéo dữ liệu chuẩn Polymarket Data API v2 (100% Cursor-only, không dùng offset/v1)."""
    clean = {k: v for k, v in base_params.items() if v is not None}
    anchors = {k: clean[k] for k in CURSOR_ANCHORS if k in clean}
    params = {**anchors, "cursor": start_cursor} if start_cursor else dict(clean)

    rows: list[dict[str, Any]] = []
    seen_cursors: set[str] = {start_cursor} if start_cursor else set()
    has_more = False
    nxt: str | None = None
    stopped = False

    for _ in range(max(1, max_pages)):
        payload = fetch_json(endpoint, params, stats=stats, lock=lock)
        if payload is None:
            break

        batch = (
            payload
            if isinstance(payload, list)
            else (payload.get("data") or payload.get("results") or payload.get("leaderboard") or [])
        )
        pag = payload.get("pagination") or {} if isinstance(payload, dict) else {}
        nxt = pag.get("next_cursor") or (payload.get("next_cursor") if isinstance(payload, dict) else None)
        has_more = bool(pag.get("has_more", bool(nxt)))

        if not batch:
            return rows, False, nxt

        for r in batch:
            if stop_ts is not None:
                t = next((x for k in ts_keys if (x := to_epoch(r.get(k))) is not None), None)
                if t is not None and t < stop_ts:
                    stopped = True
                    continue
            rows.append(r)

        if min_pnl_stop is not None and sf(batch[-1].get("pnl") or batch[-1].get("total_pnl")) < min_pnl_stop:
            stopped = True

        if stopped or not has_more or not nxt or nxt in seen_cursors:
            break
        seen_cursors.add(nxt)
        params = {**anchors, "cursor": nxt}

    return rows, (has_more and not stopped), nxt


# ======================== STEP 1: EXPANDED LEADERBOARD V2 ========================
def _extract_wallet_addr(item: dict[str, Any]) -> str:
    if not isinstance(item, dict):
        return ""
    for k in ("user_id", "proxy_wallet", "proxyWallet", "user_address", "user", "wallet", "address", "trader"):
        val = str(item.get(k) or "").strip().lower()
        if EVM_ADDR_RE.match(val):
            return val
    prof = item.get("profile")
    if isinstance(prof, dict):
        for k in ("user_id", "proxy_wallet", "proxyWallet", "address", "wallet"):
            val = str(prof.get(k) or "").strip().lower()
            if EVM_ADDR_RE.match(val):
                return val
    return ""


def step1_fetch_leaderboard(
    cat_code: str,
    rng_code: str,
    order_by: str,
    top_n: int,
    include_vol_merge: bool,
    min_pnl_stop: float,
    workers: int,
    stats: dict[str, int],
    lock: threading.Lock,
) -> tuple[pd.DataFrame, str]:
    periods = ["MONTH", "ALL"] if rng_code == "CROSS_MA" else [rng_code.upper()]
    orders = ["PNL", "VOL"] if include_vol_merge else [order_by.upper()]
    slices = [(p, o) for p in periods for o in orders]
    per_n = min(1000, math.ceil(top_n * (1.5 if len(slices) == 1 else 0.85)))

    def _pull_slice(sl: tuple[str, str]) -> list[dict[str, Any]]:
        p_code, o_code = sl
        rows, _, _ = fetch_v2_cursor(
            LEADERBOARD_URL,
            {"category": cat_code, "time_period": p_code, "order_by": o_code, "limit": min(500, max(50, per_n))},
            max_pages=math.ceil(per_n / 500),
            min_pnl_stop=min_pnl_stop if o_code == "PNL" else None,
            stats=stats,
            lock=lock,
        )
        return rows[:per_n]

    wmap: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(slices)))) as ex:
        for rows in ex.map(_pull_slice, slices):
            for idx, r in enumerate(rows, 1):
                w = _extract_wallet_addr(r)
                if not w:
                    continue
                pnl = sf(r.get("pnl") or r.get("total_pnl"))
                vol = sf(r.get("vol") or r.get("volume") or r.get("total_volume"))
                pv = round(pnl / vol * 100.0, 2) if vol > 0 else 0.0
                rank = int(sf(r.get("rank"), idx))
                nm = clean_text(
                    r.get("user_name") or r.get("userName") or r.get("name") or r.get("pseudonym") or "", 48
                ) or f"{w[:
