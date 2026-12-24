"""Polymarket Pro Wallet Finder v9.3.3 — Unified Preset + Sequential Multi-Category Sweep.

Cập nhật v9.3.3 (giữ nguyên 100% luật lọc UNIFIED_PRESET & tái dùng SQLite Cache v93):
- Thêm chế độ quét tuần tự 10 Category (bỏ OVERALL), cho phép chọn tập con để quét tiếp khi cần.
- Đặt WEATHER chạy cuối cùng để tránh áp nhầm phương sai rời rạc (use_me) cho ví đa mảng.
- Khử trùng ví toàn cục sau Chặng 1 (ví rớt Chặng 1 ở mảng A vẫn được xét ở mảng B; ví đã soi
  Tầng 1–3 chỉ kiểm toán đúng 1 lần) và tự động tính lại E[max Z] / FWER 5% theo tổng ví duy nhất.
- Cập nhật live bảng kết quả + session_state sau từng Category (chống mất trắng khi đứt phiên).
- Vá 3 lỗi tiềm ẩn khi quét dài: nâng CACHE_MAX_ROWS lên 25.000, fallback tự kéo lại T2 nếu mất
  cache ở Chặng 4, và chặn ghi cache dữ liệu rỗng/cụt khi dính HTTP 429/timeout (attempts=4 + jitter).
- Bảng đơn giữ nguyên 10 cột; chế độ nhiều Category thêm đúng 1 cột "Danh mục" + expander thống kê phễu.
- Đổi khóa session_state sang v933 để tránh xung đột với bản v9.3.2 trên Streamlit Cloud.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import sqlite3
import tempfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from statistics import NormalDist
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st

VERSION = "9.3.3"
st.set_page_config(
    page_title=f"Polymarket Pro Wallet Finder v{VERSION}",
    page_icon="⚡",
    layout="wide",
)

# ======================== FIXED API & RUNTIME CONSTANTS ========================
BASE_V2_URL = "https://data-api.polymarket.com/v2"
LEADERBOARD_URL = f"{BASE_V2_URL}/leaderboard"
POSITIONS_URL = f"{BASE_V2_URL}/positions"
ACTIVITY_URL = f"{BASE_V2_URL}/activity"

SETTLED_STATUSES = ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST", "MERGEABLE")
STATUS_PRIORITY = {"CLOSED": 5, "REDEEMABLE_LOST": 4, "REDEEMABLE": 3, "MERGEABLE": 2, "OPEN": 1}
CURSOR_ANCHORS = (
    "user", "status", "category", "time_period", "order_by",
    "sort_by", "sort_direction", "type", "side", "start",
)

# Giữ nguyên tên file cache v93 để tận dụng dữ liệu API đã quét sẵn
CACHE_DB_PATH = os.path.join(tempfile.gettempdir(), "wallet_finder_v93_cache.sqlite")
CACHE_TTL_SEC = 12 * 3600
CACHE_MAX_ROWS = 25000
DEFAULT_WORKERS = 16
HEDGE_MIN_USDC = 10.0
EULER_GAMMA = 0.5772156649015329
VN_TZ = timezone(timedelta(hours=7))

EVM_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+|```|</?[a-zA-Z_][a-zA-Z0-9_-]*[^>]*>")
EVENT_SLUG_DATE_RE = re.compile(
    r"^(.+-on-(?:january|february|march|april|may|june|july|august|september|october|november|december)-\d{1,2}(?:-\d{4})?)(?:-.*)?$",
    re.IGNORECASE,
)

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
    "All Categories (Toàn sàn - Bảng OVERALL)": "OVERALL",
    "🔥 Tất cả 10 Category (tuần tự, bỏ OVERALL)": "ALL_SEQ",
}

# Đặt WEATHER cuối để ví đa mảng không bị áp nhầm phương sai rời rạc của Weather
SWEEP_CATEGORIES: tuple[str, ...] = (
    "ESPORTS",
    "SPORTS",
    "FINANCE",
    "ECONOMICS",
    "POLITICS",
    "CRYPTO",
    "CULTURE",
    "MENTIONS",
    "TECH",
    "WEATHER",
)

RANGE_OPTIONS: dict[str, str] = {
    "Gộp chéo (Month + All)": "CROSS_MA",
    "Monthly (30d)": "MONTH",
    "All Time": "ALL",
    "Weekly (7d)": "WEEK",
}

# ======================== UNIFIED LOCKED PRESET (v9.3.x) ========================
UNIFIED_PRESET: dict[str, Any] = {
    # Chặng 1: Bề mặt
    "min_net_pnl": 1000.0,
    "min_pv_pct": 3.0,
    # Chặng 2 (Tầng 1): Độ tươi theo lệnh BUY & bán sớm gần đây
    "max_inactive_days": 7.0,
    "quick_no_sell_pct": 60.0,
    # Chặng 3 (Tầng 2): Sơ bộ kèo đóng & chặn Bot 30 ngày
    "min_markets": 100,
    "max_markets_30d": 600,        # ≤ 20 thị trường/ngày trung bình 30 ngày gần nhất
    "max_markets_window": 5000,    # Trần kỹ thuật bảo vệ RAM trên Cloud
    "max_act_pages": 8,            # Tối đa 4.000 BUY + 4.000 SELL / ví
    # Lưới 1: Cỡ mẫu độc lập & thời gian giữ (đã bỏ lọc Size tối thiểu)
    "min_events": 25,
    "min_act_matched": 25,
    "min_hold_hours": 3.0,
    "live_cutoff_hours": 1.5,
    "max_live_cap_pct": 20.0,
    # Lưới 2: Kỷ luật giữ đến đáo hạn (> 80% cả 2 vế)
    "min_zero_sell_pct": 80.0,
    "min_hold_redeem": 80.0,
    # Lưới 3: Biên an toàn trượt 2¢ + phí Weather 1% & Event-Z > 2.0
    "min_true_roi": 5.0,
    "min_cap_edge": 2.5,
    "min_event_z": 2.0,
    # Lưới 4: Cấu trúc giá & kiểm soát rủi ro (đã bỏ WEntry trùng lặp)
    "min_core_band": 80.0,         # Dải 20¢–80¢ > 80%
    "max_high_fav": 15.0,          # Dải ≥ 85¢ ≤ 15%
    "max_hedged_pct": 10.0,        # Hedge 2 đầu / SPLIT / MERGE < 10%
    "require_ex_top5": True,       # Bỏ 5 kèo thắng lớn nhất vẫn > $0
    "max_open_loss_ratio": 0.35,   # Lỗ OPEN không quá 35% lãi đã chốt
}


# ======================== PURE UTILITY HELPERS ========================
def sf(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, (dict, list, bool)):
            return default
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return default


def fmt_signed_usd(val: float) -> str:
    if abs(val) < 0.5:
        return "$0"
    return f"+${val:,.0f}" if val > 0 else f"-${abs(val):,.0f}"


def fmt_compact_usd(val: float) -> str:
    if abs(val) < 0.5:
        return "$0"
    sign = "+" if val > 0 else "-"
    av = abs(val)
    if av >= 1000.0:
        return f"{sign}${av / 1000.0:,.1f}k"
    return f"{sign}${av:,.0f}"


def clean_text(val: Any, max_len: int = 48) -> str:
    s = re.sub(r"\s+", " ", CTRL_RE.sub(" ", str(val or ""))).strip()
    return (s[: max_len - 1].rstrip() + "…") if len(s) > max_len else s


def normalize_event_slug(slug: str) -> str:
    s = str(slug or "").strip().lower()
    if not s:
        return ""
    m = EVENT_SLUG_DATE_RE.match(s)
    return m.group(1) if m else s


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


def to_epoch_series(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype="float64", index=series.index)
    num = pd.to_numeric(series, errors="coerce").where(lambda x: x > 0, np.nan)
    out = pd.Series(np.where(num > 1e11, num / 1000.0, num), index=series.index, dtype="float64")
    need = out.isna() & series.notna() & (series.astype(str).str.strip() != "")
    if need.any():
        dt = pd.to_datetime(series[need], format="mixed", utc=True, errors="coerce")
        ok = dt.notna()
        if ok.any():
            out.loc[dt[ok].index] = (
                (dt[ok] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy("float64")
            )
    return out


def slim_pos(p: dict[str, Any], status_hint: str) -> dict[str, Any]:
    """Giữ đúng 15 trường cần thiết để giảm RAM và dung lượng SQLite Cache."""
    return {
        "status": p.get("status") or status_hint,
        "condition_id": p.get("condition_id") or p.get("conditionId") or "",
        "token_id": p.get("token_id") or p.get("asset") or p.get("asset_id") or "",
        "event_id": p.get("event_id") or p.get("eventId") or "",
        "event_slug": p.get("event_slug") or p.get("eventSlug") or p.get("slug") or "",
        "outcome": p.get("outcome") or p.get("side") or "",
        "avg_price": p.get("avg_price") if p.get("avg_price") is not None else p.get("avgPrice"),
        "total_size": (
            p.get("total_size") if p.get("total_size") is not None
            else (p.get("size") if p.get("size") is not None else p.get("current_size"))
        ),
        "entry_cost_usdc": p.get("entry_cost_usdc") if p.get("entry_cost_usdc") is not None else p.get("initial_value"),
        "total_cost_usdc": p.get("total_cost_usdc"),
        "realized_pnl": p.get("realized_pnl"),
        "unrealized_pnl": p.get("unrealized_pnl"),
        "current_value": p.get("current_value"),
        "first_entry_at": p.get("first_entry_at") or p.get("created_at"),
        "last_event_at": p.get("last_event_at") or p.get("updated_at") or p.get("timestamp"),
    }


def slim_act(a: dict[str, Any]) -> dict[str, Any]:
    """Giữ đúng 8 trường cốt lõi ở Activity."""
    return {
        "type": a.get("type") or a.get("activity_type") or "TRADE",
        "side": a.get("side") or "",
        "token_id": a.get("token_id") or a.get("asset") or a.get("asset_id") or "",
        "condition_id": a.get("condition_id") or a.get("conditionId") or "",
        "usdc_size": (
            a.get("usdc_size") if a.get("usdc_size") is not None
            else (a.get("amount_usdc") if a.get("amount_usdc") is not None else a.get("amount"))
        ),
        "price": a.get("price"),
        "size": a.get("size"),
        "timestamp": a.get("timestamp") or a.get("created_at"),
    }


def count_unique_markets_30d(rows: list[dict[str, Any]], now_ts: float) -> int:
    """Đếm số thị trường (condition_id) đã đóng duy nhất trong 30 ngày gần nhất."""
    cut_30d = now_ts - 30.0 * 86400.0
    seen: set[str] = set()
    for p in rows:
        if str(p.get("status") or "").upper() == "OPEN":
            continue
        ts = to_epoch(p.get("last_event_at") or p.get("updated_at") or p.get("timestamp"))
        if ts is not None and ts >= cut_30d:
            cid = str(p.get("condition_id") or "").strip()
            tk = str(p.get("token_id") or "").strip()
            if cid:
                seen.add(f"cid:{cid}")
            elif tk:
                seen.add(f"tk:{tk}")
    return len(seen)


# ======================== 1. SQLITE DISK CACHE (WAL + LOCK) ========================
class DiskCache:
    """Bộ nhớ đệm SQLite chế độ WAL có khóa luồng, nén zlib (TTL 12h), tự dọn rác cho Streamlit Cloud."""

    def __init__(
        self,
        db_path: str = CACHE_DB_PATH,
        ttl_sec: int = CACHE_TTL_SEC,
        max_rows: int = CACHE_MAX_ROWS,
    ) -> None:
        self.db_path = db_path
        self.ttl_sec = ttl_sec
        self.max_rows = max_rows
        self._lock = threading.Lock()
        self._write_ops = 0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=20, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout=20000")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS api_cache ("
                    "cache_key TEXT PRIMARY KEY, updated_at REAL NOT NULL, payload BLOB NOT NULL)"
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_api_cache_ts ON api_cache(updated_at)")
                conn.execute("DELETE FROM api_cache WHERE updated_at < ?", (time.time() - self.ttl_sec,))

    def get(self, key: str) -> Any | None:
        now = time.time()
        with self._lock:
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
            (k, now, zlib.compress(json.dumps(v, separators=(",", ":")).encode("utf-8"), level=4))
            for k, v in items
        ]
        with self._lock:
            with self._connect() as conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO api_cache (cache_key, updated_at, payload) VALUES (?, ?, ?)",
                    rows,
                )
                self._write_ops += 1
                if self._write_ops % 8 == 0:
                    conn.execute("DELETE FROM api_cache WHERE updated_at < ?", (now - self.ttl_sec,))
                    cnt_row = conn.execute("SELECT COUNT(*) FROM api_cache").fetchone()
                    if cnt_row and int(cnt_row[0]) > self.max_rows:
                        overflow = int(cnt_row[0]) - int(self.max_rows * 0.85)
                        conn.execute(
                            "DELETE FROM api_cache WHERE cache_key IN ("
                            "SELECT cache_key FROM api_cache ORDER BY updated_at ASC LIMIT ?)",
                            (overflow,),
                        )

    def count(self) -> int:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COUNT(*) FROM api_cache WHERE updated_at >= ?", (time.time() - self.ttl_sec,)
                ).fetchone()
        return int(row[0]) if row else 0

    def clear(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute("DELETE FROM api_cache")
                conn.isolation_level = None
                conn.execute("VACUUM")
            finally:
                conn.close()


@st.cache_resource
def get_disk_cache() -> DiskCache:
    return DiskCache()


# ======================== 2. POLYMARKET V2 API CLIENT ========================
class PolymarketV2Client:
    """Client đa luồng chuẩn Data API v2 (Cursor-only) + phanh 429 đồng bộ & cờ lỗi tránh nhiễm cache."""

    def __init__(self, pool_size: int = 24) -> None:
        self.pool_size = pool_size
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._sessions: list[requests.Session] = []
        self._cooldown_until = 0.0
        self.rate_429_count = 0

    def _get_session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=self.pool_size, pool_maxsize=self.pool_size)
            sess.mount("https://", adapter)
            sess.headers.update({"Accept": "application/json", "User-Agent": f"Polymarket-Wallet-Finder/{VERSION}"})
            self._tls.session = sess
            with self._lock:
                self._sessions.append(sess)
        return sess

    def close(self) -> None:
        with self._lock:
            for sess in self._sessions:
                try:
                    sess.close()
                except Exception:
                    pass
            self._sessions.clear()

    def fetch_json(self, url: str, params: dict[str, Any], attempts: int = 4) -> Any:
        sess = self._get_session()
        self._tls.last_failed = False
        for i in range(attempts):
            wait = self._cooldown_until - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, 4.0) + random.uniform(0.05, 0.20))
            try:
                r = sess.get(url, params=params, timeout=(8.0, 18.0))
            except requests.RequestException:
                time.sleep(0.45 * (i + 1) + random.uniform(0.05, 0.15))
                continue
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    self._tls.last_failed = True
                    return None
            if r.status_code == 429:
                backoff = min(8.0, sf(r.headers.get("Retry-After"), 1.2 * (i + 1)))
                with self._lock:
                    self.rate_429_count += 1
                    self._cooldown_until = max(self._cooldown_until, time.monotonic() + min(3.0, backoff * 0.75))
                time.sleep(backoff + random.uniform(0.05, 0.25))
            elif r.status_code >= 500:
                time.sleep(0.45 * (i + 1) + random.uniform(0.05, 0.15))
            else:
                return None
        self._tls.last_failed = True
        return None

    def fetch_cursor(
        self,
        endpoint: str,
        base_params: dict[str, Any],
        max_pages: int = 10,
        stop_ts: float | None = None,
        ts_keys: tuple[str, ...] = ("last_event_at", "timestamp", "updated_at", "created_at"),
        start_cursor: str | None = None,
        min_pnl_stop: float | None = None,
        row_transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], bool, str | None]:
        self._tls.cursor_failed = False
        clean = {k: v for k, v in base_params.items() if v is not None}
        anchors = {k: clean[k] for k in CURSOR_ANCHORS if k in clean}
        params = {**anchors, "cursor": start_cursor} if start_cursor else dict(clean)

        rows: list[dict[str, Any]] = []
        seen_cursors: set[str] = {start_cursor} if start_cursor else set()
        has_more, nxt, stopped = False, None, False

        for _ in range(max(1, max_pages)):
            payload = self.fetch_json(endpoint, params)
            if payload is None:
                if getattr(self._tls, "last_failed", False):
                    self._tls.cursor_failed = True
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
                rows.append(row_transform(r) if row_transform is not None else r)

            if min_pnl_stop is not None and sf(batch[-1].get("pnl") or batch[-1].get("total_pnl")) < min_pnl_stop:
                stopped = True
            if stopped or not has_more or not nxt or nxt in seen_cursors:
                break
            seen_cursors.add(nxt)
            params = {**anchors, "cursor": nxt}

        return rows, (has_more and not stopped), nxt

    @staticmethod
    def extract_wallet(item: dict[str, Any]) -> str:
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

    def fetch_leaderboard(
        self,
        cat_code: str,
        rng_code: str,
        order_by: str,
        top_n: int,
        include_vol_merge: bool,
        min_pnl_stop: float,
        workers: int,
    ) -> pd.DataFrame:
        periods = ["MONTH", "ALL"] if rng_code == "CROSS_MA" else [rng_code.upper()]
        orders = ["PNL", "VOL"] if include_vol_merge else [order_by.upper()]
        slices = [(p, o) for p in periods for o in orders]
        per_n = min(1000, math.ceil(top_n * (1.5 if len(slices) == 1 else 0.85)))

        def _pull(sl: tuple[str, str]) -> list[dict[str, Any]]:
            p_code, o_code = sl
            rows, _, _ = self.fetch_cursor(
                LEADERBOARD_URL,
                {"category": cat_code, "time_period": p_code, "order_by": o_code, "limit": min(500, max(50, per_n))},
                max_pages=math.ceil(per_n / 500),
                min_pnl_stop=min_pnl_stop if o_code == "PNL" else None,
            )
            return rows[:per_n]

        wmap: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(slices)))) as ex:
            for rows in ex.map(_pull, slices):
                for idx, r in enumerate(rows, 1):
                    w = self.extract_wallet(r)
                    if not w:
                        continue
                    pnl = sf(r.get("pnl") or r.get("total_pnl"))
                    vol = sf(r.get("vol") or r.get("volume") or r.get("total_volume"))
                    pv = round(pnl / vol * 100.0, 2) if vol > 0 else 0.0
                    rank = int(sf(r.get("rank"), idx))
                    nm = clean_text(
                        r.get("user_name") or r.get("userName") or r.get("name") or r.get("pseudonym") or "", 48
                    ) or f"{w[:6]}...{w[-4:]}"
                    if w not in wmap or pnl > wmap[w]["pnl_usdc"]:
                        wmap[w] = {
                            "rank": min(rank, wmap[w]["rank"]) if w in wmap else rank,
                            "user_name": nm,
                            "wallet": w,
                            "pnl_usdc": round(pnl, 2),
                            "ui_vol_usdc": round(vol, 2),
                            "pnl_to_ui_vol_pct": pv,
                            "profile_url": f"[https://polymarket.com/profile/](https://polymarket.com/profile/){w}",
                        }
                    else:
                        wmap[w]["rank"] = min(rank, wmap[w]["rank"])

        if not wmap:
            return pd.DataFrame()
        return pd.DataFrame(sorted(wmap.values(), key=lambda x: (x["rank"], -x["pnl_usdc"])))

    def fetch_positions(
        self,
        wallet: str,
        status: str,
        max_pages: int,
        stop_ts: float | None = None,
        start_cursor: str | None = None,
    ) -> tuple[list[dict[str, Any]], bool, str | None]:
        params: dict[str, Any] = {"user": wallet, "status": status, "limit": 500}
        if status == "CLOSED":
            params.update({"sort_by": "TIMESTAMP", "sort_direction": "DESC"})
        return self.fetch_cursor(
            POSITIONS_URL,
            params,
            max_pages=max_pages,
            stop_ts=stop_ts if status == "CLOSED" else None,
            start_cursor=start_cursor,
            row_transform=lambda r: slim_pos(r, status),
        )


# ======================== 3. CANONICAL LEDGER BUILDER ========================
class LedgerBuilder:
    """Dựng sổ cái chuẩn Data API v2: dedup thuần token_id, total_pnl = realized + unrealized."""

    @staticmethod
    def _col(df: pd.DataFrame, names: tuple[str, ...], default: Any = None) -> pd.Series:
        return next((df[n] for n in names if n in df.columns), pd.Series([default] * len(df), index=df.index))

    @classmethod
    def build(
        cls,
        raw_pos: list[dict[str, Any]],
        raw_act: list[dict[str, Any]],
        sells_complete: bool = True,
        window_days: int = 0,
        now_ts: float | None = None,
    ) -> pd.DataFrame:
        if not raw_pos:
            return pd.DataFrame()

        df = pd.DataFrame(raw_pos)
        df["status"] = cls._col(df, ("status", "_q"), "CLOSED").astype(str).str.upper()
        for dst, ks in (
            ("condition_id", ("condition_id", "conditionId")),
            ("token_id", ("token_id", "asset", "asset_id")),
            ("event_id", ("event_id", "eventId")),
            ("event_slug", ("event_slug", "eventSlug", "slug")),
            ("outcome", ("outcome", "side")),
        ):
            df[dst] = cls._col(df, ks, "").astype(str).str.strip()

        df["outcome_norm"] = df["outcome"].str.lower()
        df["_prio"] = df["status"].map(STATUS_PRIORITY).fillna(0).astype(int)
        df["_dedup_key"] = np.where(
            df["token_id"] != "",
            "tk:" + df["token_id"],
            "co:" + df["condition_id"] + "|" + df["outcome_norm"],
        )
        df = df.sort_values("_prio", ascending=False, kind="stable").drop_duplicates("_dedup_key", keep="first")
        df = df.drop(columns=["_prio", "_dedup_key"]).reset_index(drop=True)

        df["avg_price"] = pd.to_numeric(cls._col(df, ("avg_price", "avgPrice")), errors="coerce").fillna(0.0)
        df["total_size"] = pd.to_numeric(cls._col(df, ("total_size", "size", "current_size")), errors="coerce").fillna(0.0)
        ec = pd.to_numeric(cls._col(df, ("entry_cost_usdc", "initial_value")), errors="coerce").fillna(0.0)
        tc = pd.to_numeric(cls._col(df, ("total_cost_usdc",)), errors="coerce").fillna(0.0)
        rpnl = pd.to_numeric(cls._col(df, ("realized_pnl",)), errors="coerce").fillna(0.0)
        cv = pd.to_numeric(cls._col(df, ("current_value",)), errors="coerce").fillna(0.0)
        upnl_raw = pd.to_numeric(cls._col(df, ("unrealized_pnl",)), errors="coerce")
        upnl = upnl_raw.fillna(pd.Series(np.where(df["status"] == "OPEN", cv - ec, 0.0), index=df.index)).fillna(0.0)
        df["total_pnl"] = rpnl + upnl

        df["pos_first_ts"] = to_epoch_series(cls._col(df, ("first_entry_at", "created_at")))
        df["pos_last_ts"] = to_epoch_series(cls._col(df, ("last_event_at", "updated_at", "timestamp")))

        for c, v in (
            ("act_buy", 0.0), ("buy_cnt", 0), ("sell_cnt", 0),
            ("split_merge_cnt", 0), ("first_buy_ts", np.nan), ("last_exit_ts", np.nan),
        ):
            df[c] = v

        if raw_act:
            a = pd.DataFrame(raw_act)
            a["tp"] = cls._col(a, ("type", "activity_type"), "TRADE").astype(str).str.upper()
            a["sd"] = cls._col(a, ("side",), "").astype(str).str.upper()
            a["tk"] = cls._col(a, ("token_id", "asset", "asset_id"), "").astype(str).str.strip()
            a["cid"] = cls._col(a, ("condition_id", "conditionId"), "").astype(str).str.strip()
            u = pd.to_numeric(cls._col(a, ("usdc_size", "amount_usdc", "amount")), errors="coerce").fillna(0.0)
            a["u"] = np.where(
                u > 0,
                u,
                pd.to_numeric(cls._col(a, ("price",)), errors="coerce").fillna(0.0)
                * pd.to_numeric(cls._col(a, ("size",)), errors="coerce").fillna(0.0),
            )
            a["ts"] = to_epoch_series(cls._col(a, ("timestamp", "created_at")))

            for sd, cols, agg in (
                ("BUY", ["act_buy", "buy_cnt", "first_buy_ts"], dict(act_buy=("u", "sum"), buy_cnt=("u", "count"), first_buy_ts=("ts", "min"))),
                ("SELL", ["sell_cnt", "last_exit_ts"], dict(sell_cnt=("u", "count"), last_exit_ts=("ts", "max"))),
            ):
                sub = a[(a["tp"] == "TRADE") & (a["sd"] == sd) & (a["tk"] != "")]
                if not sub.empty:
                    df = (
                        df.drop(columns=cols)
                        .merge(sub.groupby("tk", as_index=False).agg(**agg), left_on="token_id", right_on="tk", how="left")
                        .drop(columns=["tk"])
                    )

            sm = a[a["tp"].isin(("SPLIT", "MERGE")) & (a["cid"] != "")]
            if not sm.empty:
                df = (
                    df.drop(columns=["split_merge_cnt"])
                    .merge(
                        sm.groupby("cid", as_index=False).agg(split_merge_cnt=("tp", "count")),
                        left_on="condition_id", right_on="cid", how="left",
                    )
                    .drop(columns=["cid"])
                )

            for c in ("act_buy", "buy_cnt", "sell_cnt", "split_merge_cnt"):
                df[c] = df[c].fillna(0)

        pos_c = np.maximum(ec, tc)
        ts_c = np.where(
            (df["act_buy"] <= 0.05) & (pos_c <= 0.05) & (df["total_size"] > 0) & (df["avg_price"] > 0.001) & (df["avg_price"] <= 1.0),
            df["total_size"] * df["avg_price"],
            0.0,
        )
        imp_c = np.where(
            (df["avg_price"] > 0.001) & (df["avg_price"] < 0.999) & (rpnl > 0),
            rpnl * df["avg_price"] / (1.0 - df["avg_price"]),
            np.where(rpnl < 0, rpnl.abs(), 0.0),
        )
        df["true_cost"] = np.where(
            np.maximum(df["act_buy"], pos_c) > 0.05,
            np.maximum(df["act_buy"], pos_c),
            np.where(ts_c > 0.05, ts_c, imp_c),
        )
        df = df[(df["status"] == "OPEN") | (df["total_pnl"].abs() > 1e-6) | (df["true_cost"] > 0.01)].reset_index(drop=True)
        if df.empty:
            return df

        df["first_ts"] = df["first_buy_ts"].fillna(df["pos_first_ts"]).fillna(df["pos_last_ts"])
        df["last_ts"] = df["pos_last_ts"].fillna(df["last_exit_ts"]).fillna(df["first_ts"])
        exit_t = df["last_exit_ts"].fillna(df["pos_last_ts"])
        df["hold_hours"] = np.where(
            df["first_ts"].notna() & exit_t.notna() & (exit_t >= df["first_ts"]),
            (exit_t - df["first_ts"]) / 3600.0,
            np.nan,
        )

        if window_days > 0:
            cut = (time.time() if now_ts is None else now_ts) - window_days * 86400.0
            df = df[(df["status"] == "OPEN") | (df["last_ts"] >= cut) | (df["first_ts"] >= cut)].reset_index(drop=True)
            if df.empty:
                return df

        df["has_act_match"] = (df["buy_cnt"] + df["sell_cnt"]) > 0
        df["is_hold_expiry"] = (df["status"] != "OPEN") & (df["sell_cnt"] == 0) & (sells_complete | df["has_act_match"])

        norm_slug = df["event_slug"].map(normalize_event_slug)
        df["event_cluster_id"] = np.where(
            df["event_id"] != "",
            "ev:" + df["event_id"],
            np.where(norm_slug != "", "slug:" + norm_slug, "cid:" + df["condition_id"]),
        )

        sig = df[(df["condition_id"] != "") & (df["true_cost"] >= HEDGE_MIN_USDC)]
        hedged_cids = set(sig.groupby("condition_id")["outcome_norm"].nunique().loc[lambda s: s >= 2].index)
        df["is_hedged"] = df["condition_id"].isin(hedged_cids) | (df["split_merge_cnt"] > 0)
        return df


# ======================== 4. WALLET EVALUATOR (4 STREAMLINED GATES) ========================
class WalletEvaluator:
    """Chấm điểm 4 Lưới rút gọn + Event-Z Weather + E[max Z] Bailey–LdP & cảnh báo 30d."""

    @staticmethod
    def calc_evt_max_z(n_scanned: int) -> float:
        """Kỳ vọng cực đại E[max Z | H0] chuẩn Bailey & López de Prado (2014) (~3.26 ở 1.000 ví)."""
        n = max(int(n_scanned), 2)
        norm = NormalDist()
        q1 = max(1e-12, min(0.5, 1.0 / n))
        q2 = max(1e-12, min(0.5, 1.0 / (n * math.e)))
        z1 = -norm.inv_cdf(q1)
        z2 = -norm.inv_cdf(q2)
        return max(0.0, (1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)

    @staticmethod
    def calc_fwer_z(n_scanned: int, alpha: float = 0.05) -> float:
        """Ngưỡng bác bỏ Bonferroni FWER (mặc định α = 5%, ~3.89 ở 1.000 ví)."""
        n = max(int(n_scanned), 2)
        q = max(1e-12, min(0.5, alpha / n))
        return max(0.0, -NormalDist().inv_cdf(q))

    @staticmethod
    def apply_global_z_tags(cand: dict[str, Any], evt_max_z: float, fwer_z: float) -> None:
        """Cập nhật lại E[max Z], FWER 5%, màu Z và ghi chú đa danh mục một cách idempotent."""
        z_score = float(cand["z_score"])
        cap_edge = float(cand["cap_edge_pct"])
        deflated_z = z_score - evt_max_z

        if z_score >= fwer_z:
            z_tier, z_icon = "🟢 Vượt 5% ⭐", "🟢⭐"
        elif z_score >= evt_max_z:
            z_tier, z_icon = "🟢 Vượt nhiễu", "🟢"
        elif z_score >= 2.5:
            z_tier, z_icon = "🟡 TB (2.5–E[max])", "🟡"
        else:
            z_tier, z_icon = "🔴 Yếu (<2.5)", "🔴"

        edge_z_core = f"{cap_edge:+.1f}% | Z={z_score:.2f} (Δ{deflated_z:+.2f})"
        cats_list: list[str] = list(cand.get("_source_cats_list", []))
        flags_list: list[str] = list(cand.get("_base_flags", []))
        if deflated_z < 0:
            flags_list.append(f"⚠️ Z dưới E[max Z]={evt_max_z:.2f}")
        if len(cats_list) > 1:
            flags_list.append(f"⚠️ Trùng {len(cats_list)} mục ({', '.join(cats_list)})")

        cand["z_tier"] = z_tier
        cand["deflated_z"] = round(deflated_z, 3)
        cand["_deflated_z"] = cand["deflated_z"]
        cand["edge_z"] = edge_z_core
        cand["edge_z_disp"] = f"{z_icon} {edge_z_core}"
        cand["cats_disp"] = (
            cats_list[0] if len(cats_list) == 1
            else (f"{cats_list[0]} +{len(cats_list) - 1}" if cats_list else "—")
        )
        cand["flags"] = " • ".join(flags_list) if flags_list else "Pass 4/4 sạch"

    @staticmethod
    def calc_event_z(settled: pd.DataFrame, cat_code: str) -> tuple[float, int]:
        """Tính Event-Z; riêng Weather dùng phân phối rời rạc các ô loại trừ lẫn nhau để không phạt oan No rải thảm."""
        if settled.empty:
            return 0.0, 0
        cost_safe = settled["true_cost"].clip(lower=0.0).to_numpy("float64")
        if float(cost_safe.sum()) <= 0.0:
            return 0.0, 0

        tot_pnl = float(settled["total_pnl"].sum())
        p_clip = settled["avg_price"].clip(0.02, 0.98).to_numpy("float64")
        ev_ids = settled["event_cluster_id"].to_numpy()
        cids = settled["condition_id"].to_numpy()
        outcomes = settled["outcome_norm"].to_numpy()
        std_rows = cost_safe * np.sqrt((1.0 - p_clip) / p_clip)

        use_me = (cat_code == "WEATHER")
        idx_by_ev: dict[str, list[int]] = {}
        for i, ev in enumerate(ev_ids):
            if cost_safe[i] > 0.0:
                idx_by_ev.setdefault(str(ev), []).append(i)

        ev_vars: list[float] = []
        for idxs in idx_by_ev.values():
            if len(idxs) == 1:
                s = float(std_rows[idxs[0]])
                ev_vars.append(s * s)
                continue

            if use_me and all(outcomes[i] in ("yes", "no") for i in idxs):
                cid_data: dict[str, dict[str, float]] = {}
                valid_cids = True
                for i in idxs:
                    cid = str(cids[i]).strip()
                    if not cid:
                        valid_cids = False
                        break
                    c = float(cost_safe[i])
                    p = float(p_clip[i])
                    sh = c / p
                    d = cid_data.setdefault(cid, {"s_yes": 0.0, "s_no": 0.0, "q_num": 0.0, "q_den": 0.0})
                    if outcomes[i] == "yes":
                        d["s_yes"] += sh
                        d["q_num"] += c * p
                    else:
                        d["s_no"] += sh
                        d["q_num"] += c * (1.0 - p)
                    d["q_den"] += c

                if valid_cids and len(cid_data) >= 2:
                    qs = [d["q_num"] / d["q_den"] for d in cid_data.values()]
                    sum_q = sum(qs)
                    if 0.0 < sum_q <= 1.20:
                        scale = (1.0 / sum_q) if sum_q > 1.0 else 1.0
                        q_norm = [q * scale for q in qs]
                        q0 = max(0.0, 1.0 - sum(q_norm))
                        b0 = sum(d["s_no"] for d in cid_data.values())
                        payouts = [b0 + d["s_yes"] - d["s_no"] for d in cid_data.values()]
                        mu = q0 * b0 + sum(qn * pk for qn, pk in zip(q_norm, payouts))
                        var_ev = q0 * ((b0 - mu) ** 2) + sum(qn * ((pk - mu) ** 2) for qn, pk in zip(q_norm, payouts))
                        ev_vars.append(max(0.0, float(var_ev)))
                        continue

            s_ev = float(sum(std_rows[i] for i in idxs))
            ev_vars.append(s_ev * s_ev)

        denom = math.sqrt(sum(ev_vars))
        return ((tot_pnl / denom) if denom > 0.0 else 0.0), len(idx_by_ev)

    @classmethod
    def evaluate(
        cls,
        pos_df: pd.DataFrame,
        cfg: dict[str, Any],
        cat_code: str,
        evt_max_z: float,
        fwer_z: float,
        sells_complete: bool = True,
        sm_incomplete: bool = False,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        settled = pos_df[pos_df["status"] != "OPEN"].copy() if not pos_df.empty else pd.DataFrame()
        open_df = pos_df[pos_df["status"] == "OPEN"].copy() if not pos_df.empty else pd.DataFrame()
        if settled.empty:
            return {
                "gates": 0, "verdict": "❌ KHÔNG CÓ KÈO ĐÓNG", "verdict_short": "❌ 0/4",
                "z_tier": "🔴 Yếu (<2.5)",
                "recent_30d_status": "⚪ Ít (0 kèo)", "recent_30d_disp": "⚪ Ít (0 kèo)",
                "pnl_30d": 0.0, "roi_30d": 0.0, "is_recent_neg": False,
                "maturity": "🌱 Mới (?T)", "consistency_disp": "🌱 ?T · 0/0 kỳ",
                "med_pos": 0.0, "n_events": 0, "markets_30d": 0, "events_30d_disp": "0 (0 kèo/30d)",
                "hold_redeem": "—", "hold_disp": "—",
                "pnl_disp": "$0 (+0.0%)", "roi_pct": 0.0, "cap_edge_pct": 0.0,
                "z_score": 0.0, "deflated_z": round(-evt_max_z, 3),
                "edge_z": "+0.0% | Z=0.00", "edge_z_disp": "🔴 +0.0% | Z=0.00",
                "wf_label": "0/0", "core_pct": 0.0, "high_fav_pct": 0.0, "hedged_pct": 0.0,
                "ex_top5": 0.0, "ex_top5_pct": None, "ex_top5_disp": "$0 (N/A)",
                "open_pnl": 0.0, "base_flags": ["Chưa có vị thế đã đóng"], "flags": "Chưa có vị thế đã đóng",
            }

        ref_now = time.time() if now_ts is None else now_ts
        recent_30d = settled[settled["last_ts"].notna() & (settled["last_ts"] >= ref_now - 30.0 * 86400.0)]
        med_pos = (
            float(recent_30d["true_cost"].median())
            if len(recent_30d) >= 10
            else float(settled["true_cost"].median())
        )
        m30_keys = np.where(
            recent_30d["condition_id"] != "",
            "cid:" + recent_30d["condition_id"],
            "tk:" + recent_30d["token_id"],
        ) if not recent_30d.empty else np.array([], dtype=object)
        markets_30d = int(len(set(k for k in m30_keys if k != "tk:")))

        z_score, n_events = cls.calc_event_z(settled, cat_code)
        deflated_z = z_score - evt_max_z

        if z_score >= fwer_z:
            z_tier, z_icon = "🟢 Vượt 5% ⭐", "🟢⭐"
        elif z_score >= evt_max_z:
            z_tier, z_icon = "🟢 Vượt nhiễu", "🟢"
        elif z_score >= 2.5:
            z_tier, z_icon = "🟡 TB (2.5–E[max])", "🟡"
        else:
            z_tier, z_icon = "🔴 Yếu (<2.5)", "🔴"

        # Lưới 1: Cỡ mẫu độc lập, số kèo đủ lịch sử đối chiếu & thời gian giữ (đã bỏ lọc Size tối thiểu)
        matched = settled[settled["has_act_match"]]
        n_matched = len(matched)
        valid_hold = matched["hold_hours"].dropna() if len(matched["hold_hours"].dropna()) >= 5 else settled["hold_hours"].dropna()
        has_hold_data = len(valid_hold) >= 5
        med_hold = float(valid_hold.median()) if has_hold_data else np.nan
        hp = settled[settled["hold_hours"].notna()]
        live_cap_pct = (
            float(hp.loc[hp["hold_hours"] < float(cfg["live_cutoff_hours"]), "true_cost"].sum())
            / max(float(hp["true_cost"].sum()), 1.0) * 100.0
            if has_hold_data else 100.0
        )

        f1: list[str] = []
        if n_events < int(cfg["min_events"]):
            f1.append(f"Events {n_events}<{int(cfg['min_events'])}")
        if n_matched < int(cfg["min_act_matched"]):
            f1.append(f"ActMatch {n_matched}<{int(cfg['min_act_matched'])}")
        if not has_hold_data:
            f1.append("Hold N/A (<5 mẫu)")
        elif med_hold <= float(cfg["min_hold_hours"]):
            f1.append(f"Hold {med_hold:.1f}h≤{cfg['min_hold_hours']:.1f}h")
        if has_hold_data and live_cap_pct > float(cfg["max_live_cap_pct"]):
            f1.append(f"Live {live_cap_pct:.0f}%>{cfg['max_live_cap_pct']:.0f}%")

        # Lưới 2: Zero-Sell > 80% VÀ REDEEM PnL > 80%
        zero_sell_pct = float((matched["sell_cnt"] == 0).mean() * 100.0) if n_matched > 0 else 0.0
        matched_pos_pnl = float(matched.loc[matched["total_pnl"] > 0, "total_pnl"].sum())
        hold_pos_pnl = float(matched.loc[matched["is_hold_expiry"] & (matched["total_pnl"] > 0), "total_pnl"].sum())
        redeem_pnl_pct = (hold_pos_pnl / matched_pos_pnl * 100.0) if matched_pos_pnl > 0 else 0.0

        f2: list[str] = []
        if zero_sell_pct <= float(cfg["min_zero_sell_pct"]):
            f2.append(f"ZeroSell {zero_sell_pct:.0f}%≤{cfg['min_zero_sell_pct']:.0f}%")
        if redeem_pnl_pct <= float(cfg["min_hold_redeem"]):
            f2.append(f"REDEEM {redeem_pnl_pct:.0f}%≤{cfg['min_hold_redeem']:.0f}%")

        # Lưới 3: ROI ≥ 5%, Realized Edge ≥ +2.5%, Event-Z > 2.0
        tot_cost = float(settled["true_cost"].sum())
        tot_pnl = float(settled["total_pnl"].sum())
        roi_pct = (tot_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0

        p_clip = settled["avg_price"].clip(0.02, 0.98)
        cost_safe = settled["true_cost"].clip(lower=0.0)
        roi_row = np.where(cost_safe > 0.05, settled["total_pnl"] / np.where(cost_safe > 0.05, cost_safe, 1.0), 0.0)
        realized_p = np.clip(p_clip * (1.0 + roi_row), 0.0, 1.0)
        cap_edge = float(((realized_p - p_clip) * cost_safe).sum() / max(tot_cost, 1.0)) * 100.0

        f3: list[str] = []
        if roi_pct < float(cfg["min_true_roi"]):
            f3.append(f"ROI {roi_pct:+.1f}%<{cfg['min_true_roi']:.1f}%")
        if cap_edge < float(cfg["min_cap_edge"]):
            f3.append(f"Edge {cap_edge:+.1f}%<+{cfg['min_cap_edge']:.1f}%")
        if z_score <= float(cfg["min_event_z"]):
            f3.append(f"EvZ {z_score:.2f}≤{cfg['min_event_z']:.1f}")

        # Lưới 4: Core 20-80¢ > 80%, ≥85¢ ≤ 15%, Hedge < 10%, exTop5 > 0, OPEN loss ≤ 35% lãi chốt
        core_pct = float(settled.loc[(settled["avg_price"] >= 0.20) & (settled["avg_price"] <= 0.80), "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
        high_fav_pct = float(settled.loc[settled["avg_price"] >= 0.85, "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
        hedged_pct = float(settled.loc[settled["is_hedged"], "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
        sm_mkts = int((settled["split_merge_cnt"] > 0).sum())
        ex_top5 = tot_pnl - float(settled.nlargest(5, "total_pnl")["total_pnl"].sum())
        open_pnl = float(open_df["total_pnl"].sum()) if not open_df.empty else 0.0
        open_baghold = open_pnl < -float(cfg["max_open_loss_ratio"]) * max(tot_pnl, 1.0)

        f4: list[str] = []
        if core_pct <= float(cfg["min_core_band"]):
            f4.append(f"Core20-80 {core_pct:.0f}%≤{cfg['min_core_band']:.0f}%")
        if high_fav_pct > float(cfg["max_high_fav"]):
            f4.append(f"≥85¢ {high_fav_pct:.0f}%>{cfg['max_high_fav']:.0f}%")
        if hedged_pct >= float(cfg["max_hedged_pct"]):
            sm_tag = f" (SM:{sm_mkts})" if sm_mkts else ""
            f4.append(f"Hedge {hedged_pct:.0f}%{sm_tag}≥{cfg['max_hedged_pct']:.0f}%")
        if cfg["require_ex_top5"] and ex_top5 <= 0:
            f4.append(f"exTop5 {fmt_signed_usd(ex_top5)}≤0")
        if open_baghold:
            f4.append(f"Gồng lỗ OPEN {fmt_signed_usd(open_pnl)}")

        # Hiển thị exTop5 kèm % lãi (chỉ cảnh báo khi < 10%, không xóa cứng)
        ex_top5_pct: float | None = (ex_top5 / tot_pnl * 100.0) if tot_pnl > 0 else None
        if ex_top5_pct is None:
            ex_top5_disp = f"🔴 {fmt_signed_usd(ex_top5)} (N/A)"
        elif ex_top5 <= 0:
            ex_top5_disp = f"🔴 {fmt_signed_usd(ex_top5)} ({ex_top5_pct:+.1f}%)"
        elif ex_top5_pct < 10.0:
            ex_top5_disp = f"⚠️ ${ex_top5:,.0f} ({ex_top5_pct:.1f}%)"
        else:
            ex_top5_disp = f"${ex_top5:,.0f} ({ex_top5_pct:.0f}%)"

        # Phong độ 30d trượt gần nhất + Độ dày tháng & WF 30d (tham khảo trực quan, không chặn cứng)
        ts_valid = settled["last_ts"].dropna()
        if not ts_valid.empty:
            ets = ts_valid.to_numpy("float64")
            pnl_arr = settled.loc[ts_valid.index, "total_pnl"].to_numpy("float64")
            cost_arr = settled.loc[ts_valid.index, "true_cost"].to_numpy("float64")
            m30 = ets >= ref_now - 30.0 * 86400.0
            n_30d = int(m30.sum())
            pnl_30d = float(pnl_arr[m30].sum()) if n_30d > 0 else 0.0
            cost_30d = float(cost_arr[m30].sum()) if n_30d > 0 else 0.0
            roi_30d = (pnl_30d / cost_30d * 100.0) if cost_30d > 0 else 0.0
        else:
            ets = np.array([], dtype="float64")
            pnl_arr = np.array([], dtype="float64")
            n_30d, pnl_30d, roi_30d = 0, 0.0, 0.0

        is_recent_neg = bool(n_30d >= 5 and pnl_30d < -0.5)
        if n_30d < 5:
            recent_30d_status = f"⚪ Ít ({n_30d} kèo)"
            recent_30d_disp = f"⚪ Ít ({n_30d} kèo)"
        elif pnl_30d < -0.5:
            recent_30d_status = f"🔴 Âm ({fmt_signed_usd(pnl_30d)} | {roi_30d:+.1f}%)"
            recent_30d_disp = f"🔴 {fmt_compact_usd(pnl_30d)} ({roi_30d:+.1f}%)"
        elif pnl_30d > 0.5:
            recent_30d_status = f"🟢 Dương ({fmt_signed_usd(pnl_30d)} | {roi_30d:+.1f}%)"
            recent_30d_disp = f"🟢 {fmt_compact_usd(pnl_30d)} ({roi_30d:+.1f}%)"
        else:
            recent_30d_status = f"🟡 Hòa ($0 | {roi_30d:+.1f}%)"
            recent_30d_disp = f"🟡 $0 ({roi_30d:+.1f}%)"

        if len(ts_valid) >= 10:
            months = pd.to_datetime(ts_valid, unit="s", utc=True).dt.strftime("%Y-%m")
            m_pnl = settled.loc[ts_valid.index].groupby(months)["total_pnl"].sum()
            n_m, pos_m = len(m_pnl), int((m_pnl > 0).sum())
            if n_m >= 3 and pos_m == n_m:
                maturity, mat_short = f"🏆 Đều ({pos_m}/{n_m}T)", f"🏆 {pos_m}/{n_m}T"
            elif n_m >= 3 and pos_m >= 2:
                maturity, mat_short = f"🌿 Khá ({pos_m}/{n_m}T)", f"🌿 {pos_m}/{n_m}T"
            else:
                maturity, mat_short = f"🌱 Mới ({pos_m}/{n_m}T)", f"🌱 {pos_m}/{n_m}T"

            wf_pos, wf_tot = 0, 0
            for lo, hi in ((90, 60), (60, 30), (30, -1)):
                mask = (ets >= ref_now - lo * 86400.0) & (ets < ref_now - hi * 86400.0)
                if int(mask.sum()) >= 5:
                    wf_tot += 1
                    wf_pos += int(pnl_arr[mask].sum() > 0)
            wf_label = f"{wf_pos}/{wf_tot}"
        else:
            maturity, mat_short = "🌱 Mới (?T)", "🌱 ?T"
            wf_label = "0/0"

        gates = int(not f1) + int(not f2) + int(not f3) + int(not f4)
        if gates == 4:
            verdict, verdict_short = "🟢 ĐẠT CHUẨN 4/4", "🟢 4/4"
        elif gates == 3:
            verdict, verdict_short = "🟡 SÁT CHUẨN 3/4", "🟡 3/4"
        else:
            verdict, verdict_short = f"⚪ RỚT ({gates}/4)", f"⚪ {gates}/4"

        # Tách cảnh báo cố định (_base_flags) để gán lại E[max Z] toàn cục mà không bị trùng dòng
        static_notes: list[str] = []
        if not sells_complete:
            static_notes.append("⚠️ Thiếu SELL cũ (>4.000 lệnh)")
        if sm_incomplete:
            static_notes.append("⚠️ Thiếu SPLIT/MERGE do 429/mạng")
        if is_recent_neg:
            static_notes.append(f"⚠️ Âm 30d ({fmt_signed_usd(pnl_30d)})")
        if ex_top5_pct is not None and 0 < ex_top5_pct < 10.0:
            static_notes.append(f"⚠️ exTop5 thấp ({ex_top5_pct:.1f}% lãi)")
        if 7.0 <= hedged_pct < float(cfg["max_hedged_pct"]):
            static_notes.append(f"⚠️ Hedge sát trần ({hedged_pct:.1f}%)")
        if (not open_baghold) and tot_pnl > 0 and open_pnl < -0.20 * tot_pnl:
            static_notes.append(f"⚠️ Lỗ OPEN sát trần ({fmt_signed_usd(open_pnl)} | {open_pnl / tot_pnl * 100.0:+.0f}% lãi)")

        base_flags = f1 + f2 + f3 + f4 + static_notes
        all_flags = list(base_flags)
        if deflated_z < 0:
            all_flags.append(f"⚠️ Z dưới E[max Z]={evt_max_z:.2f}")

        hold_str = f"{med_hold:.1f}h" if has_hold_data else "N/A"
        edge_z_core = f"{cap_edge:+.1f}% | Z={z_score:.2f} (Δ{deflated_z:+.2f})"
        return {
            "gates": gates,
            "verdict": verdict,
            "verdict_short": verdict_short,
            "z_tier": z_tier,
            "recent_30d_status": recent_30d_status,
            "recent_30d_disp": recent_30d_disp,
            "pnl_30d": round(pnl_30d, 2),
            "roi_30d": round(roi_30d, 2),
            "is_recent_neg": is_recent_neg,
            "maturity": maturity,
            "consistency_disp": f"{mat_short} · {wf_label} kỳ",
            "med_pos": round(med_pos, 1),
            "n_events": n_events,
            "markets_30d": markets_30d,
            "events_30d_disp": f"{n_events:,} ({markets_30d:,} kèo/30d)",
            "hold_redeem": f"{hold_str} • ZS {zero_sell_pct:.0f}% • RD {redeem_pnl_pct:.0f}%",
            "hold_disp": f"{hold_str} • {zero_sell_pct:.0f}% kèo / {redeem_pnl_pct:.0f}% lãi",
            "pnl_disp": f"{fmt_signed_usd(tot_pnl)} ({roi_pct:+.1f}%)",
            "roi_pct": round(roi_pct, 2),
            "cap_edge_pct": round(cap_edge, 2),
            "z_score": round(z_score, 2),
            "deflated_z": round(deflated_z, 3),
            "edge_z": edge_z_core,
            "edge_z_disp": f"{z_icon} {edge_z_core}",
            "wf_label": wf_label,
            "core_pct": round(core_pct, 1),
            "high_fav_pct": round(high_fav_pct, 1),
            "hedged_pct": round(hedged_pct, 1),
            "ex_top5": round(ex_top5, 1),
            "ex_top5_pct": round(ex_top5_pct, 1) if ex_top5_pct is not None else None,
            "ex_top5_disp": ex_top5_disp,
            "open_pnl": round(open_pnl, 1),
            "base_flags": base_flags,
            "flags": " • ".join(all_flags) if all_flags else "Pass 4/4 sạch",
        }


# ======================== 5. STREAMING 3-TIER ENGINE (SINGLE & SEQUENTIAL MULTI) ========================
class WalletFinderEngine:
    """Phễu 3 Tầng Streaming theo lô — hỗ trợ cả quét đơn lẫn quét tuần tự nhiều Category."""

    def __init__(self, cache: DiskCache, workers: int = DEFAULT_WORKERS) -> None:
        self.cache = cache
        self.workers = workers
        self.client = PolymarketV2Client(pool_size=max(20, workers + 4))

    @staticmethod
    def _skip_entry(row: dict[str, Any], gate: str, reason: str) -> dict[str, Any]:
        return {
            "rank": int(row["rank"]),
            "gate": gate,
            "user_name": row["user_name"],
            "wallet": row["wallet"],
            "reason": reason,
        }

    def _pull_tier1(self, wallet: str, now_ts: float, max_inactive_days: float) -> tuple[str, dict[str, Any], bool]:
        acts, _, _ = self.client.fetch_cursor(
            ACTIVITY_URL, {"user": wallet, "limit": 100}, max_pages=1, row_transform=slim_act
        )
        err = bool(getattr(self.client._tls, "cursor_failed", False))
        buy_ts_list = [
            t for a in acts
            if str(a.get("type") or "TRADE").upper() == "TRADE"
            and str(a.get("side") or "").upper() == "BUY"
            and (t := to_epoch(a.get("timestamp") or a.get("created_at"))) is not None
        ]
        last_buy_ts = max(buy_ts_list) if buy_ts_list else None

        # Nếu 100 hoạt động gần nhất toàn REDEEM/SELL, kiểm tra thêm lệnh BUY gần nhất tránh loại oan
        if not err and len(acts) >= 100 and (last_buy_ts is None or (now_ts - last_buy_ts) / 86400.0 > max_inactive_days):
            extra_buys, _, _ = self.client.fetch_cursor(
                ACTIVITY_URL,
                {"user": wallet, "type": "TRADE", "side": "BUY", "limit": 20},
                max_pages=1,
                row_transform=slim_act,
            )
            err = err or bool(getattr(self.client._tls, "cursor_failed", False))
            extra_ts = [
                t for a in extra_buys
                if str(a.get("type") or "TRADE").upper() == "TRADE"
                and str(a.get("side") or "").upper() == "BUY"
                and (t := to_epoch(a.get("timestamp") or a.get("created_at"))) is not None
            ]
            if extra_ts:
                last_buy_ts = max(extra_ts) if last_buy_ts is None else max(last_buy_ts, max(extra_ts))

        return wallet, {"acts": acts, "last_buy_ts": last_buy_ts}, err

    def _pull_tier2(self, wallet: str, stop_ts: float | None) -> tuple[str, dict[str, Any], bool]:
        snap: dict[str, Any] = {}
        any_err = False
        for st_name in SETTLED_STATUSES:
            rows, more, nxt = self.client.fetch_positions(wallet, st_name, max_pages=1, stop_ts=stop_ts)
            any_err = any_err or bool(getattr(self.client._tls, "cursor_failed", False))
            snap[st_name] = {"rows": rows, "has_more": more, "next_cursor": nxt}
        return wallet, snap, any_err

    def _run_t3_worker(
        self,
        wallet: str,
        win_tag: str,
        max_act_pages: int,
        max_markets_30d: int,
        max_markets_window: int,
        stop_ts: float | None,
        now_ts: float,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], str, bool, bool]:
        # Fallback kéo lại T2 nếu key v93_t2 vừa bị eviction khỏi SQLite (tránh rớt ví im lặng)
        snap = self.cache.get(f"v93_t2:{win_tag}:{wallet}")
        if not isinstance(snap, dict):
            _, snap, t2_err = self._pull_tier2(wallet, stop_ts)
            if t2_err:
                return wallet, [], [], "API_ERR", False, True
        return self._pull_tier3(wallet, snap, max_act_pages, max_markets_30d, max_markets_window, stop_ts, now_ts)

    def _pull_tier3(
        self,
        wallet: str,
        snap: dict[str, Any],
        max_act_pages: int,
        max_markets_30d: int,
        max_markets_window: int,
        stop_ts: float | None,
        now_ts: float,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], str, bool, bool]:
        max_extra = max(1, math.ceil(max_markets_window / 500) - 1)
        settled_pos: list[dict[str, Any]] = []
        pos_truncated = False

        for st_name in SETTLED_STATUSES:
            st_snap = snap.get(st_name, {})
            base_rows = list(st_snap.get("rows", []))
            if st_snap.get("has_more") and st_snap.get("next_cursor"):
                more_rows, still_more, _ = self.client.fetch_positions(
                    wallet, st_name, max_pages=max_extra, stop_ts=stop_ts, start_cursor=st_snap["next_cursor"]
                )
                if getattr(self.client._tls, "cursor_failed", False):
                    return wallet, [], [], "API_ERR", False, True
                settled_pos.extend(base_rows + more_rows)
                if still_more:
                    pos_truncated = True
            else:
                settled_pos.extend(base_rows)

            if count_unique_markets_30d(settled_pos, now_ts) > max_markets_30d:
                return wallet, [], [], "BOT_30D", True, False
            if pos_truncated or len(settled_pos) > max_markets_window:
                return wallet, [], [], "WINDOW_CAP", True, False

        open_pos, _, _ = self.client.fetch_positions(wallet, "OPEN", max_pages=3)
        if getattr(self.client._tls, "cursor_failed", False):
            return wallet, [], [], "API_ERR", False, True

        act_start = int(stop_ts) if stop_ts else None
        sells, sells_tr, _ = self.client.fetch_cursor(
            ACTIVITY_URL, {"user": wallet, "type": "TRADE", "side": "SELL", "limit": 500, "start": act_start},
            max_pages=max_act_pages, stop_ts=stop_ts, ts_keys=("timestamp", "created_at"), row_transform=slim_act,
        )
        sells_err = bool(getattr(self.client._tls, "cursor_failed", False))

        buys, _, _ = self.client.fetch_cursor(
            ACTIVITY_URL, {"user": wallet, "type": "TRADE", "side": "BUY", "limit": 500, "start": act_start},
            max_pages=max_act_pages, stop_ts=stop_ts, ts_keys=("timestamp", "created_at"), row_transform=slim_act,
        )
        buys_err = bool(getattr(self.client._tls, "cursor_failed", False))
        if sells_err or buys_err:
            return wallet, [], [], "API_ERR", False, True

        splits, _, _ = self.client.fetch_cursor(
            ACTIVITY_URL, {"user": wallet, "type": "SPLIT", "limit": 500, "start": act_start},
            max_pages=2, stop_ts=stop_ts, ts_keys=("timestamp", "created_at"), row_transform=slim_act,
        )
        splits_err = bool(getattr(self.client._tls, "cursor_failed", False))

        merges, _, _ = self.client.fetch_cursor(
            ACTIVITY_URL, {"user": wallet, "type": "MERGE", "limit": 500, "start": act_start},
            max_pages=2, stop_ts=stop_ts, ts_keys=("timestamp", "created_at"), row_transform=slim_act,
        )
        merges_err = bool(getattr(self.client._tls, "cursor_failed", False))
        sm_err = splits_err or merges_err

        return wallet, settled_pos + open_pos, sells + buys + splits + merges, "", (not sells_tr), sm_err

    @staticmethod
    def _eval_tier1_row(t1_data: dict[str, Any], cfg: dict[str, Any], now_ts: float) -> tuple[bool, str, str]:
        acts = t1_data.get("acts") or []
        last_buy_ts = t1_data.get("last_buy_ts")
        if last_buy_ts is None:
            return False, "Tầng 1: Ngừng mua", "Không có lệnh BUY gần đây"
        days_idle = max(0.0, (now_ts - float(last_buy_ts)) / 86400.0)
        if days_idle > float(cfg["max_inactive_days"]):
            return False, "Tầng 1: Độ tươi", f"Ngừng mua {days_idle:.1f}d > {cfg['max_inactive_days']:.0f}d"

        cid_sells: dict[str, int] = {}
        for a in acts:
            if str(a.get("type") or "TRADE").upper() != "TRADE":
                continue
            cid = str(a.get("condition_id") or "").strip()
            if cid:
                cid_sells.setdefault(cid, 0)
                if str(a.get("side") or "").upper() == "SELL":
                    cid_sells[cid] += 1
        if len(cid_sells) >= 10:
            q_zs = sum(1 for v in cid_sells.values() if v == 0) / len(cid_sells) * 100.0
            floor = float(cfg["quick_no_sell_pct"])
            if q_zs < floor:
                return False, "Tầng 1: Bán sớm", f"Quick No-Sell {q_zs:.0f}% < {floor:.0f}%"
        return True, "", ""

    @staticmethod
    def _eval_tier2_snap(snap: dict[str, Any], cfg: dict[str, Any], now_ts: float) -> tuple[bool, str, str]:
        dedup_map: dict[str, tuple[int, dict[str, Any]]] = {}
        any_more = False
        for st_n in SETTLED_STATUSES:
            st_snap = snap.get(st_n, {})
            if st_snap.get("has_more", False):
                any_more = True
            prio = STATUS_PRIORITY.get(st_n, 0)
            for p in st_snap.get("rows", []):
                tk = str(p.get("token_id") or "").strip()
                cid = str(p.get("condition_id") or "").strip()
                out = str(p.get("outcome") or "").strip().lower()
                dk = f"tk:{tk}" if tk else f"co:{cid}|{out}"
                prev = dedup_map.get(dk)
                if prev is None or prio > prev[0]:
                    dedup_map[dk] = (prio, p)

        uniq_rows = [v[1] for v in dedup_map.values()]
        m30d = count_unique_markets_30d(uniq_rows, now_ts)
        if m30d > int(cfg["max_markets_30d"]):
            return False, "Tầng 2: Bot 30d", f"Đánh {m30d} kèo/30d > {int(cfg['max_markets_30d'])}"
        if not any_more and len(uniq_rows) < int(cfg["min_markets"]):
            return False, "Tầng 2: Cỡ mẫu", f"Chỉ có {len(uniq_rows)} < {int(cfg['min_markets'])} kèo đóng"
        if not any_more and sum(sf(p.get("realized_pnl")) + sf(p.get("unrealized_pnl")) for p in uniq_rows) <= 0:
            return False, "Tầng 2: Âm ROI", "Net PnL sổ cái ≤ 0"
        return True, "", ""

    def _run_category_core(
        self,
        cat_code: str,
        rng_code: str,
        order_by: str,
        top_n: int,
        include_vol_merge: bool,
        cfg: dict[str, Any],
        window_days: int,
        now_ts: float,
        stop_ts: float | None,
        progress_cb: Callable[[float, str], None],
        already_audited: set[str] | None = None,
        gate_prefix: str = "",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        rate_429_start = self.client.rate_429_count
        win_tag = f"w{window_days}"
        last_ui_ts = 0.0

        def _report(pct: float, msg: str, force: bool = False) -> None:
            nonlocal last_ui_ts
            now_m = time.monotonic()
            if force or (now_m - last_ui_ts >= 0.65):
                last_ui_ts = now_m
                progress_cb(min(0.99, max(0.01, pct)), msg)

        # Chặng 1: Leaderboard
        _report(0.04, f"⏳ [{cat_code}] Chặng 1: Kéo Top {top_n} Leaderboard ({rng_code})...", force=True)
        df_lb = self.client.fetch_leaderboard(
            cat_code, rng_code, order_by, top_n, include_vol_merge, float(cfg["min_net_pnl"]), self.workers
        )
        if df_lb.empty:
            return {
                "error": f"Không kéo được Leaderboard {cat_code} từ Data API v2.",
                "raw_wallets": set(),
                "dup_ranks": {},
                "audited_ok": set(),
                "candidates": [],
                "skipped": [],
                "stats": {
                    "category": cat_code, "lb_raw": 0, "dup_s1": 0, "drop_s1": 0,
                    "drop_t1": 0, "drop_t2": 0, "t3_audited": 0, "candidates": 0,
                    "api_err": 1, "rate_429": self.client.rate_429_count - rate_429_start,
                    "elapsed": round(time.perf_counter() - t0, 1),
                },
            }

        raw_wallets: set[str] = set()
        dup_ranks: dict[str, int] = {}
        skipped: list[dict[str, Any]] = []
        s1_pass: list[dict[str, Any]] = []
        s1_matched = 0
        dup_cnt = 0

        for row in df_lb.to_dict("records"):
            w = row["wallet"]
            raw_wallets.add(w)
            if row["pnl_usdc"] < float(cfg["min_net_pnl"]):
                if already_audited is None or w not in already_audited:
                    skipped.append(self._skip_entry(row, f"{gate_prefix}Chặng 1: Bề mặt", f"PnL ${row['pnl_usdc']:,.0f} < ${cfg['min_net_pnl']:,.0f}"))
            elif row["pnl_to_ui_vol_pct"] < float(cfg["min_pv_pct"]):
                if already_audited is None or w not in already_audited:
                    skipped.append(self._skip_entry(row, f"{gate_prefix}Chặng 1: Bề mặt", f"P/V {row['pnl_to_ui_vol_pct']:.1f}% < {cfg['min_pv_pct']:.1f}%"))
            else:
                s1_matched += 1
                if s1_matched <= top_n:
                    if already_audited is not None and w in already_audited:
                        dup_cnt += 1
                        dup_ranks[w] = int(row["rank"])
                    else:
                        s1_pass.append(row)

        total_lb = len(raw_wallets)
        evt_max_z_local = round(WalletEvaluator.calc_evt_max_z(total_lb), 2)
        fwer_z_local = round(WalletEvaluator.calc_fwer_z(total_lb), 2)
        drop_s1 = len(skipped)
        del df_lb

        api_err_wallets: set[str] = set()
        api_err_cnt = 0

        # Chặng 2 (Tầng 1): Nghỉ mua BUY > 7d & Quick No-Sell < 60%
        t1_pass: list[dict[str, Any]] = []
        t1_todo: list[dict[str, Any]] = []
        for row in s1_pass:
            c_val = self.cache.get(f"v93_t1:{row['wallet']}")
            if isinstance(c_val, dict):
                ok, gate, rsn = self._eval_tier1_row(c_val, cfg, now_ts)
                if ok:
                    t1_pass.append(row)
                else:
                    skipped.append(self._skip_entry(row, f"{gate_prefix}{gate}", rsn))
            else:
                t1_todo.append(row)

        if t1_todo:
            row_by_w = {r["wallet"]: r for r in t1_todo}
            batch_sz = max(32, self.workers * 3)
            done_t1 = 0
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                for i in range(0, len(t1_todo), batch_sz):
                    chunk = t1_todo[i : i + batch_sz]
                    t1_writes: list[tuple[str, Any]] = []
                    futs = [
                        ex.submit(self._pull_tier1, r["wallet"], now_ts, float(cfg["max_inactive_days"]))
                        for r in chunk
                    ]
                    for fut in as_completed(futs):
                        w, t1_data, t1_err = fut.result()
                        done_t1 += 1
                        if t1_err:
                            api_err_cnt += 1
                            api_err_wallets.add(w)
                            skipped.append(self._skip_entry(row_by_w[w], f"{gate_prefix}Tầng 1: Lỗi API", "429/timeout khi kéo Activity (chưa cache)"))
                        else:
                            if t1_data.get("acts") or t1_data.get("last_buy_ts") is not None:
                                t1_writes.append((f"v93_t1:{w}", t1_data))
                            ok, gate, rsn = self._eval_tier1_row(t1_data, cfg, now_ts)
                            if ok:
                                t1_pass.append(row_by_w[w])
                            else:
                                skipped.append(self._skip_entry(row_by_w[w], f"{gate_prefix}{gate}", rsn))
                        _report(
                            0.10 + 0.25 * done_t1 / len(t1_todo),
                            f"⚡ [{cat_code}] Chặng 2: BUY/No-Sell {done_t1}/{len(t1_todo)} • Đạt: {len(t1_pass)} • 429s: {self.client.rate_429_count}",
                        )
                    if t1_writes:
                        self.cache.set_many(t1_writes)
            del row_by_w
        drop_t1 = len(s1_pass) - len(t1_pass)

        # Chặng 3 (Tầng 2): Sơ bộ kèo đóng, Net PnL > 0, chặn Bot > 600 kèo/30d
        t2_pass: list[dict[str, Any]] = []
        t2_todo: list[dict[str, Any]] = []
        for row in t1_pass:
            c_val = self.cache.get(f"v93_t2:{win_tag}:{row['wallet']}")
            if isinstance(c_val, dict):
                ok, gate, rsn = self._eval_tier2_snap(c_val, cfg, now_ts)
                if ok:
                    t2_pass.append(row)
                else:
                    skipped.append(self._skip_entry(row, f"{gate_prefix}{gate}", rsn))
            else:
                t2_todo.append(row)

        if t2_todo:
            row_by_w = {r["wallet"]: r for r in t2_todo}
            batch_sz = max(24, self.workers * 2)
            done_t2 = 0
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                for i in range(0, len(t2_todo), batch_sz):
                    chunk = t2_todo[i : i + batch_sz]
                    t2_writes: list[tuple[str, Any]] = []
                    futs = [ex.submit(self._pull_tier2, r["wallet"], stop_ts) for r in chunk]
                    for fut in as_completed(futs):
                        w, snap, t2_err = fut.result()
                        done_t2 += 1
                        if t2_err:
                            api_err_cnt += 1
                            api_err_wallets.add(w)
                            skipped.append(self._skip_entry(row_by_w[w], f"{gate_prefix}Tầng 2: Lỗi API", "429/timeout khi kéo Positions (chưa cache)"))
                        else:
                            t2_writes.append((f"v93_t2:{win_tag}:{w}", snap))
                            ok, gate, rsn = self._eval_tier2_snap(snap, cfg, now_ts)
                            if ok:
                                t2_pass.append(row_by_w[w])
                            else:
                                skipped.append(self._skip_entry(row_by_w[w], f"{gate_prefix}{gate}", rsn))
                        _report(
                            0.37 + 0.25 * done_t2 / len(t2_todo),
                            f"⚡ [{cat_code}] Chặng 3: Soi sổ kèo {done_t2}/{len(t2_todo)} • Đạt: {len(t2_pass)} • 429s: {self.client.rate_429_count}",
                        )
                    if t2_writes:
                        self.cache.set_many(t2_writes)
                    del t2_writes
            del row_by_w
            gc.collect()
        drop_t2 = len(t1_pass) - len(t2_pass)

        # Chặng 4 (Tầng 3): Kiểm toán sâu & chấm 4 Lưới (đã bỏ Chặng 5 CLOB)
        candidates: list[dict[str, Any]] = []
        t3_todo: list[dict[str, Any]] = []

        def _process_t3_result(
            row: dict[str, Any],
            full_pos: list[dict[str, Any]],
            full_act: list[dict[str, Any]],
            reject_code: str,
            sells_ok: bool,
            sm_err: bool = False,
        ) -> None:
            nonlocal api_err_cnt
            if reject_code == "API_ERR":
                api_err_cnt += 1
                api_err_wallets.add(row["wallet"])
                skipped.append(self._skip_entry(row, f"{gate_prefix}Chặng 3: Lỗi API", "429/timeout khi kéo sâu Positions/Activity (chưa cache)"))
                return
            if reject_code == "BOT_30D":
                skipped.append(self._skip_entry(row, f"{gate_prefix}Chặng 3: Bot 30d", f"Vượt trần > {int(cfg['max_markets_30d']):,} kèo/30d"))
                return
            if reject_code == "WINDOW_CAP":
                skipped.append(self._skip_entry(row, f"{gate_prefix}Chặng 3: Trần dữ liệu", f"Vượt trần kỹ thuật > {int(cfg['max_markets_window']):,} kèo đóng"))
                return
            m30d = count_unique_markets_30d(full_pos, now_ts)
            if m30d > int(cfg["max_markets_30d"]):
                skipped.append(self._skip_entry(row, f"{gate_prefix}Chặng 3: Bot 30d", f"Đánh {m30d} kèo/30d > {int(cfg['max_markets_30d']):,}"))
                return

            ledger = LedgerBuilder.build(full_pos, full_act, sells_complete=sells_ok, window_days=window_days, now_ts=now_ts)
            ev = WalletEvaluator.evaluate(
                ledger, cfg, cat_code, evt_max_z_local, fwer_z_local,
                sells_complete=sells_ok, sm_incomplete=sm_err, now_ts=now_ts,
            )
            if ev["gates"] >= 3:
                candidates.append({
                    "rank": int(row["rank"]),
                    "verdict": ev["verdict"],
                    "verdict_short": ev["verdict_short"],
                    "z_tier": ev["z_tier"],
                    "recent_30d_status": ev["recent_30d_status"],
                    "recent_30d_disp": ev["recent_30d_disp"],
                    "pnl_30d": ev["pnl_30d"],
                    "roi_30d": ev["roi_30d"],
                    "maturity": ev["maturity"],
                    "consistency_disp": ev["consistency_disp"],
                    "user_name": row["user_name"],
                    "wallet": row["wallet"],
                    "cats_disp": cat_code,
                    "med_pos": ev["med_pos"],
                    "n_events": ev["n_events"],
                    "markets_30d": ev["markets_30d"],
                    "events_30d_disp": ev["events_30d_disp"],
                    "hold_redeem": ev["hold_redeem"],
                    "hold_disp": ev["hold_disp"],
                    "pnl_disp": ev["pnl_disp"],
                    "roi_pct": ev["roi_pct"],
                    "cap_edge_pct": ev["cap_edge_pct"],
                    "z_score": ev["z_score"],
                    "deflated_z": ev["deflated_z"],
                    "edge_z": ev["edge_z"],
                    "edge_z_disp": ev["edge_z_disp"],
                    "wf_label": ev["wf_label"],
                    "core_pct": ev["core_pct"],
                    "high_fav_pct": ev["high_fav_pct"],
                    "hedged_pct": ev["hedged_pct"],
                    "ex_top5": ev["ex_top5"],
                    "ex_top5_pct": ev["ex_top5_pct"],
                    "ex_top5_disp": ev["ex_top5_disp"],
                    "open_pnl": ev["open_pnl"],
                    "profile_url": row["profile_url"],
                    "flags": ev["flags"],
                    "_base_flags": ev["base_flags"],
                    "_source_cats_list": [cat_code],
                    "_gates": ev["gates"],
                    "_deflated_z": ev["deflated_z"],
                    "_roi_pct": ev["roi_pct"],
                    "_recent_neg": ev["is_recent_neg"],
                })
            else:
                skipped.append(self._skip_entry(row, f"{gate_prefix}Chặng 4 ({ev['gates']}/4)", ev["flags"]))

        for row in t2_pass:
            c_val = self.cache.get(f"v93_t3:{win_tag}:{row['wallet']}")
            if isinstance(c_val, dict):
                _process_t3_result(
                    row,
                    c_val.get("pos", []),
                    c_val.get("act", []),
                    str(c_val.get("reject_code", "")),
                    bool(c_val.get("sells_complete", True)),
                    False,
                )
            else:
                t3_todo.append(row)

        if t3_todo:
            row_by_w = {r["wallet"]: r for r in t3_todo}
            batch_sz = max(16, self.workers)
            done_t3 = 0
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                for i in range(0, len(t3_todo), batch_sz):
                    chunk = t3_todo[i : i + batch_sz]
                    t3_writes: list[tuple[str, Any]] = []
                    futs = [
                        ex.submit(
                            self._run_t3_worker,
                            r["wallet"],
                            win_tag,
                            int(cfg["max_act_pages"]),
                            int(cfg["max_markets_30d"]),
                            int(cfg["max_markets_window"]),
                            stop_ts,
                            now_ts,
                        )
                        for r in chunk
                    ]
                    for fut in as_completed(futs):
                        w, full_pos, full_act, rej_code, sells_ok, t3_err = fut.result()
                        done_t3 += 1
                        if rej_code in ("BOT_30D", "WINDOW_CAP"):
                            t3_writes.append((f"v93_t3:{win_tag}:{w}", {"pos": [], "act": [], "reject_code": rej_code, "sells_complete": True}))
                        elif (not rej_code) and (not t3_err) and full_pos:
                            t3_writes.append((f"v93_t3:{win_tag}:{w}", {"pos": full_pos, "act": full_act, "reject_code": "", "sells_complete": sells_ok}))
                        _process_t3_result(row_by_w[w], full_pos, full_act, rej_code, sells_ok, t3_err)
                        _report(
                            0.64 + 0.34 * done_t3 / len(t3_todo),
                            f"🔬 [{cat_code}] Chặng 4: Kiểm toán 4 Lưới {done_t3}/{len(t3_todo)} • Ứng viên: {len(candidates)} • 429s: {self.client.rate_429_count}",
                        )
                    if t3_writes:
                        self.cache.set_many(t3_writes)
                    del t3_writes, futs
                    gc.collect()
            del row_by_w

        audited_ok = {r["wallet"] for r in s1_pass if r["wallet"] not in api_err_wallets}
        return {
            "raw_wallets": raw_wallets,
            "dup_ranks": dup_ranks,
            "audited_ok": audited_ok,
            "candidates": candidates,
            "skipped": skipped,
            "stats": {
                "category": cat_code,
                "lb_raw": total_lb,
                "dup_s1": dup_cnt,
                "drop_s1": drop_s1,
                "drop_t1": drop_t1,
                "drop_t2": drop_t2,
                "t3_audited": len(t2_pass),
                "candidates": len(candidates),
                "api_err": api_err_cnt,
                "rate_429": self.client.rate_429_count - rate_429_start,
                "elapsed": round(time.perf_counter() - t0, 1),
            },
        }

    def run(
        self,
        cat_code: str,
        rng_code: str,
        order_by: str,
        top_n: int,
        include_vol_merge: bool,
        cfg: dict[str, Any],
        window_days: int,
        progress_cb: Callable[[float, str], None],
    ) -> dict[str, Any]:
        now_ts = time.time()
        stop_ts = (now_ts - window_days * 86400.0) if window_days > 0 else None
        try:
            res = self._run_category_core(
                cat_code=cat_code,
                rng_code=rng_code,
                order_by=order_by,
                top_n=top_n,
                include_vol_merge=include_vol_merge,
                cfg=cfg,
                window_days=window_days,
                now_ts=now_ts,
                stop_ts=stop_ts,
                progress_cb=progress_cb,
                already_audited=None,
                gate_prefix="",
            )
            if "error" in res:
                return {"error": res["error"]}

            total_lb = len(res["raw_wallets"])
            evt_max_z = round(WalletEvaluator.calc_evt_max_z(total_lb), 2)
            fwer_z = round(WalletEvaluator.calc_fwer_z(total_lb), 2)
            for c in res["candidates"]:
                WalletEvaluator.apply_global_z_tags(c, evt_max_z, fwer_z)

            cand_df = pd.DataFrame(res["candidates"])
            if not cand_df.empty:
                cand_df = cand_df.sort_values(
                    ["_gates", "_deflated_z", "_roi_pct"],
                    ascending=[False, False, False],
                ).reset_index(drop=True)

            st_d = res["stats"]
            return {
                "cand_df": cand_df,
                "skipped_df": pd.DataFrame(res["skipped"]),
                "cat_stats_df": pd.DataFrame(),
                "meta": {
                    "version": VERSION,
                    "is_multi": False,
                    "cat": cat_code,
                    "cat_count": 1,
                    "window_days": window_days,
                    "total_lb": total_lb,
                    "total_dup": 0,
                    "drop_s1": st_d["drop_s1"],
                    "drop_t1": st_d["drop_t1"],
                    "drop_t2": st_d["drop_t2"],
                    "t3_audited": st_d["t3_audited"],
                    "api_err": st_d["api_err"],
                    "min_event_z": float(cfg["min_event_z"]),
                    "evt_max_z": evt_max_z,
                    "fwer_z": fwer_z,
                    "rate_429": st_d["rate_429"],
                    "elapsed": st_d["elapsed"],
                    "scanned_at": datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y"),
                },
            }
        finally:
            self.client.close()
            gc.collect()

    def run_multi(
        self,
        cat_codes: list[str],
        rng_code: str,
        order_by: str,
        top_n: int,
        include_vol_merge: bool,
        cfg: dict[str, Any],
        window_days: int,
        progress_cb: Callable[[float, str], None],
        partial_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        # Luôn giữ WEATHER chạy cuối nếu có mặt để tránh áp nhầm phương sai rời rạc lên ví đa mảng
        ordered_cats = [c for c in cat_codes if c != "WEATHER"] + (["WEATHER"] if "WEATHER" in cat_codes else [])
        t0_all, now_ts = time.perf_counter(), time.time()
        stop_ts = (now_ts - window_days * 86400.0) if window_days > 0 else None

        global_raw_wallets: set[str] = set()
        global_audited_wallets: set[str] = set()
        cand_by_wallet: dict[str, dict[str, Any]] = {}
        skipped_all: list[dict[str, Any]] = []
        cat_stats: list[dict[str, Any]] = []
        ok_cat_cnt = 0

        try:
            for idx, cat_code in enumerate(ordered_cats):
                n_cats = len(ordered_cats)

                def _scaled_cb(local_pct: float, msg: str, _idx: int = idx, _n: int = n_cats) -> None:
                    overall = (_idx + max(0.0, min(1.0, local_pct))) / _n
                    progress_cb(min(0.99, max(0.01, overall)), f"({ _idx + 1 }/{ _n }) {msg}")

                res = self._run_category_core(
                    cat_code=cat_code,
                    rng_code=rng_code,
                    order_by=order_by,
                    top_n=top_n,
                    include_vol_merge=include_vol_merge,
                    cfg=cfg,
                    window_days=window_days,
                    now_ts=now_ts,
                    stop_ts=stop_ts,
                    progress_cb=_scaled_cb,
                    already_audited=global_audited_wallets,
                    gate_prefix=f"[{cat_code}] ",
                )
                cat_stats.append(res["stats"])
                if "error" not in res:
                    ok_cat_cnt += 1
                    global_raw_wallets.update(res["raw_wallets"])
                    global_audited_wallets.update(res["audited_ok"])
                    for w, rnk in res["dup_ranks"].items():
                        if w in cand_by_wallet:
                            c_obj = cand_by_wallet[w]
                            c_obj["rank"] = min(c_obj["rank"], rnk)
                            if cat_code not in c_obj["_source_cats_list"]:
                                c_obj["_source_cats_list"].append(cat_code)
                    for c_obj in res["candidates"]:
                        cand_by_wallet[c_obj["wallet"]] = c_obj
                    skipped_all.extend(res["skipped"])

                # Tính lại E[max Z] / FWER 5% toàn cục sau từng Category và xuất live checkpoint
                total_lb_global = len(global_raw_wallets)
                evt_max_z_g = round(WalletEvaluator.calc_evt_max_z(total_lb_global), 2)
                fwer_z_g = round(WalletEvaluator.calc_fwer_z(total_lb_global), 2)
                for c_obj in cand_by_wallet.values():
                    WalletEvaluator.apply_global_z_tags(c_obj, evt_max_z_g, fwer_z_g)

                cand_df = pd.DataFrame(list(cand_by_wallet.values()))
                if not cand_df.empty:
                    cand_df = cand_df.sort_values(
                        ["_gates", "_deflated_z", "_roi_pct"],
                        ascending=[False, False, False],
                    ).reset_index(drop=True)

                pack = {
                    "cand_df": cand_df,
                    "skipped_df": pd.DataFrame(skipped_all),
                    "cat_stats_df": pd.DataFrame(cat_stats),
                    "meta": {
                        "version": VERSION,
                        "is_multi": True,
                        "cat": f"{ok_cat_cnt}/{n_cats} Category ({', '.join(ordered_cats[:idx + 1])})",
                        "cat_count": ok_cat_cnt,
                        "window_days": window_days,
                        "total_lb": total_lb_global,
                        "total_dup": sum(int(s["dup_s1"]) for s in cat_stats),
                        "drop_s1": sum(int(s["drop_s1"]) for s in cat_stats),
                        "drop_t1": sum(int(s["drop_t1"]) for s in cat_stats),
                        "drop_t2": sum(int(s["drop_t2"]) for s in cat_stats),
                        "t3_audited": sum(int(s["t3_audited"]) for s in cat_stats),
                        "api_err": sum(int(s["api_err"]) for s in cat_stats),
                        "min_event_z": float(cfg["min_event_z"]),
                        "evt_max_z": evt_max_z_g,
                        "fwer_z": fwer_z_g,
                        "rate_429": self.client.rate_429_count,
                        "elapsed": round(time.perf_counter() - t0_all, 1),
                        "scanned_at": datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y"),
                    },
                }
                if partial_cb is not None and ok_cat_cnt > 0:
                    partial_cb(pack)

                gc.collect()
                if idx < n_cats - 1:
                    cool_s = 3.5 if int(res["stats"]["rate_429"]) > 0 else 1.5
                    progress_cb(
                        min(0.99, (idx + 1) / n_cats),
                        f"⏸️ Xong {cat_code}, nghỉ {cool_s:.1f}s hạ nhiệt API trước khi quét {ordered_cats[idx + 1]}...",
                    )
                    time.sleep(cool_s)

            if ok_cat_cnt == 0:
                return {"error": "Không kéo được Leaderboard ở bất kỳ Category nào."}
            return pack
        finally:
            self.client.close()
            gc.collect()


# ======================== 6. STREAMLIT UI ========================
def render_results(pack: dict[str, Any]) -> None:
    cand_df: pd.DataFrame = pack["cand_df"]
    skipped_df: pd.DataFrame = pack["skipped_df"]
    cat_stats_df: pd.DataFrame = pack.get("cat_stats_df", pd.DataFrame())
    m = pack["meta"]
    is_multi = bool(m.get("is_multi", False))

    pro_cnt = int((cand_df["_gates"] == 4).sum()) if not cand_df.empty else 0
    near_cnt = int((cand_df["_gates"] == 3).sum()) if not cand_df.empty else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🟢 Đạt Chuẩn 4/4", f"{pro_cnt} ví", f"LB duy nhất: {m['total_lb']:,} ví", delta_color="off")
    m2.metric("🟡 Sát Chuẩn 3/4", f"{near_cnt} ví", f"Soi sâu: {m['t3_audited']:,}", delta_color="off")
    m3.metric(
        "📐 E[max Z] (Bailey–LdP)",
        f"≈ {m['evt_max_z']:.2f}",
        f"FWER 5%: ≥ {m['fwer_z']:.2f} • Lọc > {m['min_event_z']:.1f}",
        delta_color="off",
    )
    m4.metric("⚡ Thời gian", f"{m['elapsed']}s", f"{m['scanned_at']} • 429s: {m['rate_429']}", delta_color="off")

    err_tag = f" • ⚠️ Lỗi API/429 chưa cache: **{m['api_err']}** ví" if m.get("api_err", 0) > 0 else ""
    dup_tag = f" (bỏ qua **{m['total_dup']:,}** lượt trùng S1)" if is_multi else ""
    st.caption(
        f"**Phễu lọc ({m['window_days'] or 'All'}d • {m['cat']}):** LB duy nhất {m['total_lb']:,}{dup_tag} ➔ "
        f"Chặng 1 -{m['drop_s1']:,} ➔ Chặng 2 -{m['drop_t1']:,} ➔ Chặng 3 -{m['drop_t2']:,} ➔ "
        f"Chặng 4 kiểm toán {m['t3_audited']:,} ➔ Ứng viên **{len(cand_df)}** ví{err_tag}"
    )

    if is_multi:
        st.caption(
            "🧪 **Lưu ý Paper-track đa Category:** Preset hiện chấm ROI/Edge gộp theo tham chiếu trượt 2¢ + phí Weather 1%. "
            "Các mảng ngoài Weather có thể chịu phí Taker cao hơn, bắt buộc đối chiếu lại bằng **Backtest Extractor CSV** theo đúng phí từng Category."
        )

    if not cand_df.empty:
        z_hi_cnt = int((cand_df["z_score"] >= float(m["evt_max_z"])).sum())
        z_fwer_cnt = int((cand_df["z_score"] >= float(m["fwer_z"])).sum())
        z_mid_cnt = int(((cand_df["z_score"] >= 2.5) & (cand_df["z_score"] < float(m["evt_max_z"]))).sum())
        z_low_cnt = int((cand_df["z_score"] < 2.5).sum())
        neg30_cnt = int(cand_df["_recent_neg"].sum())
        st.caption(
            f"**Phân tầng cảnh báo:** 🟢 Vượt nhiễu **{z_hi_cnt}** *(trong đó ⭐ Vượt 5%: **{z_fwer_cnt}**)* • "
            f"🟡 TB **{z_mid_cnt}** • 🔴 Yếu **{z_low_cnt}** • "
            f"⚠️ Âm 30d **{neg30_cnt}** ví"
        )

    st.subheader(f"🏆 Ứng Viên Vào Vòng Kiểm Toán CSV ({len(cand_df)} ví đạt 3/4 – 4/4)")
    if cand_df.empty:
        st.info("Không có ví nào đạt chuẩn 3/4 – 4/4 trong lượt quét này.")
    else:
        cols = ["verdict_short", "user_name"]
        if is_multi:
            cols.append("cats_disp")
        cols.extend([
            "pnl_disp",
            "edge_z_disp",
            "ex_top5_disp",
            "recent_30d_disp",
            "consistency_disp",
            "events_30d_disp",
            "hold_disp",
            "profile_url",
        ])
        st.dataframe(
            cand_df[cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "verdict_short": st.column_config.TextColumn("Kết luận"),
                "user_name": st.column_config.TextColumn("Tên ví"),
                "cats_disp": st.column_config.TextColumn("Danh mục"),
                "pnl_disp": st.column_config.TextColumn("Net PnL (ROI)"),
                "edge_z_disp": st.column_config.TextColumn("Edge | Z (Δ)"),
                "ex_top5_disp": st.column_config.TextColumn("exTop5 (% lãi)"),
                "recent_30d_disp": st.column_config.TextColumn("30d gần nhất"),
                "consistency_disp": st.column_config.TextColumn("Độ đều (Kỳ 30d)"),
                "events_30d_disp": st.column_config.TextColumn("Sự kiện (Kèo 30d)"),
                "hold_disp": st.column_config.TextColumn("Giữ lệnh (K.bán / Đáo hạn)"),
                "profile_url": st.column_config.LinkColumn("Profile", display_text="Mở ↗"),
            },
        )
        st.caption(
            f"**Màu Z** *(so với nhiễu cực đại `E[max Z]` = {m['evt_max_z']:.2f} và `FWER 5%` = {m['fwer_z']:.2f} trên {m['total_lb']:,} ví duy nhất thực quét)*: "
            f"🟢⭐ Vượt 5% (Z ≥ {m['fwer_z']:.2f}) • 🟢 Vượt nhiễu (Z ≥ {m['evt_max_z']:.2f}) • "
            f"🟡 TB (2.5 ≤ Z < {m['evt_max_z']:.2f}) • 🔴 Yếu (Z < 2.5, dễ ăn may) • **Δ** = `Z − E[max Z]`.\n\n"
            "**Độ đều (Kỳ 30d):** 🏆 dương mọi tháng (≥3T) • 🌿 dương đa số tháng (≥3T) • 🌱 ví mới (<3T) • "
            "**X/Y kỳ (WF):** số chặng 30 ngày gần nhất lãi dương (tối đa 3 chặng ~90d). "
            "**Sự kiện (Kèo 30d):** số trận/sự kiện độc lập trong cửa sổ quét và số thị trường lẻ đóng 30 ngày gần nhất. "
            "**K.bán / Đáo hạn:** % số kèo không bán non / % tiền lãi giữ tới đáo hạn `$1`. "
            "**exTop5 (% lãi):** lãi còn lại sau khi bỏ 5 kèo thắng lớn nhất (`⚠️` nếu dưới 10% lãi — chỉ cảnh báo, không xóa cứng)."
        )

        sub_flags = cand_df[(cand_df["_gates"] == 3) | cand_df["flags"].str.contains("⚠️", na=False)][
            ["user_name", "verdict_short", "z_tier", "recent_30d_disp", "med_pos", "core_pct", "hedged_pct", "open_pnl", "wallet", "flags"]
        ]
        if not sub_flags.empty:
            with st.expander(
                f"🔍 Xem chi tiết lưới thiếu & cảnh báo ({len(sub_flags)} ví)",
                expanded=(len(sub_flags) <= 15),
            ):
                st.dataframe(
                    sub_flags,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "user_name": st.column_config.TextColumn("Tên ví"),
                        "verdict_short": st.column_config.TextColumn("Kết luận"),
                        "z_tier": st.column_config.TextColumn("Tin cậy Z"),
                        "recent_30d_disp": st.column_config.TextColumn("30d gần nhất"),
                        "med_pos": st.column_config.NumberColumn("Size 30d", format="$%,.0f"),
                        "core_pct": st.column_config.NumberColumn("20–80¢", format="%.0f%%"),
                        "hedged_pct": st.column_config.NumberColumn("Hedge %", format="%.0f%%"),
                        "open_pnl": st.column_config.NumberColumn("OPEN PnL", format="$%,.0f"),
                        "wallet": st.column_config.TextColumn("Địa chỉ 0x"),
                        "flags": st.column_config.TextColumn("Lưới thiếu & cảnh báo"),
                    },
                )

    if is_multi and not cat_stats_df.empty:
        with st.expander(f"📊 Bảng thống kê phễu theo từng Category ({len(cat_stats_df)} mục)", expanded=False):
            st.dataframe(
                cat_stats_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "category": st.column_config.TextColumn("Category"),
                    "lb_raw": st.column_config.NumberColumn("LB gốc", format="%d"),
                    "dup_s1": st.column_config.NumberColumn("Trùng S1", format="%d"),
                    "drop_s1": st.column_config.NumberColumn("Rớt S1", format="%d"),
                    "drop_t1": st.column_config.NumberColumn("Rớt T1", format="%d"),
                    "drop_t2": st.column_config.NumberColumn("Rớt T2", format="%d"),
                    "t3_audited": st.column_config.NumberColumn("Soi sâu T3", format="%d"),
                    "candidates": st.column_config.NumberColumn("Ứng viên", format="%d"),
                    "api_err": st.column_config.NumberColumn("Lỗi API", format="%d"),
                    "rate_429": st.column_config.NumberColumn("429s", format="%d"),
                    "elapsed": st.column_config.NumberColumn("Giây", format="%.1f"),
                },
            )

    if not skipped_df.empty:
        with st.expander(f"⚪ Chi tiết toàn bộ {len(skipped_df)} lượt ví bị loại", expanded=False):
            st.dataframe(
                skipped_df[["rank", "gate", "user_name", "wallet", "reason"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "rank": st.column_config.NumberColumn("Hạng", format="#%d"),
                    "gate": st.column_config.TextColumn("Chặng loại"),
                    "user_name": st.column_config.TextColumn("Tên ví"),
                    "wallet": st.column_config.TextColumn("Địa chỉ 0x"),
                    "reason": st.column_config.TextColumn("Lý do"),
                },
            )


def render_ui() -> None:
    cache_mgr = get_disk_cache()
    cfg = UNIFIED_PRESET
    st.session_state.setdefault("scan_pack_v933", None)

    with st.sidebar:
        st.header(f"🔒 Finder v{VERSION} (Preset Chung)")
        window_days = st.selectbox(
            "Cửa sổ dữ liệu",
            options=[180, 90, 365, 0],
            format_func=lambda d: "Toàn bộ lịch sử" if d == 0 else f"{d} ngày gần nhất",
            index=0,
        )
        workers_in = st.slider("Số luồng song song", min_value=8, max_value=28, value=DEFAULT_WORKERS, step=4)

        st.divider()
        st.markdown(
            f"""
* **Chặng 1:** Lãi tổng ≥ `${cfg['min_net_pnl']:,.0f}` • P/V ≥ `{cfg['min_pv_pct']:.1f}%`
* **Chặng 2:** Có lệnh **BUY** ≤ `{int(cfg['max_inactive_days'])}d` • No-Sell 100 lệnh ≥ `{cfg['quick_no_sell_pct']:.0f}%`
* **Chặng 3:** ≥ `{int(cfg['min_markets'])}` kèo đóng • Bot 30d ≤ `{int(cfg['max_markets_30d'])}` kèo • Kèo đóng > `$0`
* **Lưới 1:** Events ≥ `{int(cfg['min_events'])}` • Khớp ≥ `{int(cfg['min_act_matched'])}` • Hold > `{cfg['min_hold_hours']:.1f}h` • Vốn <1.5h ≤ `{cfg['max_live_cap_pct']:.0f}%`
* **Lưới 2:** Zero-Sell > `{cfg['min_zero_sell_pct']:.0f}%` **VÀ** REDEEM > `{cfg['min_hold_redeem']:.0f}%`
* **Lưới 3:** ROI ≥ `{cfg['min_true_roi']:.1f}%` • Edge ≥ `+{cfg['min_cap_edge']:.1f}%` • **Event-Z > `{cfg['min_event_z']:.1f}`**
* **Lưới 4:** Dải 20–80¢ > `{cfg['min_core_band']:.0f}%` • ≥85¢ ≤ `{cfg['max_high_fav']:.0f}%` • Hedge < `{cfg['max_hedged_pct']:.0f}%` • exTop5 > `$0` • Lỗ OPEN ≤ `{int(cfg['max_open_loss_ratio'] * 100)}%`
            """
        )
        st.caption(
            "Bảng đơn gọn 10 cột (đa Category thêm cột Danh mục); cảnh báo hiển thị thêm exTop5 < 10%, "
            "Hedge sát trần (7%–10%), lỗ OPEN sát trần (20%–35%). Vẫn cần vòng kiểm toán CSV."
        )
        st.divider()
        cached_cnt = cache_mgr.count()
        st.caption(f"💾 SQLite WAL Cache (TTL 12h, max {CACHE_MAX_ROWS:,}): **{cached_cnt:,}** bản ghi")
        if cached_cnt > 0 and st.button("🧹 Xóa SQLite Cache", use_container_width=True):
            cache_mgr.clear()
            st.toast("Đã dọn sạch SQLite Cache!")
            st.rerun()

    st.title(f"⚡ Polymarket Pro Wallet Finder v{VERSION}")
    c1, c2, c3, c4, c5, c6 = st.columns([2.2, 1.3, 0.9, 1.0, 1.0, 1.3], vertical_alignment="bottom")
    cat_lbl = c1.selectbox("Category", options=list(CATEGORY_OPTIONS.keys()), index=0)
    rng_lbl = c2.selectbox("Range", options=list(RANGE_OPTIONS.keys()), index=0)
    order_by = c3.selectbox("Xếp hạng", options=["PNL", "VOL"], index=0)
    top_n = int(c4.number_input("Top N", min_value=20, max_value=1000, value=1000, step=50))
    merge_vol = c5.checkbox("Gộp PNL+VOL", value=True)
    cat_code_sel = CATEGORY_OPTIONS[cat_lbl]
    is_all_seq = (cat_code_sel == "ALL_SEQ")

    selected_cats = list(SWEEP_CATEGORIES)
    if is_all_seq:
        selected_cats = st.multiselect(
            "Danh sách Category quét tuần tự (WEATHER tự động chạy cuối)",
            options=list(SWEEP_CATEGORIES),
            default=list(SWEEP_CATEGORIES),
        )
        if workers_in > 12:
            st.caption("💡 Gợi ý: hạ **Số luồng song song** ở sidebar xuống **8–12** khi quét 10 Category để giảm 429.")

    run_btn = c6.button(
        "🚀 QUÉT TUẦN TỰ" if is_all_seq else "🚀 QUÉT NHANH",
        type="primary",
        use_container_width=True,
        disabled=(is_all_seq and not selected_cats),
    )

    est_n = min(10000, len(selected_cats) * top_n) if is_all_seq else top_n
    em_prev = WalletEvaluator.calc_evt_max_z(max(est_n, 2))
    fwer_prev = WalletEvaluator.calc_fwer_z(max(est_n, 2))
    st.caption(
        f"📐 **Mốc tham chiếu ({'Trần ước lượng ~' if is_all_seq else 'Top '}{est_n:,} ví):** "
        f"Cửa lọc giữ **Event-Z > {cfg['min_event_z']:.1f}** • "
        f"**E[max Z] ≈ {em_prev:.2f}** (Bailey–LdP) • **FWER 5% ≥ {fwer_prev:.2f}** "
        "*(tự tính lại theo tổng số ví duy nhất thực quét — luôn cần qua vòng kiểm toán CSV)*"
    )

    results_slot = st.empty()

    if run_btn:
        engine = WalletFinderEngine(cache=cache_mgr, workers=int(workers_in))
        status_title = (
            f"Đang quét tuần tự {len(selected_cats)} Category (Finder v{VERSION})..."
            if is_all_seq
            else f"Đang quét Finder v{VERSION} (Preset chung, bỏ Chặng 5)..."
        )
        with st.status(status_title, expanded=True) as box:
            bar = st.progress(0.02, text="Khởi động bộ quét đa luồng...")
            try:
                if is_all_seq:
                    def _on_partial(partial_pack: dict[str, Any]) -> None:
                        st.session_state["scan_pack_v933"] = partial_pack
                        with results_slot.container():
                            render_results(partial_pack)

                    pack = engine.run_multi(
                        cat_codes=selected_cats,
                        rng_code=RANGE_OPTIONS[rng_lbl],
                        order_by=order_by,
                        top_n=top_n,
                        include_vol_merge=merge_vol,
                        cfg=cfg,
                        window_days=int(window_days),
                        progress_cb=lambda p, m: bar.progress(min(0.99, max(0.01, p)), text=m),
                        partial_cb=_on_partial,
                    )
                else:
                    pack = engine.run(
                        cat_code=cat_code_sel,
                        rng_code=RANGE_OPTIONS[rng_lbl],
                        order_by=order_by,
                        top_n=top_n,
                        include_vol_merge=merge_vol,
                        cfg=cfg,
                        window_days=int(window_days),
                        progress_cb=lambda p, m: bar.progress(min(0.99, max(0.01, p)), text=m),
                    )
                if "error" in pack:
                    box.update(label=f"❌ {pack['error']}", state="error")
                else:
                    bar.progress(1.0, text="Hoàn tất!")
                    box.update(
                        label=f"✅ Quét xong {pack['meta']['total_lb']:,} ví duy nhất ({pack['meta']['cat_count']} mục) trong {pack['meta']['elapsed']}s",
                        state="complete",
                        expanded=False,
                    )
                    st.session_state["scan_pack_v933"] = pack
            except Exception as exc:
                box.update(label=f"❌ Lỗi thực thi: {exc}", state="error")

    pack = st.session_state.get("scan_pack_v933")
    if pack:
        with results_slot.container():
            render_results(pack)


if __name__ == "__main__":
    render_ui()
