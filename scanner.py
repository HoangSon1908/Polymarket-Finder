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
        return pd.DataFrame(), "Leaderboard trả về rỗng"
    df = pd.DataFrame(sorted(wmap.values(), key=lambda x: (x["rank"], -x["pnl_usdc"])))
    return df, ""


# ======================== CANONICAL LEDGER (PURE TOKEN_ID DEDUP) ========================
def _col(df: pd.DataFrame, names: tuple[str, ...], default: Any = None) -> pd.Series:
    return next((df[n] for n in names if n in df.columns), pd.Series([default] * len(df), index=df.index))


def build_ledger(
    raw_pos: list[dict[str, Any]],
    raw_act: list[dict[str, Any]],
    sells_complete: bool = True,
    window_days: int = 0,
    now_ts: float | None = None,
) -> pd.DataFrame:
    """Dựng sổ cái chuẩn Cách C: dedup thuần theo token_id (ưu tiên trạng thái đóng), tính total_pnl = realized + unrealized."""
    if not raw_pos:
        return pd.DataFrame()
    df = pd.DataFrame(raw_pos)
    df["status"] = _col(df, ("status", "_q"), "CLOSED").astype(str).str.upper()
    for dst, ks in (
        ("condition_id", ("condition_id", "conditionId")),
        ("token_id", ("token_id", "asset", "asset_id")),
        ("event_id", ("event_id", "eventId")),
        ("event_slug", ("event_slug", "eventSlug", "slug")),
        ("outcome", ("outcome", "side")),
    ):
        df[dst] = _col(df, ks, "").astype(str).str.strip()

    # Dedup thuần theo token_id (tránh bug nhân đôi vị thế khi đổi trạng thái giữa 2 request)
    df["_prio"] = df["status"].map(STATUS_PRIORITY).fillna(0).astype(int)
    df["_dedup_key"] = np.where(
        df["token_id"] != "",
        "tk:" + df["token_id"],
        "co:" + df["condition_id"] + "|" + df["outcome"].str.lower(),
    )
    df = df.sort_values("_prio", ascending=False, kind="stable").drop_duplicates("_dedup_key", keep="first")
    df = df.drop(columns=["_prio", "_dedup_key"]).reset_index(drop=True)

    df["avg_price"] = pd.to_numeric(_col(df, ("avg_price", "avgPrice")), errors="coerce").fillna(0.0)
    df["total_size"] = pd.to_numeric(_col(df, ("total_size", "size", "current_size")), errors="coerce").fillna(0.0)
    ec = pd.to_numeric(_col(df, ("entry_cost_usdc", "initial_value")), errors="coerce").fillna(0.0)
    tc = pd.to_numeric(_col(df, ("total_cost_usdc",)), errors="coerce").fillna(0.0)
    rpnl = pd.to_numeric(_col(df, ("realized_pnl",)), errors="coerce").fillna(0.0)
    cv = pd.to_numeric(_col(df, ("current_value",)), errors="coerce").fillna(0.0)
    upnl_raw = pd.to_numeric(_col(df, ("unrealized_pnl",)), errors="coerce")
    upnl = upnl_raw.fillna(pd.Series(np.where(df["status"] == "OPEN", cv - ec, 0.0), index=df.index)).fillna(0.0)
    df["realized_pnl"] = rpnl
    df["unrealized_pnl"] = upnl
    df["total_pnl"] = rpnl + upnl

    df["pos_first_ts"] = to_epoch_series(_col(df, ("first_entry_at", "created_at")))
    df["pos_last_ts"] = to_epoch_series(_col(df, ("last_event_at", "updated_at", "timestamp")))

    for c, v in (("act_buy", 0.0), ("buy_cnt", 0), ("sell_cnt", 0), ("split_merge_cnt", 0), ("first_buy_ts", np.nan), ("last_exit_ts", np.nan)):
        df[c] = v

    if raw_act:
        a = pd.DataFrame(raw_act)
        a["tp"] = _col(a, ("type", "activity_type"), "TRADE").astype(str).str.upper()
        a["sd"] = _col(a, ("side",), "").astype(str).str.upper()
        a["tk"] = _col(a, ("token_id", "asset", "asset_id"), "").astype(str).str.strip()
        a["cid"] = _col(a, ("condition_id", "conditionId"), "").astype(str).str.strip()
        u = pd.to_numeric(_col(a, ("usdc_size", "amount_usdc", "amount")), errors="coerce").fillna(0.0)
        a["u"] = np.where(
            u > 0,
            u,
            pd.to_numeric(_col(a, ("price",)), errors="coerce").fillna(0.0)
            * pd.to_numeric(_col(a, ("size",)), errors="coerce").fillna(0.0),
        )
        a["ts"] = to_epoch_series(_col(a, ("timestamp", "created_at")))

        for sd, cols, agg in (
            ("BUY", ["act_buy", "buy_cnt", "first_buy_ts"], dict(act_buy=("u", "sum"), buy_cnt=("u", "count"), first_buy_ts=("ts", "min"))),
            ("SELL", ["sell_cnt", "last_exit_ts"], dict(sell_cnt=("u", "count"), last_exit_ts=("ts", "max"))),
        ):
            sub = a[(a["tp"] == "TRADE") & (a["sd"] == sd) & (a["tk"] != "")]
            if not sub.empty:
                df = df.drop(columns=cols).merge(sub.groupby("tk", as_index=False).agg(**agg), left_on="token_id", right_on="tk", how="left").drop(columns=["tk"])

        sm = a[a["tp"].isin(("SPLIT", "MERGE")) & (a["cid"] != "")]
        if not sm.empty:
            sm_g = sm.groupby("cid", as_index=False).agg(split_merge_cnt=("tp", "count"))
            df = df.drop(columns=["split_merge_cnt"]).merge(sm_g, left_on="condition_id", right_on="cid", how="left").drop(columns=["cid"])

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
    df["true_cost"] = np.where(np.maximum(df["act_buy"], pos_c) > 0.05, np.maximum(df["act_buy"], pos_c), np.where(ts_c > 0.05, ts_c, imp_c))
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

    # Fix Polymarket v2: unburned total losses appear as REDEEMABLE_LOST
    df["real_win"] = np.where(df["status"] == "REDEEMABLE_LOST", False, df["total_pnl"] > 0)
    df["has_act_match"] = (df["buy_cnt"] + df["sell_cnt"]) > 0
    df["is_hold_expiry"] = (df["status"] != "OPEN") & (df["sell_cnt"] == 0) & (sells_complete | df["has_act_match"])
    df["event_cluster_id"] = np.where(
        df["event_id"] != "",
        "ev:" + df["event_id"],
        np.where(df["event_slug"] != "", "slug:" + df["event_slug"], "cid:" + df["condition_id"]),
    )

    sig = df[(df["condition_id"] != "") & (df["true_cost"] >= 10.0)]
    hedged_cids = set(sig.groupby("condition_id")["outcome"].nunique().loc[lambda s: s >= 2].index)
    df["is_hedged"] = df["condition_id"].isin(hedged_cids) | (df["split_merge_cnt"] > 0)
    return df


# ======================== CLOB PROBE & FEE-ADJUSTED LOG-G ========================
def analyze_clob_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    pre_d, d1m, d5m, clv = [], [], [], []
    for s in samples:
        ep, ets = sf(s.get("entry_price")), int(sf(s.get("entry_ts")))
        pts = sorted([(int(sf(h.get("t"))), sf(h.get("p"))) for h in (s.get("history") or []) if h.get("t") is not None])
        if not (0.03 <= ep <= 0.97) or ets <= 0 or len(pts) < 3:
            continue
        p_pre = next((p for t, p in reversed(pts) if t <= ets), None)
        p1 = next((p for t, p in pts if t >= ets + 60), None)
        p5 = next((p for t, p in pts if t >= ets + 300), None)
        if p1 is None:
            continue
        nt = [(t, p) for t, p in pts if t >= ets + 60 and 0.03 <= p <= 0.97]
        p_ref = (
            next((p for t, p in nt if t >= ets + 3600), None)
            if (len(nt) >= 2 and nt[len(nt) // 2][0] >= ets + 3600)
            else (nt[len(nt) // 2][1] if len(nt) >= 2 else None)
        )
        d1m.append((p1 - ep) * 100.0)
        if p_pre is not None:
            pre_d.append((ep - p_pre) * 100.0)
        if p5 is not None:
            d5m.append((p5 - ep) * 100.0)
        if p_ref is not None:
            clv.append((p_ref - p1) * 100.0)

    n = len(d1m)
    med1 = round(float(np.median(d1m)), 2) if n else None
    med5 = round(float(np.median(d5m)), 2) if d5m else None
    med_clv = round(float(np.median(clv)), 2) if clv else None
    mk = round(sum(x < -0.5 for x in pre_d) / len(pre_d) * 100.0, 1) if pre_d else None
    sn = round(sum(x > 2.0 for x in d1m) / n * 100.0, 1) if n else None

    if n < 3 or med1 is None:
        cls = "INSUFFICIENT"
    elif med1 > 2.0 or (sn or 0.0) >= 45.0:
        cls = "LATENCY_SNIPER"
    elif (mk or 0.0) >= 55.0:
        cls = "PASSIVE_MAKER"
    elif med1 <= 1.0 and (med_clv is None or med_clv >= 0.0):
        cls = "SLOW_ALPHA"
    else:
        cls = "MODERATE_LAG"

    return {
        "n_samples": n,
        "med_drift_1m_c": med1,
        "med_drift_5m_c": med5,
        "med_clv_60s_c": med_clv,
        "maker_ratio_pct": mk,
        "sniper_pct": sn,
        "execution_class": cls,
    }


def probe_clob(
    raw_act: list[dict[str, Any]],
    stats: dict[str, int],
    lock: threading.Lock,
    max_samples: int = 12,
) -> dict[str, Any]:
    now_t = time.time()
    buys: list[tuple[int, str, float]] = []
    for a in raw_act:
        if str(a.get("type") or "TRADE").upper() != "TRADE" or str(a.get("side") or "").upper() != "BUY":
            continue
        ep = sf(a.get("price"))
        ts = to_epoch(a.get("timestamp") or a.get("created_at"))
        tk = str(a.get("token_id") or a.get("asset") or a.get("asset_id") or "").strip()
        if tk and (0.03 <= ep <= 0.97) and ts is not None and ts <= now_t - 360:
            buys.append((int(ts), tk, ep))

    buys.sort(reverse=True)
    seen: set[str] = set()
    picked = []
    for ts, tk, ep in buys:
        if tk not in seen:
            seen.add(tk)
            picked.append((ts, tk, ep))
        if len(picked) >= max_samples:
            break

    if not picked:
        return analyze_clob_samples([])

    def _one(b: tuple[int, str, float]) -> dict[str, Any]:
        ts, tk, ep = b
        pay = fetch_json(
            CLOB_HIST_URL,
            {"market": tk, "startTs": ts - 300, "endTs": ts + 7200, "fidelity": 1},
            stats=stats,
            lock=lock,
            attempts=2,
        )
        return {"entry_ts": ts, "entry_price": ep, "history": (pay.get("history") if isinstance(pay, dict) else []) or []}

    with ThreadPoolExecutor(max_workers=4) as ex:
        return analyze_clob_samples(list(ex.map(_one, picked)))


def calc_fee_adjusted_log_g(
    settled: pd.DataFrame,
    cat_code: str,
    clob_probe: dict[str, Any] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Tính Shrunk LogG (+60s + Phí Taker Polymarket r*p*(1-p)) & Walk-Forward 3 lát 30 ngày."""
    sub = settled[settled["true_cost"] > 0.05]
    if sub.empty:
        return {"shrunk_log_g_pct": 0.0, "shrunk_log_g_lcb_pct": -5.0, "wf_label": "0/0", "n_events": 0, "delay_c": 1.0}

    pr = clob_probe or {}
    cn, d1m, mk = int(pr.get("n_samples") or 0), pr.get("med_drift_1m_c"), pr.get("maker_ratio_pct")
    if cn >= 3 and d1m is not None:
        delay_c = round(min(10.0, max(0.0, float(d1m))) + (1.5 if (mk or 0.0) >= 55.0 else (0.5 if (mk or 0.0) >= 40.0 else 0.0)), 2)
    else:
        delay_c = 1.0

    fee_rate = CATEGORY_TAKER_FEE_RATE.get(cat_code, 0.02)
    c = sub["true_cost"].to_numpy("float64")
    pnl = sub["total_pnl"].to_numpy("float64")
    p = sub["avg_price"].clip(0.02, 0.98).to_numpy("float64")

    # Giá hiệu dụng cho người copy = p + delay + phí Taker r * p_d * (1 - p_d)
    p_d = np.minimum(0.99, p + max(0.0, delay_c) / 100.0)
    p_eff = np.minimum(0.995, p_d + fee_rate * p_d * (1.0 - p_d))
    pnl_adj = np.maximum(0.0, c + pnl) * (p / p_eff) - c

    ep = (
        pd.DataFrame(
            {
                "ev": sub["event_cluster_id"].to_numpy(),
                "c": c,
                "pa": pnl_adj,
                "ts": sub["last_ts"].fillna(sub["first_ts"]).to_numpy("float64"),
            }
        )
        .groupby("ev", sort=False)
        .agg(ev_cost=("c", "sum"), ev_pnl_adj=("pa", "sum"), ev_ts=("ts", "max"))
        .reset_index()
    )
    if len(ep) >= 10:
        kept = ep[ep["ev_cost"] >= min(5.0, max(1.0, 0.05 * float(ep["ev_cost"].median())))]
        if not kept.empty:
            ep = kept.reset_index(drop=True)

    ep["ev_roi_adj"] = (ep["ev_pnl_adj"] / ep["ev_cost"]).clip(-1.0, 8.0)
    n_ev = len(ep)
    g_adj = np.log(np.clip(1.0 + 0.05 * ep["ev_roi_adj"].to_numpy("float64"), 0.01, None))
    w_eb = n_ev / (n_ev + 20.0)
    shrunk_g = float(w_eb * g_adj.mean() * 100.0)
    se = float(np.std(g_adj, ddof=1) / math.sqrt(n_ev) * 100.0) if n_ev >= 2 else 5.0
    shrunk_lcb = shrunk_g - 1.28 * w_eb * se

    ref_now = time.time() if now_ts is None else now_ts
    ets = ep["ev_ts"].to_numpy("float64")
    wf_pos, wf_tot = 0, 0
    for lo, hi in ((90, 60), (60, 30), (30, -1)):
        m = np.isfinite(ets) & (ets >= ref_now - lo * 86400.0) & (ets < ref_now - hi * 86400.0)
        if int(m.sum()) >= 3:
            wf_tot += 1
            wf_pos += int(g_adj[m].mean() > 0)

    return {
        "shrunk_log_g_pct": round(shrunk_g, 3),
        "shrunk_log_g_lcb_pct": round(shrunk_lcb, 3),
        "wf_label": f"{wf_pos}/{wf_tot}",
        "n_events": n_ev,
        "delay_c": delay_c,
    }


# ======================== 4 PILLARS EVALUATOR (v8.3 CORE + EVENT-Z) ========================
def evaluate_4_pillars(
    pos_df: pd.DataFrame,
    cfg: dict[str, Any],
    cat_code: str,
    z_min_dyn: float,
    evt_max_z: float,
    clob_probe: dict[str, Any] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    settled = pos_df[pos_df["status"] != "OPEN"].copy() if not pos_df.empty else pd.DataFrame()
    open_df = pos_df[pos_df["status"] == "OPEN"].copy() if not pos_df.empty else pd.DataFrame()
    if settled.empty:
        return {
            "gates": 0,
            "verdict": "❌ KHÔNG CÓ KÈO ĐÓNG",
            "maturity": "🌱 Rising (?T)",
            "flags": "Chưa có vị thế đã đóng",
            "z_score": 0.0,
            "deflated_z": -evt_max_z,
        }

    ref_now = time.time() if now_ts is None else now_ts
    min_size_req = float(cfg["min_med_pos_weather"] if cat_code == "WEATHER" else cfg["min_med_pos_other"])

    # Lưới 1: Median Size 30d + Hold Hours + Live Cap%
    recent_30d = settled[settled["last_ts"].notna() & (settled["last_ts"] >= ref_now - 30 * 86400.0)]
    if len(recent_30d) >= 10:
        med_pos, size_scope = float(recent_30d["true_cost"].median()), "30d"
    else:
        med_pos, size_scope = float(settled["true_cost"].median()), "all"

    matched = settled[settled["has_act_match"]]
    n_matched = len(matched)
    valid_hold = matched["hold_hours"].dropna() if len(matched["hold_hours"].dropna()) >= 5 else settled["hold_hours"].dropna()
    med_hold = float(valid_hold.median()) if len(valid_hold) >= 5 else np.nan
    hp = settled[settled["hold_hours"].notna()]
    live_cap_pct = (
        float(hp.loc[hp["hold_hours"] < cfg["live_cutoff_hours"], "true_cost"].sum())
        / max(float(hp["true_cost"].sum()), 1.0)
        * 100.0
        if len(valid_hold) >= 5
        else 0.0
    )

    f1: list[str] = []
    if med_pos < min_size_req:
        f1.append(f"Size({size_scope}) ${med_pos:.0f}<${min_size_req:.0f}")
    if n_matched < cfg["min_act_matched"]:
        f1.append(f"ActMatch {n_matched}<{cfg['min_act_matched']}")
    if not np.isnan(med_hold) and med_hold < cfg["min_hold_hours"]:
        f1.append(f"Hold {med_hold:.1f}h<{cfg['min_hold_hours']}h")
    if live_cap_pct > cfg["max_live_cap_pct"]:
        f1.append(f"Live {live_cap_pct:.0f}%>{cfg['max_live_cap_pct']:.0f}%")
    g1_ok = len(f1) == 0

    # Lưới 2: Giữ ĐỒNG THỜI Zero-Sell% VÀ REDEEM PnL%
    zero_sell_pct = float((matched["sell_cnt"] == 0).mean() * 100.0) if n_matched > 0 else 0.0
    matched_pos_pnl = float(matched.loc[matched["total_pnl"] > 0, "total_pnl"].sum())
    hold_pos_pnl = float(matched.loc[matched["is_hold_expiry"] & (matched["total_pnl"] > 0), "total_pnl"].sum())
    redeem_pnl_pct = (hold_pos_pnl / matched_pos_pnl * 100.0) if matched_pos_pnl > 0 else 0.0

    f2: list[str] = []
    if zero_sell_pct < cfg["min_zero_sell_pct"]:
        f2.append(f"ZeroSell {zero_sell_pct:.0f}%<{cfg['min_zero_sell_pct']:.0f}%")
    if redeem_pnl_pct < cfg["min_hold_redeem"]:
        f2.append(f"REDEEM {redeem_pnl_pct:.0f}%<{cfg['min_hold_redeem']:.0f}%")
    g2_ok = len(f2) == 0

    # Lưới 3: ROI, Capital Edge & Event-Cluster Z-score động theo N
    tot_cost = float(settled["true_cost"].sum())
    tot_pnl = float(settled["total_pnl"].sum())
    roi_pct = (tot_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0

    p_clip = settled["avg_price"].clip(0.02, 0.98)
    w_entry = float((p_clip * settled["true_cost"]).sum() / max(tot_cost, 1.0)) * 100.0
    w_wr = float((settled["real_win"].astype(float) * settled["true_cost"]).sum() / max(tot_cost, 1.0)) * 100.0
    cap_edge = w_wr - w_entry

    settled["_std_row"] = settled["true_cost"].clip(lower=0.0) * np.sqrt((1.0 - p_clip) / p_clip)
    grp_ev = settled.groupby("event_cluster_id", dropna=False).agg(pnl=("total_pnl", "sum"), std=("_std_row", "sum"))
    denom = float(np.sqrt((grp_ev["std"] ** 2).sum()))
    z_score = (tot_pnl / denom) if denom > 0 else 0.0
    deflated_z = z_score - evt_max_z

    f3: list[str] = []
    if roi_pct < cfg["min_true_roi"]:
        f3.append(f"ROI {roi_pct:+.1f}%<{cfg['min_true_roi']:.1f}%")
    if cap_edge < cfg["min_cap_edge"]:
        f3.append(f"Edge {cap_edge:+.1f}%<+{cfg['min_cap_edge']:.1f}%")
    if z_score < z_min_dyn:
        f3.append(f"EvZ {z_score:.2f}<{z_min_dyn:.2f}")
    g3_ok = len(f3) == 0

    # Lưới 4: Dải 20-80%, chặn >=85¢, Hedge, exTop5, OPEN Baghold
    core_pct = float(settled.loc[(settled["avg_price"] >= 0.20) & (settled["avg_price"] <= 0.80), "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
    high_fav_pct = float(settled.loc[settled["avg_price"] >= 0.85, "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
    hedged_pct = float(settled.loc[settled["is_hedged"], "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
    ex_top5 = tot_pnl - float(settled.nlargest(5, "total_pnl")["total_pnl"].sum())
    open_pnl = float(open_df["total_pnl"].sum()) if not open_df.empty else 0.0
    open_baghold = cfg["require_open_net_positive"] and (open_pnl < -0.35 * max(tot_pnl, 1.0))

    f4: list[str] = []
    if w_entry > cfg["max_w_entry"]:
        f4.append(f"WEntry {w_entry:.0f}¢>{cfg['max_w_entry']:.0f}¢")
    if core_pct < cfg["min_core_band"]:
        f4.append(f"Core20-80 {core_pct:.0f}%<{cfg['min_core_band']:.0f}%")
    if high_fav_pct > cfg["max_high_fav"]:
        f4.append(f"≥85¢ {high_fav_pct:.0f}%>{cfg['max_high_fav']:.0f}%")
    if hedged_pct > cfg["max_hedged_pct"]:
        f4.append(f"Hedge {hedged_pct:.0f}%>{cfg['max_hedged_pct']:.0f}%")
    if cfg["require_ex_top5"] and ex_top5 <= 0:
        f4.append(f"exTop5 ${ex_top5:+,.0f}≤0")
    if open_baghold:
        f4.append(f"Gồng lỗ OPEN ${open_pnl:+,.0f}")
    g4_ok = len(f4) == 0

    ts_valid = settled["last_ts"].dropna()
    if len(ts_valid) >= 10:
        months = pd.to_datetime(ts_valid, unit="s", utc=True).dt.strftime("%Y-%m")
        m_pnl = settled.loc[ts_valid.index].groupby(months)["total_pnl"].sum()
        n_months, pos_months = len(m_pnl), int((m_pnl > 0).sum())
        if n_months >= 3 and pos_months >= 3:
            maturity = f"🏆 Mature ({pos_months}/{n_months}T)"
        elif n_months >= 2 and pos_months >= 2:
            maturity = f"🌿 Growing ({pos_months}/{n_months}T)"
        else:
            maturity = f"🌱 Rising ({pos_months}/{n_months}T)"
    else:
        maturity = "🌱 Rising (?T)"

    # CLOB Probe & Fee-Adjusted LogG (chỉ cảnh báo/hạ cấp khi đủ mẫu >= 5 và cực đoan)
    pr = clob_probe or {}
    clob_n = int(pr.get("n_samples") or 0)
    d1m = pr.get("med_drift_1m_c")
    clv = pr.get("med_clv_60s_c")
    mk = pr.get("maker_ratio_pct")
    ec = str(pr.get("execution_class") or "INSUFFICIENT")

    sniper_kill = clob_n >= int(cfg["min_clob_kill_samples"]) and (
        (d1m is not None and float(d1m) > float(cfg["max_clob_drift_c"])) or ec == "LATENCY_SNIPER"
    )
    lg_info = calc_fee_adjusted_log_g(settled, cat_code, clob_probe=clob_probe, now_ts=ref_now)

    gates = int(g1_ok) + int(g2_ok) + int(g3_ok) + int(g4_ok)
    all_flags = f1 + f2 + f3 + f4 + ([f"🔴 Sniper +1m {d1m:+.1f}¢"] if sniper_kill else [])

    if sniper_kill:
        verdict = "🔴 SNIPER (CẢNH BÁO)"
    elif gates == 4:
        verdict = "🟢 ĐẠT CHUẨN 4/4"
    elif gates == 3:
        verdict = "🟡 SÁT CHUẨN 3/4"
    else:
        verdict = f"⚪ RỚT ({gates}/4)"

    hold_str = f"{med_hold:.1f}h" if not np.isnan(med_hold) else "—"
    return {
        "gates": gates,
        "sniper_kill": sniper_kill,
        "verdict": verdict,
        "maturity": maturity,
        "med_pos": round(med_pos, 1),
        "n_settled": len(settled),
        "n_events": lg_info["n_events"],
        "hold_redeem": f"{hold_str} • ZS {zero_sell_pct:.0f}% • RD {redeem_pnl_pct:.0f}%",
        "pnl_disp": f"${tot_pnl:+,.0f} ({roi_pct:+.1f}%)",
        "edge_z": f"{cap_edge:+.1f}% | Z={z_score:.2f} (Δ{deflated_z:+.2f})",
        "z_score": round(z_score, 3),
        "deflated_z": round(deflated_z, 3),
        "shrunk_log_g_pct": lg_info["shrunk_log_g_pct"],
        "shrunk_log_g_lcb_pct": lg_info["shrunk_log_g_lcb_pct"],
        "wf_label": lg_info["wf_label"],
        "clob_n": clob_n,
        "clob_drift_1m_c": d1m,
        "clob_clv_60s_c": clv,
        "maker_ratio_pct": mk,
        "execution_class": ec,
        "flags": " • ".join(all_flags) if all_flags else "Pass 4/4",
    }


# ======================== 3-TIER FAIL-FAST PIPELINE ========================
def _pull_pos(
    wallet: str,
    st_name: str,
    max_pages: int,
    stop_ts: float | None,
    start_cursor: str | None,
    stats: dict[str, int],
    lock: threading.Lock,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    p: dict[str, Any] = {"user": wallet, "status": st_name, "limit": 500}
    if st_name == "CLOSED":
        p.update({"sort_by": "TIMESTAMP", "sort_direction": "DESC"})
    rows, more, nxt = fetch_v2_cursor(
        POSITIONS_URL,
        p,
        max_pages=max_pages,
        stop_ts=stop_ts if st_name == "CLOSED" else None,
        start_cursor=start_cursor,
        stats=stats,
        lock=lock,
    )
    return [{**x, "_q": st_name} for x in rows], more, nxt


def _worker_tier1(wallet: str, stats: dict[str, int], lock: threading.Lock) -> tuple[str, list[dict[str, Any]]]:
    acts, _, _ = fetch_v2_cursor(ACTIVITY_URL, {"user": wallet, "limit": 100}, max_pages=1, stats=stats, lock=lock)
    return wallet, acts


def _worker_tier2(
    wallet: str,
    stop_ts: float | None,
    stats: dict[str, int],
    lock: threading.Lock,
) -> tuple[str, dict[str, Any]]:
    snap: dict[str, Any] = {}
    for st_name in SETTLED_STATUSES:
        rows, more, nxt = _pull_pos(wallet, st_name, 1, stop_ts, None, stats, lock)
        snap[st_name] = {"rows": rows, "has_more": more, "next_cursor": nxt}
    return wallet, snap


def _worker_tier3(
    wallet: str,
    snap: dict[str, Any],
    max_act_pages: int,
    max_markets: int,
    stop_ts: float | None,
    stats: dict[str, int],
    lock: threading.Lock,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], bool, bool]:
    max_extra_pages = max(1, math.ceil(max_markets / 500) - 1)
    settled_pos: list[dict[str, Any]] = []
    pos_truncated = False

    for st_name in SETTLED_STATUSES:
        st_snap = snap.get(st_name, {})
        base_rows = list(st_snap.get("rows", []))
        if st_snap.get("has_more") and st_snap.get("next_cursor"):
            more_rows, still_more, _ = _pull_pos(
                wallet, st_name, max_extra_pages, stop_ts, st_snap["next_cursor"], stats, lock
            )
            settled_pos.extend(base_rows + more_rows)
            if still_more:
                pos_truncated = True
        else:
            settled_pos.extend(base_rows)

    open_pos, _, _ = _pull_pos(wallet, "OPEN", 3, None, None, stats, lock)
    act_start = int(stop_ts) if stop_ts else None
    sells, sells_tr, _ = fetch_v2_cursor(
        ACTIVITY_URL,
        {"user": wallet, "type": "TRADE", "side": "SELL", "limit": 500, "start": act_start},
        max_pages=max_act_pages,
        stop_ts=stop_ts,
        ts_keys=("timestamp", "created_at"),
        stats=stats,
        lock=lock,
    )
    buys, _, _ = fetch_v2_cursor(
        ACTIVITY_URL,
        {"user": wallet, "type": "TRADE", "side": "BUY", "limit": 500, "start": act_start},
        max_pages=max_act_pages,
        stop_ts=stop_ts,
        ts_keys=("timestamp", "created_at"),
        stats=stats,
        lock=lock,
    )
    return wallet, settled_pos + open_pos, sells + buys, pos_truncated, (not sells_tr)


def run_finder_v9(
    cat_code: str,
    rng_code: str,
    order_by: str,
    top_n: int,
    include_vol_merge: bool,
    cfg: dict[str, Any],
    window_days: int,
    workers: int,
    cache: DiskCache,
    progress_cb: Callable[[float, str], None],
) -> dict[str, Any]:
    t0, now_ts = time.perf_counter(), time.time()
    stop_ts = (now_ts - window_days * 86400.0) if window_days > 0 else None
    stats, lock = {"429": 0}, threading.Lock()
    win_tag = f"w{window_days}"

    # ---- BƯỚC 1: LEADERBOARD ----
    progress_cb(0.05, f"⏳ Bước 1: Kéo Top {top_n} Leaderboard ({cat_code} • {rng_code})...")
    df_lb, lb_err = step1_fetch_leaderboard(
        cat_code, rng_code, order_by, top_n, include_vol_merge, float(cfg["min_net_pnl"]), workers, stats, lock
    )
    if df_lb.empty:
        return {"error": f"Không kéo được Leaderboard từ Data API v2 ({lb_err})."}

    total_lb = len(df_lb)
    z_min_dyn, evt_max_z = calc_dynamic_z_min(total_lb, strict=bool(cfg["z_strict"]))

    skipped: list[dict[str, Any]] = []
    s1_pass: list[dict[str, Any]] = []
    for row in df_lb.to_dict("records"):
        if row["pnl_usdc"] < cfg["min_net_pnl"]:
            skipped.append({**row, "gate": "Bước 1: Bề mặt", "reason": f"PnL ${row['pnl_usdc']:,.0f} < ${cfg['min_net_pnl']:,.0f}"})
        elif row["pnl_to_ui_vol_pct"] < cfg["min_pv_pct"]:
            skipped.append({**row, "gate": "Bước 1: Bề mặt", "reason": f"P/V {row['pnl_to_ui_vol_pct']:.1f}% < {cfg['min_pv_pct']:.1f}%"})
        else:
            s1_pass.append(row)
    s1_pass = s1_pass[:top_n]
    drop_s1 = len(skipped)
    cache_writes: list[tuple[str, Any]] = []

    # ---- TẦNG 1 (FAIL-FAST): ĐỘ TƯƠI & DIỆT SỚM BÁN NON ----
    t1_map: dict[str, list[dict[str, Any]]] = {}
    t1_todo: list[str] = []
    for r in s1_pass:
        c_val = cache.get(f"v9_t1:{r['wallet']}")
        if c_val is not None:
            t1_map[r["wallet"]] = c_val
        else:
            t1_todo.append(r["wallet"])

    if t1_todo:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_tier1, w, stats, lock) for w in t1_todo]
            for fut in as_completed(futs):
                w, acts = fut.result()
                t1_map[w] = acts
                if acts:
                    cache_writes.append((f"v9_t1:{w}", acts))
                done += 1
                if done % 4 == 0 or done == len(t1_todo):
                    progress_cb(0.15 + 0.22 * (done / len(t1_todo)), f"⚡ Tầng 1 (Fail-Fast): Sàng độ tươi {done}/{len(t1_todo)} • 429s: {stats['429']}")

    t1_pass: list[dict[str, Any]] = []
    quick_zs_floor = max(35.0, float(cfg["min_zero_sell_pct"]) - 20.0)
    for row in s1_pass:
        acts = t1_map.get(row["wallet"], [])
        valid_ts = [t for a in acts if (t := to_epoch(a.get("timestamp") or a.get("created_at"))) is not None]
        if not valid_ts:
            skipped.append({**row, "gate": "Tầng 1: Ngừng hoạt động", "reason": "Không có Activity gần đây"})
            continue
        days_inactive = max(0.0, (now_ts - max(valid_ts)) / 86400.0)
        if days_inactive > cfg["max_inactive_days"]:
            skipped.append({**row, "gate": "Tầng 1: Độ tươi", "reason": f"Ngừng đánh {days_inactive:.1f}d > {cfg['max_inactive_days']:.0f}d"})
            continue
        cid_sells: dict[str, int] = {}
        for a in acts:
            cid = str(a.get("condition_id") or "").strip()
            if not cid:
                continue
            cid_sells.setdefault(cid, 0)
            if str(a.get("type") or "TRADE").upper() == "TRADE" and str(a.get("side") or "").upper() == "SELL":
                cid_sells[cid] += 1
        if len(cid_sells) >= 10:
            q_zs = sum(1 for v in cid_sells.values() if v == 0) / len(cid_sells) * 100.0
            if q_zs < quick_zs_floor:
                skipped.append({**row, "gate": "Tầng 1: Bán sớm", "reason": f"Quick Zero-Sell {q_zs:.0f}% < {quick_zs_floor:.0f}%"})
                continue
        t1_pass.append(row)
    drop_t1 = len(s1_pass) - len(t1_pass)

    # ---- TẦNG 2 (FAIL-FAST): SNAPSHOT 4 TRẠNG THÁI + NEXT_CURSOR ----
    t2_snaps: dict[str, dict[str, Any]] = {}
    t2_todo: list[str] = []
    for r in t1_pass:
        c_val = cache.get(f"v9_t2:{win_tag}:{r['wallet']}")
        if c_val is not None:
            t2_snaps[r["wallet"]] = c_val
        else:
            t2_todo.append(r["wallet"])

    if t2_todo:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_tier2, w, stop_ts, stats, lock) for w in t2_todo]
            for fut in as_completed(futs):
                w, snap = fut.result()
                t2_snaps[w] = snap
                cache_writes.append((f"v9_t2:{win_tag}:{w}", snap))
                done += 1
                if done % 3 == 0 or done == len(t2_todo):
                    progress_cb(0.40 + 0.22 * (done / len(t2_todo)), f"⚡ Tầng 2 (Fail-Fast): Soi sổ lệnh {done}/{len(t2_todo)} • 429s: {stats['429']}")

    t2_pass: list[dict[str, Any]] = []
    for row in t1_pass:
        snap = t2_snaps.get(row["wallet"], {})
        all_rows = [x for st_n in SETTLED_STATUSES for x in snap.get(st_n, {}).get("rows", [])]
        any_more = any(snap.get(st_n, {}).get("has_more", False) for st_n in SETTLED_STATUSES)
        if not any_more and len(all_rows) < cfg["min_markets"]:
            skipped.append({**row, "gate": "Tầng 2: Cỡ mẫu", "reason": f"Chỉ có {len(all_rows)} < {cfg['min_markets']} kèo đóng"})
            continue
        if not any_more:
            quick_pnl = sum(sf(p.get("realized_pnl")) + sf(p.get("unrealized_pnl")) for p in all_rows)
            if quick_pnl <= 0:
                skipped.append({**row, "gate": "Tầng 2: Âm ROI", "reason": f"Net PnL sổ cái ${quick_pnl:+,.0f} ≤ 0"})
                continue
        t2_pass.append(row)
    drop_t2 = len(t1_pass) - len(t2_pass)

    # ---- TẦNG 3: DEEP AUDIT (KÉO NỐI TIẾP START_CURSOR) ----
    t3_data: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], bool, bool]] = {}
    t3_todo: list[str] = []
    for r in t2_pass:
        c_val = cache.get(f"v9_t3:{win_tag}:{r['wallet']}")
        if c_val is not None:
            t3_data[r["wallet"]] = (c_val["pos"], c_val["act"], bool(c_val.get("truncated", False)), bool(c_val.get("sells_complete", True)))
        else:
            t3_todo.append(r["wallet"])

    if t3_todo:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_worker_tier3, w, t2_snaps[w], int(cfg["max_act_pages"]), int(cfg["max_markets"]), stop_ts, stats, lock)
                for w in t3_todo
            ]
            for fut in as_completed(futs):
                w, full_pos, full_act, is_tr, sells_ok = fut.result()
                t3_data[w] = (full_pos, full_act, is_tr, sells_ok)
                if full_pos:
                    cache_writes.append((f"v9_t3:{win_tag}:{w}", {"pos": full_pos, "act": full_act, "truncated": is_tr, "sells_complete": sells_ok}))
                done += 1
                if done % 2 == 0 or done == len(t3_todo):
                    progress_cb(0.64 + 0.24 * (done / len(t3_todo)), f"🔬 Tầng 3 (Kiểm toán 4 Lưới): Tải sâu {done}/{len(t3_todo)} • 429s: {stats['429']}")

    # Đánh giá 4 Lưới trước, chỉ chạy CLOB Probe cho ví đạt >= 3/4 Lưới
    pre_cands: list[tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]] = []
    for row in t2_pass:
        w = row["wallet"]
        full_pos, full_act, is_tr, sells_ok = t3_data.get(w, ([], [], False, True))
        settled_cnt = sum(1 for p in full_pos if str(p.get("status") or p.get("_q") or "").upper() != "OPEN")
        if is_tr or settled_cnt > int(cfg["max_markets"]):
            skipped.append({**row, "gate": "Tầng 3: Chặn Bot / Cắt cụt", "reason": f"Vượt trần > {int(cfg['max_markets']):,} kèo đóng"})
            continue

        ledger = build_ledger(full_pos, full_act, sells_complete=sells_ok, window_days=window_days, now_ts=now_ts)
        ev0 = evaluate_4_pillars(ledger, cfg, cat_code, z_min_dyn, evt_max_z, clob_probe=None, now_ts=now_ts)
        if ev0["gates"] >= 3:
            pre_cands.append((row, ledger, full_act))
        else:
            skipped.append({**row, "gate": f"Tầng 3 ({ev0['gates']}/4)", "reason": ev0["flags"]})

    # ---- BƯỚC 3B: CLOB PROBE (CHỈ CHO NHÓM ĐẠT 3/4 - 4/4) ----
    clob_map: dict[str, dict[str, Any]] = {}
    clob_todo: list[tuple[str, list[dict[str, Any]]]] = []
    for row, _, full_act in pre_cands:
        w = row["wallet"]
        c_val = cache.get(f"v9_clob:{w}")
        if c_val is not None:
            clob_map[w] = c_val
        else:
            clob_todo.append((w, full_act))

    if clob_todo:
        done = 0
        progress_cb(0.90, f"📡 Bước 3B: Đo CLOB +1m/CLV cho {len(clob_todo)} ứng viên tinh lọc...")
        with ThreadPoolExecutor(max_workers=min(8, len(clob_todo))) as ex:
            futs = {ex.submit(probe_clob, act, stats, lock, 12): w for w, act in clob_todo}
            for fut in as_completed(futs):
                w = futs[fut]
                pr = fut.result()
                clob_map[w] = pr
                cache_writes.append((f"v9_clob:{w}", pr))
                done += 1
                progress_cb(0.90 + 0.08 * (done / len(clob_todo)), f"📡 CLOB Probe: {done}/{len(clob_todo)} ví...")

    if cache_writes:
        cache.set_many(cache_writes)

    candidates: list[dict[str, Any]] = []
    for row, ledger, _ in pre_cands:
        w = row["wallet"]
        ev = evaluate_4_pillars(ledger, cfg, cat_code, z_min_dyn, evt_max_z, clob_probe=clob_map.get(w), now_ts=now_ts)
        candidates.append(
            {
                "rank": row["rank"],
                "verdict": ev["verdict"],
                "maturity": ev["maturity"],
                "user_name": row["user_name"],
                "wallet": w,
                "med_pos": ev["med_pos"],
                "n_settled": ev["n_settled"],
                "n_events": ev["n_events"],
                "hold_redeem": ev["hold_redeem"],
                "pnl_disp": ev["pnl_disp"],
                "edge_z": ev["edge_z"],
                "shrunk_log_g_pct": ev["shrunk_log_g_pct"],
                "wf_label": ev["wf_label"],
                "clob_drift_1m_c": ev["clob_drift_1m_c"],
                "clob_clv_60s_c": ev["clob_clv_60s_c"],
                "maker_ratio_pct": ev["maker_ratio_pct"],
                "execution_class": ev["execution_class"],
                "profile_url": row["profile_url"],
                "flags": ev["flags"],
                "_gates": ev["gates"],
                "_sniper": ev["sniper_kill"],
                "_deflated_z": ev["deflated_z"],
                "_log_g_lcb": ev["shrunk_log_g_lcb_pct"],
            }
        )

    cand_df = pd.DataFrame(candidates)
    if not cand_df.empty:
        cand_df = cand_df.sort_values(
            ["_sniper", "_gates", "_deflated_z", "_log_g_lcb"],
            ascending=[True, False, False, False],
        ).reset_index(drop=True)

    return {
        "cand_df": cand_df,
        "skipped_df": pd.DataFrame(skipped),
        "meta": {
            "cat": cat_code,
            "fee_rate_pct": round(CATEGORY_TAKER_FEE_RATE.get(cat_code, 0.02) * 100.0, 1),
            "rng": rng_code,
            "window_days": window_days,
            "total_lb": total_lb,
            "drop_s1": drop_s1,
            "drop_t1": drop_t1,
            "drop_t2": drop_t2,
            "t3_audited": len(t2_pass),
            "clob_probed": len(pre_cands),
            "z_min_dyn": z_min_dyn,
            "evt_max_z": evt_max_z,
            "rate_429": stats["429"],
            "elapsed": round(time.perf_counter() - t0, 1),
            "scanned_at": datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y"),
        },
    }


# ======================== STREAMLIT UI ========================
def _metric(col: Any, lbl: str, val: Any, delta: Any = None, dc: str = "normal") -> None:
    col.metric(lbl, val, delta=delta, delta_color=dc, **({"border": True} if _HAS_BORDER else {}))


def main() -> None:
    cache_mgr = DiskCache()
    st.session_state.setdefault("scan_pack_v9", None)
    st.session_state.setdefault("bt_url", os.getenv("BACKTEST_APP_URL", ""))

    with st.sidebar:
        st.header(f"🔒 Finder v{VERSION} (Anti-Overfit)")
        preset_name = st.radio("Bộ luật khóa cứng:", options=list(STRATEGY_PRESETS.keys()), index=1)
        cfg = STRATEGY_PRESETS[preset_name]

        window_days = st.selectbox(
            "Cửa sổ dữ liệu",
            options=[180, 90, 365, 0],
            format_func=lambda d: "Toàn bộ lịch sử" if d == 0 else f"{d} ngày gần nhất",
            index=0,
            help="Giới hạn cửa sổ giúp tránh loại oan ví lâu năm vượt trần 5,000 kèo đóng.",
        )
        workers_in = st.slider("Số luồng song song", min_value=8, max_value=36, value=DEFAULT_WORKERS, step=4)
        st.session_state["bt_url"] = st.text_input(
            "🔗 URL App Backtest Extractor",
            value=st.session_state["bt_url"],
            placeholder="[https://polymarket-backtest.streamlit.app](https://polymarket-backtest.streamlit.app)",
        ).strip()

        st.divider()
        st.markdown(
            f"""
* **Bề mặt:** PnL ≥ `${cfg['min_net_pnl']:,.0f}` • P/V ≥ `{cfg['min_pv_pct']}%`
* **Tầng 1:** Nghỉ ≤ `{int(cfg['max_inactive_days'])}d` • Diệt bán non sớm
* **Chống Cắt Cụt:** Trần `{int(cfg['max_markets']):,}` kèo đóng • Đủ 4 trạng thái (`+MERGEABLE`)
* **Lưới 1 (Size 30d):** Weather ≥ `${cfg['min_med_pos_weather']:.0f}` • Khác ≥ `${cfg['min_med_pos_other']:.0f}` • Hold ≥ `{cfg['min_hold_hours']}h`
* **Lưới 2 (Hold):** Zero-Sell ≥ `{cfg['min_zero_sell_pct']:.0f}%` **VÀ** REDEEM ≥ `{cfg['min_hold_redeem']:.0f}%`
* **Lưới 3 (Edge):** ROI ≥ `{cfg['min_true_roi']}%` • Edge ≥ `+{cfg['min_cap_edge']}%` • **Event-Z động**
* **Lưới 4 (Rủi ro):** Dải 20–80% ≥ `{cfg['min_core_band']:.0f}%` • Chặn ≥85¢, Hedge, exTop5 ≤ 0
* **CLOB Probe (3/4+):** Cảnh báo Sniper khi `n ≥ {cfg['min_clob_kill_samples']}` & `+1m > {cfg['max_clob_drift_c']}¢`
            """
        )
        st.divider()
        cached_cnt = cache_mgr.count()
        st.caption(f"💾 SQLite Disk Cache (TTL 12h): **{cached_cnt:,}** bản ghi")
        if cached_cnt > 0 and st.button("🧹 Xóa SQLite Cache", use_container_width=True):
            cache_mgr.clear()
            st.toast("Đã dọn sạch SQLite Cache!")
            st.rerun()

    st.title(f"⚡ Polymarket Pro Wallet Finder v{VERSION} (Hybrid v8.3 + CLOB)")

    c1, c2, c3, c4, c5, c6 = st.columns([2.0, 1.3, 0.9, 1.0, 1.0, 1.4], vertical_alignment="bottom")
    cat_lbl = c1.selectbox("Category", options=list(CATEGORY_OPTIONS.keys()), index=0)
    rng_lbl = c2.selectbox("Range", options=list(RANGE_OPTIONS.keys()), index=0)
    order_by = c3.selectbox("Xếp hạng", options=["PNL", "VOL"], index=0)
    top_n = int(c4.number_input("Top N", min_value=20, max_value=1000, value=300, step=50))
    merge_vol = c5.checkbox("Gộp PNL+VOL", value=False)
    run_btn = c6.button("🚀 QUÉT NHANH", type="primary", use_container_width=True)

    cat_code_prev = CATEGORY_OPTIONS[cat_lbl]
    z_preview, em_preview = calc_dynamic_z_min(top_n, strict=bool(cfg["z_strict"]))
    fee_prev = CATEGORY_TAKER_FEE_RATE.get(cat_code_prev, 0.02) * 100.0
    st.caption(
        f"📐 **Chống Overfit (Top {top_n}):** E[max Z] = `{em_preview:.2f}` ➔ Sàn **Event-Z ≥ `{z_preview:.2f}`** • "
        f"Phí Taker mô phỏng cho `{cat_code_prev}`: **`{fee_prev:.0f}%·p·(1-p)`**"
    )

    if run_btn:
        cat_code, rng_code = CATEGORY_OPTIONS[cat_lbl], RANGE_OPTIONS[rng_lbl]
        with st.status(f"Đang quét Finder v{VERSION}...", expanded=True) as box:
            bar = st.progress(0.02, text="Khởi động bộ quét đa luồng Fail-Fast...")
            try:
                pack = run_finder_v9(
                    cat_code=cat_code,
                    rng_code=rng_code,
                    order_by=order_by,
                    top_n=top_n,
                    include_vol_merge=merge_vol,
                    cfg=cfg,
                    window_days=int(window_days),
                    workers=int(workers_in),
                    cache=cache_mgr,
                    progress_cb=lambda p, m: bar.progress(min(0.99, max(0.01, p)), text=m),
                )
                if "error" in pack:
                    box.update(label=f"❌ {pack['error']}", state="error")
                else:
                    bar.progress(1.0, text="Hoàn tất!")
                    box.update(
                        label=f"✅ Quét xong {pack['meta']['total_lb']} ví trong {pack['meta']['elapsed']}s",
                        state="complete",
                        expanded=False,
                    )
                    st.session_state["scan_pack_v9"] = pack
            except Exception as exc:
                box.update(label=f"❌ Lỗi thực thi: {exc}", state="error")

    pack = st.session_state.get("scan_pack_v9")
    if not pack:
        return

    cand_df: pd.DataFrame = pack["cand_df"]
    skipped_df: pd.DataFrame = pack["skipped_df"]
    m = pack["meta"]
    bt_url = st.session_state["bt_url"]

    pro_cnt = int(((cand_df["_gates"] == 4) & (~cand_df["_sniper"])).sum()) if not cand_df.empty else 0
    near_cnt = int(((cand_df["_gates"] == 3) & (~cand_df["_sniper"])).sum()) if not cand_df.empty else 0
    sniper_cnt = int(cand_df["_sniper"].sum()) if not cand_df.empty else 0

    m1, m2, m3, m4 = st.columns(4)
    _metric(m1, "🟢 Đạt Chuẩn 4/4", f"{pro_cnt} ví", f"Sát chuẩn 3/4: {near_cnt}", "off")
    _metric(m2, "🔴 Cảnh báo Sniper", f"{sniper_cnt} ví", f"CLOB Probed: {m['clob_probed']}", "inverse" if sniper_cnt else "off")
    _metric(m3, "📐 Sàn Event-Z", f"≥ {m['z_min_dyn']:.2f}", f"LB {m['total_lb']} • Fee {m['fee_rate_pct']:.0f}%", "off")
    _metric(m4, "⚡ Thời gian", f"{m['elapsed']}s", f"{m['scanned_at']} • 429s: {m['rate_429']}", "off")

    st.caption(
        f"**Phễu Fail-Fast ({m['window_days'] or 'All'}d):** LB `{m['total_lb']}` ➔ "
        f"Bề mặt `-{m['drop_s1']}` ➔ Tầng 1 `-{m['drop_t1']}` ➔ Tầng 2 `-{m['drop_t2']}` ➔ "
        f"Kiểm toán sâu Tầng 3 `{m['t3_audited']}` ➔ CLOB Probe `{m['clob_probed']}` ví"
    )

    st.subheader(f"🏆 Ứng Viên Copy-Trade ({len(cand_df)} ví đạt 3/4 – 4/4 • Xếp theo Deflated Event-Z)")
    if cand_df.empty:
        st.info("Không có ví nào đạt chuẩn 3/4 – 4/4 trong tập quét này.")
    else:
        @_FRAGMENT
        def _render_candidates() -> None:
            cls_map = {
                "SLOW_ALPHA": "🟢 Slow Alpha",
                "MODERATE_LAG": "🟡 Mod. Lag",
                "PASSIVE_MAKER": "🟠 Maker",
                "LATENCY_SNIPER": "🔴 Sniper",
            }
            bt_link = lambda w, n="": f"{bt_url.rstrip('/')}/?{urlencode({'wallet': w, 'autorun': '1', **({'name': n} if n else {})})}" if bt_url else ""

            disp = cand_df.copy()
            disp["exec_cls"] = disp["execution_class"].map(lambda x: cls_map.get(str(x), "⚪ N/A"))
            if bt_url:
                disp["audit_url"] = [bt_link(w, n) for w, n in zip(disp["wallet"], disp["user_name"])]

            cols = [
                "rank", "verdict", "maturity", "user_name", "med_pos", "n_events",
                "hold_redeem", "pnl_disp", "edge_z", "shrunk_log_g_pct", "wf_label",
                "clob_drift_1m_c", "clob_clv_60s_c", "maker_ratio_pct", "exec_cls", "wallet",
            ] + (["audit_url"] if bt_url else []) + ["profile_url"]

            cc = {
                "rank": st.column_config.NumberColumn("Hạng", format="#%d"),
                "verdict": st.column_config.TextColumn("Kết luận"),
                "maturity": st.column_config.TextColumn("Độ dày"),
                "user_name": st.column_config.TextColumn("Tên ví"),
                "med_pos": st.column_config.NumberColumn("Size 30d", format="$%,.0f"),
                "n_events": st.column_config.NumberColumn("Events", format="%d"),
                "hold_redeem": st.column_config.TextColumn("Hold • ZS • RD"),
                "pnl_disp": st.column_config.TextColumn("Net PnL (ROI)"),
                "edge_z": st.column_config.TextColumn("Edge | EventZ (Δ)"),
                "shrunk_log_g_pct": st.column_config.NumberColumn("LogG (+60s+Fee)", format="%+.3f%%"),
                "wf_label": st.column_config.TextColumn("WF 30d"),
                "clob_drift_1m_c": st.column_config.NumberColumn("CLOB +1m", format="%+.2f¢"),
                "clob_clv_60s_c": st.column_config.NumberColumn("CLV 60s", format="%+.2f¢"),
                "maker_ratio_pct": st.column_config.NumberColumn("Maker %", format="%.0f%%"),
                "exec_cls": st.column_config.TextColumn("Loại lệnh"),
                "wallet": st.column_config.TextColumn("Địa chỉ 0x"),
                "audit_url": st.column_config.LinkColumn("Backtest", display_text="Audit ↗"),
                "profile_url": st.column_config.LinkColumn("Profile", display_text="Mở ↗"),
            }
            ev = st.dataframe(
                disp[cols],
                use_container_width=True,
                hide_index=True,
                column_config=cc,
                on_select="rerun",
                selection_mode="single-row",
                key="cand_tbl_v9",
            )
            if sel := getattr(getattr(ev, "selection", None), "rows", []):
                r = disp.iloc[sel[0]]
                a1, a2, a3 = st.columns([2.2, 1.3, 1.0])
                a1.info(f"Đang chọn: **{r['user_name']}** (`{r['wallet']}`) — {r['flags']}")
                if bt_url:
                    a2.link_button("🧬 Mở Backtest Extractor ↗", bt_link(str(r["wallet"]), str(r["user_name"])), type="primary", use_container_width=True)
                a3.link_button("Profile ↗", str(r["profile_url"]), use_container_width=True)

        _render_candidates()

        if near_cnt > 0 or sniper_cnt > 0:
            sub_flags = cand_df[(cand_df["_gates"] == 3) | (cand_df["_sniper"])][["user_name", "verdict", "maturity", "wallet", "flags"]]
            with st.expander(f"🔍 Xem chi tiết lưới thiếu / cảnh báo Sniper ({len(sub_flags)} ví)", expanded=False):
                st.dataframe(sub_flags, use_container_width=True, hide_index=True)

    t1, t2 = st.tabs(["📥 Xuất JSON & Danh sách 0x", f"⚪ Ví bị loại ({len(skipped_df)})"])
    with t1:
        cands_out = cand_df.drop(columns=[c for c in cand_df.columns if c.startswith("_")], errors="ignore").to_dict("records") if not cand_df.empty else []
        js = json.dumps({"schema_version": "9.0", "meta": m, "candidates": cands_out}, ensure_ascii=False, separators=(",", ":"))
        wl = "\n".join(c["wallet"] for c in cands_out)
        d1, d2 = st.columns(2)
        d1.download_button("📥 Tải finder_v9.json", js.encode("utf-8"), "finder_v9.json", "application/json", use_container_width=True)
        d2.download_button("📋 Tải wallets.txt", (wl + "\n").encode("utf-8"), "wallets.txt", "text/plain", use_container_width=True, disabled=not cands_out)
        st.code(wl or "(trống)", language="text")
    with t2:
        if not skipped_df.empty:
            st.dataframe(
                skipped_df[["rank", "gate", "user_name", "wallet", "reason"]],
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
