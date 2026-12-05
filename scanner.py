"""Polymarket Pro Wallet Finder v9.2.1 — Cloud-Optimized OOP Architecture.

Thiết kế hướng đối tượng tối ưu cho Streamlit Community Cloud (quét mượt Top 1000 + Gộp bảng + 180d):
1. DiskCache            : SQLite WAL + Lock trong thư mục tạm (/tmp), nén zlib, tự dọn rác & giới hạn dung lượng.
2. PolymarketV2Client   : HTTP Keep-Alive đa luồng, Cursor-only Data API v2, cắt gọn JSON (slim) & phanh 429 đồng bộ.
3. LedgerBuilder        : Sổ cái chuẩn v2 (4 trạng thái + OPEN, dedup thuần token_id, bắt SPLIT/MERGE).
4. ClobTransferAnalyzer : Đo độ trễ +1m, CLV 60s, Maker % để cảnh báo Latency Sniper.
5. WalletEvaluator      : Chấm 4 Lưới độc lập (Event-Z động, Realized Edge, Hold bảo thủ) + Fee LogG.
6. WalletFinderEngine   : Phễu 3 Tầng Streaming theo lô (xả RAM & ghi cache ngay từng tầng, cắt sớm Bot >5.000 kèo).
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st

VERSION = "9.2.1"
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

CACHE_DB_PATH = os.path.join(tempfile.gettempdir(), "wallet_finder_v92_cache.sqlite")
CACHE_TTL_SEC = 12 * 3600
CACHE_MAX_ROWS = 6000
DEFAULT_WORKERS = 16
VN_TZ = timezone(timedelta(hours=7))
EVM_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+|```|</?[a-zA-Z_][a-zA-Z0-9_-]*[^>]*>")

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

# Phí Taker Polymarket chuẩn: fee = C * r * p * (1 - p) (Maker = 0%).
# Politics dùng mức bảo thủ Elections (5%); Crypto Hold >= 2.5h dùng mức 1% (trừ BTC 5m/15m).
CATEGORY_TAKER_FEE_RATE: dict[str, float] = {
    "WEATHER": 0.01,
    "ESPORTS": 0.05,
    "SPORTS": 0.05,
    "FINANCE": 0.05,
    "TECH": 0.05,
    "POLITICS": 0.05,
    "MENTIONS": 0.01,
    "ECONOMICS": 0.01,
    "CRYPTO": 0.01,
    "CULTURE": 0.01,
    "OVERALL": 0.05,
}

RANGE_OPTIONS: dict[str, str] = {
    "Gộp chéo (Month + All)": "CROSS_MA",
    "Monthly (30d)": "MONTH",
    "All Time": "ALL",
    "Weekly (7d)": "WEEK",
}

STRATEGY_PRESETS: dict[str, dict[str, Any]] = {
    "Chuẩn Copy-Trade (4/4)": {
        "min_net_pnl": 800.0,
        "min_pv_pct": 3.0,
        "min_markets": 60,
        "min_events": 30,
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
        "min_events": 25,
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


# ======================== PURE UTILITY HELPERS ========================
def sf(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, (dict, list, bool)):
            return default
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return default


def clean_text(val: Any, max_len: int = 48) -> str:
    s = re.sub(r"\s+", " ", CTRL_RE.sub(" ", str(val or ""))).strip()
    return (s[: max_len - 1].rstrip() + "…") if len(s) > max_len else s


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
    """Cắt bỏ trường thừa (title/description/icon...) giữ đúng 15 trường cần thiết -> giảm ~70% RAM & Cache."""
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
    """Cắt bỏ trường thừa ở Activity giữ đúng 8 trường cốt lõi -> giảm ~80% RAM & Cache."""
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
    """Client đa luồng chuẩn Data API v2 (Cursor-only) + phanh 429 đồng bộ cho quét 1.000 ví."""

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

    def fetch_json(self, url: str, params: dict[str, Any], attempts: int = 3) -> Any:
        sess = self._get_session()
        for i in range(attempts):
            wait = self._cooldown_until - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, 4.0))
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
                backoff = min(6.0, sf(r.headers.get("Retry-After"), 1.0 * (i + 1)))
                with self._lock:
                    self.rate_429_count += 1
                    self._cooldown_until = max(self._cooldown_until, time.monotonic() + min(2.0, backoff * 0.6))
                time.sleep(backoff)
            elif r.status_code >= 500:
                time.sleep(0.45 * (i + 1))
            else:
                return None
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
        clean = {k: v for k, v in base_params.items() if v is not None}
        anchors = {k: clean[k] for k in CURSOR_ANCHORS if k in clean}
        params = {**anchors, "cursor": start_cursor} if start_cursor else dict(clean)

        rows: list[dict[str, Any]] = []
        seen_cursors: set[str] = {start_cursor} if start_cursor else set()
        has_more, nxt, stopped = False, None, False

        for _ in range(max(1, max_pages)):
            payload = self.fetch_json(endpoint, params)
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
                            "profile_url": f"https://polymarket.com/profile/{w}",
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

        # Dedup thuần theo token_id (ưu tiên trạng thái đóng cao nhất, chống double-count)
        df["_prio"] = df["status"].map(STATUS_PRIORITY).fillna(0).astype(int)
        df["_dedup_key"] = np.where(
            df["token_id"] != "",
            "tk:" + df["token_id"],
            "co:" + df["condition_id"] + "|" + df["outcome"].str.lower(),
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


# ======================== 4. CLOB TRANSFERABILITY ANALYZER ========================
class ClobTransferAnalyzer:
    """Đo độ trễ giá CLOB (+1m), CLV 60s và tỷ lệ Maker để nhận diện Latency Sniper."""

    @staticmethod
    def analyze(samples: list[dict[str, Any]]) -> dict[str, Any]:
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
            cls_name = "INSUFFICIENT"
        elif med1 > 2.0 or (sn or 0.0) >= 45.0:
            cls_name = "LATENCY_SNIPER"
        elif (mk or 0.0) >= 55.0:
            cls_name = "PASSIVE_MAKER"
        elif med1 <= 1.0 and (med_clv is None or med_clv >= 0.0):
            cls_name = "SLOW_ALPHA"
        else:
            cls_name = "MODERATE_LAG"

        return {
            "n_samples": n,
            "med_drift_1m_c": med1,
            "med_drift_5m_c": med5,
            "med_clv_60s_c": med_clv,
            "maker_ratio_pct": mk,
            "sniper_pct": sn,
            "execution_class": cls_name,
        }

    @staticmethod
    def pick_samples(raw_act: list[dict[str, Any]], max_samples: int = 12, now_ts: float | None = None) -> list[tuple[int, str, float]]:
        """Trích xuất tối đa 12 lệnh mua gần nhất (tuple nhẹ) để giải phóng toàn bộ raw_act khỏi RAM."""
        now_t = time.time() if now_ts is None else now_ts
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
        picked: list[tuple[int, str, float]] = []
        for ts, tk, ep in buys:
            if tk not in seen:
                seen.add(tk)
                picked.append((ts, tk, ep))
            if len(picked) >= max_samples:
                break
        return picked

    @classmethod
    def probe_picked(cls, client: PolymarketV2Client, picked: list[tuple[int, str, float]]) -> dict[str, Any]:
        if not picked:
            return cls.analyze([])

        def _one(b: tuple[int, str, float]) -> dict[str, Any]:
            ts, tk, ep = b
            pay = client.fetch_json(CLOB_HIST_URL, {"market": tk, "startTs": ts - 300, "endTs": ts + 7200, "fidelity": 1}, attempts=2)
            return {"entry_ts": ts, "entry_price": ep, "history": (pay.get("history") if isinstance(pay, dict) else []) or []}

        with ThreadPoolExecutor(max_workers=4) as ex:
            return cls.analyze(list(ex.map(_one, picked)))


# ======================== 5. WALLET EVALUATOR (4 PILLARS + FEE LOG-G) ========================
class WalletEvaluator:
    """Chấm điểm 4 Lưới độc lập chống Overfit + Event-Z động + Fee-Adjusted LogG."""

    @staticmethod
    def calc_evt_max_z(n_scanned: int) -> float:
        n = max(int(n_scanned), 2)
        a = math.sqrt(2.0 * math.log(n))
        return max(0.0, a - (math.log(max(math.log(n), 1.0001)) + math.log(4.0 * math.pi)) / (2.0 * a))

    @classmethod
    def calc_dynamic_z_min(cls, n_scanned: int, strict: bool = True) -> tuple[float, float]:
        em = cls.calc_evt_max_z(n_scanned)
        z_req = max(1.65, round(0.75 * em, 2)) if strict else max(1.45, round(0.65 * em, 2))
        return z_req, round(em, 2)

    @staticmethod
    def calc_fee_adjusted_log_g(
        settled: pd.DataFrame,
        cat_code: str,
        clob_probe: dict[str, Any] | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        sub = settled[settled["true_cost"] > 0.05]
        if sub.empty:
            return {
                "shrunk_log_g_pct": 0.0, "shrunk_log_g_maker_pct": 0.0,
                "shrunk_log_g_lcb_pct": -5.0, "wf_label": "0/0", "n_events": 0,
            }

        pr = clob_probe or {}
        cn, d1m, mk = int(pr.get("n_samples") or 0), pr.get("med_drift_1m_c"), pr.get("maker_ratio_pct")
        if cn >= 3 and d1m is not None:
            delay_c = round(
                min(10.0, max(0.0, float(d1m))) + (1.5 if (mk or 0.0) >= 55.0 else (0.5 if (mk or 0.0) >= 40.0 else 0.0)),
                2,
            )
        else:
            delay_c = 1.0

        fee_rate = CATEGORY_TAKER_FEE_RATE.get(cat_code, 0.05)
        c = sub["true_cost"].to_numpy("float64")
        pnl = sub["total_pnl"].to_numpy("float64")
        p = sub["avg_price"].clip(0.02, 0.98).to_numpy("float64")

        p_maker = np.minimum(0.99, p + max(0.0, delay_c) / 100.0)
        p_taker = np.minimum(0.995, p_maker + fee_rate * p_maker * (1.0 - p_maker))
        payout = np.maximum(0.0, c + pnl)
        pnl_maker = payout * (p / p_maker) - c
        pnl_taker = payout * (p / p_taker) - c

        ep = (
            pd.DataFrame({
                "ev": sub["event_cluster_id"].to_numpy(),
                "c": c, "pt": pnl_taker, "pm": pnl_maker,
                "ts": sub["last_ts"].fillna(sub["first_ts"]).to_numpy("float64"),
            })
            .groupby("ev", sort=False)
            .agg(ev_cost=("c", "sum"), ev_pnl_taker=("pt", "sum"), ev_pnl_maker=("pm", "sum"), ev_ts=("ts", "max"))
            .reset_index()
        )
        if len(ep) >= 10:
            kept = ep[ep["ev_cost"] >= min(5.0, max(1.0, 0.05 * float(ep["ev_cost"].median())))]
            if not kept.empty:
                ep = kept.reset_index(drop=True)

        n_ev = len(ep)
        roi_taker = (ep["ev_pnl_taker"] / ep["ev_cost"]).clip(-1.0, 8.0).to_numpy("float64")
        roi_maker = (ep["ev_pnl_maker"] / ep["ev_cost"]).clip(-1.0, 8.0).to_numpy("float64")
        g_taker = np.log(np.clip(1.0 + 0.05 * roi_taker, 0.01, None))
        g_maker = np.log(np.clip(1.0 + 0.05 * roi_maker, 0.01, None))

        w_eb = n_ev / (n_ev + 20.0)
        shrunk_g = float(w_eb * g_taker.mean() * 100.0)
        shrunk_g_maker = float(w_eb * g_maker.mean() * 100.0)
        se = float(np.std(g_taker, ddof=1) / math.sqrt(n_ev) * 100.0) if n_ev >= 2 else 5.0
        shrunk_lcb = shrunk_g - 1.28 * w_eb * se

        ref_now = time.time() if now_ts is None else now_ts
        ets = ep["ev_ts"].to_numpy("float64")
        wf_pos, wf_tot = 0, 0
        for lo, hi in ((90, 60), (60, 30), (30, -1)):
            m = np.isfinite(ets) & (ets >= ref_now - lo * 86400.0) & (ets < ref_now - hi * 86400.0)
            if int(m.sum()) >= 3:
                wf_tot += 1
                wf_pos += int(g_taker[m].mean() > 0)

        return {
            "shrunk_log_g_pct": round(shrunk_g, 3),
            "shrunk_log_g_maker_pct": round(shrunk_g_maker, 3),
            "shrunk_log_g_lcb_pct": round(shrunk_lcb, 3),
            "wf_label": f"{wf_pos}/{wf_tot}",
            "n_events": int(n_ev),
        }

    @classmethod
    def evaluate(
        cls,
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
                "gates": 0, "final_gates": 0, "sniper_kill": False, "verdict": "❌ KHÔNG CÓ KÈO ĐÓNG",
                "maturity": "🌱 Rising (?T)", "med_pos": 0.0, "n_events": 0, "hold_redeem": "—",
                "pnl_disp": "$0 (+0.0%)", "edge_z": "+0.0% | Z=0.00", "deflated_z": round(-evt_max_z, 3),
                "shrunk_log_g_pct": 0.0, "shrunk_log_g_lcb_pct": -5.0, "wf_label": "0/0",
                "clob_drift_1m_c": None, "clob_clv_60s_c": None, "maker_ratio_pct": None,
                "execution_class": "INSUFFICIENT", "flags": "Chưa có vị thế đã đóng",
            }

        ref_now = time.time() if now_ts is None else now_ts
        min_size_req = float(cfg["min_med_pos_weather"] if cat_code == "WEATHER" else cfg["min_med_pos_other"])
        lg = cls.calc_fee_adjusted_log_g(settled, cat_code, clob_probe=clob_probe, now_ts=ref_now)

        # Lưới 1: Size 30d + Sàn Events + Hold (bảo thủ khi thiếu mẫu) + Live Cap%
        recent_30d = settled[settled["last_ts"].notna() & (settled["last_ts"] >= ref_now - 30 * 86400.0)]
        med_pos, size_scope = (
            (float(recent_30d["true_cost"].median()), "30d")
            if len(recent_30d) >= 10
            else (float(settled["true_cost"].median()), "all")
        )
        matched = settled[settled["has_act_match"]]
        n_matched = len(matched)
        valid_hold = matched["hold_hours"].dropna() if len(matched["hold_hours"].dropna()) >= 5 else settled["hold_hours"].dropna()
        has_hold_data = len(valid_hold) >= 5
        med_hold = float(valid_hold.median()) if has_hold_data else np.nan
        hp = settled[settled["hold_hours"].notna()]
        live_cap_pct = (
            float(hp.loc[hp["hold_hours"] < cfg["live_cutoff_hours"], "true_cost"].sum())
            / max(float(hp["true_cost"].sum()), 1.0) * 100.0
            if has_hold_data else 100.0
        )

        f1: list[str] = []
        if med_pos < min_size_req:
            f1.append(f"Size({size_scope}) ${med_pos:.0f}<${min_size_req:.0f}")
        if lg["n_events"] < int(cfg["min_events"]):
            f1.append(f"Events {lg['n_events']}<{int(cfg['min_events'])}")
        if n_matched < int(cfg["min_act_matched"]):
            f1.append(f"ActMatch {n_matched}<{int(cfg['min_act_matched'])}")
        if not has_hold_data:
            f1.append("Hold N/A (<5 mẫu)")
        elif med_hold < float(cfg["min_hold_hours"]):
            f1.append(f"Hold {med_hold:.1f}h<{cfg['min_hold_hours']}h")
        if has_hold_data and live_cap_pct > float(cfg["max_live_cap_pct"]):
            f1.append(f"Live {live_cap_pct:.0f}%>{cfg['max_live_cap_pct']:.0f}%")

        # Lưới 2: Zero-Sell% VÀ REDEEM PnL%
        zero_sell_pct = float((matched["sell_cnt"] == 0).mean() * 100.0) if n_matched > 0 else 0.0
        matched_pos_pnl = float(matched.loc[matched["total_pnl"] > 0, "total_pnl"].sum())
        hold_pos_pnl = float(matched.loc[matched["is_hold_expiry"] & (matched["total_pnl"] > 0), "total_pnl"].sum())
        redeem_pnl_pct = (hold_pos_pnl / matched_pos_pnl * 100.0) if matched_pos_pnl > 0 else 0.0

        f2: list[str] = []
        if zero_sell_pct < float(cfg["min_zero_sell_pct"]):
            f2.append(f"ZeroSell {zero_sell_pct:.0f}%<{cfg['min_zero_sell_pct']:.0f}%")
        if redeem_pnl_pct < float(cfg["min_hold_redeem"]):
            f2.append(f"REDEEM {redeem_pnl_pct:.0f}%<{cfg['min_hold_redeem']:.0f}%")

        # Lưới 3: ROI, Capital Edge (Realized Payout liên tục) & Event-Z động
        tot_cost = float(settled["true_cost"].sum())
        tot_pnl = float(settled["total_pnl"].sum())
        roi_pct = (tot_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0

        p_clip = settled["avg_price"].clip(0.02, 0.98)
        cost_safe = settled["true_cost"].clip(lower=0.0)
        w_entry = float((p_clip * cost_safe).sum() / max(tot_cost, 1.0)) * 100.0
        roi_row = np.where(cost_safe > 0.05, settled["total_pnl"] / np.where(cost_safe > 0.05, cost_safe, 1.0), 0.0)
        realized_p = np.clip(p_clip * (1.0 + roi_row), 0.0, 1.0)
        cap_edge = float(((realized_p - p_clip) * cost_safe).sum() / max(tot_cost, 1.0)) * 100.0

        settled["_std_row"] = cost_safe * np.sqrt((1.0 - p_clip) / p_clip)
        grp_ev = settled.groupby("event_cluster_id", dropna=False).agg(std=("_std_row", "sum"))
        denom = float(np.sqrt((grp_ev["std"] ** 2).sum()))
        z_score = (tot_pnl / denom) if denom > 0 else 0.0
        deflated_z = z_score - evt_max_z

        f3: list[str] = []
        if roi_pct < float(cfg["min_true_roi"]):
            f3.append(f"ROI {roi_pct:+.1f}%<{cfg['min_true_roi']:.1f}%")
        if cap_edge < float(cfg["min_cap_edge"]):
            f3.append(f"Edge {cap_edge:+.1f}%<+{cfg['min_cap_edge']:.1f}%")
        if z_score < z_min_dyn:
            f3.append(f"EvZ {z_score:.2f}<{z_min_dyn:.2f}")

        # Lưới 4: Cấu trúc giá, Hedge (+SPLIT/MERGE), exTop5, OPEN Baghold
        core_pct = float(settled.loc[(settled["avg_price"] >= 0.20) & (settled["avg_price"] <= 0.80), "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
        high_fav_pct = float(settled.loc[settled["avg_price"] >= 0.85, "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
        hedged_pct = float(settled.loc[settled["is_hedged"], "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
        sm_mkts = int((settled["split_merge_cnt"] > 0).sum())
        ex_top5 = tot_pnl - float(settled.nlargest(5, "total_pnl")["total_pnl"].sum())
        open_pnl = float(open_df["total_pnl"].sum()) if not open_df.empty else 0.0
        open_baghold = bool(cfg["require_open_net_positive"]) and (open_pnl < -0.35 * max(tot_pnl, 1.0))

        f4: list[str] = []
        if w_entry > float(cfg["max_w_entry"]):
            f4.append(f"WEntry {w_entry:.0f}¢>{cfg['max_w_entry']:.0f}¢")
        if core_pct < float(cfg["min_core_band"]):
            f4.append(f"Core20-80 {core_pct:.0f}%<{cfg['min_core_band']:.0f}%")
        if high_fav_pct > float(cfg["max_high_fav"]):
            f4.append(f"≥85¢ {high_fav_pct:.0f}%>{cfg['max_high_fav']:.0f}%")
        if hedged_pct > float(cfg["max_hedged_pct"]):
            f4.append(f"Hedge {hedged_pct:.0f}%{f' (SM:{sm_mkts})' if sm_mkts else ''}>{cfg['max_hedged_pct']:.0f}%")
        if cfg["require_ex_top5"] and ex_top5 <= 0:
            f4.append(f"exTop5 ${ex_top5:+,.0f}≤0")
        if open_baghold:
            f4.append(f"Gồng lỗ OPEN ${open_pnl:+,.0f}")

        # Độ dày lịch sử
        ts_valid = settled["last_ts"].dropna()
        if len(ts_valid) >= 10:
            months = pd.to_datetime(ts_valid, unit="s", utc=True).dt.strftime("%Y-%m")
            m_pnl = settled.loc[ts_valid.index].groupby(months)["total_pnl"].sum()
            n_m, pos_m = len(m_pnl), int((m_pnl > 0).sum())
            maturity = (
                f"🏆 Mature ({pos_m}/{n_m}T)" if (n_m >= 3 and pos_m >= 3)
                else (f"🌿 Growing ({pos_m}/{n_m}T)" if (n_m >= 2 and pos_m >= 2) else f"🌱 Rising ({pos_m}/{n_m}T)")
            )
        else:
            maturity = "🌱 Rising (?T)"

        pr = clob_probe or {}
        clob_n = int(pr.get("n_samples") or 0)
        d1m, clv, mk = pr.get("med_drift_1m_c"), pr.get("med_clv_60s_c"), pr.get("maker_ratio_pct")
        ec = str(pr.get("execution_class") or "INSUFFICIENT")
        sniper_kill = bool(
            clob_n >= int(cfg["min_clob_kill_samples"])
            and ((d1m is not None and float(d1m) > float(cfg["max_clob_drift_c"])) or ec == "LATENCY_SNIPER")
        )

        gates = int(not f1) + int(not f2) + int(not f3) + int(not f4)
        extra_flags: list[str] = []
        if sniper_kill:
            extra_flags.append(f"🔴 Sniper +1m {d1m:+.1f}¢" if d1m is not None else "🔴 Sniper")
        if lg["shrunk_log_g_pct"] <= 0:
            if lg["shrunk_log_g_maker_pct"] > 0:
                extra_flags.append(f"LogG(Taker) {lg['shrunk_log_g_pct']:+.3f}%≤0 [Dương Maker {lg['shrunk_log_g_maker_pct']:+.3f}%]")
            else:
                extra_flags.append(f"LogG(+60s+Fee) {lg['shrunk_log_g_pct']:+.3f}%≤0")

        if sniper_kill:
            verdict, final_gates = "🔴 SNIPER (CẢNH BÁO)", 0
        elif gates == 4 and lg["shrunk_log_g_pct"] > 0:
            verdict, final_gates = "🟢 ĐẠT CHUẨN 4/4", 4
        elif gates >= 3:
            verdict, final_gates = "🟡 SÁT CHUẨN 3/4", 3
        else:
            verdict, final_gates = f"⚪ RỚT ({gates}/4)", gates

        all_flags = f1 + f2 + f3 + f4 + extra_flags
        hold_str = f"{med_hold:.1f}h" if has_hold_data else "N/A"
        return {
            "gates": gates,
            "final_gates": final_gates,
            "sniper_kill": sniper_kill,
            "verdict": verdict,
            "maturity": maturity,
            "med_pos": round(med_pos, 1),
            "n_events": lg["n_events"],
            "hold_redeem": f"{hold_str} • ZS {zero_sell_pct:.0f}% • RD {redeem_pnl_pct:.0f}%",
            "pnl_disp": f"${tot_pnl:+,.0f} ({roi_pct:+.1f}%)",
            "edge_z": f"{cap_edge:+.1f}% | Z={z_score:.2f} (Δ{deflated_z:+.2f})",
            "deflated_z": round(deflated_z, 3),
            "shrunk_log_g_pct": lg["shrunk_log_g_pct"],
            "shrunk_log_g_lcb_pct": lg["shrunk_log_g_lcb_pct"],
            "wf_label": lg["wf_label"],
            "clob_drift_1m_c": d1m,
            "clob_clv_60s_c": clv,
            "maker_ratio_pct": mk,
            "execution_class": ec,
            "flags": " • ".join(all_flags) if all_flags else "Pass 4/4 + LogG>0",
        }


# ======================== 6. STREAMING 3-TIER FAIL-FAST ENGINE ========================
class WalletFinderEngine:
    """Phễu 3 Tầng Streaming theo lô — giữ đỉnh RAM thấp (<300 MB) khi quét 1.000 ví trên Cloud."""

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

    def _pull_tier1(self, wallet: str) -> tuple[str, list[dict[str, Any]]]:
        acts, _, _ = self.client.fetch_cursor(
            ACTIVITY_URL, {"user": wallet, "limit": 100}, max_pages=1, row_transform=slim_act
        )
        return wallet, acts

    def _pull_tier2(self, wallet: str, stop_ts: float | None) -> tuple[str, dict[str, Any]]:
        snap: dict[str, Any] = {}
        for st_name in SETTLED_STATUSES:
            rows, more, nxt = self.client.fetch_positions(wallet, st_name, max_pages=1, stop_ts=stop_ts)
            snap[st_name] = {"rows": rows, "has_more": more, "next_cursor": nxt}
        return wallet, snap

    def _pull_tier3(
        self,
        wallet: str,
        snap: dict[str, Any],
        max_act_pages: int,
        max_markets: int,
        stop_ts: float | None,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], bool, bool]:
        max_extra = max(1, math.ceil(max_markets / 500) - 1)
        settled_pos: list[dict[str, Any]] = []
        pos_truncated = False

        for st_name in SETTLED_STATUSES:
            st_snap = snap.get(st_name, {})
            base_rows = list(st_snap.get("rows", []))
            if st_snap.get("has_more") and st_snap.get("next_cursor"):
                more_rows, still_more, _ = self.client.fetch_positions(
                    wallet, st_name, max_pages=max_extra, stop_ts=stop_ts, start_cursor=st_snap["next_cursor"]
                )
                settled_pos.extend(base_rows + more_rows)
                if still_more:
                    pos_truncated = True
            else:
                settled_pos.extend(base_rows)
            # Cắt sớm Bot > max_markets ngay tại Positions, tiết kiệm tới 19 request Activity/Open
            if pos_truncated or len(settled_pos) > max_markets:
                return wallet, [], [], True, True

        open_pos, _, _ = self.client.fetch_positions(wallet, "OPEN", max_pages=3)
        act_start = int(stop_ts) if stop_ts else None
        sells, sells_tr, _ = self.client.fetch_cursor(
            ACTIVITY_URL, {"user": wallet, "type": "TRADE", "side": "SELL", "limit": 500, "start": act_start},
            max_pages=max_act_pages, stop_ts=stop_ts, ts_keys=("timestamp", "created_at"), row_transform=slim_act,
        )
        buys, _, _ = self.client.fetch_cursor(
            ACTIVITY_URL, {"user": wallet, "type": "TRADE", "side": "BUY", "limit": 500, "start": act_start},
            max_pages=max_act_pages, stop_ts=stop_ts, ts_keys=("timestamp", "created_at"), row_transform=slim_act,
        )
        splits, _, _ = self.client.fetch_cursor(
            ACTIVITY_URL, {"user": wallet, "type": "SPLIT", "limit": 500, "start": act_start},
            max_pages=2, stop_ts=stop_ts, ts_keys=("timestamp", "created_at"), row_transform=slim_act,
        )
        merges, _, _ = self.client.fetch_cursor(
            ACTIVITY_URL, {"user": wallet, "type": "MERGE", "limit": 500, "start": act_start},
            max_pages=2, stop_ts=stop_ts, ts_keys=("timestamp", "created_at"), row_transform=slim_act,
        )
        return wallet, settled_pos + open_pos, sells + buys + splits + merges, False, (not sells_tr)

    @staticmethod
    def _eval_tier1_row(row: dict[str, Any], acts: list[dict[str, Any]], cfg: dict[str, Any], now_ts: float, quick_zs_floor: float) -> tuple[bool, str, str]:
        valid_ts = [t for a in acts if (t := to_epoch(a.get("timestamp") or a.get("created_at"))) is not None]
        if not valid_ts:
            return False, "Tầng 1: Ngừng hoạt động", "Không có Activity gần đây"
        days_idle = max(0.0, (now_ts - max(valid_ts)) / 86400.0)
        if days_idle > cfg["max_inactive_days"]:
            return False, "Tầng 1: Độ tươi", f"Ngừng đánh {days_idle:.1f}d > {cfg['max_inactive_days']:.0f}d"
        cid_sells: dict[str, int] = {}
        for a in acts:
            cid = str(a.get("condition_id") or "").strip()
            if cid:
                cid_sells.setdefault(cid, 0)
                if str(a.get("type") or "TRADE").upper() == "TRADE" and str(a.get("side") or "").upper() == "SELL":
                    cid_sells[cid] += 1
        if len(cid_sells) >= 10:
            q_zs = sum(1 for v in cid_sells.values() if v == 0) / len(cid_sells) * 100.0
            if q_zs < quick_zs_floor:
                return False, "Tầng 1: Bán sớm", f"Quick Zero-Sell {q_zs:.0f}% < {quick_zs_floor:.0f}%"
        return True, "", ""

    @staticmethod
    def _eval_tier2_snap(snap: dict[str, Any], cfg: dict[str, Any]) -> tuple[bool, str, str]:
        all_rows = [x for st_n in SETTLED_STATUSES for x in snap.get(st_n, {}).get("rows", [])]
        any_more = any(snap.get(st_n, {}).get("has_more", False) for st_n in SETTLED_STATUSES)
        if not any_more and len(all_rows) < cfg["min_markets"]:
            return False, "Tầng 2: Cỡ mẫu", f"Chỉ có {len(all_rows)} < {cfg['min_markets']} kèo đóng"
        if not any_more and sum(sf(p.get("realized_pnl")) + sf(p.get("unrealized_pnl")) for p in all_rows) <= 0:
            return False, "Tầng 2: Âm ROI", "Net PnL sổ cái ≤ 0"
        return True, "", ""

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
        t0, now_ts = time.perf_counter(), time.time()
        stop_ts = (now_ts - window_days * 86400.0) if window_days > 0 else None
        win_tag = f"w{window_days}"
        last_ui_ts = 0.0

        def _report(pct: float, msg: str, force: bool = False) -> None:
            nonlocal last_ui_ts
            now_m = time.monotonic()
            if force or (now_m - last_ui_ts >= 0.65):
                last_ui_ts = now_m
                progress_cb(min(0.99, max(0.01, pct)), msg)

        try:
            # Bước 1: Leaderboard
            _report(0.04, f"⏳ Bước 1: Kéo Top {top_n} Leaderboard ({cat_code} • {rng_code})...", force=True)
            df_lb = self.client.fetch_leaderboard(
                cat_code, rng_code, order_by, top_n, include_vol_merge, float(cfg["min_net_pnl"]), self.workers
            )
            if df_lb.empty:
                return {"error": "Không kéo được Leaderboard từ Data API v2."}

            total_lb = len(df_lb)
            z_min_dyn, evt_max_z = WalletEvaluator.calc_dynamic_z_min(total_lb, strict=bool(cfg["z_strict"]))

            skipped: list[dict[str, Any]] = []
            s1_pass: list[dict[str, Any]] = []
            for row in df_lb.to_dict("records"):
                if row["pnl_usdc"] < cfg["min_net_pnl"]:
                    skipped.append(self._skip_entry(row, "Bước 1: Bề mặt", f"PnL ${row['pnl_usdc']:,.0f} < ${cfg['min_net_pnl']:,.0f}"))
                elif row["pnl_to_ui_vol_pct"] < cfg["min_pv_pct"]:
                    skipped.append(self._skip_entry(row, "Bước 1: Bề mặt", f"P/V {row['pnl_to_ui_vol_pct']:.1f}% < {cfg['min_pv_pct']:.1f}%"))
                else:
                    s1_pass.append(row)
            s1_pass = s1_pass[:top_n]
            drop_s1 = len(skipped)
            del df_lb

            # Tầng 1 (Streaming theo lô): Độ tươi & Diệt sớm bán non
            t1_pass: list[dict[str, Any]] = []
            t1_todo: list[dict[str, Any]] = []
            quick_zs_floor = max(35.0, float(cfg["min_zero_sell_pct"]) - 20.0)

            for row in s1_pass:
                c_val = self.cache.get(f"v92s_t1:{row['wallet']}")
                if c_val is not None:
                    ok, gate, rsn = self._eval_tier1_row(row, c_val, cfg, now_ts, quick_zs_floor)
                    if ok:
                        t1_pass.append(row)
                    else:
                        skipped.append(self._skip_entry(row, gate, rsn))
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
                        futs = [ex.submit(self._pull_tier1, r["wallet"]) for r in chunk]
                        for fut in as_completed(futs):
                            w, acts = fut.result()
                            done_t1 += 1
                            if acts:
                                t1_writes.append((f"v92s_t1:{w}", acts))
                            ok, gate, rsn = self._eval_tier1_row(row_by_w[w], acts, cfg, now_ts, quick_zs_floor)
                            if ok:
                                t1_pass.append(row_by_w[w])
                            else:
                                skipped.append(self._skip_entry(row_by_w[w], gate, rsn))
                            _report(0.10 + 0.24 * done_t1 / len(t1_todo), f"⚡ Tầng 1: Sàng độ tươi {done_t1}/{len(t1_todo)} • Đạt: {len(t1_pass)} • 429s: {self.client.rate_429_count}")
                        if t1_writes:
                            self.cache.set_many(t1_writes)
                del row_by_w
            drop_t1 = len(s1_pass) - len(t1_pass)

            # Tầng 2 (Streaming theo lô): Snapshot 4 trạng thái -> ghi SQLite & xả RAM ngay
            t2_pass: list[dict[str, Any]] = []
            t2_todo: list[dict[str, Any]] = []
            for row in t1_pass:
                c_val = self.cache.get(f"v92s_t2:{win_tag}:{row['wallet']}")
                if c_val is not None:
                    ok, gate, rsn = self._eval_tier2_snap(c_val, cfg)
                    if ok:
                        t2_pass.append(row)
                    else:
                        skipped.append(self._skip_entry(row, gate, rsn))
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
                            w, snap = fut.result()
                            done_t2 += 1
                            t2_writes.append((f"v92s_t2:{win_tag}:{w}", snap))
                            ok, gate, rsn = self._eval_tier2_snap(snap, cfg)
                            if ok:
                                t2_pass.append(row_by_w[w])
                            else:
                                skipped.append(self._skip_entry(row_by_w[w], gate, rsn))
                            _report(0.36 + 0.24 * done_t2 / len(t2_todo), f"⚡ Tầng 2: Soi sổ lệnh {done_t2}/{len(t2_todo)} • Đạt: {len(t2_pass)} • 429s: {self.client.rate_429_count}")
                        if t2_writes:
                            self.cache.set_many(t2_writes)
                        del t2_writes
                del row_by_w
                gc.collect()
            drop_t2 = len(t1_pass) - len(t2_pass)

            # Tầng 3 (Streaming theo lô nhỏ): Đọc T2 từng lô, kéo T3, chấm 4 Lưới & xả RAM tức thì
            pre_cands: list[tuple[dict[str, Any], pd.DataFrame, list[tuple[int, str, float]]]] = []
            t3_todo: list[dict[str, Any]] = []

            def _process_t3_result(
                row: dict[str, Any],
                full_pos: list[dict[str, Any]],
                full_act: list[dict[str, Any]],
                is_tr: bool,
                sells_ok: bool,
            ) -> None:
                settled_cnt = sum(1 for p in full_pos if str(p.get("status") or "").upper() != "OPEN")
                if is_tr or settled_cnt > int(cfg["max_markets"]):
                    skipped.append(self._skip_entry(row, "Tầng 3: Chặn Bot / Cắt cụt", f"Vượt trần > {int(cfg['max_markets']):,} kèo đóng"))
                    return
                ledger = LedgerBuilder.build(full_pos, full_act, sells_complete=sells_ok, window_days=window_days, now_ts=now_ts)
                ev0 = WalletEvaluator.evaluate(ledger, cfg, cat_code, z_min_dyn, evt_max_z, clob_probe=None, now_ts=now_ts)
                if ev0["gates"] >= 3:
                    picks = ClobTransferAnalyzer.pick_samples(full_act, 12, now_ts=now_ts)
                    pre_cands.append((row, ledger, picks))
                else:
                    skipped.append(self._skip_entry(row, f"Tầng 3 ({ev0['gates']}/4)", ev0["flags"]))

            for row in t2_pass:
                c_val = self.cache.get(f"v92s_t3:{win_tag}:{row['wallet']}")
                if c_val is not None:
                    _process_t3_result(
                        row,
                        c_val.get("pos", []),
                        c_val.get("act", []),
                        bool(c_val.get("truncated", False)),
                        bool(c_val.get("sells_complete", True)),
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
                        futs = []
                        for r in chunk:
                            snap = self.cache.get(f"v92s_t2:{win_tag}:{r['wallet']}") or {}
                            futs.append(
                                ex.submit(self._pull_tier3, r["wallet"], snap, int(cfg["max_act_pages"]), int(cfg["max_markets"]), stop_ts)
                            )
                        for fut in as_completed(futs):
                            w, full_pos, full_act, is_tr, sells_ok = fut.result()
                            done_t3 += 1
                            if is_tr:
                                t3_writes.append((f"v92s_t3:{win_tag}:{w}", {"pos": [], "act": [], "truncated": True, "sells_complete": True}))
                            elif full_pos:
                                t3_writes.append((f"v92s_t3:{win_tag}:{w}", {"pos": full_pos, "act": full_act, "truncated": False, "sells_complete": sells_ok}))
                            _process_t3_result(row_by_w[w], full_pos, full_act, is_tr, sells_ok)
                            _report(0.62 + 0.26 * done_t3 / len(t3_todo), f"🔬 Tầng 3: Kiểm toán 4 Lưới {done_t3}/{len(t3_todo)} • Ứng viên: {len(pre_cands)} • 429s: {self.client.rate_429_count}")
                        if t3_writes:
                            self.cache.set_many(t3_writes)
                        del t3_writes, futs
                        gc.collect()
                del row_by_w

            # Bước 3B: CLOB Probe riêng cho nhóm 3/4 - 4/4 (tối đa 4x4 = 16 luồng)
            clob_map: dict[str, dict[str, Any]] = {}
            clob_todo: list[tuple[str, list[tuple[int, str, float]]]] = []
            for row, _, picks in pre_cands:
                w = row["wallet"]
                c_val = self.cache.get(f"v9_clob:{w}")
                if c_val is not None:
                    clob_map[w] = c_val
                else:
                    clob_todo.append((w, picks))

            if clob_todo:
                _report(0.90, f"📡 Bước 3B: Đo CLOB +1m/CLV cho {len(clob_todo)} ứng viên...", force=True)
                clob_writes: list[tuple[str, Any]] = []
                with ThreadPoolExecutor(max_workers=min(4, len(clob_todo))) as ex:
                    futs = {ex.submit(ClobTransferAnalyzer.probe_picked, self.client, picks): w for w, picks in clob_todo}
                    for done, fut in enumerate(as_completed(futs), 1):
                        w = futs[fut]
                        pr = fut.result()
                        clob_map[w] = pr
                        clob_writes.append((f"v9_clob:{w}", pr))
                        _report(0.90 + 0.08 * done / len(clob_todo), f"📡 CLOB Probe: {done}/{len(clob_todo)} ví...")
                if clob_writes:
                    self.cache.set_many(clob_writes)

            candidates = []
            for row, ledger, _ in pre_cands:
                w = row["wallet"]
                ev = WalletEvaluator.evaluate(ledger, cfg, cat_code, z_min_dyn, evt_max_z, clob_probe=clob_map.get(w), now_ts=now_ts)
                candidates.append({
                    "rank": int(row["rank"]),
                    "verdict": ev["verdict"],
                    "maturity": ev["maturity"],
                    "user_name": row["user_name"],
                    "wallet": w,
                    "med_pos": ev["med_pos"],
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
                    "_gates": ev["final_gates"],
                    "_sniper": ev["sniper_kill"],
                    "_deflated_z": ev["deflated_z"],
                    "_log_g_lcb": ev["shrunk_log_g_lcb_pct"],
                })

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
                    "version": VERSION,
                    "cat": cat_code,
                    "fee_rate_pct": round(CATEGORY_TAKER_FEE_RATE.get(cat_code, 0.05) * 100.0, 1),
                    "window_days": window_days,
                    "total_lb": total_lb,
                    "drop_s1": drop_s1,
                    "drop_t1": drop_t1,
                    "drop_t2": drop_t2,
                    "t3_audited": len(t2_pass),
                    "clob_probed": len(pre_cands),
                    "z_min_dyn": z_min_dyn,
                    "evt_max_z": evt_max_z,
                    "rate_429": self.client.rate_429_count,
                    "elapsed": round(time.perf_counter() - t0, 1),
                    "scanned_at": datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y"),
                },
            }
        finally:
            self.client.close()
            gc.collect()


# ======================== 7. STREAMLIT UI ========================
def render_ui() -> None:
    cache_mgr = get_disk_cache()
    st.session_state.setdefault("scan_pack_v92", None)

    with st.sidebar:
        st.header(f"🔒 Finder v{VERSION} (Cloud)")
        preset_name = st.radio("Bộ luật khóa cứng:", options=list(STRATEGY_PRESETS.keys()), index=1)
        cfg = STRATEGY_PRESETS[preset_name]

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
* **Bề mặt:** PnL ≥ ${cfg['min_net_pnl']:,.0f} • P/V ≥ {cfg['min_pv_pct']}%
* **Tầng 1:** Nghỉ ≤ {int(cfg['max_inactive_days'])}d • Diệt bán non sớm
* **Chống Cắt Cụt:** Trần {int(cfg['max_markets']):,} kèo đóng • 4 trạng thái + SPLIT/MERGE
* **Lưới 1:** Size 30d (Weather ≥ ${cfg['min_med_pos_weather']:.0f} • Khác ≥ ${cfg['min_med_pos_other']:.0f}) • Events ≥ {int(cfg['min_events'])} • Hold ≥ {cfg['min_hold_hours']}h
* **Lưới 2:** Zero-Sell ≥ {cfg['min_zero_sell_pct']:.0f}% **VÀ** REDEEM ≥ {cfg['min_hold_redeem']:.0f}%
* **Lưới 3:** ROI ≥ {cfg['min_true_roi']}% • Realized Edge ≥ +{cfg['min_cap_edge']}% • **Event-Z động**
* **Lưới 4:** Dải 20–80% ≥ {cfg['min_core_band']:.0f}% • Chặn ≥85¢, Hedge/SM, exTop5 ≤ 0
* **Chốt 4/4 & CLOB:** Bắt buộc `LogG(+60s+Fee) > 0` • Cảnh báo Sniper khi `n ≥ {cfg['min_clob_kill_samples']}` & `+1m > {cfg['max_clob_drift_c']}¢`
            """
        )
        st.divider()
        cached_cnt = cache_mgr.count()
        st.caption(f"💾 SQLite WAL Cache (TTL 12h): **{cached_cnt:,}** bản ghi")
        if cached_cnt > 0 and st.button("🧹 Xóa SQLite Cache", use_container_width=True):
            cache_mgr.clear()
            st.toast("Đã dọn sạch SQLite Cache!")
            st.rerun()

    st.title(f"⚡ Polymarket Pro Wallet Finder v{VERSION}")
    c1, c2, c3, c4, c5, c6 = st.columns([2.0, 1.3, 0.9, 1.0, 1.0, 1.4], vertical_alignment="bottom")
    cat_lbl = c1.selectbox("Category", options=list(CATEGORY_OPTIONS.keys()), index=0)
    rng_lbl = c2.selectbox("Range", options=list(RANGE_OPTIONS.keys()), index=0)
    order_by = c3.selectbox("Xếp hạng", options=["PNL", "VOL"], index=0)
    top_n = int(c4.number_input("Top N", min_value=20, max_value=1000, value=1000, step=50))
    merge_vol = c5.checkbox("Gộp PNL+VOL", value=True)
    run_btn = c6.button("🚀 QUÉT NHANH", type="primary", use_container_width=True)

    cat_code_prev = CATEGORY_OPTIONS[cat_lbl]
    z_prev, em_prev = WalletEvaluator.calc_dynamic_z_min(top_n, strict=bool(cfg["z_strict"]))
    fee_prev = CATEGORY_TAKER_FEE_RATE.get(cat_code_prev, 0.05) * 100.0
    st.caption(
        f"📐 **Chống Overfit (Top {top_n}):** E[max Z] = {em_prev:.2f} ➔ Sàn **Event-Z ≥ {z_prev:.2f}** • "
        f"Phí Taker mô phỏng {cat_code_prev}: **{fee_prev:.0f}%·p·(1-p)**"
    )

    if run_btn:
        engine = WalletFinderEngine(cache=cache_mgr, workers=int(workers_in))
        with st.status(f"Đang quét Finder v{VERSION} (Streaming từng lô)...", expanded=True) as box:
            bar = st.progress(0.02, text="Khởi động bộ quét đa luồng Fail-Fast...")
            try:
                pack = engine.run(
                    cat_code=CATEGORY_OPTIONS[cat_lbl],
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
                    box.update(label=f"✅ Quét xong {pack['meta']['total_lb']} ví trong {pack['meta']['elapsed']}s", state="complete", expanded=False)
                    st.session_state["scan_pack_v92"] = pack
            except Exception as exc:
                box.update(label=f"❌ Lỗi thực thi: {exc}", state="error")

    pack = st.session_state.get("scan_pack_v92")
    if not pack:
        return

    cand_df: pd.DataFrame = pack["cand_df"]
    skipped_df: pd.DataFrame = pack["skipped_df"]
    m = pack["meta"]

    pro_cnt = int(((cand_df["_gates"] == 4) & (~cand_df["_sniper"])).sum()) if not cand_df.empty else 0
    near_cnt = int(((cand_df["_gates"] == 3) & (~cand_df["_sniper"])).sum()) if not cand_df.empty else 0
    sniper_cnt = int(cand_df["_sniper"].sum()) if not cand_df.empty else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🟢 Đạt Chuẩn 4/4", f"{pro_cnt} ví", f"Sát chuẩn 3/4: {near_cnt}", delta_color="off")
    m2.metric("🔴 Cảnh báo Sniper", f"{sniper_cnt} ví", f"CLOB Probed: {m['clob_probed']}", delta_color="inverse" if sniper_cnt else "off")
    m3.metric("📐 Sàn Event-Z", f"≥ {m['z_min_dyn']:.2f}", f"LB {m['total_lb']} • Fee {m['fee_rate_pct']:.0f}%", delta_color="off")
    m4.metric("⚡ Thời gian", f"{m['elapsed']}s", f"{m['scanned_at']} • 429s: {m['rate_429']}", delta_color="off")

    st.caption(
        f"**Phễu Fail-Fast ({m['window_days'] or 'All'}d):** LB {m['total_lb']} ➔ "
        f"Bề mặt -{m['drop_s1']} ➔ Tầng 1 -{m['drop_t1']} ➔ Tầng 2 -{m['drop_t2']} ➔ "
        f"Kiểm toán sâu Tầng 3 {m['t3_audited']} ➔ CLOB Probe {m['clob_probed']} ví"
    )

    st.subheader(f"🏆 Ứng Viên Copy-Trade ({len(cand_df)} ví đạt 3/4 – 4/4 • Xếp theo Deflated Event-Z)")
    if cand_df.empty:
        st.info("Không có ví nào đạt chuẩn 3/4 – 4/4 trong tập quét này.")
    else:
        cls_map = {
            "SLOW_ALPHA": "🟢 Slow Alpha",
            "MODERATE_LAG": "🟡 Mod. Lag",
            "PASSIVE_MAKER": "🟠 Maker",
            "LATENCY_SNIPER": "🔴 Sniper",
        }
        disp = cand_df.copy()
        disp["exec_cls"] = disp["execution_class"].map(lambda x: cls_map.get(str(x), "⚪ N/A"))
        cols = [
            "rank", "verdict", "maturity", "user_name", "wallet", "med_pos", "n_events",
            "hold_redeem", "pnl_disp", "edge_z", "shrunk_log_g_pct", "wf_label",
            "clob_drift_1m_c", "clob_clv_60s_c", "maker_ratio_pct", "exec_cls", "profile_url",
        ]
        st.dataframe(
            disp[cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "rank": st.column_config.NumberColumn("Hạng", format="#%d"),
                "verdict": st.column_config.TextColumn("Kết luận"),
                "maturity": st.column_config.TextColumn("Độ dày"),
                "user_name": st.column_config.TextColumn("Tên ví"),
                "wallet": st.column_config.TextColumn("Địa chỉ 0x"),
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
                "profile_url": st.column_config.LinkColumn("Profile", display_text="Mở ↗"),
            },
        )

        export_records = [{k: v for k, v in rec.items() if not k.startswith("_")} for rec in cand_df.to_dict("records")]
        wl_txt = "\n".join(str(r["wallet"]) for r in export_records)
        js_txt = json.dumps({"schema_version": VERSION, "meta": m, "candidates": export_records}, ensure_ascii=False, separators=(",", ":"), default=str)
        cat_tag = str(m["cat"]).lower()
        d1, d2 = st.columns(2)
        d1.download_button(f"📋 Tải danh sách 0x ({len(export_records)} ví)", (wl_txt + "\n").encode("utf-8"), f"wallets_{cat_tag}.txt", "text/plain", use_container_width=True)
        d2.download_button(f"📥 Tải finder_v92_{cat_tag}.json", js_txt.encode("utf-8"), f"finder_v92_{cat_tag}.json", "application/json", use_container_width=True)

        if near_cnt > 0 or sniper_cnt > 0:
            sub_flags = cand_df[(cand_df["_gates"] == 3) | (cand_df["_sniper"])][["user_name", "verdict", "maturity", "wallet", "flags"]]
            with st.expander(f"🔍 Xem chi tiết lưới thiếu / LogG / Sniper ({len(sub_flags)} ví)", expanded=False):
                st.dataframe(sub_flags, use_container_width=True, hide_index=True)

    if not skipped_df.empty:
        with st.expander(f"⚪ Chi tiết toàn bộ {len(skipped_df)} ví bị loại", expanded=False):
            st.dataframe(skipped_df[["rank", "gate", "user_name", "wallet", "reason"]], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render_ui()
