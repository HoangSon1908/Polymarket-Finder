from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import re
import sqlite3
import threading
import time
import zlib
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st

st.set_page_config(
    page_title="Polymarket Pro Wallet Finder (v8.3 Fast)",
    page_icon="⚡",
    layout="wide",
)

# ======================== FIXED STRATEGY CONSTANTS ========================
BASE_V2_URL = "https://data-api.polymarket.com/v2"
LEADERBOARD_URL = f"{BASE_V2_URL}/leaderboard"
POSITIONS_URL = f"{BASE_V2_URL}/positions"
ACTIVITY_URL = f"{BASE_V2_URL}/activity"

CACHE_DB_PATH = "wallet_finder_v8_cache.sqlite"
CACHE_TTL_SEC = 12 * 3600  # 12 giờ
DEFAULT_WORKERS = 24       # 24 luồng song song trên requests Session

VN_TZ = timezone(timedelta(hours=7))
EVM_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
_THREAD_LOCAL = threading.local()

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

RANGE_OPTIONS: dict[str, str] = {
    "Monthly (30d)": "month",
    "All Time": "all",
    "Weekly (7d)": "week",
    "Gộp chéo (Month + All)": "CROSS_MA",
}

# Khóa cứng bậc tự do tham số chống p-hacking
STRATEGY_PRESETS: dict[str, dict[str, Any]] = {
    "Chuẩn Copy-Trade (4/4)": {
        "min_net_pnl": 800.0,
        "min_pv_pct": 3.0,
        "min_markets": 60,
        "max_markets": 4000,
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
        "max_act_pages": 5,
    },
    "Nới lỏng Săn Gem (3/4+)": {
        "min_net_pnl": 500.0,
        "min_pv_pct": 2.5,
        "min_markets": 40,
        "max_markets": 4000,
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
        "max_act_pages": 5,
    },
}


# ======================== HTTP SESSION ========================
def get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.headers.update({"Accept": "application/json", "User-Agent": "Polymarket-Wallet-Finder/8.3"})
        _THREAD_LOCAL.session = sess
    return sess


def sf(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None and not isinstance(val, (dict, list, bool)) else default
    except (ValueError, TypeError):
        return default


def to_epoch(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        ts = float(val)
        return ts / 1000.0 if ts > 1e12 else ts
    s = str(val).strip()
    if s.isdigit():
        ts = float(s)
        return ts / 1000.0 if ts > 1e12 else ts
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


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
        with self._connect() as conn:
            conn.execute("DELETE FROM api_cache")
            conn.execute("VACUUM")


# ======================== DATA API V2 CURSOR FETCHER ========================
def fetch_v2_cursor(
    endpoint: str,
    base_params: dict[str, Any],
    max_pages: int = 10,
    max_items: int | None = None,
    diag_out: list[str] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Kéo dữ liệu chuẩn Polymarket Data API v2 (100% Cursor-only, không dùng offset/v1)."""
    sess = get_http_session()
    params = dict(base_params)
    anchor_keys = [k for k in ("user", "status", "category", "time_period", "order_by") if k in params]
    rows: list[dict[str, Any]] = []
    seen_cursors: set[str] = set()
    has_more_left = False

    for _ in range(max_pages):
        resp = None
        for attempt in range(4):
            try:
                r = sess.get(endpoint, params=params, timeout=18)
                if r.status_code == 429:
                    time.sleep(min(4.0, 0.8 * (2 ** attempt)))
                    continue
                if r.status_code >= 500:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                resp = r
                break
            except requests.RequestException as exc:
                if diag_out is not None and attempt == 3:
                    diag_out.append(f"Lỗi mạng: {exc}")
                time.sleep(0.4 * (attempt + 1))

        if resp is None:
            break

        if resp.status_code != 200:
            if diag_out is not None:
                diag_out.append(f"HTTP {resp.status_code}: {resp.text[:180].strip()}")
            break

        try:
            payload = resp.json()
        except ValueError:
            if diag_out is not None:
                diag_out.append(f"JSON không hợp lệ: {resp.text[:140].strip()}")
            break

        if isinstance(payload, list):
            if not payload and diag_out is not None and not rows:
                diag_out.append(f"API trả về mảng rỗng [] (params={params})")
            rows.extend(payload)
            break

        batch = (
            payload.get("data")
            or payload.get("results")
            or payload.get("leaderboard")
            or payload.get("items")
            or []
        )
        if batch:
            rows.extend(batch)
        elif diag_out is not None and not rows:
            diag_out.append(f"HTTP 200 nhưng data rỗng (keys={list(payload.keys())}, params={params})")

        pag = payload.get("pagination") or {}
        nxt = pag.get("next_cursor") or payload.get("next_cursor")
        has_more = bool(pag.get("has_more", bool(nxt)))

        if max_items is not None and len(rows) >= max_items:
            rows = rows[:max_items]
            has_more_left = has_more
            break

        if not nxt or not has_more or nxt in seen_cursors or not batch:
            has_more_left = False
            break

        seen_cursors.add(nxt)
        params = {k: base_params[k] for k in anchor_keys}
        params["cursor"] = nxt
        has_more_left = True

    return rows, has_more_left


# ======================== STEP 1: EXPANDED LEADERBOARD V2 ========================
def _extract_wallet_addr(item: dict[str, Any]) -> str:
    """Trích xuất địa chỉ 0x bất kể API trả về user_id, proxy_wallet hay camelCase."""
    if not isinstance(item, dict):
        return ""
    for k in ("user_id", "proxy_wallet", "proxyWallet", "user", "wallet", "address", "trader", "userAddress"):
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
    category: str,
    rng_code: str,
    order_by: str,
    top_n: int,
    include_vol_merge: bool,
    workers: int,
) -> tuple[pd.DataFrame, str]:
    periods = ["month", "all"] if rng_code == "CROSS_MA" else [rng_code]
    orders = ["PNL", "VOL"] if include_vol_merge else [order_by]
    slices = [(p, o) for p in periods for o in orders]

    per_slice_n = top_n if len(slices) == 1 else max(40, int(math.ceil(top_n * 0.7)))
    page_lim = min(20, per_slice_n)
    max_pages = max(1, math.ceil(per_slice_n / page_lim)) + 1

    diag_logs: list[str] = []

    def _pull_slice(p_code: str, o_code: str) -> tuple[str, str, list[dict[str, Any]]]:
        raw, _ = fetch_v2_cursor(
            LEADERBOARD_URL,
            {"category": category, "time_period": p_code, "order_by": o_code, "limit": page_lim},
            max_pages=max_pages,
            max_items=per_slice_n,
            diag_out=diag_logs,
        )
        if not raw and p_code.islower():
            raw, _ = fetch_v2_cursor(
                LEADERBOARD_URL,
                {"category": category, "time_period": p_code.upper(), "order_by": o_code, "limit": page_lim},
                max_pages=max_pages,
                max_items=per_slice_n,
                diag_out=diag_logs,
            )
        return p_code, o_code, raw

    slice_outputs: list[tuple[str, str, list[dict[str, Any]]]] = []
    with ThreadPoolExecutor(max_workers=min(len(slices), workers)) as ex:
        futs = [ex.submit(_pull_slice, p, o) for p, o in slices]
        for fut in as_completed(futs):
            slice_outputs.append(fut.result())

    wallet_map: dict[str, dict[str, Any]] = {}
    raw_sample = ""
    for p_lbl, o_lbl, raw in slice_outputs:
        if raw and not raw_sample:
            raw_sample = str(raw[0])[:260]
        for idx, item in enumerate(raw, start=1):
            wallet = _extract_wallet_addr(item)
            if not wallet:
                continue
            pnl = sf(item.get("pnl") or item.get("total_pnl") or item.get("totalPnl"))
            vol = sf(item.get("vol") or item.get("volume") or item.get("total_volume") or item.get("totalVolume"))
            rank = int(sf(item.get("rank"), idx))
            uname = (
                str(
                    item.get("user_name")
                    or item.get("userName")
                    or item.get("name")
                    or item.get("pseudonym")
                    or ""
                ).strip()
                or f"{wallet[:6]}...{wallet[-4:]}"
            )
            pv_pct = round((pnl / vol * 100.0) if vol > 0 else 0.0, 2)

            prev = wallet_map.get(wallet)
            if prev is None or pnl > prev["pnl_usdc"]:
                wallet_map[wallet] = {
                    "rank": min(rank, prev["rank"]) if prev else rank,
                    "user_name": uname,
                    "wallet": wallet,
                    "pnl_usdc": round(pnl, 2),
                    "ui_volume_usdc": round(vol, 2),
                    "pnl_to_ui_vol_pct": pv_pct,
                    "source_slice": f"{p_lbl.upper()}/{o_lbl}",
                    "profile_url": f"https://polymarket.com/profile/{wallet}",
                }

    if not wallet_map:
        if raw_sample:
            err_msg = f"Không đọc được địa chỉ 0x từ mẫu JSON: {raw_sample}"
        elif diag_logs:
            err_msg = diag_logs[0]
        else:
            err_msg = "API trả về danh sách trống."
        return pd.DataFrame(), err_msg

    df = pd.DataFrame(wallet_map.values()).sort_values(["rank", "pnl_usdc"], ascending=[True, False])
    return df.head(top_n).reset_index(drop=True), ""


# ======================== LEDGER BUILDER & 4 PILLARS ========================
def _build_ledger(raw_pos: list[dict[str, Any]], raw_act: list[dict[str, Any]]) -> pd.DataFrame:
    if not raw_pos:
        return pd.DataFrame()

    act_by_tid: dict[str, dict[str, Any]] = {}
    act_by_co: dict[tuple[str, str], dict[str, Any]] = {}

    for a in raw_act:
        atype = str(a.get("type") or a.get("activity_type") or "").upper()
        side = str(a.get("side") or "").upper()
        ts = to_epoch(a.get("timestamp") or a.get("created_at"))
        usdc = sf(a.get("usdc_size") or a.get("amount_usdc") or a.get("amount"))
        if usdc <= 0:
            usdc = sf(a.get("size")) * sf(a.get("price"))
        tid = str(a.get("asset") or a.get("token_id") or a.get("asset_id") or "").strip()
        co = (str(a.get("condition_id") or "").strip(), str(a.get("outcome") or "").strip().lower())

        for store, key in ((act_by_tid, tid), (act_by_co, co)):
            if not key or (isinstance(key, tuple) and not key[0]):
                continue
            st_d = store.setdefault(
                key,
                {
                    "buys": 0,
                    "sells": 0,
                    "redeems": 0,
                    "buy_usdc": 0.0,
                    "buy_ts_w": 0.0,
                    "first_buy_ts": 0.0,
                    "last_exit_ts": 0.0,
                },
            )
            if atype == "TRADE" and side == "BUY":
                st_d["buys"] += 1
                st_d["buy_usdc"] += usdc
                if ts:
                    st_d["buy_ts_w"] += ts * max(usdc, 1.0)
                    if st_d["first_buy_ts"] == 0.0 or ts < st_d["first_buy_ts"]:
                        st_d["first_buy_ts"] = ts
            elif atype == "TRADE" and side == "SELL":
                st_d["sells"] += 1
                if ts and ts > st_d["last_exit_ts"]:
                    st_d["last_exit_ts"] = ts
            elif atype == "REDEEM":
                st_d["redeems"] += 1
                if ts and ts > st_d["last_exit_ts"]:
                    st_d["last_exit_ts"] = ts

    rows, seen_keys = [], set()
    ordered_pos = sorted(raw_pos, key=lambda x: 1 if str(x.get("status", "")).upper() == "OPEN" else 0)
    for p in ordered_pos:
        cid = str(p.get("condition_id") or "").strip()
        tid = str(p.get("token_id") or p.get("asset") or p.get("asset_id") or "").strip()
        outcome = str(p.get("outcome") or "").strip()
        status = str(p.get("status") or "OPEN").upper()
        key = (cid, tid or outcome.lower())
        if key in seen_keys:
            continue
        seen_keys.add(key)

        act = act_by_tid.get(tid) or act_by_co.get((cid, outcome.lower())) or {}
        avg_p = sf(p.get("avg_price"))
        cur_sz = sf(p.get("current_size"))
        entry_cost = sf(p.get("entry_cost_usdc"))
        true_cost = (
            entry_cost
            if entry_cost > 0
            else (act.get("buy_usdc", 0.0) if act.get("buy_usdc", 0.0) > 0 else cur_sz * avg_p)
        )
        # Bắt buộc theo chuẩn Data API v2: total_pnl = realized_pnl + unrealized_pnl
        total_pnl = sf(p.get("realized_pnl")) + sf(p.get("unrealized_pnl"))

        buys = int(act.get("buys", 0))
        sells = int(act.get("sells", 0))
        redeems = int(act.get("redeems", 0))
        has_act = (buys + sells + redeems) > 0

        hold_h = np.nan
        if buys > 0 and act.get("buy_ts_w", 0.0) > 0 and act.get("last_exit_ts", 0.0) > 0:
            vwap_buy_ts = act["buy_ts_w"] / max(act["buy_usdc"], float(buys))
            if act["last_exit_ts"] > vwap_buy_ts:
                hold_h = (act["last_exit_ts"] - vwap_buy_ts) / 3600.0

        ev_ts = (
            to_epoch(p.get("last_event_at"))
            or to_epoch(p.get("updated_at"))
            or to_epoch(p.get("created_at"))
            or (act.get("last_exit_ts") or act.get("first_buy_ts") or None)
        )

        if status == "OPEN":
            exit_style = "OPEN"
        elif not has_act:
            exit_style = "UNKNOWN"
        elif sells == 0:
            exit_style = "HOLD_TO_EXPIRY"
        elif redeems > 0:
            exit_style = "PARTIAL_SELL"
        else:
            exit_style = "SOLD_EARLY"

        rows.append(
            {
                "condition_id": cid,
                "token_id": tid,
                "outcome": outcome,
                "status": status,
                "avg_price": avg_p,
                "true_cost": true_cost,
                "total_pnl": total_pnl,
                "real_win": total_pnl > 0,
                "sell_count": sells,
                "has_act_match": has_act,
                "hold_hours": hold_h,
                "exit_style": exit_style,
                "event_ts": ev_ts if ev_ts else np.nan,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    cid_out_cnt = df[df["true_cost"] >= 10.0].groupby("condition_id")["outcome"].nunique()
    hedged_cids = set(cid_out_cnt[cid_out_cnt >= 2].index) - {""}
    df["is_hedged"] = df["condition_id"].isin(hedged_cids)
    return df


def _evaluate_4_pillars(
    pos_df: pd.DataFrame,
    cfg: dict[str, Any],
    cat_code: str,
    z_min_dyn: float,
    evt_max_z: float,
) -> dict[str, Any]:
    settled = pos_df[pos_df["status"] != "OPEN"].copy()
    open_df = pos_df[pos_df["status"] == "OPEN"].copy()
    if settled.empty:
        return {
            "gates": 0,
            "verdict": "❌ KHÔNG CÓ KÈO ĐÓNG",
            "maturity": "🌱 Rising (?T)",
            "flags": "Chưa có vị thế đã đóng",
            "z_score": 0.0,
            "deflated_z": -evt_max_z,
        }

    now_ts = time.time()
    min_size_req = float(cfg["min_med_pos_weather"] if cat_code == "WEATHER" else cfg["min_med_pos_other"])

    # Lưới 1: Median Size 30 ngày gần nhất (fallback toàn tập nếu < 10 kèo có timestamp trong 30d)
    recent_30d = settled[settled["event_ts"].notna() & (settled["event_ts"] >= now_ts - 30 * 86400)]
    if len(recent_30d) >= 10:
        med_pos = float(recent_30d["true_cost"].median())
        size_scope = "30d"
    else:
        med_pos = float(settled["true_cost"].median())
        size_scope = "all"

    matched = settled[settled["has_act_match"]]
    n_matched = len(matched)
    valid_hold = matched["hold_hours"].dropna()
    med_hold = float(valid_hold.median()) if len(valid_hold) >= 5 else np.nan
    live_cap_pct = (
        float(matched.loc[matched["hold_hours"] < cfg["live_cutoff_hours"], "true_cost"].sum())
        / max(float(matched["true_cost"].sum()), 1.0)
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

    # Lưới 2: Giữ ĐỒNG THỜI cả Zero-Sell (số kèo) & REDEEM PnL (tỷ trọng lãi)
    zero_sell_pct = float((matched["sell_count"] == 0).mean() * 100.0) if n_matched > 0 else 0.0
    matched_pos_pnl = float(matched.loc[matched["total_pnl"] > 0, "total_pnl"].sum())
    hold_pos_pnl = float(
        matched.loc[(matched["exit_style"] == "HOLD_TO_EXPIRY") & (matched["total_pnl"] > 0), "total_pnl"].sum()
    )
    redeem_pnl_pct = (hold_pos_pnl / matched_pos_pnl * 100.0) if matched_pos_pnl > 0 else 0.0

    f2: list[str] = []
    if zero_sell_pct < cfg["min_zero_sell_pct"]:
        f2.append(f"ZeroSell {zero_sell_pct:.0f}%<{cfg['min_zero_sell_pct']:.0f}%")
    if redeem_pnl_pct < cfg["min_hold_redeem"]:
        f2.append(f"REDEEM {redeem_pnl_pct:.0f}%<{cfg['min_hold_redeem']:.0f}%")
    g2_ok = len(f2) == 0

    # Lưới 3: True Edge, ROI & Z-score động theo N (gom cụm theo condition_id)
    tot_cost = float(settled["true_cost"].sum())
    tot_pnl = float(settled["total_pnl"].sum())
    roi_pct = (tot_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0

    p_clip = settled["avg_price"].clip(0.02, 0.98)
    w_entry = float((p_clip * settled["true_cost"]).sum() / max(tot_cost, 1.0)) * 100.0
    w_wr = float((settled["real_win"].astype(float) * settled["true_cost"]).sum() / max(tot_cost, 1.0)) * 100.0
    cap_edge = w_wr - w_entry

    settled["_std_row"] = settled["true_cost"].clip(lower=0.0) * np.sqrt((1.0 - p_clip) / p_clip)
    grp_cid = settled.groupby("condition_id", dropna=False).agg(pnl=("total_pnl", "sum"), std=("_std_row", "sum"))
    denom = float(np.sqrt((grp_cid["std"] ** 2).sum()))
    z_score = (tot_pnl / denom) if denom > 0 else 0.0
    deflated_z = z_score - evt_max_z

    f3: list[str] = []
    if roi_pct < cfg["min_true_roi"]:
        f3.append(f"ROI {roi_pct:+.1f}%<{cfg['min_true_roi']:.1f}%")
    if cap_edge < cfg["min_cap_edge"]:
        f3.append(f"Edge {cap_edge:+.1f}%<+{cfg['min_cap_edge']:.1f}%")
    if z_score < z_min_dyn:
        f3.append(f"Z {z_score:.2f}<{z_min_dyn:.2f}")
    g3_ok = len(f3) == 0

    # Lưới 4: Dải 20–80%, chặn >=85¢, Hedge, exTop5, OPEN PnL (KHÔNG chặn cứng theo tháng)
    core_cost = float(settled.loc[(settled["avg_price"] >= 0.20) & (settled["avg_price"] <= 0.80), "true_cost"].sum())
    core_pct = core_cost / max(tot_cost, 1.0) * 100.0
    high_fav_pct = float(settled.loc[settled["avg_price"] >= 0.85, "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
    hedged_pct = float(settled.loc[settled["is_hedged"], "true_cost"].sum()) / max(tot_cost, 1.0) * 100.0
    top5_pnl = float(settled.nlargest(5, "total_pnl")["total_pnl"].sum())
    ex_top5 = tot_pnl - top5_pnl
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

    ts_valid = settled["event_ts"].dropna()
    if len(ts_valid) >= 10:
        months = pd.to_datetime(ts_valid, unit="s", utc=True).dt.strftime("%Y-%m")
        m_pnl = settled.loc[ts_valid.index].groupby(months)["total_pnl"].sum()
        n_months = len(m_pnl)
        pos_months = int((m_pnl > 0).sum())
        if n_months >= 3 and pos_months >= 3:
            maturity = f"🏆 Mature ({pos_months}/{n_months}T)"
        elif n_months >= 2 and pos_months >= 2:
            maturity = f"🌿 Growing ({pos_months}/{n_months}T)"
        else:
            maturity = f"🌱 Rising ({pos_months}/{n_months}T)"
    else:
        maturity = "🌱 Rising (?T)"

    gates = int(g1_ok) + int(g2_ok) + int(g3_ok) + int(g4_ok)
    all_flags = f1 + f2 + f3 + f4
    if gates == 4:
        verdict = "🟢 ĐẠT CHUẨN 4/4"
    elif gates == 3:
        verdict = "🟡 SÁT CHUẨN 3/4"
    else:
        verdict = f"⚪ RỚT ({gates}/4)"

    hold_str = f"{med_hold:.1f}h" if not np.isnan(med_hold) else "—"
    return {
        "gates": gates,
        "verdict": verdict,
        "maturity": maturity,
        "med_pos": round(med_pos, 1),
        "n_settled": len(settled),
        "hold_redeem": f"{hold_str} • ZS {zero_sell_pct:.0f}% • RD {redeem_pnl_pct:.0f}%",
        "pnl_disp": f"${tot_pnl:+,.0f} ({roi_pct:+.1f}%)",
        "edge_z": f"{cap_edge:+.1f}% | Z={z_score:.2f} (Δ{deflated_z:+.2f})",
        "z_score": round(z_score, 3),
        "deflated_z": round(deflated_z, 3),
        "flags": " • ".join(all_flags) if all_flags else "Pass 4/4",
    }


# ======================== 3-TIER FAIL-FAST PIPELINE ========================
def _worker_tier1(wallet: str) -> tuple[str, list[dict[str, Any]]]:
    acts, _ = fetch_v2_cursor(ACTIVITY_URL, {"user": wallet, "limit": 100}, max_pages=1)
    return wallet, acts


def _worker_tier2(wallet: str) -> tuple[str, dict[str, Any]]:
    snap: dict[str, Any] = {}
    for st_name in ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST"):
        rows, more = fetch_v2_cursor(
            POSITIONS_URL, {"user": wallet, "status": st_name, "limit": 500}, max_pages=1
        )
        for r in rows:
            r.setdefault("status", st_name)
        snap[st_name] = {"rows": rows, "has_more": more}
    return wallet, snap


def _worker_tier3(
    wallet: str, t2_snap: dict[str, Any], max_act_pages: int, max_markets: int
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], bool]:
    max_pos_pages = max(2, math.ceil(max_markets / 500))
    all_pos: list[dict[str, Any]] = []
    is_truncated = False

    for st_name in ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST"):
        if t2_snap.get(st_name, {}).get("has_more", False):
            rows, still_more = fetch_v2_cursor(
                POSITIONS_URL,
                {"user": wallet, "status": st_name, "limit": 500},
                max_pages=max_pos_pages,
                max_items=max_markets,
            )
            if still_more:
                is_truncated = True
            for r in rows:
                r.setdefault("status", st_name)
            all_pos.extend(rows)
        else:
            all_pos.extend(t2_snap.get(st_name, {}).get("rows", []))

    open_rows, _ = fetch_v2_cursor(
        POSITIONS_URL, {"user": wallet, "status": "OPEN", "limit": 500}, max_pages=3, max_items=1500
    )
    for r in open_rows:
        r.setdefault("status", "OPEN")
    all_pos.extend(open_rows)

    full_act, _ = fetch_v2_cursor(
        ACTIVITY_URL, {"user": wallet, "limit": 500}, max_pages=max_act_pages
    )
    return wallet, all_pos, full_act, is_truncated


def run_finder_v8(
    cat_code: str,
    rng_code: str,
    order_by: str,
    top_n: int,
    include_vol_merge: bool,
    cfg: dict[str, Any],
    workers: int,
    cache: DiskCache,
    progress_cb: Callable[[float, str], None],
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # ---- BƯỚC 1: LEADERBOARD ----
    progress_cb(0.05, f"⏳ Bước 1: Kéo Top {top_n} Leaderboard ({cat_code} • {rng_code})...")
    df_lb, lb_err = step1_fetch_leaderboard(cat_code, rng_code, order_by, top_n, include_vol_merge, workers)
    if df_lb.empty:
        return {"error": f"Không kéo được Leaderboard từ Data API v2 ({lb_err})."}

    total_lb = len(df_lb)
    z_min_dyn, evt_max_z = calc_dynamic_z_min(total_lb, strict=bool(cfg["z_strict"]))

    skipped: list[dict[str, Any]] = []
    s1_pass: list[dict[str, Any]] = []
    for row in df_lb.to_dict("records"):
        if row["pnl_usdc"] < cfg["min_net_pnl"]:
            skipped.append(
                {**row, "gate": "Bước 1: Bề mặt", "reason": f"PnL ${row['pnl_usdc']:,.0f} < ${cfg['min_net_pnl']:,.0f}"}
            )
        elif row["pnl_to_ui_vol_pct"] < cfg["min_pv_pct"]:
            skipped.append(
                {**row, "gate": "Bước 1: Bề mặt", "reason": f"P/V {row['pnl_to_ui_vol_pct']:.1f}% < {cfg['min_pv_pct']:.1f}%"}
            )
        else:
            s1_pass.append(row)

    drop_s1 = len(skipped)
    cache_writes: list[tuple[str, Any]] = []

    # ---- TẦNG 1 (FAIL-FAST): ĐỘ TƯƠI & DIỆT SỚM BÁN NON ----
    t1_map: dict[str, list[dict[str, Any]]] = {}
    t1_todo: list[str] = []
    for r in s1_pass:
        c_val = cache.get(f"t1_act:{r['wallet']}")
        if c_val is not None:
            t1_map[r["wallet"]] = c_val
        else:
            t1_todo.append(r["wallet"])

    if t1_todo:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_tier1, w) for w in t1_todo]
            for fut in as_completed(futs):
                w, acts = fut.result()
                t1_map[w] = acts
                if acts:
                    cache_writes.append((f"t1_act:{w}", acts))
                done += 1
                progress_cb(
                    0.15 + 0.25 * (done / len(t1_todo)),
                    f"⚡ Tầng 1 (Fail-Fast): Sàng độ tươi & bán non {done}/{len(t1_todo)} ví...",
                )

    t1_pass: list[dict[str, Any]] = []
    now_ts = time.time()
    quick_zs_floor = max(35.0, float(cfg["min_zero_sell_pct"]) - 20.0)

    for row in s1_pass:
        w = row["wallet"]
        acts = t1_map.get(w, [])
        ts_list = [to_epoch(a.get("timestamp") or a.get("created_at")) for a in acts]
        valid_ts = [t for t in ts_list if t is not None]
        if not valid_ts:
            skipped.append({**row, "gate": "Tầng 1: Ngừng hoạt động", "reason": "Không có Activity gần đây"})
            continue

        days_inactive = max(0.0, (now_ts - max(valid_ts)) / 86400.0)
        if days_inactive > cfg["max_inactive_days"]:
            skipped.append(
                {**row, "gate": "Tầng 1: Độ tươi", "reason": f"Ngừng đánh {days_inactive:.1f}d > {cfg['max_inactive_days']:.0f}d"}
            )
            continue

        cid_sells: dict[str, int] = {}
        for a in acts:
            cid = str(a.get("condition_id") or "").strip()
            if not cid:
                continue
            cid_sells.setdefault(cid, 0)
            if str(a.get("type") or "").upper() == "TRADE" and str(a.get("side") or "").upper() == "SELL":
                cid_sells[cid] += 1

        if len(cid_sells) >= 10:
            q_zs = sum(1 for v in cid_sells.values() if v == 0) / len(cid_sells) * 100.0
            if q_zs < quick_zs_floor:
                skipped.append(
                    {
                        **row,
                        "gate": "Tầng 1: Bán sớm",
                        "reason": f"Quick Zero-Sell {q_zs:.0f}% < {quick_zs_floor:.0f}% (Lướt sóng)",
                    }
                )
                continue

        t1_pass.append(row)

    drop_t1 = len(s1_pass) - len(t1_pass)

    # ---- TẦNG 2 (FAIL-FAST): SNAPSHOT POSITIONS ----
    t2_snaps: dict[str, dict[str, Any]] = {}
    t2_todo: list[str] = []
    for r in t1_pass:
        c_val = cache.get(f"t2_snap:{r['wallet']}")
        if c_val is not None:
            t2_snaps[r["wallet"]] = c_val
        else:
            t2_todo.append(r["wallet"])

    if t2_todo:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_tier2, w) for w in t2_todo]
            for fut in as_completed(futs):
                w, snap = fut.result()
                t2_snaps[w] = snap
                cache_writes.append((f"t2_snap:{w}", snap))
                done += 1
                progress_cb(
                    0.45 + 0.25 * (done / len(t2_todo)),
                    f"⚡ Tầng 2 (Fail-Fast): Soi nhanh sổ lệnh {done}/{len(t2_todo)} ví...",
                )

    t2_pass: list[dict[str, Any]] = []
    for row in t1_pass:
        w = row["wallet"]
        snap = t2_snaps.get(w, {})
        all_snap_rows = (
            snap.get("CLOSED", {}).get("rows", [])
            + snap.get("REDEEMABLE", {}).get("rows", [])
            + snap.get("REDEEMABLE_LOST", {}).get("rows", [])
        )
        any_more = any(snap.get(k, {}).get("has_more", False) for k in ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST"))

        if not any_more and len(all_snap_rows) < cfg["min_markets"]:
            skipped.append(
                {**row, "gate": "Tầng 2: Cỡ mẫu", "reason": f"Chỉ có {len(all_snap_rows)} < {cfg['min_markets']} kèo đóng"}
            )
            continue

        if not any_more:
            quick_pnl = sum(sf(p.get("realized_pnl")) + sf(p.get("unrealized_pnl")) for p in all_snap_rows)
            if quick_pnl <= 0:
                skipped.append({**row, "gate": "Tầng 2: Âm ROI", "reason": f"Net PnL sổ cái ${quick_pnl:+,.0f} ≤ 0"})
                continue

        t2_pass.append(row)

    drop_t2 = len(t1_pass) - len(t2_pass)

    # ---- TẦNG 3 (DEEP AUDIT & ANTI-TRUNCATION): CHỈ CHẠY CHO NHÓM SỐNG SÓT ----
    t3_data: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], bool]] = {}
    t3_todo: list[str] = []
    for r in t2_pass:
        c_val = cache.get(f"t3_v83:{r['wallet']}")
        if c_val is not None:
            t3_data[r["wallet"]] = (c_val["pos"], c_val["act"], bool(c_val.get("truncated", False)))
        else:
            t3_todo.append(r["wallet"])

    if t3_todo:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_worker_tier3, w, t2_snaps[w], int(cfg["max_act_pages"]), int(cfg["max_markets"]))
                for w in t3_todo
            ]
            for fut in as_completed(futs):
                w, full_pos, full_act, is_tr = fut.result()
                t3_data[w] = (full_pos, full_act, is_tr)
                if full_pos:
                    cache_writes.append((f"t3_v83:{w}", {"pos": full_pos, "act": full_act, "truncated": is_tr}))
                done += 1
                progress_cb(
                    0.72 + 0.26 * (done / len(t3_todo)),
                    f"🔬 Tầng 3 (Kiểm toán 4 Lưới): Tải sâu {done}/{len(t3_todo)} ví tinh lọc...",
                )

    if cache_writes:
        cache.set_many(cache_writes)

    candidates: list[dict[str, Any]] = []
    for row in t2_pass:
        w = row["wallet"]
        full_pos, full_act, is_tr = t3_data.get(w, ([], [], False))
        settled_cnt = sum(1 for p in full_pos if str(p.get("status") or "").upper() != "OPEN")
        if is_tr or settled_cnt > int(cfg["max_markets"]):
            skipped.append(
                {
                    **row,
                    "gate": "Tầng 3: Chặn Bot / Cắt cụt",
                    "reason": f"Vượt trần > {int(cfg['max_markets']):,} kèo đóng (Tránh thiên lệch cắt cụt)",
                }
            )
            continue

        ledger = _build_ledger(full_pos, full_act)
        ev = _evaluate_4_pillars(ledger, cfg, cat_code, z_min_dyn, evt_max_z)
        if ev["gates"] >= 3:
            candidates.append(
                {
                    "rank": row["rank"],
                    "verdict": ev["verdict"],
                    "maturity": ev["maturity"],
                    "user_name": row["user_name"],
                    "wallet": w,
                    "med_pos": ev["med_pos"],
                    "n_settled": ev["n_settled"],
                    "hold_redeem": ev["hold_redeem"],
                    "pnl_disp": ev["pnl_disp"],
                    "edge_z": ev["edge_z"],
                    "profile_url": row["profile_url"],
                    "flags": ev["flags"],
                    "_gates": ev["gates"],
                    "_deflated_z": ev["deflated_z"],
                }
            )
        else:
            skipped.append({**row, "gate": f"Tầng 3 ({ev['gates']}/4)", "reason": ev["flags"]})

    cand_df = pd.DataFrame(candidates)
    if not cand_df.empty:
        cand_df = cand_df.sort_values(["_gates", "_deflated_z"], ascending=[False, False]).reset_index(drop=True)

    return {
        "cand_df": cand_df,
        "skipped_df": pd.DataFrame(skipped),
        "meta": {
            "cat": cat_code,
            "rng": rng_code,
            "total_lb": total_lb,
            "drop_s1": drop_s1,
            "drop_t1": drop_t1,
            "drop_t2": drop_t2,
            "t3_audited": len(t2_pass),
            "z_min_dyn": z_min_dyn,
            "evt_max_z": evt_max_z,
            "elapsed": round(time.perf_counter() - t0, 1),
            "scanned_at": datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y"),
        },
    }


# ======================== STREAMLIT UI ========================
cache_mgr = DiskCache()
if "scan_pack_v8" not in st.session_state:
    st.session_state["scan_pack_v8"] = None

with st.sidebar:
    st.header("🔒 Chế Độ Lọc (v8.3 Anti-Overfit)")
    preset_name = st.radio("Bộ luật khóa cứng:", options=list(STRATEGY_PRESETS.keys()), index=1)
    cfg = STRATEGY_PRESETS[preset_name]

    workers_in = st.slider(
        "Số luồng song song",
        min_value=8,
        max_value=36,
        value=DEFAULT_WORKERS,
        step=4,
        help="20–28 là tối ưu trên lõi requests. Giảm nếu gặp HTTP 429.",
    )

    st.divider()
    st.markdown(
        f"""
* **Bề mặt:** PnL ≥ `${cfg['min_net_pnl']:,.0f}` • P/V ≥ `{cfg['min_pv_pct']}%`
* **Tầng 1 (Fail-Fast):** Nghỉ ≤ `{int(cfg['max_inactive_days'])}d` • Diệt bán non sớm
* **Chống Cắt Cụt:** Loại thẳng ví vượt trần `>{int(cfg['max_markets']):,}` kèo đóng
* **Lưới 1 (Size 30d):** Weather ≥ `${cfg['min_med_pos_weather']:.0f}` • Khác ≥ `${cfg['min_med_pos_other']:.0f}` • Hold ≥ `{cfg['min_hold_hours']}h`
* **Lưới 2 (Hold):** Zero-Sell ≥ `{cfg['min_zero_sell_pct']:.0f}%` **VÀ** REDEEM ≥ `{cfg['min_hold_redeem']:.0f}%`
* **Lưới 3 (Edge):** ROI ≥ `{cfg['min_true_roi']}%` • Edge ≥ `+{cfg['min_cap_edge']}%` • **Z động theo Top N**
* **Lưới 4 (Rủi ro):** Dải `20–80%` ≥ `{cfg['min_core_band']:.0f}%` • Chặn `≥85¢`, Hedge, `exTop5 ≤ 0` • **Nhãn Mature/Rising**
        """
    )

    st.divider()
    cached_cnt = cache_mgr.count()
    st.caption(f"💾 SQLite Disk Cache (TTL 12h): **{cached_cnt:,}** bản ghi")
    if cached_cnt > 0 and st.button("🧹 Xóa SQLite Cache", use_container_width=True):
        cache_mgr.clear()
        st.toast("Đã dọn sạch SQLite Cache!")
        st.rerun()

st.title("⚡ Polymarket Pro Wallet Finder v8.3 (Fast 3-Tier)")

with st.expander("📖 Kiến trúc Phễu 3 Tầng & Chống Cắt Cụt (Chỉ đọc)", expanded=False):
    g1, g2, g3, g4 = st.columns(4)
    g1.markdown(
        "**1. Phễu Fail-Fast (>10x)**\n"
        "- Chạy trên lõi `requests` 24 luồng ổn định\n"
        "- Tầng 1 diệt ví ngủ đông & lướt sóng\n"
        "- Tầng 3 loại thẳng ví vượt trần `4,000` kèo (chống cắt cụt)"
    )
    g2.markdown(
        "**2. Z-Score Động theo N**\n"
        "- Tự tính nhiễu cực đại $\\mathbb{E}[\\max Z \\mid H_0]$\n"
        "- Quét càng sâu (Top 500–1,000), sàn Z tự nâng\n"
        "- Xếp hạng theo **Deflated Z**"
    )
    g3.markdown(
        "**3. Giữ nguyên 2 chân Lưới 2**\n"
        "- Zero-Sell (theo số kèo) chặn lướt sóng\n"
        "- REDEEM PnL (theo $) chặn ăn tiền từ bán non\n"
        "- Đảm bảo 100% copy được kiểu Hold-to-Expiry"
    )
    g4.markdown(
        "**4. Nhãn Mature / Rising**\n"
        "- Không bóp chết ví đang lên ở cửa Finder\n"
        "- Gắn nhãn `🏆 Mature`, `🌿 Growing`, `🌱 Rising`\n"
        "- Bắt buộc qua **Backtest Extractor** trước khi xuống tiền"
    )

c1, c2, c3, c4, c5, c6 = st.columns([2.0, 1.3, 0.9, 1.0, 1.1, 1.4])
cat_lbl = c1.selectbox("Category", options=list(CATEGORY_OPTIONS.keys()), index=0)
rng_lbl = c2.selectbox("Range", options=list(RANGE_OPTIONS.keys()), index=3)
order_by = c3.selectbox("Xếp hạng", options=["PNL", "VOL"], index=0)
top_n = c4.number_input("Top N", min_value=20, max_value=1000, value=500, step=50)
merge_vol = c5.checkbox("Gộp PNL+VOL", value=False, help="Quét gộp cả bảng PNL và VOL để đỡ sót ví")
c6.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
run_btn = c6.button("🚀 QUÉT NHANH", type="primary", use_container_width=True)

z_preview, em_preview = calc_dynamic_z_min(int(top_n), strict=bool(cfg["z_strict"]))
st.caption(
    f"📐 **Ngưỡng chống Overfit tự động cho Top {int(top_n)}:** "
    f"Nhiễu cực đại kỳ vọng `E[max Z] = {em_preview:.2f}` ➔ Sàn duyệt tự động **`Z ≥ {z_preview:.2f}`**"
)

if run_btn:
    cat_code = CATEGORY_OPTIONS[cat_lbl]
    rng_code = RANGE_OPTIONS[rng_lbl]
    pbar = st.progress(0.02, text="Khởi động bộ quét đa luồng Fail-Fast...")

    def _ui_progress(pct: float, msg: str) -> None:
        pbar.progress(min(0.99, max(0.01, pct)), text=msg)

    try:
        pack = run_finder_v8(
            cat_code=cat_code,
            rng_code=rng_code,
            order_by=order_by,
            top_n=int(top_n),
            include_vol_merge=merge_vol,
            cfg=cfg,
            workers=int(workers_in),
            cache=cache_mgr,
            progress_cb=_ui_progress,
        )
        pbar.empty()
        if "error" in pack:
            st.error(pack["error"])
        else:
            st.session_state["scan_pack_v8"] = pack
            st.rerun()
    except Exception as exc:
        pbar.empty()
        st.error(f"Lỗi thực thi: {exc}")

pack = st.session_state["scan_pack_v8"]
if pack:
    cand_df: pd.DataFrame = pack["cand_df"]
    skipped_df: pd.DataFrame = pack["skipped_df"]
    m = pack["meta"]

    pro_cnt = int((cand_df["_gates"] == 4).sum()) if not cand_df.empty else 0
    near_cnt = int((cand_df["_gates"] == 3).sum()) if not cand_df.empty else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🏆 Đạt Chuẩn 4/4", f"{pro_cnt} ví")
    m2.metric("🟡 Sát Chuẩn 3/4", f"{near_cnt} ví")
    m3.metric("📋 Đã quét / Z sàn", f"{m['total_lb']} ví", f"Z ≥ {m['z_min_dyn']:.2f} (E[max]={m['evt_max_z']:.2f})")
    m4.metric("⚡ Thời gian", f"{m['elapsed']}s", m["scanned_at"])

    st.caption(
        f"**Phễu Fail-Fast:** Tổng LB `{m['total_lb']}` ➔ "
        f"Rớt Bề mặt `-{m['drop_s1']}` ➔ "
        f"Tầng 1 (Ngủ đông/Bán sớm) `-{m['drop_t1']}` ➔ "
        f"Tầng 2 (Ít kèo/Âm ROI) `-{m['drop_t2']}` ➔ "
        f"Kiểm toán sâu Tầng 3 `{m['t3_audited']}` ví ➔ "
        f"**🏆 Đạt 4/4: `{pro_cnt}`** *(Sát chuẩn 3/4: {near_cnt})*"
    )

    st.subheader(f"🏆 Ứng Viên Copy-Trade ({len(cand_df)} ví đạt 3/4 – 4/4 • Xếp theo Deflated Z)")
    if cand_df.empty:
        st.info("Không có ví nào đạt chuẩn 3/4 – 4/4 trong tập quét này.")
    else:
        st.caption(
            "Copy địa chỉ `0x...` dán sang **Polymarket Backtest Extractor** để kiểm định độc lập 4 trục "
            "(IS/OOS 70/30, LOGO, Ma sát phí Taker, Bootstrap) trước khi cấp vốn."
        )
        disp_cols = [
            "rank", "verdict", "maturity", "user_name", "wallet",
            "med_pos", "n_settled", "hold_redeem", "pnl_disp", "edge_z", "profile_url",
        ]
        st.dataframe(
            cand_df[disp_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "rank": st.column_config.NumberColumn("Hạng", format="#%d", width="small"),
                "verdict": st.column_config.TextColumn("Kết luận", width="small"),
                "maturity": st.column_config.TextColumn("Độ dày", width="small"),
                "user_name": st.column_config.TextColumn("Tên ví", width="medium"),
                "wallet": st.column_config.TextColumn("Địa chỉ 0x", width="medium"),
                "med_pos": st.column_config.NumberColumn("Size 30d", format="$%,.0f", width="small"),
                "n_settled": st.column_config.NumberColumn("Kèo đóng", format="%d", width="small"),
                "hold_redeem": st.column_config.TextColumn("Hold • ZS • REDEEM", width="medium"),
                "pnl_disp": st.column_config.TextColumn("Net PnL (ROI)", width="small"),
                "edge_z": st.column_config.TextColumn("Edge | Z (ΔDeflated)", width="medium"),
                "profile_url": st.column_config.LinkColumn("Profile", display_text="Mở ↗", width="small"),
            },
        )

        if near_cnt > 0:
            near_df = cand_df[cand_df["_gates"] == 3][["user_name", "maturity", "wallet", "flags"]]
            with st.expander(f"🔍 Xem lưới bị thiếu của {near_cnt} ví Sát Chuẩn (3/4)", expanded=False):
                st.dataframe(near_df, use_container_width=True, hide_index=True)

    if not skipped_df.empty:
        with st.expander(f"⚪ Chi tiết toàn bộ {len(skipped_df)} ví bị loại", expanded=False):
            st.dataframe(
                skipped_df[["rank", "gate", "user_name", "wallet", "reason"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "rank": st.column_config.NumberColumn("Hạng", format="#%d", width="small"),
                    "gate": st.column_config.TextColumn("Cửa chặn", width="medium"),
                    "user_name": st.column_config.TextColumn("Tên ví", width="medium"),
                    "wallet": st.column_config.TextColumn("Địa chỉ 0x", width="medium"),
                    "reason": st.column_config.TextColumn("Lý do rớt", width="large"),
                },
            )
