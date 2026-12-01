import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import streamlit as st

st.set_page_config(
    page_title="Polymarket Pro Wallet Finder v7.1",
    page_icon="📡",
    layout="wide",
)

# ======================== CONSTANTS & API V2 ========================
BASE_V2_URL = "https://data-api.polymarket.com/v2"
LEADERBOARD_URL = f"{BASE_V2_URL}/leaderboard"
POSITIONS_URL = f"{BASE_V2_URL}/positions"
ACTIVITY_URL = f"{BASE_V2_URL}/activity"

VN_TZ = timezone(timedelta(hours=7))
EVM_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
_THREAD_LOCAL = threading.local()
_STD_NORM = NormalDist(0.0, 1.0)
EULER_GAMMA = 0.5772156649

AUDIT_WINDOW_DAYS = 180
SETTLED_STATUSES = ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST", "MERGEABLE")

# Chuẩn chữ thường của Data API v2 /v2/leaderboard
CATEGORY_OPTIONS: dict[str, str] = {
    "Weather (Thời tiết & Nhiệt độ)": "weather",
    "Esports (CS2, Dota 2, LoL...)": "esports",
    "Sports (NBA, Tennis, Bóng đá...)": "sports",
    "Politics (Chính trị & Bầu cử)": "politics",
    "Crypto (Tiền mã hóa)": "crypto",
    "Finance (Chỉ số, Cổ phiếu, Vàng)": "finance",
    "Economics (Fed, CPI, GDP)": "economics",
    "Culture (Văn hóa & Giải trí)": "culture",
    "Mentions (Từ khóa & Phát ngôn)": "mentions",
    "Tech (Công nghệ & AI)": "tech",
    "All Categories (Toàn sàn)": "overall",
}

RANGE_OPTIONS: dict[str, str] = {
    "Today (24h)": "day",
    "Weekly (7d)": "week",
    "Monthly (30d)": "month",
    "All Time": "all",
}

# Tách sàn vốn trung vị theo độ dày thanh khoản từng Category
CATEGORY_MIN_MED_POS: dict[str, tuple[float, float]] = {
    "weather": (40.0, 25.0),
    "mentions": (100.0, 50.0),
    "culture": (100.0, 50.0),
    "economics": (150.0, 75.0),
}

# Khóa cứng bậc tự do tham số (Anti-Overfit Presets)
STRATEGY_PRESETS: dict[str, dict[str, Any]] = {
    "Chuẩn Copy-Trade (4/4)": {
        "min_net_pnl": 1000.0,
        "min_pv_pct": 3.0,
        "min_markets": 80,
        "min_n_eff": 60.0,
        "max_30d_markets": 600,
        "max_30d_buys": 1500,
        "max_dead_open": 1500,
        "max_inactive_days": 7.0,
        "min_active_months": 3,
        "min_trades_per_month": 10,
        "min_med_pos_usdc": 300.0,
        "min_hold_hours": 3.0,
        "live_cutoff_hours": 1.5,
        "max_live_cap_pct": 20.0,
        "min_act_matched": 25,
        "min_hold_redeem": 80.0,
        "min_zero_sell_pct": 75.0,
        "min_true_roi": 4.0,
        "min_cap_edge": 3.0,
        "min_z_score": 2.00,
        "max_w_entry": 78.0,
        "min_core_band": 70.0,
        "max_high_fav": 15.0,
        "max_hedged_pct": 10.0,
        "require_ex_top5": True,
        "require_open_net_positive": True,
        "require_both_halves_pos": True,
        "min_pos_month_ratio": 0.66,
        "max_pos_pages_per_status": 4,
        "max_act_pages": 6,
    },
    "Nới lỏng Săn Gem (3/4+)": {
        "min_net_pnl": 800.0,
        "min_pv_pct": 2.5,
        "min_markets": 50,
        "min_n_eff": 40.0,
        "max_30d_markets": 800,
        "max_30d_buys": 2000,
        "max_dead_open": 1500,
        "max_inactive_days": 14.0,
        "min_active_months": 1,
        "min_trades_per_month": 10,
        "min_med_pos_usdc": 150.0,
        "min_hold_hours": 2.5,
        "live_cutoff_hours": 1.5,
        "max_live_cap_pct": 25.0,
        "min_act_matched": 20,
        "min_hold_redeem": 75.0,
        "min_zero_sell_pct": 70.0,
        "min_true_roi": 3.5,
        "min_cap_edge": 2.5,
        "min_z_score": 1.65,
        "max_w_entry": 80.0,
        "min_core_band": 65.0,
        "max_high_fav": 20.0,
        "max_hedged_pct": 12.0,
        "require_ex_top5": True,
        "require_open_net_positive": True,
        "require_both_halves_pos": False,
        "min_pos_month_ratio": 0.50,
        "max_pos_pages_per_status": 4,
        "max_act_pages": 5,
    },
}


# ======================== HTTP & MATH HELPERS ========================
def get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        retry_cfg = Retry(
            total=3,
            backoff_factor=0.6,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=retry_cfg)
        sess.mount("https://", adapter)
        sess.headers.update({"Accept": "application/json", "User-Agent": "Polymarket-Wallet-Finder/7.1"})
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


def to_epoch(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        ts = float(val)
        if math.isnan(ts) or math.isinf(ts) or ts <= 0:
            return None
        return ts / 1000.0 if ts > 1e11 else ts
    s = str(val).strip()
    if s.isdigit():
        ts = float(s)
        return ts / 1000.0 if ts > 1e11 else ts
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def expected_max_z_h0(num_trials: int) -> float:
    """Bailey & López de Prado (2014): E[max Z | H0] khi quét M ví độc lập."""
    m = max(int(num_trials), 2)
    z1 = _STD_NORM.inv_cdf(1.0 - 1.0 / m)
    z2 = _STD_NORM.inv_cdf(1.0 - 1.0 / (m * math.e))
    return (1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2


def get_effective_cfg(preset_name: str, cat_code: str) -> dict[str, Any]:
    cfg = dict(STRATEGY_PRESETS[preset_name])
    if cat_code in CATEGORY_MIN_MED_POS:
        idx = 0 if "Chuẩn" in preset_name else 1
        cfg["min_med_pos_usdc"] = CATEGORY_MIN_MED_POS[cat_code][idx]
    return cfg


def fetch_v2_cursor(
    endpoint: str,
    base_params: dict[str, Any],
    max_pages: int = 4,
    max_items: int | None = None,
    stop_before_ts: float | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Kéo dữ liệu chuẩn Polymarket Data API v2 (Cursor-only, dừng sớm theo timestamp)."""
    sess = get_http_session()
    params = dict(base_params)
    anchor_keys = [k for k in ("user", "status") if k in params]
    rows: list[dict[str, Any]] = []
    seen_cursors: set[str] = set()
    capped = False

    for page_idx in range(max_pages):
        try:
            resp = sess.get(endpoint, params=params, timeout=15)
            if resp.status_code == 429:
                time.sleep(1.2)
                resp = sess.get(endpoint, params=params, timeout=15)
            if not resp.ok:
                break
            payload = resp.json()
        except Exception:
            break

        batch = payload.get("data") if isinstance(payload, dict) else payload
        if not batch:
            break
        rows.extend(batch)

        if max_items is not None and len(rows) >= max_items:
            rows = rows[:max_items]
            break

        if stop_before_ts is not None:
            batch_ts = [
                t
                for r in batch
                if (t := to_epoch(r.get("timestamp") or r.get("last_event_at") or r.get("updated_at") or r.get("created_at"))) is not None
            ]
            if batch_ts and min(batch_ts) < stop_before_ts:
                break

        if not isinstance(payload, dict):
            break
        pag = payload.get("pagination") or {}
        nxt = pag.get("next_cursor") or payload.get("next_cursor")
        has_more = pag.get("has_more", bool(nxt))
        if not nxt or not has_more or nxt in seen_cursors:
            break

        if page_idx == max_pages - 1:
            capped = True
            break

        seen_cursors.add(nxt)
        params = {k: base_params[k] for k in anchor_keys}
        params["cursor"] = nxt

    return rows, capped


# ======================== BƯỚC 1: LEADERBOARD V2 (FIXED) ========================
def step1_fetch_leaderboard(
    category: str, time_period: str, sort_by: str, top_n: int
) -> tuple[pd.DataFrame, str]:
    """Gọi 1 request duy nhất tới /v2/leaderboard (hỗ trợ limit <= 1000) và báo rõ lỗi nếu hỏng."""
    sess = get_http_session()
    params = {
        "category": category.lower(),
        "time_period": time_period.lower(),
        "sort_by": sort_by.upper(),
        "limit": min(1000, int(top_n)),
    }
    try:
        resp = sess.get(LEADERBOARD_URL, params=params, timeout=15)
        if resp.status_code == 429:
            time.sleep(1.5)
            resp = sess.get(LEADERBOARD_URL, params=params, timeout=15)
        if not resp.ok:
            return pd.DataFrame(), f"HTTP {resp.status_code} từ `/v2/leaderboard`: {resp.text[:250]}"
        payload = resp.json()
    except Exception as exc:
        return pd.DataFrame(), f"Lỗi kết nối `/v2/leaderboard`: {exc}"

    raw = payload.get("data") if isinstance(payload, dict) else payload
    if not raw:
        return pd.DataFrame(), f"API trả về danh sách rỗng cho `{category}` / `{time_period}` / `{sort_by}`."

    rows, seen = [], set()
    for idx, item in enumerate(raw[: int(top_n)], start=1):
        wallet = str(
            item.get("user_id")
            or item.get("proxy_wallet")
            or item.get("proxyWallet")
            or item.get("user")
            or ""
        ).strip().lower()
        if not EVM_ADDR_RE.match(wallet) or wallet in seen:
            continue
        seen.add(wallet)

        pnl = sf(item.get("pnl"))
        vol = sf(item.get("volume") or item.get("vol"))
        uname = (
            str(item.get("user_name") or item.get("userName") or item.get("name") or "").strip()
            or f"{wallet[:6]}...{wallet[-4:]}"
        )
        rows.append(
            {
                "rank": int(sf(item.get("rank"), idx)),
                "user_name": uname,
                "wallet": wallet,
                "pnl_usdc": round(pnl, 2),
                "ui_volume_usdc": round(vol, 2),
                "pnl_to_ui_vol_pct": round((pnl / vol * 100.0) if vol > 0 else 0.0, 2),
                "profile_url": f"https://polymarket.com/profile/{wallet}",
            }
        )

    if not rows:
        sample_keys = list(raw[0].keys()) if isinstance(raw[0], dict) else []
        return pd.DataFrame(), f"Không đọc được địa chỉ ví 0x... (các trường API trả về: `{sample_keys}`)."

    return pd.DataFrame(rows).sort_values("rank").reset_index(drop=True), ""


# ======================== BƯỚC 2: ROLLING 30D PROBE & CACHE ========================
def _probe_wallet(wallet: str, cfg: dict[str, Any]) -> dict[str, Any]:
    now_ts = time.time()
    cutoff_30d = now_ts - 30.0 * 86400.0
    cutoff_audit = now_ts - AUDIT_WINDOW_DAYS * 86400.0

    # 1. Quét Activity 30 ngày gần nhất (dừng sớm ngay khi qua mốc 30d) để chặn Bot HFT / Spam
    recent_acts, act_capped = fetch_v2_cursor(
        ACTIVITY_URL,
        {"user": wallet, "limit": 500},
        max_pages=4,
        stop_before_ts=cutoff_30d,
    )

    days_since_last: float | None = None
    cids_30d: set[str] = set()
    buys_30d = 0
    for a in recent_acts:
        ts = to_epoch(a.get("timestamp") or a.get("created_at"))
        if ts is not None:
            age_d = max(0.0, (now_ts - ts) / 86400.0)
            if days_since_last is None or age_d < days_since_last:
                days_since_last = age_d
            if ts < cutoff_30d:
                continue
        cid = str(a.get("condition_id") or "").strip()
        if cid:
            cids_30d.add(cid)
        if str(a.get("type") or "").upper() == "TRADE" and str(a.get("side") or "").upper() == "BUY":
            buys_30d += 1

    if days_since_last is None or days_since_last > float(cfg["max_inactive_days"]):
        return {
            "days_since_last": days_since_last,
            "markets_30d": len(cids_30d),
            "buys_30d": buys_30d,
            "act_capped_30d": act_capped,
            "seed_acts": recent_acts,
            "raw_positions": [],
            "settled_count": 0,
            "dead_open": 0,
            "early_reject": f"Ngủ đông ({days_since_last:.1f}d > {cfg['max_inactive_days']:.0f}d)" if days_since_last is not None else "Không có Activity",
        }

    if act_capped or len(cids_30d) > int(cfg["max_30d_markets"]) or buys_30d > int(cfg["max_30d_buys"]):
        return {
            "days_since_last": days_since_last,
            "markets_30d": len(cids_30d),
            "buys_30d": buys_30d,
            "act_capped_30d": act_capped,
            "seed_acts": recent_acts,
            "raw_positions": [],
            "settled_count": 0,
            "dead_open": 0,
            "early_reject": f"Bot/HFT 30 ngày ({len(cids_30d)} mkts, {buys_30d} buys{'+' if act_capped else ''})",
        }

    # 2. Kéo Positions cửa sổ 180 ngày
    max_p = int(cfg["max_pos_pages_per_status"])
    raw_pos: list[dict[str, Any]] = []
    for st_name in (*SETTLED_STATUSES, "OPEN"):
        batch, _ = fetch_v2_cursor(
            POSITIONS_URL,
            {"user": wallet, "status": st_name, "limit": 500},
            max_pages=max_p if st_name != "OPEN" else 3,
            stop_before_ts=cutoff_audit if st_name != "OPEN" else None,
        )
        for item in batch:
            item.setdefault("status", st_name)
        raw_pos.extend(batch)

    settled_cids: set[str] = set()
    dead_open = 0
    for p in raw_pos:
        st_u = str(p.get("status") or "OPEN").upper()
        if st_u == "OPEN":
            cur_p = sf(p.get("current_price") or p.get("curPrice"))
            if cur_p <= 0.02 or cur_p >= 0.98:
                dead_open += 1
        else:
            cid = str(p.get("condition_id") or "").strip()
            if cid:
                settled_cids.add(cid)

    return {
        "days_since_last": days_since_last,
        "markets_30d": len(cids_30d),
        "buys_30d": buys_30d,
        "act_capped_30d": act_capped,
        "seed_acts": recent_acts,
        "raw_positions": raw_pos,
        "settled_count": len(settled_cids),
        "dead_open": dead_open,
        "early_reject": "",
    }


def step2_surface_filter(
    df_s1: pd.DataFrame,
    cfg: dict[str, Any],
    wallet_cache: dict[str, dict],
    progress_cb=None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    passed_2a, skipped = [], []
    for _, r in df_s1.iterrows():
        if r["pnl_usdc"] < float(cfg["min_net_pnl"]):
            skipped.append({"rank": r["rank"], "user_name": r["user_name"], "wallet": r["wallet"], "gate": "Bước 2A: Bề mặt", "reason": f"PnL ${r['pnl_usdc']:,.0f} < ${cfg['min_net_pnl']:,.0f}"})
        elif r["pnl_to_ui_vol_pct"] < float(cfg["min_pv_pct"]):
            skipped.append({"rank": r["rank"], "user_name": r["user_name"], "wallet": r["wallet"], "gate": "Bước 2A: Sàn P/V", "reason": f"P/V {r['pnl_to_ui_vol_pct']:.2f}% < {cfg['min_pv_pct']}%"})
        else:
            passed_2a.append(r)

    to_probe = [r["wallet"] for r in passed_2a if r["wallet"] not in wallet_cache]
    done = len(passed_2a) - len(to_probe)
    if to_probe:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(_probe_wallet, w, cfg): w for w in to_probe}
            for fut in as_completed(futs):
                w = futs[fut]
                try:
                    wallet_cache[w] = fut.result()
                except Exception:
                    wallet_cache[w] = {"early_reject": "Lỗi API probe", "raw_positions": [], "seed_acts": []}
                done += 1
                if progress_cb:
                    progress_cb(done, len(passed_2a))

    passed_2b = []
    for r in passed_2a:
        w = r["wallet"]
        info = wallet_cache.get(w, {})
        if info.get("early_reject"):
            skipped.append({"rank": r["rank"], "user_name": r["user_name"], "wallet": w, "gate": "Bước 2B: Rolling 30d", "reason": info["early_reject"]})
        elif int(info.get("dead_open", 0)) > int(cfg["max_dead_open"]):
            skipped.append({"rank": r["rank"], "user_name": r["user_name"], "wallet": w, "gate": "Bước 2B: Xác OPEN", "reason": f"Xác OPEN {info['dead_open']} > {cfg['max_dead_open']}"})
        elif int(info.get("settled_count", 0)) < int(cfg["min_markets"]):
            skipped.append({"rank": r["rank"], "user_name": r["user_name"], "wallet": w, "gate": "Bước 2B: Cỡ mẫu", "reason": f"Chỉ có {info.get('settled_count', 0)} kèo đóng < {cfg['min_markets']}"})
        else:
            passed_2b.append(r)

    return pd.DataFrame(passed_2b).reset_index(drop=True) if passed_2b else pd.DataFrame(), skipped


# ======================== BƯỚC 3: LEDGER 180D & 4 LƯỚI LỌC ========================
def _build_ledger(raw_pos: list[dict[str, Any]], raw_act: list[dict[str, Any]]) -> pd.DataFrame:
    if not raw_pos:
        return pd.DataFrame()

    now_ts = time.time()
    cutoff_audit = now_ts - AUDIT_WINDOW_DAYS * 86400.0

    act_by_tid: dict[str, dict[str, Any]] = {}
    act_by_co: dict[tuple[str, str], dict[str, Any]] = {}

    for a in raw_act:
        atype = str(a.get("type") or "").upper()
        side = str(a.get("side") or "").upper()
        ts = to_epoch(a.get("timestamp") or a.get("created_at"))
        usdc = sf(a.get("usdc_size") or a.get("amount_usdc"))
        if usdc <= 0:
            usdc = sf(a.get("size")) * sf(a.get("price"))
        tid = str(a.get("asset") or a.get("token_id") or "").strip()
        co = (str(a.get("condition_id") or "").strip(), str(a.get("outcome") or "").strip().lower())

        for store, key in ((act_by_tid, tid), (act_by_co, co)):
            if not key or (isinstance(key, tuple) and not key[0]):
                continue
            st_d = store.setdefault(
                key,
                {"buys": 0, "sells": 0, "redeems": 0, "buy_usdc": 0.0, "buy_ts_w": 0.0, "first_ts": 0.0, "last_exit_ts": 0.0},
            )
            if ts:
                if st_d["first_ts"] == 0.0 or ts < st_d["first_ts"]:
                    st_d["first_ts"] = ts
            if atype == "TRADE" and side == "BUY":
                st_d["buys"] += 1
                st_d["buy_usdc"] += usdc
                if ts:
                    st_d["buy_ts_w"] += ts * max(usdc, 1.0)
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
        tid = str(p.get("token_id") or "").strip()
        outcome = str(p.get("outcome") or "").strip()
        status = str(p.get("status") or "OPEN").upper()
        key = (cid, tid or outcome.lower())
        if key in seen_keys:
            continue
        seen_keys.add(key)

        act = act_by_tid.get(tid) or act_by_co.get((cid, outcome.lower())) or {}
        pos_ts = (
            to_epoch(p.get("last_event_at"))
            or to_epoch(p.get("updated_at"))
            or to_epoch(p.get("created_at"))
            or (act.get("last_exit_ts") if act.get("last_exit_ts", 0.0) > 0 else None)
            or (act.get("first_ts") if act.get("first_ts", 0.0) > 0 else None)
        )

        if status != "OPEN" and pos_ts is not None and pos_ts < cutoff_audit:
            continue

        avg_p = sf(p.get("avg_price"))
        cur_sz = sf(p.get("current_size"))
        entry_cost = sf(p.get("entry_cost_usdc"))
        true_cost = entry_cost if entry_cost > 0 else (act.get("buy_usdc", 0.0) if act.get("buy_usdc", 0.0) > 0 else cur_sz * avg_p)
        total_pnl = sf(p.get("realized_pnl")) + sf(p.get("unrealized_pnl"))

        buys, sells, redeems = int(act.get("buys", 0)), int(act.get("sells", 0)), int(act.get("redeems", 0))
        has_act = (buys + sells + redeems) > 0
        hold_h = np.nan
        if buys > 0 and act.get("buy_ts_w", 0.0) > 0 and act.get("last_exit_ts", 0.0) > 0:
            vwap_buy_ts = act["buy_ts_w"] / max(act["buy_usdc"], float(buys))
            if act["last_exit_ts"] > vwap_buy_ts:
                hold_h = (act["last_exit_ts"] - vwap_buy_ts) / 3600.0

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

        month_str = (
            datetime.fromtimestamp(pos_ts, tz=VN_TZ).strftime("%Y-%m")
            if pos_ts is not None
            else "Unknown"
        )

        rows.append(
            {
                "condition_id": cid,
                "token_id": tid,
                "outcome": outcome,
                "status": status,
                "event_ts": pos_ts if pos_ts is not None else np.nan,
                "month": month_str,
                "avg_price": avg_p,
                "true_cost": true_cost,
                "total_pnl": total_pnl,
                "real_win": total_pnl > 0,
                "sell_count": sells,
                "has_act_match": has_act,
                "hold_hours": hold_h,
                "exit_style": exit_style,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    cid_out_cnt = df[df["true_cost"] >= 10.0].groupby("condition_id")["outcome"].nunique()
    hedged_cids = set(cid_out_cnt[cid_out_cnt >= 2].index) - {""}
    df["is_hedged"] = df["condition_id"].isin(hedged_cids)
    return df


def _evaluate_4_pillars(pos_df: pd.DataFrame, cfg: dict[str, Any], top_n_scanned: int) -> dict[str, Any]:
    settled = pos_df[(pos_df["status"] != "OPEN") & (pos_df["true_cost"] > 0.05)].copy()
    open_df = pos_df[pos_df["status"] == "OPEN"].copy()

    if settled.empty:
        return {"passed": False, "gates": 0, "verdict": "❌ KHÔNG CÓ KÈO ĐÓNG", "flags": "Chưa có vị thế tất toán trong 180d"}

    tot_cost = float(settled["true_cost"].sum())
    tot_pnl = float(settled["total_pnl"].sum())
    open_pnl = float(open_df["total_pnl"].sum()) if not open_df.empty else 0.0

    cond_df = (
        settled.groupby("condition_id", dropna=False)
        .agg(
            cost=("true_cost", "sum"),
            pnl=("total_pnl", "sum"),
            w_p=("avg_price", lambda s: float(np.average(s, weights=settled.loc[s.index, "true_cost"]))),
            event_ts=("event_ts", "max"),
            month=("month", "last"),
        )
        .reset_index()
    )

    c_arr = cond_df["cost"].values
    n_eff = float((c_arr.sum() ** 2) / np.sum(c_arr ** 2)) if np.sum(c_arr ** 2) > 0 else 0.0

    valid_m = cond_df[cond_df["month"] != "Unknown"]
    m_agg = valid_m.groupby("month").agg(n=("pnl", "count"), pnl=("pnl", "sum"))
    active_m_df = m_agg[m_agg["n"] >= int(cfg["min_trades_per_month"])]
    active_months = len(active_m_df)
    pos_months = int((active_m_df["pnl"] > 0).sum()) if active_months > 0 else 0
    pos_month_ratio = (pos_months / active_months) if active_months > 0 else 0.0

    ts_cond = cond_df.dropna(subset=["event_ts"]).sort_values("event_ts")
    if len(ts_cond) >= 20:
        mid = len(ts_cond) // 2
        h1_pnl = float(ts_cond.iloc[:mid]["pnl"].sum())
        h2_pnl = float(ts_cond.iloc[mid:]["pnl"].sum())
        both_halves_pos = (h1_pnl > 0) and (h2_pnl > 0)
        split_label = f"{'2/2' if both_halves_pos else '1/2'} nửa+"
    else:
        both_halves_pos = True
        split_label = "N/A"

    # ---- LƯỚI 1: Quy mô, Timing & Độ dài lịch sử ----
    med_pos = float(settled["true_cost"].median())
    matched = settled[settled["has_act_match"]]
    act_matched = len(matched)
    valid_holds = matched["hold_hours"].dropna()
    med_hold = float(valid_holds.median()) if not valid_holds.empty else 0.0
    live_cap_pct = (
        float(matched.loc[matched["hold_hours"] < float(cfg["live_cutoff_hours"]), "true_cost"].sum())
        / max(float(matched["true_cost"].sum()), 1.0)
        * 100.0
        if not matched.empty
        else 100.0
    )

    f1 = []
    if med_pos < float(cfg["min_med_pos_usdc"]):
        f1.append(f"Size ${med_pos:.0f}<${cfg['min_med_pos_usdc']:.0f}")
    if act_matched < int(cfg["min_act_matched"]):
        f1.append(f"Khớp Act {act_matched}<{cfg['min_act_matched']}")
    if med_hold < float(cfg["min_hold_hours"]):
        f1.append(f"Hold {med_hold:.1f}h<{cfg['min_hold_hours']}h")
    if live_cap_pct > float(cfg["max_live_cap_pct"]):
        f1.append(f"Live {live_cap_pct:.0f}%>{cfg['max_live_cap_pct']:.0f}%")
    if active_months < int(cfg["min_active_months"]):
        f1.append(f"Lịch sử {active_months}T<{cfg['min_active_months']}T")
    g1_ok = len(f1) == 0

    # ---- LƯỚI 2: Diamond Hands (Hold-to-Expiry) ----
    if act_matched > 0:
        zero_sell_pct = float((matched["sell_count"] == 0).mean() * 100.0)
        hold_redeem_pct = float((matched["exit_style"] == "HOLD_TO_EXPIRY").mean() * 100.0)
    else:
        zero_sell_pct, hold_redeem_pct = 0.0, 0.0

    f2 = []
    if zero_sell_pct < float(cfg["min_zero_sell_pct"]):
        f2.append(f"ZeroSell {zero_sell_pct:.0f}%<{cfg['min_zero_sell_pct']:.0f}%")
    if hold_redeem_pct < float(cfg["min_hold_redeem"]):
        f2.append(f"REDEEM {hold_redeem_pct:.0f}%<{cfg['min_hold_redeem']:.0f}%")
    g2_ok = len(f2) == 0

    # ---- LƯỚI 3: True Edge, N_eff & Deflated Z-score ----
    true_roi = (tot_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0
    p_clip = settled["avg_price"].clip(0.02, 0.98)
    shares = settled["true_cost"] / p_clip
    tot_shares = float(shares.sum())
    win_shares = float(shares[settled["real_win"]].sum())
    w_entry_share = (tot_cost / tot_shares) if tot_shares > 0 else 0.5
    cap_edge = ((win_shares / tot_shares) - w_entry_share) * 100.0 if tot_shares > 0 else 0.0

    p_cond = cond_df["w_p"].clip(0.02, 0.98).values
    var_sum = float(np.sum((c_arr ** 2) * (1.0 - p_cond) / p_cond))
    z_raw = float(cond_df["pnl"].sum()) / math.sqrt(var_sum) if var_sum > 0 else 0.0
    e_max_z = expected_max_z_h0(top_n_scanned)
    z_deflated = z_raw - e_max_z

    f3 = []
    if true_roi < float(cfg["min_true_roi"]):
        f3.append(f"ROI {true_roi:.1f}%<{cfg['min_true_roi']}%")
    if cap_edge < float(cfg["min_cap_edge"]):
        f3.append(f"Edge {cap_edge:+.1f}%<{cfg['min_cap_edge']}%")
    if n_eff < float(cfg["min_n_eff"]):
        f3.append(f"Neff {n_eff:.0f}<{cfg['min_n_eff']:.0f}")
    if z_raw < float(cfg["min_z_score"]):
        f3.append(f"Z {z_raw:.2f}<{cfg['min_z_score']}")
    g3_ok = len(f3) == 0

    # ---- LƯỚI 4: Chống Hình Sin, Dải 20–80% & Rủi ro ----
    w_entry = float((settled["avg_price"] * settled["true_cost"]).sum() / tot_cost * 100.0) if tot_cost > 0 else 50.0
    core_band_pct = float(settled.loc[(settled["avg_price"] >= 0.20) & (settled["avg_price"] <= 0.80), "true_cost"].sum() / tot_cost * 100.0)
    high_fav_pct = float(settled.loc[settled["avg_price"] > 0.85, "true_cost"].sum() / tot_cost * 100.0)
    hedged_pct = float(settled.loc[settled["is_hedged"], "true_cost"].sum() / tot_cost * 100.0)
    top5_pnl = float(cond_df.nlargest(5, "pnl")["pnl"].sum())
    ex_top5 = tot_pnl - top5_pnl

    f4 = []
    if w_entry > float(cfg["max_w_entry"]):
        f4.append(f"WEntry {w_entry:.0f}¢>{cfg['max_w_entry']:.0f}¢")
    if core_band_pct < float(cfg["min_core_band"]):
        f4.append(f"Core20-80 {core_band_pct:.0f}%<{cfg['min_core_band']:.0f}%")
    if high_fav_pct > float(cfg["max_high_fav"]):
        f4.append(f">85¢ {high_fav_pct:.0f}%>{cfg['max_high_fav']:.0f}%")
    if hedged_pct > float(cfg["max_hedged_pct"]):
        f4.append(f"Hedge {hedged_pct:.0f}%>{cfg['max_hedged_pct']:.0f}%")
    if cfg["require_ex_top5"] and ex_top5 <= 0:
        f4.append(f"exTop5 ${ex_top5:+,.0f}≤0")
    if cfg["require_open_net_positive"] and (tot_pnl + open_pnl) <= 0:
        f4.append(f"Gồng lỗ OPEN ${open_pnl:+,.0f}")
    if cfg["require_both_halves_pos"] and not both_halves_pos:
        f4.append("PnL hình sin (lệch nửa kỳ)")
    if active_months >= 2 and pos_month_ratio < float(cfg["min_pos_month_ratio"]):
        f4.append(f"Tháng dương {pos_months}/{active_months}")
    g4_ok = len(f4) == 0

    gates = int(g1_ok) + int(g2_ok) + int(g3_ok) + int(g4_ok)
    all_flags = f1 + f2 + f3 + f4
    if active_months < 3 and "Lịch sử" not in " ".join(all_flags):
        all_flags.append(f"⚠️ Chỉ {active_months}T (Cần test OOS)")

    if gates == 4:
        verdict = "🏆 CHUẨN 4/4" if z_deflated >= 0 else "🟢 ĐẠT 4/4 (OOS)"
    elif gates == 3:
        verdict = "🟡 SÁT CHUẨN 3/4"
    else:
        verdict = f"❌ RỚT ({gates}/4)"

    return {
        "passed": gates == 4,
        "gates": gates,
        "verdict": verdict,
        "med_pos": round(med_pos, 1),
        "n_eff_str": f"{n_eff:.0f} ({active_months}T)",
        "consistency": f"{split_label} • {pos_months}/{active_months}T+" if active_months > 0 else split_label,
        "hold_redeem": f"{med_hold:.1f}h • {hold_redeem_pct:.0f}%",
        "pnl_disp": f"${tot_pnl:+,.0f} ({true_roi:+.1f}%)",
        "edge_z": f"{cap_edge:+.1f}% | Z={z_raw:.2f} (Δ{z_deflated:+.2f})",
        "flags": " • ".join(all_flags) if all_flags else "Sạch 100%",
        "z_score": z_raw,
        "z_deflated": z_deflated,
        "pos_month_ratio": pos_month_ratio,
    }


def step3_audit_pipeline(
    df_s2: pd.DataFrame,
    cfg: dict[str, Any],
    top_n_scanned: int,
    wallet_cache: dict[str, dict],
    act_cache: dict[str, list],
    progress_cb=None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], int]:
    if df_s2.empty:
        return pd.DataFrame(), [], 0

    need_3b, skipped_3a = [], []
    for _, row in df_s2.iterrows():
        w = row["wallet"]
        raw_pos = wallet_cache.get(w, {}).get("raw_positions", [])
        quick_df = _build_ledger(raw_pos, [])
        settled = quick_df[quick_df["status"] != "OPEN"] if not quick_df.empty else pd.DataFrame()
        net_pnl = float(settled["total_pnl"].sum()) if not settled.empty else 0.0
        cost = float(settled["true_cost"].sum()) if not settled.empty else 0.0
        if settled.empty or cost <= 0 or net_pnl <= 0:
            skipped_3a.append(
                {"rank": row["rank"], "user_name": row["user_name"], "wallet": w, "gate": "Bước 3A: Âm ROI (180d)", "reason": f"Net PnL 180d ${net_pnl:+,.0f} ≤ 0"}
            )
        else:
            need_3b.append(row)

    to_fetch_act = [r["wallet"] for r in need_3b if r["wallet"] not in act_cache]
    done = len(need_3b) - len(to_fetch_act)
    if to_fetch_act:
        cutoff_audit = time.time() - AUDIT_WINDOW_DAYS * 86400.0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {
                ex.submit(
                    fetch_v2_cursor,
                    ACTIVITY_URL,
                    {"user": w, "limit": 500},
                    int(cfg["max_act_pages"]),
                    None,
                    cutoff_audit,
                ): w
                for w in to_fetch_act
            }
            for fut in as_completed(futs):
                w = futs[fut]
                try:
                    act_cache[w], _ = fut.result()
                except Exception:
                    act_cache[w] = wallet_cache.get(w, {}).get("seed_acts", [])
                done += 1
                if progress_cb:
                    progress_cb(done, len(need_3b))

    candidates, skipped_3b = [], []
    for row in need_3b:
        w = row["wallet"]
        ledger = _build_ledger(wallet_cache.get(w, {}).get("raw_positions", []), act_cache.get(w, []))
        ev = _evaluate_4_pillars(ledger, cfg, top_n_scanned)
        if ev["gates"] >= 3:
            candidates.append(
                {
                    "rank": row["rank"],
                    "verdict": ev["verdict"],
                    "user_name": row["user_name"],
                    "wallet": w,
                    "med_pos": ev["med_pos"],
                    "n_eff_str": ev["n_eff_str"],
                    "consistency": ev["consistency"],
                    "hold_redeem": ev["hold_redeem"],
                    "pnl_disp": ev["pnl_disp"],
                    "edge_z": ev["edge_z"],
                    "profile_url": row["profile_url"],
                    "flags": ev["flags"],
                    "_gates": ev["gates"],
                    "_z_def": ev["z_deflated"],
                    "_pmr": ev["pos_month_ratio"],
                }
            )
        else:
            skipped_3b.append({"rank": row["rank"], "user_name": row["user_name"], "wallet": w, "gate": f"Bước 3B ({ev['gates']}/4)", "reason": ev["flags"]})

    cand_df = pd.DataFrame(candidates)
    if not cand_df.empty:
        cand_df = cand_df.sort_values(["_gates", "_z_def", "_pmr"], ascending=[False, False, False]).reset_index(drop=True)
    return cand_df, skipped_3a + skipped_3b, len(skipped_3a)


# ======================== SESSION & SIDEBAR ========================
for k, v in [("wallet_cache", {}), ("act_cache", {}), ("scan_pack", None)]:
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.header("🔒 Chế Độ Lọc (v7.1 Anti-Overfit)")
    preset_name = st.radio("Bộ luật khóa cứng:", options=list(STRATEGY_PRESETS.keys()), index=0)

    c_preview = STRATEGY_PRESETS[preset_name]
    st.divider()
    st.markdown(
        f"""
* **Bề mặt:** PnL ≥ `${c_preview['min_net_pnl']:,.0f}` • P/V ≥ `{c_preview['min_pv_pct']}%`
* **Chặn Bot (30d):** ≤ `{c_preview['max_30d_markets']}` mkts • ≤ `{c_preview['max_30d_buys']}` buys • ≤ `{int(c_preview['max_inactive_days'])}d`
* **Cỡ mẫu & Lịch sử:** `N_eff ≥ {int(c_preview['min_n_eff'])}` • `≥ {c_preview['min_active_months']}` tháng (cửa sổ 180d)
* **Lưới 1 (Size):** Weather `$40/$25` • Sports/Khác `${c_preview['min_med_pos_usdc']:,.0f}` • Hold ≥ `{c_preview['min_hold_hours']}h`
* **Lưới 2 (Hold):** Zero-Sell ≥ `{c_preview['min_zero_sell_pct']:.0f}%` • REDEEM ≥ `{c_preview['min_hold_redeem']:.0f}%`
* **Lưới 3 (Edge):** ROI ≥ `{c_preview['min_true_roi']}%` • Edge ≥ `+{c_preview['min_cap_edge']}%` • Z ≥ `{c_preview['min_z_score']}`
* **Lưới 4 (Độ bền):** Dải 20–80% ≥ `{c_preview['min_core_band']:.0f}%` • Chặn hình sin: `{'Bật' if c_preview['require_both_halves_pos'] else 'Mềm'}`
"""
    )

    if st.session_state["wallet_cache"]:
        st.divider()
        st.caption(f"💾 Cache: **{len(st.session_state['wallet_cache'])}** ví")
        if st.button("🧹 Xóa Cache API", use_container_width=True):
            st.session_state["wallet_cache"] = {}
            st.session_state["act_cache"] = {}
            st.rerun()


# ======================== MAIN DASHBOARD ========================
st.title("📡 Polymarket Pro Wallet Finder v7.1")
st.caption("Ưu tiên **True Edge (Deflated Z)** & **Độ bền đường PnL** • Bỏ trần tổng 4,000 kèo, thay bằng **Rolling 30d Bot Cap + Cửa sổ 180 ngày**.")

c1, c2, c3, c4, c5 = st.columns([2.2, 1.2, 1.0, 0.9, 1.5])
cat_lbl = c1.selectbox("Category", options=list(CATEGORY_OPTIONS.keys()), index=0)
rng_lbl = c2.selectbox("Range", options=list(RANGE_OPTIONS.keys()), index=2)
sort_by = c3.selectbox("Xếp hạng", options=["PNL", "VOLUME"], index=0)
top_n = c4.number_input("Top N", min_value=10, max_value=100, value=50, step=10)
c5.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
run_btn = c5.button("🚀 QUÉT LEADERBOARD", type="primary", use_container_width=True)

cat_code = CATEGORY_OPTIONS[cat_lbl]
rng_code = RANGE_OPTIONS[rng_lbl]
active_cfg = get_effective_cfg(preset_name, cat_code)
e_max_z_disp = expected_max_z_h0(int(top_n))

st.info(
    f"📐 **Hiệu chỉnh Selection Bias (Top {int(top_n)} ví):** Kỳ vọng ăn may `E[max Z | H0] = {e_max_z_disp:.2f}` "
    f"• Sàn vốn trung vị áp dụng cho **{cat_code.upper()}**: **≥ ${active_cfg['min_med_pos_usdc']:,.0f}**."
)

if run_btn:
    t0 = time.perf_counter()
    pbar = st.progress(0.05, text=f"⏳ Bước 1: Kéo Top {int(top_n)} ({cat_code.upper()} • {rng_code.upper()})...")
    df_s1, lb_err = step1_fetch_leaderboard(cat_code, rng_code, sort_by, int(top_n))
    if lb_err or df_s1.empty:
        pbar.empty()
        st.error(f"Không thu thập được dữ liệu Leaderboard: {lb_err}")
    else:
        def cb_s2(d: int, tot: int):
            pbar.progress(min(0.55, 0.10 + 0.45 * d / max(1, tot)), text=f"⏳ Bước 2: Rolling 30d & Positions {d}/{tot} ví...")

        df_s2, skip_s2 = step2_surface_filter(df_s1, active_cfg, st.session_state["wallet_cache"], cb_s2)

        def cb_s3(d: int, tot: int):
            pbar.progress(min(0.98, 0.60 + 0.38 * d / max(1, tot)), text=f"🔬 Bước 3B: Kiểm toán 180d Activity {d}/{tot} ví...")

        cand_df, skip_s3, drop_3a_cnt = step3_audit_pipeline(
            df_s2, active_cfg, int(top_n), st.session_state["wallet_cache"], st.session_state["act_cache"], cb_s3
        )
        pbar.empty()

        st.session_state["scan_pack"] = {
            "cand_df": cand_df,
            "skipped_df": pd.DataFrame(skip_s2 + skip_s3),
            "meta": {
                "cat": cat_code.upper(),
                "rng": rng_code.upper(),
                "total_lb": len(df_s1),
                "drop_s2": len(skip_s2),
                "drop_3a": drop_3a_cnt,
                "drop_3b": len(skip_s3) - drop_3a_cnt,
                "elapsed": round(time.perf_counter() - t0, 1),
                "scanned_at": datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y"),
            },
        }

pack = st.session_state["scan_pack"]
if pack:
    cand_df: pd.DataFrame = pack["cand_df"]
    skipped_df: pd.DataFrame = pack["skipped_df"]
    m = pack["meta"]

    pro_cnt = int((cand_df["_gates"] == 4).sum()) if not cand_df.empty else 0
    near_cnt = int((cand_df["_gates"] == 3).sum()) if not cand_df.empty else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🏆 Đạt Chuẩn 4/4", f"{pro_cnt} ví")
    m2.metric("🟡 Sát Chuẩn 3/4", f"{near_cnt} ví")
    m3.metric("📋 Đã quét Leaderboard", f"{m['total_lb']} ví", f"{m['cat']} • {m['rng']}")
    m4.metric("⏱️ Thời gian", f"{m['elapsed']}s", m["scanned_at"])

    st.caption(
        f"**Phễu lọc v7.1:** Tổng LB `{m['total_lb']}` ➔ "
        f"Rớt Bước 2 (P/V, Rolling 30d Bot) `-{m['drop_s2']}` ➔ "
        f"Rớt 3A âm ROI 180d `-{m['drop_3a']}` ➔ "
        f"Rớt 4 Lưới `-{m['drop_3b']}` ➔ "
        f"**🏆 Đạt chuẩn `{pro_cnt}` ví** *(Sát chuẩn 3/4: {near_cnt})*"
    )

    st.subheader(f"🏆 Ứng Viên Copy-Trade ({len(cand_df)} ví đạt 3/4 – 4/4 • Xếp theo Deflated Z)")
    if cand_df.empty:
        st.info("Không có ví nào đạt chuẩn 3/4 – 4/4 trong tập quét này.")
    else:
        disp_cols = [
            "rank", "verdict", "user_name", "wallet", "med_pos",
            "n_eff_str", "consistency", "hold_redeem", "pnl_disp", "edge_z", "profile_url",
        ]
        st.dataframe(
            cand_df[disp_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "rank": st.column_config.NumberColumn("Hạng", format="#%d", width="small"),
                "verdict": st.column_config.TextColumn("Kết luận", width="medium"),
                "user_name": st.column_config.TextColumn("Tên ví", width="medium"),
                "wallet": st.column_config.TextColumn("Địa chỉ 0x", width="medium"),
                "med_pos": st.column_config.NumberColumn("Size TB", format="$%,.0f", width="small"),
                "n_eff_str": st.column_config.TextColumn("N_eff (Tháng)", width="small"),
                "consistency": st.column_config.TextColumn("Độ bền PnL", width="small"),
                "hold_redeem": st.column_config.TextColumn("Hold • REDEEM", width="small"),
                "pnl_disp": st.column_config.TextColumn("PnL 180d (ROI)", width="medium"),
                "edge_z": st.column_config.TextColumn("Edge | Z (ΔDeflated)", width="medium"),
                "profile_url": st.column_config.LinkColumn("Profile", display_text="Mở ↗", width="small"),
            },
        )

        flagged_df = cand_df[cand_df["flags"] != "Sạch 100%"][["user_name", "wallet", "verdict", "flags"]]
        if not flagged_df.empty:
            with st.expander(f"🔍 Xem cảnh báo / lưới bị thiếu ({len(flagged_df)} ví)", expanded=False):
                st.dataframe(flagged_df, use_container_width=True, hide_index=True)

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
