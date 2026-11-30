from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st

st.set_page_config(
    page_title="Polymarket Pro Wallet Finder (v6.2)",
    page_icon="📡",
    layout="wide",
)

# ======================== FIXED STRATEGY CONSTANTS ========================
BASE_V2_URL = "https://data-api.polymarket.com/v2"
LEADERBOARD_URL = f"{BASE_V2_URL}/leaderboard"
POSITIONS_URL = f"{BASE_V2_URL}/positions"
ACTIVITY_URL = f"{BASE_V2_URL}/activity"

VN_TZ = timezone(timedelta(hours=7))
EVM_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
_THREAD_LOCAL = threading.local()

CATEGORY_OPTIONS: dict[str, str] = {
    "Esports (CS2, Dota 2, LoL...)": "ESPORTS",
    "Sports (NBA, Tennis, Bóng đá...)": "SPORTS",
    "Finance (Chỉ số, Cổ phiếu, Vàng)": "FINANCE",
    "Economics (Fed, CPI, GDP)": "ECONOMICS",
    "Weather (Thời tiết & Nhiệt độ)": "WEATHER",
    "Politics (Chính trị & Bầu cử)": "POLITICS",
    "Crypto (Tiền mã hóa)": "CRYPTO",
    "Culture (Văn hóa & Giải trí)": "CULTURE",
    "Mentions (Từ khóa & Phát ngôn)": "MENTIONS",
    "Tech (Công nghệ & AI)": "TECH",
    "All Categories (Toàn sàn)": "OVERALL",
}

RANGE_OPTIONS: dict[str, str] = {
    "Today (24h)": "DAY",
    "Weekly (7d)": "WEEK",
    "Monthly (30d)": "MONTH",
    "All Time": "ALL",
}

# Khóa cứng bậc tự do tham số (Degrees-of-Freedom Constraints) tránh p-hacking
STRATEGY_PRESETS: dict[str, dict[str, Any]] = {
    "Chuẩn Copy-Trade (4/4)": {
        "min_net_pnl": 1000.0,
        "min_pv_pct": 1.0,
        "min_markets": 100,
        "max_markets": 4000,
        "max_dead_open": 1500,
        "max_inactive_days": 7.0,
        "min_med_pos_usdc": 300.0,
        "min_hold_hours": 3.0,
        "live_cutoff_hours": 1.5,
        "max_live_cap_pct": 20.0,
        "min_act_matched": 25,
        "min_hold_redeem": 80.0,
        "min_zero_sell_pct": 75.0,
        "min_true_roi": 3.0,
        "min_cap_edge": 2.5,
        "min_z_score": 1.65,
        "max_w_entry": 78.0,
        "min_core_band": 70.0,
        "max_high_fav": 15.0,
        "max_hedged_pct": 10.0,
        "require_ex_top5": True,
        "require_open_net_positive": True,
        "allow_3_of_4": False,
        "max_act_pages": 5,
    },
    "Nới lỏng Săn Gem (3/4+)": {
        "min_net_pnl": 1000.0,
        "min_pv_pct": 1.0,
        "min_markets": 60,
        "max_markets": 4000,
        "max_dead_open": 1500,
        "max_inactive_days": 14.0,
        "min_med_pos_usdc": 150.0,
        "min_hold_hours": 2.5,
        "live_cutoff_hours": 1.5,
        "max_live_cap_pct": 25.0,
        "min_act_matched": 20,
        "min_hold_redeem": 75.0,
        "min_zero_sell_pct": 70.0,
        "min_true_roi": 2.0,
        "min_cap_edge": 2.0,
        "min_z_score": 1.35,
        "max_w_entry": 80.0,
        "min_core_band": 65.0,
        "max_high_fav": 20.0,
        "max_hedged_pct": 12.0,
        "require_ex_top5": True,
        "require_open_net_positive": True,
        "allow_3_of_4": True,
        "max_act_pages": 5,
    },
}


# ======================== HTTP & API V2 CURSOR-ONLY ========================
def get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.headers.update({"Accept": "application/json", "User-Agent": "Polymarket-Wallet-Finder/6.2"})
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


def fetch_v2_cursor(
    endpoint: str,
    base_params: dict[str, Any],
    max_pages: int = 10,
    stop_cid_cap: int | None = None,
    max_items: int | None = None,
    err_out: list[str] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Kéo dữ liệu chuẩn Polymarket Data API v2 (100% Cursor-only, không dùng offset/v1)."""
    sess = get_http_session()
    params = dict(base_params)
    anchor_keys = [
        k for k in ("user", "status", "category", "timePeriod", "time_period", "orderBy", "order_by")
        if k in params
    ]
    rows: list[dict[str, Any]] = []
    seen_cursors: set[str] = set()
    seen_cids: set[str] = set()
    capped = False

    for _ in range(max_pages):
        payload = None
        last_err = ""
        for attempt in range(3):
            try:
                resp = sess.get(endpoint, params=params, timeout=12)
                if resp.status_code == 429:
                    last_err = "HTTP 429 Rate Limit"
                    time.sleep(0.8 * (attempt + 1))
                    continue
                if not resp.ok:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:180]}"
                    if resp.status_code in (400, 404, 422):
                        break
                    time.sleep(0.4 * (attempt + 1))
                    continue
                payload = resp.json()
                break
            except Exception as exc:
                last_err = str(exc)
                if attempt < 2:
                    time.sleep(0.4 * (attempt + 1))

        if payload is None:
            if err_out is not None and last_err:
                err_out.append(last_err)
            break

        batch = payload.get("data") if isinstance(payload, dict) else payload
        if not batch or not isinstance(batch, list):
            break

        rows.extend(batch)
        if stop_cid_cap is not None:
            for r in batch:
                cid = str(r.get("condition_id") or "").strip()
                if cid:
                    seen_cids.add(cid)
            if len(seen_cids) > stop_cid_cap:
                capped = True
                break

        if max_items is not None and len(rows) >= max_items:
            rows = rows[:max_items]
            break

        if not isinstance(payload, dict):
            break
        pag = payload.get("pagination") or {}
        nxt = pag.get("next_cursor")
        if not nxt or not pag.get("has_more", False) or nxt in seen_cursors:
            break

        seen_cursors.add(nxt)
        params = {k: base_params[k] for k in anchor_keys}
        params["cursor"] = nxt

    return rows, capped


# ======================== BƯỚC 1: LEADERBOARD V2 ========================
def step1_fetch_leaderboard(category: str, time_period: str, order_by: str, top_n: int) -> tuple[pd.DataFrame, str]:
    page_lim = min(20, top_n)
    max_p = max(1, math.ceil(top_n / page_lim)) + 1
    errs: list[str] = []

    raw, _ = fetch_v2_cursor(
        LEADERBOARD_URL,
        {"category": category, "timePeriod": time_period, "orderBy": order_by, "limit": page_lim},
        max_pages=max_p,
        max_items=top_n,
        err_out=errs,
    )
    if not raw:
        raw, _ = fetch_v2_cursor(
            LEADERBOARD_URL,
            {"category": category, "time_period": time_period.lower(), "order_by": order_by, "limit": page_lim},
            max_pages=max_p,
            max_items=top_n,
            err_out=errs,
        )

    if not raw:
        return pd.DataFrame(), " | ".join(errs) if errs else "API trả về danh sách rỗng."

    rows, seen = [], set()
    for idx, item in enumerate(raw, start=1):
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
        vol = sf(item.get("vol") or item.get("volume"))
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
        return pd.DataFrame(), f"Có {len(raw)} dòng nhưng không tìm thấy địa chỉ ví hợp lệ (keys: {list(raw[0].keys())[:8]})."
    return pd.DataFrame(rows).sort_values("rank").reset_index(drop=True), ""


# ======================== BƯỚC 2: THĂM DÒ & CACHE POSITIONS ========================
def _probe_wallet(wallet: str, max_settled_cap: int, max_dead_cap: int) -> dict[str, Any]:
    now_ts = time.time()
    days_since_last: float | None = None
    seed_acts, _ = fetch_v2_cursor(ACTIVITY_URL, {"user": wallet, "limit": 100}, max_pages=1)
    ts_list = [to_epoch(r.get("timestamp") or r.get("created_at")) for r in seed_acts]
    valid_ts = [t for t in ts_list if t is not None]
    if valid_ts:
        days_since_last = max(0.0, (now_ts - max(valid_ts)) / 86400.0)

    open_pages = max(2, math.ceil((max_dead_cap + 200) / 500))
    open_rows, open_capped = fetch_v2_cursor(
        POSITIONS_URL,
        {"user": wallet, "status": "OPEN", "limit": 500},
        max_pages=open_pages,
        stop_cid_cap=max_dead_cap + 100,
    )
    dead_open = sum(
        1
        for r in open_rows
        if not (0.02 <= sf(r.get("current_price")) <= 0.98 and (sf(r.get("current_value")) > 1.0 or sf(r.get("current_size")) > 1.0))
        and not (sf(r.get("current_price")) > 0.98 and sf(r.get("current_value")) > 1.0)
    )

    closed_pages = min(10, max(2, math.ceil((max_settled_cap + 200) / 500)))
    closed_rows, settled_capped = fetch_v2_cursor(
        POSITIONS_URL,
        {"user": wallet, "status": "CLOSED", "limit": 500},
        max_pages=closed_pages,
        stop_cid_cap=max_settled_cap,
    )

    redeem_rows, lost_rows = [], []
    if not settled_capped:
        redeem_rows, _ = fetch_v2_cursor(POSITIONS_URL, {"user": wallet, "status": "REDEEMABLE", "limit": 500}, max_pages=2)
        lost_rows, _ = fetch_v2_cursor(POSITIONS_URL, {"user": wallet, "status": "REDEEMABLE_LOST", "limit": 500}, max_pages=2)

    settled_cids = {
        str(r.get("condition_id") or "").strip()
        for r in (closed_rows + redeem_rows + lost_rows)
        if r.get("condition_id")
    }
    settled_cnt = len(settled_cids)
    if settled_cnt > max_settled_cap:
        settled_capped = True

    return {
        "settled_markets": settled_cnt,
        "settled_capped": settled_capped,
        "dead_zero_open": dead_open,
        "open_capped": open_capped,
        "days_since_last": round(days_since_last, 1) if days_since_last is not None else None,
        "raw_positions": open_rows + closed_rows + redeem_rows + lost_rows,
    }


def step2_surface_filter(
    df_s1: pd.DataFrame, cfg: dict[str, Any], wallet_cache: dict[str, dict], progress_cb=None
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    passed_rows, skipped_rows, pre_pass = [], [], []

    for _, row in df_s1.iterrows():
        w = row["wallet"]
        fails = []
        if row["pnl_usdc"] < cfg["min_net_pnl"]:
            fails.append(f"PnL < ${cfg['min_net_pnl']:,.0f}")
        if row["pnl_to_ui_vol_pct"] < cfg["min_pv_pct"]:
            fails.append(f"P/V {row['pnl_to_ui_vol_pct']:.1f}% < {cfg['min_pv_pct']:.1f}%")
        if fails:
            skipped_rows.append(
                {
                    "rank": row["rank"],
                    "user_name": row["user_name"],
                    "wallet": w,
                    "gate": "Bước 2A: Bề mặt",
                    "reason": " | ".join(fails),
                }
            )
        else:
            pre_pass.append(row)

    to_fetch = [r["wallet"] for r in pre_pass if r["wallet"] not in wallet_cache]
    done = len(pre_pass) - len(to_fetch)
    if to_fetch:
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = {
                ex.submit(_probe_wallet, w, int(cfg["max_markets"]), int(cfg["max_dead_open"])): w
                for w in to_fetch
            }
            for fut in as_completed(futs):
                w = futs[fut]
                try:
                    wallet_cache[w] = fut.result()
                except Exception as exc:
                    wallet_cache[w] = {
                        "settled_markets": 0,
                        "settled_capped": False,
                        "dead_zero_open": 0,
                        "open_capped": False,
                        "days_since_last": None,
                        "raw_positions": [],
                        "error": str(exc),
                    }
                done += 1
                if progress_cb:
                    progress_cb(done, len(pre_pass))

    for row in pre_pass:
        w = row["wallet"]
        info = wallet_cache.get(w, {})
        m_cnt, m_cap = int(info.get("settled_markets", 0)), bool(info.get("settled_capped", False))
        dead_cnt, d_last = int(info.get("dead_zero_open", 0)), info.get("days_since_last")

        fails = []
        if m_cnt < cfg["min_markets"]:
            fails.append(f"Ít mẫu ({m_cnt} < {cfg['min_markets']})")
        elif m_cap or m_cnt > cfg["max_markets"]:
            fails.append(f"Quá trần mẫu (>{cfg['max_markets']})")
        if dead_cnt > cfg["max_dead_open"]:
            fails.append(f"Xác 0¢ cao ({dead_cnt} > {cfg['max_dead_open']})")
        if d_last is None:
            fails.append("Không có dấu vết Activity")
        elif d_last > cfg["max_inactive_days"]:
            fails.append(f"Ngừng đánh {d_last:.0f}d > {cfg['max_inactive_days']:.0f}d")

        if fails:
            skipped_rows.append(
                {
                    "rank": row["rank"],
                    "user_name": row["user_name"],
                    "wallet": w,
                    "gate": "Bước 2B: Thăm dò",
                    "reason": " | ".join(fails),
                }
            )
        else:
            passed_rows.append(row.to_dict())

    return pd.DataFrame(passed_rows), skipped_rows


# ======================== BƯỚC 3: LEDGER & 4 LƯỚI LỌC ========================
def _build_ledger(raw_pos: list[dict[str, Any]], raw_act: list[dict[str, Any]]) -> pd.DataFrame:
    if not raw_pos:
        return pd.DataFrame()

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
                {"buys": 0, "sells": 0, "redeems": 0, "buy_usdc": 0.0, "buy_ts_w": 0.0, "last_exit_ts": 0.0},
            )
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
        avg_p = sf(p.get("avg_price"))
        cur_sz = sf(p.get("current_size"))
        entry_cost = sf(p.get("entry_cost_usdc"))
        realized_pnl = sf(p.get("realized_pnl"))
        unrealized_pnl = sf(p.get("unrealized_pnl"))
        total_pnl = realized_pnl + unrealized_pnl

        # Suy luận vốn chuẩn (vá lỗi Size TB = $0 khi kèo CLOSED cũ thiếu entry_cost_usdc & nằm ngoài Activity)
        clob_cost = max(entry_cost, act.get("buy_usdc", 0.0))
        if clob_cost > 0.05:
            true_cost = clob_cost
        elif status == "OPEN" and cur_sz > 0 and avg_p > 0:
            true_cost = cur_sz * avg_p
        elif status != "OPEN" and realized_pnl > 0 and 0.005 < avg_p < 0.995:
            true_cost = realized_pnl * avg_p / (1.0 - avg_p)
        elif status != "OPEN" and realized_pnl < 0:
            true_cost = abs(realized_pnl)
        elif status != "OPEN" and total_pnl > 0 and 0.005 < avg_p < 0.995:
            true_cost = total_pnl * avg_p / (1.0 - avg_p)
        elif status != "OPEN" and total_pnl < 0:
            true_cost = abs(total_pnl)
        else:
            true_cost = cur_sz * avg_p

        buys, sells, redeems = int(act.get("buys", 0)), int(act.get("sells", 0)), int(act.get("redeems", 0))
        has_act = (buys + sells + redeems) > 0
        if status != "OPEN" and true_cost <= 0.01 and abs(total_pnl) <= 1e-6 and not has_act:
            continue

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
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    cid_out_cnt = df[df["true_cost"] >= 10.0].groupby("condition_id")["outcome"].nunique()
    hedged_cids = set(cid_out_cnt[cid_out_cnt >= 2].index) - {""}
    df["is_hedged"] = df["condition_id"].isin(hedged_cids)
    return df


def _evaluate_4_pillars(pos_df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    settled = pos_df[pos_df["status"] != "OPEN"].copy()
    if settled.empty:
        return {"passed": False, "gates": 0, "verdict": "❌ KHÔNG CÓ KÈO ĐÓNG", "flags": "Chưa có vị thế đã đóng"}

    total_cost = float(settled["true_cost"].sum())
    net_pnl = float(settled["total_pnl"].sum())
    open_pnl = float(pos_df.loc[pos_df["status"] == "OPEN", "total_pnl"].sum())
    true_roi = (net_pnl / total_cost * 100.0) if total_cost > 0 else 0.0

    # Share-Weighted True Edge & Z-score gom theo condition_id
    known_p = settled.loc[(settled["avg_price"] > 0.005) & (settled["avg_price"] < 0.995), "avg_price"]
    fb_p = float(known_p.median()) if not known_p.empty else 0.50
    eff_p = np.where((settled["avg_price"] > 0.005) & (settled["avg_price"] < 0.995), settled["avg_price"], fb_p)
    shares = np.where(
        settled["real_win"],
        np.maximum(settled["true_cost"] + settled["total_pnl"], settled["true_cost"] / eff_p),
        settled["true_cost"] / eff_p,
    )

    tot_shares = float(shares.sum())
    win_shares = float(shares[settled["real_win"]].sum())
    w_entry = (total_cost / tot_shares * 100.0) if tot_shares > 0 else 50.0
    cap_edge = ((win_shares / tot_shares * 100.0) if tot_shares > 0 else 0.0) - w_entry

    settled["_std"] = shares * np.sqrt(eff_p * (1.0 - eff_p))
    grp = settled.groupby(np.where(settled["condition_id"] != "", settled["condition_id"], settled["token_id"])).agg(
        mkt_pnl=("total_pnl", "sum"), mkt_std=("_std", "sum")
    )
    denom = float(np.sqrt((grp["mkt_std"] ** 2).sum()))
    z_score = (net_pnl / denom) if denom > 1e-6 else 0.0

    # Lưới 1 & 2: Timing, Size & Diamond Hands
    act_matched = settled[settled["has_act_match"]]
    zero_sell_pct = float((act_matched["sell_count"] == 0).mean() * 100.0) if not act_matched.empty else 0.0
    sized = settled[settled["true_cost"] > 1.0]
    med_pos = float(sized["true_cost"].median()) if not sized.empty else 0.0

    valid_holds = pos_df[pos_df["hold_hours"].notna()]
    med_hold = float(valid_holds["hold_hours"].median()) if not valid_holds.empty else 0.0
    vh_cost = float(valid_holds["true_cost"].sum())
    live_cap_pct = (
        float(valid_holds.loc[valid_holds["hold_hours"] < cfg["live_cutoff_hours"], "true_cost"].sum() / vh_cost * 100.0)
        if vh_cost > 0
        else 0.0
    )

    matched_exits = settled[settled["exit_style"].isin(["HOLD_TO_EXPIRY", "SOLD_EARLY", "PARTIAL_SELL"])]
    hold_pnl = float(matched_exits.loc[matched_exits["exit_style"] == "HOLD_TO_EXPIRY", "total_pnl"].sum())
    m_net = float(matched_exits["total_pnl"].sum())
    if matched_exits.empty:
        hold_share = 0.0
    elif m_net > 0:
        hold_share = max(-100.0, min(100.0, hold_pnl / m_net * 100.0))
    else:
        pos_h = float(
            matched_exits.loc[
                (matched_exits["exit_style"] == "HOLD_TO_EXPIRY") & (matched_exits["total_pnl"] > 0), "total_pnl"
            ].sum()
        )
        pos_e = float(
            matched_exits.loc[
                (matched_exits["exit_style"] == "SOLD_EARLY") & (matched_exits["total_pnl"] > 0), "total_pnl"
            ].sum()
        )
        hold_share = (pos_h / (pos_h + pos_e) * 100.0) if (pos_h + pos_e) > 0 else 0.0

    # Lưới 4: Dải 20-80% & Rủi ro
    priced = settled[settled["avg_price"] > 0.005]
    p_cost = float(priced["true_cost"].sum())
    core_band = (
        float(priced[(priced["avg_price"] >= 0.20) & (priced["avg_price"] <= 0.80)]["true_cost"].sum() / p_cost * 100.0)
        if p_cost > 0
        else 100.0
    )
    high_fav = float(priced[priced["avg_price"] >= 0.85]["true_cost"].sum() / p_cost * 100.0) if p_cost > 0 else 0.0
    hedged_pct = float(settled.loc[settled["is_hedged"], "true_cost"].sum() / total_cost * 100.0) if total_cost > 0 else 0.0
    pnl_ex_top5 = net_pnl - float(grp["mkt_pnl"][grp["mkt_pnl"] > 0].nlargest(5).sum())

    failed, passed_cnt = [], 0

    g1 = []
    if len(act_matched) < cfg["min_act_matched"]:
        g1.append(f"Act<{cfg['min_act_matched']}")
    if med_pos < cfg["min_med_pos_usdc"]:
        g1.append(f"Size ${med_pos:,.0f}<${cfg['min_med_pos_usdc']:,.0f}")
    if len(valid_holds) >= 5 and med_hold < cfg["min_hold_hours"]:
        g1.append(f"Hold {med_hold:.1f}h<{cfg['min_hold_hours']:.1f}h")
    if len(valid_holds) >= 5 and live_cap_pct > cfg["max_live_cap_pct"]:
        g1.append(f"Live {live_cap_pct:.0f}%>{cfg['max_live_cap_pct']:.0f}%")
    if not g1:
        passed_cnt += 1
    else:
        failed.append("L1: " + ", ".join(g1))

    g2 = []
    if zero_sell_pct < cfg["min_zero_sell_pct"]:
        g2.append(f"ZeroSell {zero_sell_pct:.0f}%")
    if hold_share < cfg["min_hold_redeem"]:
        g2.append(f"REDEEM {hold_share:.0f}%")
    if not g2:
        passed_cnt += 1
    else:
        failed.append("L2: " + ", ".join(g2))

    g3 = []
    if true_roi < cfg["min_true_roi"]:
        g3.append(f"ROI {true_roi:+.1f}%")
    if cap_edge < cfg["min_cap_edge"]:
        g3.append(f"Edge {cap_edge:+.1f}%")
    if z_score < cfg["min_z_score"]:
        g3.append(f"Z={z_score:.2f}")
    if not g3:
        passed_cnt += 1
    else:
        failed.append("L3: " + ", ".join(g3))

    g4 = []
    if w_entry > cfg["max_w_entry"]:
        g4.append(f"Entry {w_entry:.0f}%")
    if core_band < cfg["min_core_band"]:
        g4.append(f"Band20-80 {core_band:.0f}%")
    if high_fav > cfg["max_high_fav"]:
        g4.append(f">=85¢ {high_fav:.0f}%")
    if hedged_pct > cfg["max_hedged_pct"]:
        g4.append(f"Hedge {hedged_pct:.0f}%")
    if cfg["require_ex_top5"] and pnl_ex_top5 <= 0:
        g4.append(f"exTop5 ${pnl_ex_top5:+,.0f}")
    if cfg["require_open_net_positive"] and (net_pnl + open_pnl) <= 0:
        g4.append("Gồng lỗ OPEN")
    if not g4:
        passed_cnt += 1
    else:
        failed.append("L4: " + ", ".join(g4))

    if passed_cnt == 4:
        verdict, ok = "🏆 CHUẨN PRO (4/4)", True
    elif passed_cnt == 3:
        verdict, ok = "🟡 SÁT CHUẨN (3/4)", bool(cfg["allow_3_of_4"])
    else:
        verdict, ok = f"❌ LOẠI ({passed_cnt}/4)", False

    return {
        "passed": ok,
        "gates": passed_cnt,
        "verdict": verdict,
        "med_pos": round(med_pos, 0),
        "hold_redeem": f"{med_hold:.1f}h • {hold_share:.0f}%",
        "pnl_disp": f"${net_pnl:+,.0f} (Open ${open_pnl:+,.0f})",
        "edge_z": f"{cap_edge:+.1f}% • Z={z_score:.2f}",
        "net_pnl": net_pnl,
        "z_score": z_score,
        "flags": " | ".join(failed) if failed else "✅ Đạt trọn vẹn 4/4 Lưới",
    }


def step3_audit_pipeline(
    df_s2: pd.DataFrame, cfg: dict[str, Any], wallet_cache: dict[str, dict], act_cache: dict[str, list], progress_cb=None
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
                {
                    "rank": row["rank"],
                    "user_name": row["user_name"],
                    "wallet": w,
                    "gate": "Bước 3A: Âm ROI",
                    "reason": f"Net PnL sổ cái ${net_pnl:+,.0f} ≤ 0",
                }
            )
        else:
            need_3b.append(row)

    to_fetch_act = [r["wallet"] for r in need_3b if r["wallet"] not in act_cache]
    done = len(need_3b) - len(to_fetch_act)
    if to_fetch_act:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {
                ex.submit(fetch_v2_cursor, ACTIVITY_URL, {"user": w, "limit": 500}, int(cfg["max_act_pages"])): w
                for w in to_fetch_act
            }
            for fut in as_completed(futs):
                w = futs[fut]
                try:
                    act_cache[w], _ = fut.result()
                except Exception:
                    act_cache[w] = []
                done += 1
                if progress_cb:
                    progress_cb(done, len(need_3b))

    candidates, skipped_3b = [], []
    for row in need_3b:
        w = row["wallet"]
        ledger = _build_ledger(wallet_cache.get(w, {}).get("raw_positions", []), act_cache.get(w, []))
        ev = _evaluate_4_pillars(ledger, cfg)
        if ev["gates"] >= 3:
            candidates.append(
                {
                    "rank": row["rank"],
                    "verdict": ev["verdict"],
                    "user_name": row["user_name"],
                    "wallet": w,
                    "med_pos": ev["med_pos"],
                    "hold_redeem": ev["hold_redeem"],
                    "pnl_disp": ev["pnl_disp"],
                    "edge_z": ev["edge_z"],
                    "profile_url": row["profile_url"],
                    "flags": ev["flags"],
                    "_gates": ev["gates"],
                    "_z": ev["z_score"],
                }
            )
        else:
            skipped_3b.append(
                {
                    "rank": row["rank"],
                    "user_name": row["user_name"],
                    "wallet": w,
                    "gate": f"Bước 3B ({ev['gates']}/4)",
                    "reason": ev["flags"],
                }
            )

    cand_df = pd.DataFrame(candidates)
    if not cand_df.empty:
        cand_df = cand_df.sort_values(["_gates", "_z"], ascending=[False, False]).reset_index(drop=True)
    return cand_df, skipped_3a + skipped_3b, len(skipped_3a)


# ======================== SESSION & SIDEBAR ========================
for k, v in [("wallet_cache", {}), ("act_cache", {}), ("scan_pack", None)]:
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.header("🔒 Chế Độ Lọc (Anti-Overfit)")
    preset_name = st.radio("Bộ luật khóa cứng:", options=list(STRATEGY_PRESETS.keys()), index=0)
    cfg = STRATEGY_PRESETS[preset_name]

    st.divider()
    st.markdown(
        f"""
* **Bước 2A (Bề mặt):** PnL ≥ `${cfg['min_net_pnl']:,.0f}` • P/V ≥ `{cfg['min_pv_pct']}%`
* **Bước 2B (Thăm dò):** `{cfg['min_markets']}–{cfg['max_markets']}` kèo • ≤ `{int(cfg['max_inactive_days'])}d`
* **Lưới 1:** Size ≥ `${cfg['min_med_pos_usdc']:,.0f}` • Hold ≥ `{cfg['min_hold_hours']}h`
* **Lưới 2:** Zero-Sell ≥ `{cfg['min_zero_sell_pct']:.0f}%` • REDEEM ≥ `{cfg['min_hold_redeem']:.0f}%`
* **Lưới 3:** ROI ≥ `{cfg['min_true_roi']}%` • Edge ≥ `+{cfg['min_cap_edge']}%` • `Z ≥ {cfg['min_z_score']}`
* **Lưới 4:** Dải 20–80% ≥ `{cfg['min_core_band']:.0f}%` • Hedge ≤ `{cfg['max_hedged_pct']:.0f}%`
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
st.title("📡 Polymarket Pro Wallet Finder")

with st.expander("📖 Xem nhanh cơ chế Phễu lọc (Bước 2 ➔ Bước 3 & 4 Lưới)", expanded=False):
    st.markdown("**A. Các cửa lọc sơ loại (Phễu lọc)**")
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown("**Bước 2A: Bề mặt**\n- Lọc ngay trên số liệu Leaderboard\n- Yêu cầu PnL ≥ `$1,000` & P/V ≥ `1.0%`\n- Loại ví rác / wash-trade trước khi gọi API sâu")
    s2.markdown("**Bước 2B: Thăm dò**\n- Quét nhanh Positions & ngày đánh gần nhất\n- Đủ mẫu `60–4,000` kèo, hoạt động gần đây\n- Loại ví ít mẫu, bot spam hoặc ví đã nghỉ")
    s3.markdown("**Bước 3A: Sàng âm ROI**\n- Cộng nhanh Net PnL các kèo đã đóng\n- Nếu sổ cái thực tế ≤ `$0` thì loại ngay\n- Tiết kiệm băng thông, không kéo Activity")
    s4.markdown("**Bước 3B: Kiểm toán 4 Lưới**\n- Kéo Activity ghép sổ cái đầy đủ\n- Chấm điểm độc lập 4 Lưới bên dưới\n- Chỉ giữ ví đạt `4/4` (Chuẩn) hoặc `3/4` (Sát chuẩn)")

    st.divider()
    st.markdown("**B. Chi tiết 4 Lưới Lọc ở Bước 3B**")
    g1, g2, g3, g4 = st.columns(4)
    g1.markdown("**1. Timing & Quy mô**\n- Chặn đánh Live / sát giờ\n- Loại ví lệnh bé khó nhân size\n- Đủ mẫu khớp Activity")
    g2.markdown("**2. Diamond Hands**\n- Giữ đáo hạn REDEEM ≥ 75–80%\n- Không lướt sóng bán non\n- Tránh phụ thuộc tốc độ khớp lệnh")
    g3.markdown("**3. True Edge & Z-score**\n- Lợi thế thực vượt giá thị trường\n- Kiểm định Z-score gom theo `condition_id`\n- Chống chọn trúng ví ăn may")
    g4.markdown("**4. Dải 20–80% & Rủi ro**\n- Khóa dải xác suất lõi, chặn cày 85¢+\n- Cấm Hedge 2 đầu & gồng lỗ OPEN\n- Bắt buộc dương PnL ngoài Top 5 kèo")

c1, c2, c3, c4, c5 = st.columns([2.2, 1.2, 1.0, 0.9, 1.5])
cat_lbl = c1.selectbox("Category", options=list(CATEGORY_OPTIONS.keys()), index=0)
rng_lbl = c2.selectbox("Range", options=list(RANGE_OPTIONS.keys()), index=2)
order_by = c3.selectbox("Xếp hạng", options=["PNL", "VOL"], index=0)
top_n = c4.number_input("Top N", min_value=10, max_value=100, value=50, step=10)
c5.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
run_btn = c5.button("🚀 QUÉT LEADERBOARD", type="primary", use_container_width=True)

if run_btn:
    cat_code, rng_code = CATEGORY_OPTIONS[cat_lbl], RANGE_OPTIONS[rng_lbl]
    t0 = time.perf_counter()
    pbar = st.progress(0.05, text=f"⏳ Bước 1: Kéo Top {int(top_n)} ({cat_code} • {rng_code})...")

    df_s1, s1_err = step1_fetch_leaderboard(cat_code, rng_code, order_by, int(top_n))
    if df_s1.empty:
        pbar.empty()
        st.error(f"Không thu thập được dữ liệu Leaderboard từ Data API v2. Chi tiết: {s1_err}")
    else:
        def cb_s2(d: int, tot: int):
            pbar.progress(min(0.55, 0.10 + 0.45 * d / max(1, tot)), text=f"⏳ Bước 2: Thăm dò vị thế {d}/{tot} ví...")

        df_s2, skip_s2 = step2_surface_filter(df_s1, cfg, st.session_state["wallet_cache"], cb_s2)

        def cb_s3(d: int, tot: int):
            pbar.progress(min(0.98, 0.60 + 0.38 * d / max(1, tot)), text=f"🔬 Bước 3B: Kiểm toán Activity {d}/{tot} ví...")

        cand_df, skip_s3, drop_3a_cnt = step3_audit_pipeline(
            df_s2, cfg, st.session_state["wallet_cache"], st.session_state["act_cache"], cb_s3
        )
        pbar.empty()

        st.session_state["scan_pack"] = {
            "cand_df": cand_df,
            "skipped_df": pd.DataFrame(skip_s2 + skip_s3),
            "meta": {
                "cat": cat_code,
                "rng": rng_code,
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
        f"**Phễu lọc:** Tổng LB `{m['total_lb']}` ➔ "
        f"Rớt Bước 2 `-{m['drop_s2']}` ➔ "
        f"Rớt 3A âm ROI `-{m['drop_3a']}` ➔ "
        f"Rớt 4 Lưới `-{m['drop_3b']}` ➔ "
        f"**🏆 Đạt chuẩn `{pro_cnt}` ví** *(Sát chuẩn 3/4: {near_cnt})*"
    )

    st.subheader(f"🏆 Ứng Viên Copy-Trade ({len(cand_df)} ví đạt 3/4 – 4/4)")
    if cand_df.empty:
        st.info("Không có ví nào đạt chuẩn 3/4 – 4/4 trong tập quét này.")
    else:
        st.caption("Copy địa chỉ `0x...` dán sang **Polymarket Backtest Extractor** để xuất sổ cái sạch phân tích sâu.")
        disp_cols = ["rank", "verdict", "user_name", "wallet", "med_pos", "hold_redeem", "pnl_disp", "edge_z", "profile_url"]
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
                "hold_redeem": st.column_config.TextColumn("Hold • REDEEM", width="small"),
                "pnl_disp": st.column_config.TextColumn("Net PnL (Open)", width="medium"),
                "edge_z": st.column_config.TextColumn("TrueEdge • Z", width="small"),
                "profile_url": st.column_config.LinkColumn("Profile", display_text="Mở ↗", width="small"),
            },
        )

        if near_cnt > 0:
            near_df = cand_df[cand_df["_gates"] == 3][["user_name", "wallet", "flags"]]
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
