"""Polymarket Pro Wallet Finder v10.3 — Lean Single-File Streamlit App (<500 LOC)."""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st

VERSION = "10.3"
BASE_V2 = "https://data-api.polymarket.com/v2"
CLOB_HIST = "https://clob.polymarket.com/prices-history"
VN_TZ = timezone(timedelta(hours=7))
EVM_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+|```|</?[a-zA-Z_][a-zA-Z0-9_-]*[^>]*>")
ANCHORS = ("user", "status", "category", "time_period", "order_by", "sort_by", "sort_direction", "type", "side", "start")
SETTLED_ST = ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST", "MERGEABLE")
ST_PRIO = {"CLOSED": 5, "REDEEMABLE_LOST": 4, "REDEEMABLE": 3, "MERGEABLE": 2, "OPEN": 1}
TAKER_FEE = {"WEATHER": 0.01, "POLITICS": 0.01, "MENTIONS": 0.01, "ESPORTS": 0.05, "SPORTS": 0.05, "FINANCE": 0.05, "TECH": 0.05}

CATEGORIES = {
    "Weather (Thời tiết)": "WEATHER", "Esports (CS2/LoL/Dota)": "ESPORTS", "Sports (NBA/Tennis/Bóng đá)": "SPORTS",
    "Finance (Cổ phiếu/Vàng)": "FINANCE", "Economics (Fed/CPI/GDP)": "ECONOMICS", "Politics (Chính trị)": "POLITICS",
    "Crypto (Tiền mã hóa)": "CRYPTO", "Culture (Giải trí)": "CULTURE", "Mentions (Từ khóa)": "MENTIONS",
    "Tech (Công nghệ/AI)": "TECH", "All Categories (Toàn sàn)": "OVERALL",
}
RANGES = {"Gộp chéo (Month + All)": "CROSS_MA", "Monthly (30d)": "MONTH", "All Time": "ALL", "Weekly (7d)": "WEEK"}
PRESETS = {
    "v10 Copyability (CLOB + LogG)": dict(min_pnl=500, min_pv=2.0, min_ev=20, max_mkts=6000, max_ev=2500, max_idle=14, min_ev_usd=40, min_hold=2.5, max_live=25, min_zs=72, min_rd=70, min_roi=2.0, min_edge=0.2, min_core=50, max_fav=22, max_hedge=12, max_drift=2.5, min_score=65, strict=False),
    "Strict Copy-Trade (4/4)": dict(min_pnl=800, min_pv=3.0, min_ev=25, max_mkts=6000, max_ev=2500, max_idle=10, min_ev_usd=60, min_hold=3.0, max_live=20, min_zs=75, min_rd=78, min_roi=4.5, min_edge=1.5, min_core=65, max_fav=15, max_hedge=10, max_drift=2.0, min_score=72, strict=True),
}
_FRAGMENT = getattr(st, "fragment", lambda fn: fn)
_HAS_BORDER = "border" in inspect.signature(st.metric).parameters

def sf(v: Any, d: float = 0.0) -> float:
    try:
        f = float(v) if v is not None and not isinstance(v, (bool, dict, list)) else d
        return d if math.isnan(f) or math.isinf(f) else f
    except Exception:
        return d

def clean_text(v: Any, n: int = 80) -> str:
    s = re.sub(r"\s+", " ", _CTRL_RE.sub(" ", str(v or ""))).strip()
    return (s[: n - 1].rstrip() + "…") if len(s) > n else s

def to_epoch(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    f = sf(v, -1.0)
    if f > 0:
        return f / 1000.0 if f > 1e11 else f
    dt = pd.to_datetime(str(v).strip(), utc=True, errors="coerce")
    return None if pd.isna(dt) else float((dt - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds())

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

# ---------------- THREAD-SAFE HTTP & POLYMARKET v2 ----------------
def _make_pool(pool_size: int = 16) -> tuple[Callable[[], requests.Session], Callable[[], None]]:
    tls, created, lock = threading.local(), [], threading.Lock()
    def get_s() -> requests.Session:
        if not hasattr(tls, "s"):
            s = requests.Session()
            s.mount("https://", HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size))
            tls.s = s
            with lock:
                created.append(s)
        return tls.s
    return get_s, lambda: [s.close() for s in created]

def fetch_json(get_s: Callable[[], requests.Session], url: str, params: dict[str, Any], stats: dict[str, int], lock: threading.Lock, attempts: int = 3) -> Any:
    for i in range(attempts):
        try:
            r = get_s().get(url, params=params, timeout=(8.0, 18.0))
        except requests.RequestException:
            time.sleep(0.35 * (i + 1))
            continue
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                return None
        if r.status_code == 429:
            with lock:
                stats["429"] += 1
            time.sleep(min(6.0, sf(r.headers.get("Retry-After"), 1.0 * (i + 1))))
        elif r.status_code >= 500:
            time.sleep(0.45 * (i + 1))
        else:
            return None
    return None

def fetch_cursor(
    get_s: Callable[[], requests.Session], url: str, base_params: dict[str, Any], stats: dict[str, int], lock: threading.Lock,
    max_pages: int = 6, stop_ts: float | None = None, ts_keys: tuple[str, ...] = ("last_event_at", "timestamp"),
    start_cursor: str | None = None, min_pnl_stop: float | None = None,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    clean = {k: v for k, v in base_params.items() if v is not None}
    anc = {k: clean[k] for k in ANCHORS if k in clean}
    params = {**anc, "cursor": start_cursor} if start_cursor else dict(clean)
    rows, seen, more, nxt, stopped = [], ({start_cursor} if start_cursor else set()), False, None, False
    for _ in range(max(1, max_pages)):
        if (pay := fetch_json(get_s, url, params, stats, lock)) is None:
            break
        batch = pay if isinstance(pay, list) else (pay.get("data") or pay.get("results") or pay.get("leaderboard") or [])
        pag = pay.get("pagination") or {} if isinstance(pay, dict) else {}
        nxt = pag.get("next_cursor") or (pay.get("next_cursor") if isinstance(pay, dict) else None)
        more = bool(pag.get("has_more", bool(nxt)))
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
        if stopped or not more or not nxt or nxt in seen:
            break
        seen.add(nxt)
        params = {**anc, "cursor": nxt}
    return rows, (more and not stopped), nxt

# ---------------- CANONICAL LEDGER ----------------
def _col(df: pd.DataFrame, names: tuple[str, ...], default: Any = None) -> pd.Series:
    return next((df[n] for n in names if n in df.columns), pd.Series([default] * len(df), index=df.index))

def build_ledger(raw_pos: list[dict[str, Any]], raw_act: list[dict[str, Any]], sells_complete: bool = True, window_days: int = 0, now_ts: float | None = None) -> pd.DataFrame:
    if not raw_pos:
        return pd.DataFrame()
    df = pd.DataFrame(raw_pos)
    df["status"] = _col(df, ("status", "_q"), "CLOSED").astype(str).str.upper()
    for dst, ks in (("condition_id", ("condition_id",)), ("token_id", ("token_id", "asset", "asset_id")), ("event_id", ("event_id",)), ("event_slug", ("event_slug", "slug")), ("outcome", ("outcome",))):
        df[dst] = _col(df, ks, "").astype(str).str.strip()
    df["_p"] = df["status"].map(ST_PRIO).fillna(0)
    df["_k"] = np.where(df["token_id"] != "", "tk:" + df["token_id"], "co:" + df["condition_id"] + "|" + df["outcome"].str.lower())
    df = df.sort_values("_p", ascending=False, kind="stable").drop_duplicates("_k", keep="first").drop(columns=["_p", "_k"]).reset_index(drop=True)

    df["avg_price"] = pd.to_numeric(_col(df, ("avg_price",)), errors="coerce").fillna(0.0)
    df["total_size"] = pd.to_numeric(_col(df, ("total_size",)), errors="coerce").fillna(0.0)
    ec, tc = pd.to_numeric(_col(df, ("entry_cost_usdc",)), errors="coerce").fillna(0.0), pd.to_numeric(_col(df, ("total_cost_usdc",)), errors="coerce").fillna(0.0)
    rpnl, cv = pd.to_numeric(_col(df, ("realized_pnl",)), errors="coerce").fillna(0.0), pd.to_numeric(_col(df, ("current_value",)), errors="coerce").fillna(0.0)
    upnl = pd.to_numeric(_col(df, ("unrealized_pnl",)), errors="coerce").fillna(pd.Series(np.where(df["status"] == "OPEN", cv - ec, 0.0), index=df.index)).fillna(0.0)
    df["total_pnl"] = rpnl + upnl
    df["pos_first_ts"], df["pos_last_ts"] = to_epoch_series(_col(df, ("first_entry_at", "created_at"))), to_epoch_series(_col(df, ("last_event_at", "updated_at", "timestamp")))
    for c, v in (("act_buy", 0.0), ("buy_cnt", 0), ("sell_cnt", 0), ("first_buy_ts", np.nan), ("last_exit_ts", np.nan)):
        df[c] = v
    if raw_act:
        a = pd.DataFrame(raw_act)
        a["tp"], a["sd"] = _col(a, ("type", "activity_type"), "TRADE").astype(str).str.upper(), _col(a, ("side",), "").astype(str).str.upper()
        a["tk"] = _col(a, ("token_id", "asset", "asset_id"), "").astype(str).str.strip()
        u = pd.to_numeric(_col(a, ("usdc_size", "amount_usdc", "amount")), errors="coerce").fillna(0.0)
        a["u"] = np.where(u > 0, u, pd.to_numeric(_col(a, ("price",)), errors="coerce").fillna(0) * pd.to_numeric(_col(a, ("size",)), errors="coerce").fillna(0))
        a["ts"] = to_epoch_series(_col(a, ("timestamp", "created_at")))
        for sd, cols, agg in (
            ("BUY", ["act_buy", "buy_cnt", "first_buy_ts"], dict(act_buy=("u", "sum"), buy_cnt=("u", "count"), first_buy_ts=("ts", "min"))),
            ("SELL", ["sell_cnt", "last_exit_ts"], dict(sell_cnt=("u", "count"), last_exit_ts=("ts", "max"))),
        ):
            sub = a[(a["tp"] == "TRADE") & (a["sd"] == sd) & (a["tk"] != "")]
            if not sub.empty:
                df = df.drop(columns=cols).merge(sub.groupby("tk", as_index=False).agg(**agg), left_on="token_id", right_on="tk", how="left").drop(columns=["tk"])
        for c in ("act_buy", "buy_cnt", "sell_cnt"):
            df[c] = df[c].fillna(0)

    pos_c = np.maximum(ec, tc)
    ts_c = np.where((df["act_buy"] <= 0.05) & (pos_c <= 0.05) & (df["total_size"] > 0) & (df["avg_price"] > 0.001) & (df["avg_price"] <= 1.0), df["total_size"] * df["avg_price"], 0.0)
    imp_c = np.where((df["avg_price"] > 0.001) & (df["avg_price"] < 0.999) & (rpnl > 0), rpnl * df["avg_price"] / (1.0 - df["avg_price"]), np.where(rpnl < 0, rpnl.abs(), 0.0))
    df["true_cost"] = np.where(np.maximum(df["act_buy"], pos_c) > 0.05, np.maximum(df["act_buy"], pos_c), np.where(ts_c > 0.05, ts_c, imp_c))
    df = df[(df["status"] == "OPEN") | (df["total_pnl"].abs() > 1e-6) | (df["true_cost"] > 0.01)].reset_index(drop=True)
    if df.empty:
        return df

    df["first_ts"] = df["first_buy_ts"].fillna(df["pos_first_ts"]).fillna(df["pos_last_ts"])
    df["last_ts"] = df["pos_last_ts"].fillna(df["last_exit_ts"]).fillna(df["first_ts"])
    exit_t = df["last_exit_ts"].fillna(df["pos_last_ts"])
    df["hold_hours"] = np.where(df["first_ts"].notna() & exit_t.notna() & (exit_t >= df["first_ts"]), (exit_t - df["first_ts"]) / 3600.0, np.nan)
    if window_days > 0:
        cut = (time.time() if now_ts is None else now_ts) - window_days * 86400.0
        df = df[(df["status"] == "OPEN") | (df["last_ts"] >= cut) | (df["first_ts"] >= cut)].reset_index(drop=True)
        if df.empty:
            return df

    # Fix Polymarket v2 bug: unburned total losses appear with status=REDEEMABLE
    df["is_win"] = np.where(df["status"] == "REDEEMABLE_LOST", False, df["total_pnl"] > 0)
    df["has_act"] = (df["buy_cnt"] + df["sell_cnt"]) > 0
    df["is_hold"] = (df["status"] != "OPEN") & (df["sell_cnt"] == 0) & (sells_complete | df["has_act"])
    df["event_cluster_id"] = np.where(df["event_id"] != "", "ev:" + df["event_id"], np.where(df["event_slug"] != "", "slug:" + df["event_slug"], "cid:" + df["condition_id"]))
    sig = df[(df["condition_id"] != "") & (df["true_cost"] >= 10.0)]
    df["is_hedged"] = df["condition_id"].isin(set(sig.groupby("condition_id")["outcome"].nunique().loc[lambda s: s >= 2].index))
    return df

# ---------------- CLOB TRANSFERABILITY + v10.3 COPYABILITY ----------------
def analyze_clob_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    pre_d, d1m, d5m, clv = [], [], [], []
    for s in samples:
        ep, ets = sf(s.get("entry_price")), int(sf(s.get("entry_ts")))
        pts = sorted([(int(sf(h.get("t"))), sf(h.get("p"))) for h in (s.get("history") or []) if h.get("t") is not None])
        if not (0.03 <= ep <= 0.97) or ets <= 0 or len(pts) < 3:
            continue
        p_pre = next((p for t, p in reversed(pts) if t <= ets), None)
        p1, p5 = next((p for t, p in pts if t >= ets + 60), None), next((p for t, p in pts if t >= ets + 300), None)
        if p1 is None:
            continue
        nt = [(t, p) for t, p in pts if t >= ets + 60 and 0.03 <= p <= 0.97]
        p_ref = (next((p for t, p in nt if t >= ets + 3600), None) if (len(nt) >= 2 and nt[len(nt) // 2][0] >= ets + 3600) else (nt[len(nt) // 2][1] if len(nt) >= 2 else None))
        d1m.append((p1 - ep) * 100.0)
        if p_pre is not None:
            pre_d.append((ep - p_pre) * 100.0)
        if p5 is not None:
            d5m.append((p5 - ep) * 100.0)
        if p_ref is not None:
            clv.append((p_ref - p1) * 100.0)
    n = len(d1m)
    med1, med_clv = (round(float(np.median(d1m)), 2) if n else None), (round(float(np.median(clv)), 2) if clv else None)
    mk, sn = (round(sum(x < -0.5 for x in pre_d) / len(pre_d) * 100.0, 1) if pre_d else None), (round(sum(x > 2.0 for x in d1m) / n * 100.0, 1) if n else None)
    cls = "INSUFFICIENT" if (n < 3 or med1 is None) else ("LATENCY_SNIPER" if (med1 > 2.0 or (sn or 0) >= 45) else ("PASSIVE_MAKER" if (mk or 0) >= 55 else ("SLOW_ALPHA" if (med1 <= 1.0 and (med_clv is None or med_clv >= 0)) else "MODERATE_LAG")))
    return dict(n_samples=n, med_drift_1m_c=med1, med_drift_5m_c=round(float(np.median(d5m)), 2) if d5m else None, med_clv_60s_c=med_clv, maker_ratio_pct=mk, sniper_pct=sn, execution_class=cls)

def probe_clob(get_s: Callable[[], requests.Session], raw_act: list[dict[str, Any]], stats: dict[str, int], lock: threading.Lock, max_samples: int = 12) -> dict[str, Any]:
    now_t = time.time()
    buys = sorted([(int(ts), str(a.get("token_id") or a.get("asset") or "").strip(), sf(a.get("price"))) for a in raw_act if str(a.get("side") or "").upper() == "BUY" and 0.03 <= sf(a.get("price")) <= 0.97 and (ts := to_epoch(a.get("timestamp"))) and ts <= now_t - 360], reverse=True)
    seen: set[str] = set()
    picked = [(ts, tk, ep) for ts, tk, ep in buys if tk and not (tk in seen or seen.add(tk))][:max_samples]
    if not picked:
        return analyze_clob_samples([])
    def _one(b: tuple[int, str, float]) -> dict[str, Any]:
        ts, tk, ep = b
        pay = fetch_json(get_s, CLOB_HIST, {"market": tk, "startTs": ts - 300, "endTs": ts + 7200, "fidelity": 1}, stats, lock, attempts=2)
        return dict(entry_ts=ts, entry_price=ep, history=(pay.get("history") if isinstance(pay, dict) else []) or [])
    with ThreadPoolExecutor(max_workers=4) as ex:
        return analyze_clob_samples(list(ex.map(_one, picked)))

def build_event_episodes(settled: pd.DataFrame, delay_c: float = 0.0, fee_rate: float = 0.02) -> pd.DataFrame:
    sub = settled[settled["true_cost"] > 0.05]
    if sub.empty:
        return pd.DataFrame()
    c, pnl, p = sub["true_cost"].to_numpy("float64"), sub["total_pnl"].to_numpy("float64"), sub["avg_price"].clip(0.02, 0.98).to_numpy("float64")
    p_d = np.minimum(0.99, p + max(0.0, delay_c) / 100.0)
    pnl_adj = np.maximum(0.0, c + pnl) * (p / np.minimum(0.995, p_d + max(0.0, fee_rate) * p_d * (1.0 - p_d))) - c
    ep = pd.DataFrame({"ev": sub["event_cluster_id"].to_numpy(), "c": c, "pa": pnl_adj, "ts": sub["last_ts"].fillna(sub["first_ts"]).to_numpy("float64")}).groupby("ev", sort=False).agg(ev_cost=("c", "sum"), ev_pnl_adj=("pa", "sum"), ev_ts=("ts", "max")).reset_index()
    if len(ep) >= 10 and not (kept := ep[ep["ev_cost"] >= min(5.0, max(1.0, 0.05 * float(ep["ev_cost"].median())))]).empty:
        ep = kept.reset_index(drop=True)
    ep["ev_roi_adj"] = (ep["ev_pnl_adj"] / ep["ev_cost"]).clip(-1.0, 8.0)
    return ep

def score_wallet(df: pd.DataFrame, cfg: dict[str, Any], z_min: float, clob_probe: dict[str, Any] | None = None, sells_complete: bool = True, now_ts: float | None = None, cat: str = "OVERALL") -> dict[str, Any]:
    settled = df[df["status"] != "OPEN"] if not df.empty else pd.DataFrame()
    open_df = df[df["status"] == "OPEN"] if not df.empty else pd.DataFrame()
    if settled.empty:
        return dict(copy_verdict="REJECT", hygiene_ok=False, hygiene_fails=["no_settled"], copyability_score=0.0, roi_pct=0.0, shrunk_log_g_pct=0.0, shrunk_log_g_lcb_pct=-5.0)
    ref_now, pool = (time.time() if now_ts is None else now_ts), (settled if sells_complete else settled[settled["has_act"]])
    tot_c, tot_p = float(settled["true_cost"].sum()), float(settled["total_pnl"].sum())
    roi = (tot_p / tot_c * 100.0) if tot_c > 0 else 0.0
    p_c, c_a = settled["avg_price"].clip(0.02, 0.98), settled["true_cost"].clip(lower=0.0)
    rp = np.clip(p_c * (1.0 + np.where(c_a > 0.05, settled["total_pnl"] / c_a.replace(0, np.nan), 0.0)), 0.0, 1.0)
    cap_edge = float(((rp - p_c) * c_a).sum() / max(tot_c, 1.0) * 100.0)
    denom = float(np.sqrt((pd.DataFrame({"g": settled["event_cluster_id"], "s": c_a * np.sqrt((1 - p_c) / p_c)}).groupby("g", sort=False)["s"].sum() ** 2).sum()))
    ev_z = tot_p / denom if denom > 0 else 0.0
    vh = pool["hold_hours"].dropna() if len(pool["hold_hours"].dropna()) >= 5 else settled["hold_hours"].dropna()
    med_hold = round(float(vh.median()), 2) if len(vh) >= 5 else None
    hp = settled[settled["hold_hours"].notna()]
    live_pct = float(hp.loc[hp["hold_hours"] < 1.5, "true_cost"].sum() / max(float(hp["true_cost"].sum()), 1.0) * 100.0) if med_hold is not None else 100.0
    zs_pct = float((pool["sell_cnt"] == 0).mean() * 100.0) if len(pool) else 0.0
    pos_p = float(pool.loc[pool["total_pnl"] > 0, "total_pnl"].sum())
    rd_pct = float(pool.loc[pool["is_hold"] & (pool["total_pnl"] > 0), "total_pnl"].sum() / pos_p * 100.0) if pos_p > 0 else 0.0
    core_pct = float(settled.loc[(settled["avg_price"] >= 0.20) & (settled["avg_price"] <= 0.80), "true_cost"].sum() / max(tot_c, 1.0) * 100.0)
    fav_pct = float(settled.loc[settled["avg_price"] >= 0.85, "true_cost"].sum() / max(tot_c, 1.0) * 100.0)
    hedge_pct = float(settled.loc[settled["is_hedged"], "true_cost"].sum() / max(tot_c, 1.0) * 100.0)
    ex5 = tot_p - float(settled.nlargest(5, "total_pnl")["total_pnl"].sum())
    baghold = (float(open_df["total_pnl"].sum()) if not open_df.empty else 0.0) < -0.35 * max(tot_p, 1.0)

    pr = clob_probe or {}
    cn, d1m, clv, mk, ec = int(pr.get("n_samples") or 0), pr.get("med_drift_1m_c"), pr.get("med_clv_60s_c"), pr.get("maker_ratio_pct"), str(pr.get("execution_class") or "INSUFFICIENT")
    delay_c = round(min(10.0, max(0.0, float(d1m))) + (1.5 if (mk or 0) >= 55 else (0.5 if (mk or 0) >= 40 else 0.0)), 2) if (cn >= 3 and d1m is not None) else 1.0
    ep = build_event_episodes(settled, delay_c=delay_c, fee_rate=TAKER_FEE.get(cat, 0.02))
    n_ev, med_ev = len(ep), (round(float(ep["ev_cost"].median()), 2) if len(ep) else 0.0)
    g_adj = np.log(np.clip(1.0 + 0.05 * ep["ev_roi_adj"].to_numpy("float64"), 0.01, None)) if n_ev else np.array([0.0])
    w_eb = n_ev / (n_ev + 20.0)
    shrunk_g = float(w_eb * g_adj.mean() * 100.0) if n_ev else 0.0
    shrunk_lcb = shrunk_g - 1.28 * w_eb * (float(np.std(g_adj, ddof=1) / math.sqrt(n_ev) * 100.0) if n_ev >= 2 else 5.0)
    wf_pos, wf_tot = 0, 0
    if n_ev:
        ets = ep["ev_ts"].to_numpy("float64")
        for lo, hi in ((90, 60), (60, 30), (30, -1)):
            m = np.isfinite(ets) & (ets >= ref_now - lo * 86400.0) & (ets < ref_now - hi * 86400.0)
            if int(m.sum()) >= 3:
                wf_tot += 1
                wf_pos += int(g_adj[m].mean() > 0)

    hold_ok = med_hold is not None and med_hold >= cfg["min_hold"]
    disc = 16 * np.clip((zs_pct - 55) / 43, 0, 1) + 6 * np.clip((rd_pct - 60) / 35, 0, 1) + (6 if hold_ok else 0) + 6 * np.clip(1 - max(0, live_pct - 10) / 30, 0, 1)
    struct = 6 * np.clip((core_pct - 40) / 40, 0, 1) + 5 * np.clip(1 - max(0, fav_pct - 10) / 25, 0, 1) + 4 * np.clip(1 - max(0, hedge_pct - 5) / 20, 0, 1) + (4 if ex5 > 0 else 0) + (3 if not baghold else -6)
    lg_p = float(np.clip((shrunk_g + 0.05) / 1.05, 0, 1) * 8)
    comp = (min(2.0, lg_p) if shrunk_g <= 0 else lg_p) + 4 * np.clip(cap_edge / 4, 0, 1) + 4 * np.clip(roi / 8, 0, 1)
    clob_p = 12.0 if (cn < 3 or d1m is None) else float(np.clip(18 * np.clip(1 - max(0, float(d1m)) / 3, 0, 1) - (5 if (mk or 0) >= 55 else 0) + np.clip(float(clv or 0) * 1.5, -3, 3), 0, 18))
    score = round(float(np.clip(disc + struct + comp + clob_p + (10 * wf_pos / wf_tot if wf_tot else 4.0), 0, 100)), 1)

    sniper_kill = cn >= 5 and ((d1m is not None and float(d1m) > cfg["max_drift"]) or ec == "LATENCY_SNIPER")
    fails = [msg for bad, msg in (
        (tot_p <= 0 or roi < cfg["min_roi"], f"ROI {roi:+.1f}%<{cfg['min_roi']}%"), (cap_edge < cfg["min_edge"], f"Edge {cap_edge:+.1f}%"),
        (n_ev < cfg["min_ev"], f"Ev {n_ev}<{cfg['min_ev']}"), (med_ev < cfg["min_ev_usd"], f"EvSize ${med_ev:.0f}"),
        (not hold_ok, "Hold N/A" if med_hold is None else f"Hold {med_hold:.1f}h"), (live_pct > cfg["max_live"], f"Live {live_pct:.0f}%"),
        (zs_pct < cfg["min_zs"], f"ZS {zs_pct:.0f}%"), (rd_pct < cfg["min_rd"], f"RD {rd_pct:.0f}%"),
        (core_pct < cfg["min_core"], f"Core {core_pct:.0f}%"), (fav_pct > cfg["max_fav"], f">=85c {fav_pct:.0f}%"),
        (hedge_pct > cfg["max_hedge"], f"Hedge {hedge_pct:.0f}%"), (ex5 <= 0, f"exTop5 ${ex5:+,.0f}"),
        (baghold, "OpenBaghold"), (sniper_kill, f"Sniper +1m {d1m}c"),
    ) if bad]
    verdict = "COPY_READY" if (not fails and tot_p > 0 and roi >= cfg["min_roi"] and shrunk_g > 0 and score >= cfg["min_score"] and (not cfg["strict"] or ev_z >= z_min)) else ("WATCHLIST" if (not sniper_kill and ec != "LATENCY_SNIPER" and tot_p > 0 and roi > 0 and len(fails) <= 1 and score >= 52 and shrunk_g > 0) else "REJECT")
    return dict(copy_verdict=verdict, hygiene_ok=not fails, hygiene_fails=fails, copyability_score=score, shrunk_log_g_pct=round(shrunk_g, 3), shrunk_log_g_lcb_pct=round(shrunk_lcb, 3), zero_sell_pct=round(zs_pct, 1), clob_drift_1m_c=d1m, clob_clv_60s_c=clv, maker_ratio_pct=mk, execution_class=ec, wf_label=f"{wf_pos}/{wf_tot}", n_events=n_ev, med_event_usd=med_ev, med_hold_hours=med_hold, net_pnl_usd=round(tot_p, 2), roi_pct=round(roi, 2), cap_edge_pct=round(cap_edge, 2), event_z=round(ev_z, 2))

# ---------------- STREAMING 3-TIER SCANNER ----------------
def run_scan(cat: str, rng: str, order_by: str, top_n: int, merge_vol: bool, cfg: dict[str, Any], window_days: int, workers: int = 20, progress_cb: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    t0, now_ts, stats, lock = time.perf_counter(), time.time(), {"429": 0}, threading.Lock()
    cut = (now_ts - window_days * 86400.0) if window_days > 0 else None
    a_evt = math.sqrt(2 * math.log(max(top_n, 2)))
    em = max(0.0, a_evt - (math.log(max(math.log(max(top_n, 2)), 1.01)) + math.log(4 * math.pi)) / (2 * a_evt))
    z_min = max(1.65, round(0.75 * em, 2)) if cfg["strict"] else max(1.45, round(0.65 * em, 2))
    get_s, close_all = _make_pool(max(16, workers))

    try:
        if progress_cb:
            progress_cb(0.05, f"Step 1: Pulling Leaderboard ({cat} • {rng})...")
        slices = [(p, o) for p in (["MONTH", "ALL"] if rng == "CROSS_MA" else [rng.upper()]) for o in (["PNL", "VOL"] if merge_vol else [order_by])]
        per_n = min(1000, math.ceil(top_n * (1.5 if len(slices) == 1 else 0.85)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            raw_s = list(ex.map(lambda s: fetch_cursor(get_s, f"{BASE_V2}/leaderboard", {"category": cat, "time_period": s[0], "order_by": s[1], "limit": min(500, max(50, per_n))}, stats, lock, max_pages=math.ceil(per_n / 500), min_pnl_stop=cfg["min_pnl"] if s[1] == "PNL" else None), slices))
            wmap: dict[str, dict[str, Any]] = {}
            for rows, _, _ in raw_s:
                for idx, r in enumerate(rows[:per_n], 1):
                    w = next((v.lower() for k in ("user_id", "proxyWallet", "proxy_wallet", "user_address", "wallet", "address", "user") if EVM_RE.match(v := str(r.get(k) or "").strip())), "")
                    if not w:
                        continue
                    pnl, vol = sf(r.get("pnl") or r.get("total_pnl")), sf(r.get("vol") or r.get("volume") or r.get("total_volume"))
                    nm = clean_text(r.get("user_name") or r.get("userName") or r.get("name") or r.get("pseudonym") or "", 48) or f"{w[:6]}...{w[-4:]}"
                    if w not in wmap or pnl > wmap[w]["pnl"]:
                        wmap[w] = dict(rank=min(int(sf(r.get("rank"), idx)), wmap[w]["rank"]) if w in wmap else int(sf(r.get("rank"), idx)), user_name=nm, wallet=w, pnl=pnl, pv=round(pnl / vol * 100, 2) if vol > 0 else 0.0, profile_url=f"https://polymarket.com/profile/{w}")
                    else:
                        wmap[w]["rank"] = min(wmap[w]["rank"], int(sf(r.get("rank"), idx)))
            if not wmap:
                return {"error": "Leaderboard trả về rỗng."}

            all_lb = sorted(wmap.values(), key=lambda x: (x["rank"], -x["pnl"]))
            skipped = [{**r, "gate": "Surface", "reason": f"PnL ${r['pnl']:,.0f} / P/V {r['pv']:.1f}%"} for r in all_lb if r["pnl"] < cfg["min_pnl"] or r["pv"] < cfg["min_pv"]]
            s1_pass = [r for r in all_lb if r["pnl"] >= cfg["min_pnl"] and r["pv"] >= cfg["min_pv"]][:top_n]
            cands, t3, q_zs, max_p = [], 0, max(35.0, cfg["min_zs"] - 20.0), max(2, math.ceil(cfg["max_mkts"] / 500))

            def _pull(w: str, st_n: str, mp: int, cur: str | None = None) -> tuple[list[dict[str, Any]], bool, str | None]:
                p = {"user": w, "status": st_n, "limit": 500, **({"sort_by": "TIMESTAMP", "sort_direction": "DESC"} if st_n == "CLOSED" else {})}
                rs, hm, nc = fetch_cursor(get_s, f"{BASE_V2}/positions", p, stats, lock, max_pages=mp, stop_ts=cut if st_n == "CLOSED" else None, start_cursor=cur)
                return [{**x, "_q": st_n} for x in rs], hm, nc

            def _audit(row: dict[str, Any]) -> tuple[str, dict[str, Any], bool]:
                w = row["wallet"]
                acts1, _, _ = fetch_cursor(get_s, f"{BASE_V2}/activity", {"user": w, "limit": 100}, stats, lock, max_pages=1)
                ts_l = [t for a in acts1 if (t := to_epoch(a.get("timestamp") or a.get("created_at"))) is not None]
                if not ts_l or (now_ts - max(ts_l)) / 86400.0 > cfg["max_idle"]:
                    return "skip", {**row, "gate": "Tier 1", "reason": "Inactive"}, False
                all_cids = {str(a.get("condition_id") or "") for a in acts1} - {""}
                sell_cids = {str(a.get("condition_id") or "") for a in acts1 if str(a.get("side") or "").upper() == "SELL"}
                if len(all_cids) >= 10 and len(all_cids - sell_cids) / len(all_cids) * 100 < q_zs:
                    return "skip", {**row, "gate": "Tier 1", "reason": "Early seller"}, False
                snap = {s: _pull(w, s, 1) for s in SETTLED_ST}
                flat, any_m = [x for rs, _, _ in snap.values() for x in rs], any(hm for _, hm, _ in snap.values())
                if not any_m and (len(flat) < cfg["min_ev"] or sum(sf(x.get("realized_pnl")) + sf(x.get("unrealized_pnl")) for x in flat) <= 0):
                    return "skip", {**row, "gate": "Tier 2", "reason": "Small sample / Neg PnL"}, False
                act_s = int(cut) if cut else None
                more_s = [(_pull(w, s, max_p - 1, snap[s][2]) if (snap[s][1] and snap[s][2]) else ([], False, None)) for s in SETTLED_ST]
                settled_p = [x for s, (mr, _, _) in zip(SETTLED_ST, more_s) for x in (snap[s][0] + mr)]
                ev_est = len({str(p.get("event_id") or p.get("event_slug") or p.get("condition_id") or "") for p in settled_p} - {""})
                if any(tr for _, tr, _ in more_s) or (len(settled_p) > cfg["max_mkts"] and ev_est > cfg["max_ev"]):
                    return "skip", {**row, "gate": "Tier 3: Truncated", "reason": f">{cfg['max_mkts']} settled ({ev_est} ev)"}, True
                open_p = _pull(w, "OPEN", 3)[0]
                sells, sells_tr, _ = fetch_cursor(get_s, f"{BASE_V2}/activity", {"user": w, "type": "TRADE", "side": "SELL", "limit": 500, "start": act_s}, stats, lock, max_pages=6, stop_ts=cut, ts_keys=("timestamp",))
                buys = fetch_cursor(get_s, f"{BASE_V2}/activity", {"user": w, "type": "TRADE", "side": "BUY", "limit": 500, "start": act_s}, stats, lock, max_pages=6, stop_ts=cut, ts_keys=("timestamp",))[0]
                ledger = build_ledger(settled_p + open_p, sells + buys, sells_complete=not sells_tr, window_days=window_days, now_ts=now_ts)
                ev = score_wallet(ledger, cfg, z_min, sells_complete=not sells_tr, now_ts=now_ts, cat=cat)
                if ev["copy_verdict"] in ("COPY_READY", "WATCHLIST"):
                    ev = score_wallet(ledger, cfg, z_min, clob_probe=probe_clob(get_s, buys, stats, lock, 12), sells_complete=not sells_tr, now_ts=now_ts, cat=cat)
                if ev["copy_verdict"] in ("COPY_READY", "WATCHLIST"):
                    return "cand", {**row, **ev}, True
                return "skip", {**row, "gate": f"Tier 3 ({ev['copyability_score']:.0f}pt)", "reason": " • ".join(ev["hygiene_fails"][:4]) or "Below threshold"}, True

            futs = [ex.submit(_audit, r) for r in s1_pass]
            for done, fut in enumerate(as_completed(futs), 1):
                kind, payload, did_t3 = fut.result()
                t3 += int(did_t3)
                (cands if kind == "cand" else skipped).append(payload)
                if progress_cb and (done % 3 == 0 or done == len(futs)):
                    progress_cb(0.10 + 0.88 * done / max(len(futs), 1), f"Audited {done}/{len(futs)} • Found {len(cands)} • 429s: {stats['429']}")
    finally:
        close_all()

    cands.sort(key=lambda r: (2 if r["copy_verdict"] == "COPY_READY" else 1, r["copyability_score"], r["shrunk_log_g_lcb_pct"]), reverse=True)
    return dict(candidates=cands, skipped_df=pd.DataFrame(skipped), meta=dict(cat=cat, rng=rng, window_days=window_days, total_lb=len(all_lb), t3=t3, rate_429=stats["429"], elapsed=round(time.perf_counter() - t0, 1), scanned_at=datetime.now(VN_TZ).strftime("%H:%M:%S %d/%m")))

# ---------------- STREAMLIT UI ----------------
def _metric(col: Any, lbl: str, val: Any, delta: Any = None, dc: str = "normal") -> None:
    col.metric(lbl, val, delta=delta, delta_color=dc, **({"border": True} if _HAS_BORDER else {}))

def main() -> None:
    st.set_page_config(page_title=f"Polymarket Wallet Finder v{VERSION}", page_icon="⚡", layout="wide")
    st.session_state.setdefault("bt_url", os.getenv("BACKTEST_APP_URL", ""))
    with st.sidebar:
        st.header(f"⚡ Finder v{VERSION}")
        cfg = dict(PRESETS[st.radio("Bộ lọc:", list(PRESETS.keys()), index=0)])
        win = st.selectbox("Cửa sổ", [90, 180, 365, 0], format_func=lambda d: "Toàn bộ" if d == 0 else f"{d} ngày gần nhất", index=0)
        workers = st.slider("Luồng quét song song", 8, 36, 20, 4)
        st.session_state["bt_url"] = st.text_input("🔗 URL App Backtest", value=st.session_state["bt_url"], placeholder="https://polymarket-backtest.streamlit.app").strip()
        st.caption(f"ZS ≥ `{cfg['min_zs']}%` • Hold ≥ `{cfg['min_hold']}h` • ROI ≥ `{cfg['min_roi']}%` • CLOB +1m ≤ `{cfg['max_drift']}¢`")

    st.title(f"⚡ Polymarket Pro Wallet Finder v{VERSION}")
    c1, c2, c3, c4, c5, c6 = st.columns([2.0, 1.3, 0.8, 0.9, 1.0, 1.3], vertical_alignment="bottom")
    cat, rng, order = CATEGORIES[c1.selectbox("Category", list(CATEGORIES.keys()))], RANGES[c2.selectbox("Range", list(RANGES.keys()))], c3.selectbox("Sort", ["PNL", "VOL"])
    top_n, merge_v = int(c4.number_input("Top N", 20, 1000, 200, 20)), c5.checkbox("Gộp VOL")
    if c6.button("🚀 QUÉT NHANH", type="primary", use_container_width=True):
        with st.status("Đang quét Finder v10...", expanded=True) as box:
            bar = st.progress(0.02, text="Khởi động...")
            pack = run_scan(cat, rng, order, top_n, merge_v, cfg, int(win), workers, lambda p, m: bar.progress(min(0.99, p), text=m))
            if "error" in pack:
                box.update(label=f"❌ {pack['error']}", state="error")
            else:
                bar.progress(1.0, text="Hoàn tất!")
                box.update(label=f"✅ Quét xong {pack['meta']['total_lb']} ví trong {pack['meta']['elapsed']}s", state="complete", expanded=False)
                st.session_state["scan_pack"] = pack

    pack = st.session_state.get("scan_pack")
    if not pack:
        return
    cands, sk_df, m, bt_url = pack["candidates"], pack["skipped_df"], pack["meta"], st.session_state["bt_url"]
    drifts = [c["clob_drift_1m_c"] for c in cands if c.get("clob_drift_1m_c") is not None]
    avg_d = sum(drifts) / len(drifts) if drifts else None
    k1, k2, k3, k4 = st.columns(4)
    _metric(k1, "🟢 Copy-Ready", f"{sum(c['copy_verdict']=='COPY_READY' for c in cands)} ví", f"Tổng đạt: {len(cands)}", "off")
    _metric(k2, "🟡 Watchlist", f"{sum(c['copy_verdict']=='WATCHLIST' for c in cands)} ví", f"LB {m['total_lb']} • T3 {m['t3']}", "off")
    _metric(k3, "📡 CLOB +1m TB", f"{avg_d:+.2f}¢" if avg_d is not None else "—", f"Cửa sổ {m['window_days'] or 'All'}d", "inverse" if avg_d is not None else "off")
    _metric(k4, "⚡ Thời gian", f"{m['elapsed']}s", f"{m['scanned_at']} • 429s: {m['rate_429']}", "off")

    if not cands:
        st.info("Không có ví nào đạt chuẩn Copy-Ready / Watchlist trong tập quét này.")
    else:
        if bt_url and len(cands) >= 2:
            st.markdown(f"🔗 **[So sánh chéo Top {min(len(cands), 8)} ví trên App Backtest ↗]({bt_url.rstrip('/')}/?{urlencode({'wallets': ','.join(c['wallet'] for c in cands[:8]), 'autorun': '1'})})**")
        @_FRAGMENT
        def _table() -> None:
            em = {"SLOW_ALPHA": "🟢 Slow Alpha", "MODERATE_LAG": "🟡 Mod. Lag", "PASSIVE_MAKER": "🟠 Maker", "LATENCY_SNIPER": "🔴 Sniper"}
            bt_link = lambda w, n="": f"{bt_url.rstrip('/')}/?{urlencode({'wallet': w, 'autorun': '1', **({'name': n} if n else {})})}" if bt_url else ""
            df = pd.DataFrame([dict(rank=c["rank"], status="🟢 Copy-Ready" if c["copy_verdict"] == "COPY_READY" else "🟡 Watchlist", user_name=c["user_name"], score=c["copyability_score"], logg=c["shrunk_log_g_pct"], zs=c["zero_sell_pct"], d1m=c["clob_drift_1m_c"], clv=c["clob_clv_60s_c"], mk=c["maker_ratio_pct"], cls=em.get(c["execution_class"], "⚪ N/A"), wf=c["wf_label"], ev=c["n_events"], sz=c["med_event_usd"], hold=c["med_hold_hours"], roi=c["roi_pct"], ez=c["event_z"], wallet=c["wallet"], audit=bt_link(c["wallet"], c["user_name"]), profile=c["profile_url"]) for c in cands])
            cols = ["rank", "status", "user_name", "score", "logg", "zs", "d1m", "clv", "mk", "cls", "wf", "ev", "sz", "hold", "roi", "ez", "wallet"] + (["audit"] if bt_url else []) + ["profile"]
            cc = dict(rank=st.column_config.NumberColumn("Hạng", format="#%d"), status=st.column_config.TextColumn("Trạng thái"), user_name=st.column_config.TextColumn("Tên ví"), score=st.column_config.ProgressColumn("Điểm Copy", min_value=0, max_value=100, format="%.1f"), logg=st.column_config.NumberColumn("LogG (+60s+Fee)", format="%+.3f%%"), zs=st.column_config.NumberColumn("Zero-Sell", format="%.0f%%"), d1m=st.column_config.NumberColumn("CLOB +1m", format="%+.2f¢"), clv=st.column_config.NumberColumn("CLV 60s", format="%+.2f¢"), mk=st.column_config.NumberColumn("Maker %", format="%.0f%%"), cls=st.column_config.TextColumn("Loại Lệnh"), wf=st.column_config.TextColumn("WF 30d"), ev=st.column_config.NumberColumn("Events", format="%d"), sz=st.column_config.NumberColumn("Size/Ev", format="$%,.0f"), hold=st.column_config.NumberColumn("Hold", format="%.1fh"), roi=st.column_config.NumberColumn("ROI", format="%+.1f%%"), ez=st.column_config.NumberColumn("EventZ", format="%.2f"), wallet=st.column_config.TextColumn("0x"), audit=st.column_config.LinkColumn("Backtest", display_text="Audit ↗"), profile=st.column_config.LinkColumn("Profile", display_text="Mở ↗"))
            ev = st.dataframe(df[cols], use_container_width=True, hide_index=True, column_config=cc, on_select="rerun", selection_mode="single-row", key="cand_tbl")
            if sel := getattr(getattr(ev, "selection", None), "rows", []):
                r = df.iloc[sel[0]]
                a1, a2, a3 = st.columns([2.2, 1.3, 1.0])
                a1.info(f"Đang chọn: **{r['user_name']}** (`{r['wallet']}`)")
                if bt_url:
                    a2.link_button("🧬 Kiểm Toán 5 Trục ↗", bt_link(str(r["wallet"]), str(r["user_name"])), type="primary", use_container_width=True)
                a3.link_button("Profile ↗", str(r["profile"]), use_container_width=True)
        _table()

    t1, t2 = st.tabs(["📥 Xuất JSON & 0x", f"⚪ Ví bị loại ({len(sk_df)})"])
    with t1:
        js, wl = json.dumps({"schema_version": "2.0", "meta": m, "candidates": cands}, ensure_ascii=False, separators=(",", ":")), "\n".join(c["wallet"] for c in cands)
        d1, d2 = st.columns(2)
        d1.download_button("📥 Tải finder_v10.json", js.encode(), "finder_v10.json", "application/json", use_container_width=True)
        d2.download_button("📋 Tải danh sách 0x", (wl + "\n").encode(), "wallets.txt", "text/plain", use_container_width=True, disabled=not cands)
        st.code(wl or "(trống)", language="text")
    with t2:
        if not sk_df.empty:
            st.dataframe(sk_df[["rank", "gate", "user_name", "wallet", "reason"]], use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()
