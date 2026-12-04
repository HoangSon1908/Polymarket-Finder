import marimo

__generated_with = "0.10.0"
app = marimo.App(width="full", app_title="Polymarket Pro Wallet Finder (v8.3 Fast)")


@app.cell
def _imports():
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

    import marimo as mo
    import numpy as np
    import pandas as pd
    import requests
    from requests.adapters import HTTPAdapter

    return (
        Any,
        Callable,
        HTTPAdapter,
        ThreadPoolExecutor,
        as_completed,
        datetime,
        json,
        math,
        mo,
        np,
        pd,
        re,
        requests,
        sqlite3,
        threading,
        time,
        timedelta,
        timezone,
        zlib,
    )


@app.cell
def _constants(re, threading, timedelta, timezone):
    BASE_V2_URL = "https://data-api.polymarket.com/v2"
    LEADERBOARD_URL = f"{BASE_V2_URL}/leaderboard"
    POSITIONS_URL = f"{BASE_V2_URL}/positions"
    ACTIVITY_URL = f"{BASE_V2_URL}/activity"

    CACHE_DB_PATH = "wallet_finder_v8_cache.sqlite"
    CACHE_TTL_SEC = 12 * 3600
    DEFAULT_WORKERS = 24

    VN_TZ = timezone(timedelta(hours=7))
    EVM_ADDR_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
    THREAD_LOCAL = threading.local()

    CATEGORY_OPTIONS = {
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

    RANGE_OPTIONS = {
        "Monthly (30d)": "month",
        "All Time": "all",
        "Weekly (7d)": "week",
        "Gộp chéo (Month + All)": "CROSS_MA",
    }

    STRATEGY_PRESETS = {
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

    return (
        ACTIVITY_URL,
        BASE_V2_URL,
        CACHE_DB_PATH,
        CACHE_TTL_SEC,
        CATEGORY_OPTIONS,
        DEFAULT_WORKERS,
        EVM_ADDR_RE,
        LEADERBOARD_URL,
        POSITIONS_URL,
        RANGE_OPTIONS,
        STRATEGY_PRESETS,
        THREAD_LOCAL,
        VN_TZ,
    )


@app.cell
def _core_engine(
    ACTIVITY_URL,
    Any,
    CACHE_DB_PATH,
    CACHE_TTL_SEC,
    Callable,
    DEFAULT_WORKERS,
    EVM_ADDR_RE,
    HTTPAdapter,
    LEADERBOARD_URL,
    POSITIONS_URL,
    THREAD_LOCAL,
    ThreadPoolExecutor,
    VN_TZ,
    as_completed,
    datetime,
    json,
    math,
    np,
    pd,
    requests,
    sqlite3,
    time,
    zlib,
):
    # 1. Dán nguyên khối các hàm backend từ file Finder v8.3 gốc của bạn vào cell này:
    #    - get_http_session, sf, to_epoch, calc_evt_max_z, calc_dynamic_z_min
    #    - DiskCache (gợi ý thêm PRAGMA journal_mode=WAL; trong _init_db để tránh lock SQLite)
    #    - fetch_v2_cursor, step1_fetch_leaderboard, _extract_wallet_addr
    #    - _build_ledger, _evaluate_4_pillars
    #    - _worker_tier1, _worker_tier2, _worker_tier3, run_finder_v8
    pass
    return (
        DiskCache,
        calc_dynamic_z_min,
        calc_evt_max_z,
        run_finder_v8,
    )


@app.cell
def _sidebar_controls(DEFAULT_WORKERS, DiskCache, STRATEGY_PRESETS, mo):
    cache_mgr = DiskCache()

    preset_radio = mo.ui.radio(
        options=list(STRATEGY_PRESETS.keys()),
        value="Nới lỏng Săn Gem (3/4+)",
        label="Bộ luật khóa cứng:",
    )
    workers_slider = mo.ui.slider(
        start=8,
        stop=36,
        step=4,
        value=DEFAULT_WORKERS,
        label="Số luồng song song (20–28 tối ưu)",
    )
    clear_cache_btn = mo.ui.run_button(
        label="🧹 Xóa SQLite Cache",
        kind="warn",
    )

    return cache_mgr, clear_cache_btn, preset_radio, workers_slider


@app.cell
def _render_sidebar(
    STRATEGY_PRESETS,
    cache_mgr,
    clear_cache_btn,
    mo,
    preset_radio,
    workers_slider,
):
    if clear_cache_btn.value:
        cache_mgr.clear()

    cfg = STRATEGY_PRESETS[preset_radio.value]
    cached_cnt = cache_mgr.count()

    mo.sidebar(
        [
            mo.md("## 🔒 Chế Độ Lọc (v8.3 Anti-Overfit)"),
            preset_radio,
            workers_slider,
            mo.md("---"),
            mo.md(
                f"""
- **Bề mặt:** PnL ≥ `${cfg['min_net_pnl']:,.0f}` • P/V ≥ `{cfg['min_pv_pct']}%`
- **Tầng 1 (Fail-Fast):** Nghỉ ≤ `{int(cfg['max_inactive_days'])}d` • Diệt bán non sớm
- **Chống Cắt Cụt:** Loại ví vượt trần > `{int(cfg['max_markets']):,}` kèo đóng
- **Lưới 1 (Size 30d):** Weather ≥ `${cfg['min_med_pos_weather']:.0f}` • Khác ≥ `${cfg['min_med_pos_other']:.0f}` • Hold ≥ `{cfg['min_hold_hours']}h`
- **Lưới 2 (Hold):** Zero-Sell ≥ `{cfg['min_zero_sell_pct']:.0f}%` **VÀ** REDEEM ≥ `{cfg['min_hold_redeem']:.0f}%`
- **Lưới 3 (Edge):** ROI ≥ `{cfg['min_true_roi']}%` • Edge ≥ `+{cfg['min_cap_edge']}%` • **Z động theo Top N**
- **Lưới 4 (Rủi ro):** Dải 20–80% ≥ `{cfg['min_core_band']:.0f}%` • Chặn ≥85¢, Hedge, exTop5 ≤ 0
                """
            ),
            mo.md("---"),
            mo.md(f"💾 **SQLite Disk Cache (TTL 12h):** `{cached_cnt:,}` bản ghi"),
            clear_cache_btn,
        ]
    )
    return (cfg,)


@app.cell
def _filter_bar(CATEGORY_OPTIONS, RANGE_OPTIONS, calc_dynamic_z_min, cfg, mo):
    cat_dd = mo.ui.dropdown(
        options=list(CATEGORY_OPTIONS.keys()),
        value="Weather (Thời tiết & Nhiệt độ)",
        label="Category",
    )
    rng_dd = mo.ui.dropdown(
        options=list(RANGE_OPTIONS.keys()),
        value="Gộp chéo (Month + All)",
        label="Range",
    )
    order_dd = mo.ui.dropdown(
        options=["PNL", "VOL"],
        value="PNL",
        label="Xếp hạng",
    )
    top_n_num = mo.ui.number(
        start=20,
        stop=1000,
        step=50,
        value=500,
        label="Top N",
    )
    merge_vol_chk = mo.ui.checkbox(
        value=False,
        label="Gộp PNL+VOL",
    )
    run_btn = mo.ui.run_button(
        label="🚀 QUÉT NHANH",
        kind="success",
    )

    z_prev, em_prev = calc_dynamic_z_min(int(top_n_num.value), strict=bool(cfg["z_strict"]))

    mo.vstack(
        [
            mo.md("# ⚡ Polymarket Pro Wallet Finder v8.3 (marimo 3-Tier)"),
            mo.hstack(
                [cat_dd, rng_dd, order_dd, top_n_num, merge_vol_chk, run_btn],
                justify="start",
                align="end",
                gap=1.0,
            ),
            mo.md(
                f"📐 **Ngưỡng chống Overfit tự động cho Top {int(top_n_num.value)}:** "
                f"Nhiễu cực đại kỳ vọng `E[max Z] = {em_prev:.2f}` ➔ Sàn duyệt tự động **`Z ≥ {z_prev:.2f}`**"
            ),
        ]
    )
    return cat_dd, merge_vol_chk, order_dd, rng_dd, run_btn, top_n_num


@app.cell
def _execute_scan(
    CATEGORY_OPTIONS,
    RANGE_OPTIONS,
    cache_mgr,
    cat_dd,
    cfg,
    merge_vol_chk,
    mo,
    order_dd,
    rng_dd,
    run_btn,
    run_finder_v8,
    top_n_num,
    workers_slider,
):
    # Cổng chặn bắt buộc: chỉ gọi API khi bấm nút 🚀 QUÉT NHANH
    mo.stop(
        not run_btn.value,
        mo.callout(
            mo.md("Chọn **Category / Range / Top N** rồi bấm **🚀 QUÉT NHANH** để bắt đầu sàng lọc."),
            kind="info",
        ),
    )

    cat_code = CATEGORY_OPTIONS[cat_dd.value]
    rng_code = RANGE_OPTIONS[rng_dd.value]

    with mo.status.progress_bar(
        total=100,
        title="Khởi động bộ quét đa luồng Fail-Fast...",
        show_eta=True,
    ) as bar:
        last_pct = [0]

        def _ui_progress(pct: float, msg: str) -> None:
            target = min(99, max(1, int(pct * 100)))
            step = max(0, target - last_pct[0])
            last_pct[0] = target
            bar.update(increment=step, title=msg)

        pack = run_finder_v8(
            cat_code=cat_code,
            rng_code=rng_code,
            order_by=order_dd.value,
            top_n=int(top_n_num.value),
            include_vol_merge=bool(merge_vol_chk.value),
            cfg=cfg,
            workers=int(workers_slider.value),
            cache=cache_mgr,
            progress_cb=_ui_progress,
        )

    return (pack,)


@app.cell
def _render_results(mo, pack):
    if "error" in pack:
        mo.stop(True, mo.callout(mo.md(f"❌ {pack['error']}"), kind="danger"))

    cand_df = pack["cand_df"]
    skipped_df = pack["skipped_df"]
    m = pack["meta"]

    pro_cnt = int((cand_df["_gates"] == 4).sum()) if not cand_df.empty else 0
    near_cnt = int((cand_df["_gates"] == 3).sum()) if not cand_df.empty else 0

    metrics_row = mo.hstack(
        [
            mo.stat(label="🏆 Đạt Chuẩn 4/4", value=f"{pro_cnt} ví"),
            mo.stat(label="🟡 Sát Chuẩn 3/4", value=f"{near_cnt} ví"),
            mo.stat(
                label="📋 Đã quét / Z sàn",
                value=f"{m['total_lb']} ví",
                caption=f"Z ≥ {m['z_min_dyn']:.2f} (E[max]={m['evt_max_z']:.2f})",
            ),
            mo.stat(label="⚡ Thời gian", value=f"{m['elapsed']}s", caption=m["scanned_at"]),
        ],
        widths="equal",
    )

    funnel_md = mo.md(
        f"**Phễu Fail-Fast:** Tổng LB `{m['total_lb']}` ➔ "
        f"Rớt Bề mặt `-{m['drop_s1']}` ➔ "
        f"Tầng 1 `-{m['drop_t1']}` ➔ "
        f"Tầng 2 `-{m['drop_t2']}` ➔ "
        f"Kiểm toán sâu Tầng 3 `{m['t3_audited']}` ví ➔ "
        f"**🏆 Đạt 4/4: `{pro_cnt}`** *(Sát chuẩn 3/4: {near_cnt})*"
    )

    disp_cols = [
        "rank",
        "verdict",
        "maturity",
        "user_name",
        "wallet",
        "med_pos",
        "n_settled",
        "hold_redeem",
        "pnl_disp",
        "edge_z",
        "profile_url",
    ]

    if cand_df.empty:
        main_view = mo.callout(mo.md("Không có ví nào đạt chuẩn 3/4 – 4/4 trong tập quét này."), kind="neutral")
    else:
        main_view = mo.ui.table(
            cand_df[disp_cols],
            selection=None,
            pagination=True,
            page_size=25,
            label=f"🏆 Ứng Viên Copy-Trade ({len(cand_df)} ví đạt 3/4 – 4/4 • Xếp theo Deflated Z)",
        )

    accordions = {}
    if near_cnt > 0:
        near_df = cand_df[cand_df["_gates"] == 3][["user_name", "maturity", "wallet", "flags"]]
        accordions[f"🔍 Xem lưới bị thiếu của {near_cnt} ví Sát Chuẩn (3/4)"] = mo.ui.table(
            near_df, selection=None, pagination=True, page_size=15
        )
    if not skipped_df.empty:
        accordions[f"⚪ Chi tiết toàn bộ {len(skipped_df)} ví bị loại"] = mo.ui.table(
            skipped_df[["rank", "gate", "user_name", "wallet", "reason"]],
            selection=None,
            pagination=True,
            page_size=20,
        )

    mo.vstack(
        [
            metrics_row,
            funnel_md,
            main_view,
            mo.accordion(accordions) if accordions else mo.md(""),
        ]
    )
    return
