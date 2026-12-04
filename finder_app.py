# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "marimo>=0.20",
#     "httpx[http2]>=0.27,<1.0",
#     "orjson>=3.10",
#     "numpy>=1.26",
#     "pandas>=2.2",
#     "pytest>=8.0",
# ]
# ///

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full", app_title="Polymarket Pro Wallet Finder v9.0")

with app.setup:
    import html
    import os
    from pathlib import Path
    import sys
    from urllib.parse import urlencode

    import marimo as mo
    import pandas as pd

    APP_DIR = Path(__file__).resolve().parent
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))

    from poly_core import (
        CATEGORY_OPTIONS,
        CORE_VERSION,
        HAS_HTTP2,
        RANGE_OPTIONS,
        STRATEGY_PRESETS,
        IntelStore,
        PolymarketClient,
        calc_dynamic_z_min,
        json_dumps,
        run_finder_scan,
        run_receipts_check,
        sanitize_untrusted_text,
    )


@app.function
def build_backtest_link(base_url: str, wallet: str, name: str = "") -> str:
    base = base_url.strip().rstrip("/")
    if not base:
        return ""
    params = {"wallet": wallet, "autorun": "1"}
    if name:
        params["name"] = name
    return f"{base}/?{urlencode(params)}"


@app.function
def build_compare_link(base_url: str, wallets: list[str]) -> str:
    base = base_url.strip().rstrip("/")
    if not base or len(wallets) < 2:
        return ""
    return f"{base}/?{urlencode({'wallets': ','.join(wallets[:10]), 'autorun': '1'})}"


@app.function
def format_verdict(code: str, gates: int) -> str:
    if code == "PASS_4_OF_4":
        return "🟢 ĐẠT CHUẨN 4/4"
    if code == "NEAR_3_OF_4":
        return "🟡 SÁT CHUẨN 3/4"
    return f"⚪ RỚT ({gates}/4)"


@app.function
def format_maturity(code: str, pos_m: int, n_m: int) -> str:
    icon = {"MATURE": "🏆 Mature", "GROWING": "🌿 Growing"}.get(code, "🌱 Rising")
    return f"{icon} ({pos_m}/{n_m}T)" if n_m > 0 else f"{icon} (?T)"


@app.function
def render_handoff_html(sel_name: str, sel_wallet: str, audit_href: str) -> str:
    safe_name = html.escape(sanitize_untrusted_text(sel_name, max_len=64))
    safe_wallet = html.escape(str(sel_wallet or "").strip())
    prof_href = html.escape(f"https://polymarket.com/profile/{sel_wallet.strip()}", quote=True)
    parts = [f"Ví đang chọn: <strong><code>{safe_name}</code></strong> (<code>{safe_wallet}</code>)"]
    clean_href = str(audit_href or "").strip()
    if clean_href.startswith(("http://", "https://")):
        safe_href = html.escape(clean_href, quote=True)
        parts.append(
            f'<a href="{safe_href}" target="_blank" rel="noopener"><b>🧬 Mở Kiểm Toán 4 Trục (Tab Backtest ↗)</b></a>'
        )
    parts.append(f'<a href="{prof_href}" target="_blank" rel="noopener">Profile Polymarket ↗</a>')
    return " &nbsp;|&nbsp; ".join(parts)


@app.cell
def _():
    is_script_mode = mo.app_meta().mode == "script"
    get_store_rev, set_store_rev = mo.state(0)
    client = PolymarketClient(max_concurrency=24)
    store = IntelStore(
        db_path=os.getenv("POLY_CACHE_DB") or None,
        turso_url=os.getenv("TURSO_DATABASE_URL") or None,
        turso_token=os.getenv("TURSO_AUTH_TOKEN") or None,
    )
    return client, get_store_rev, is_script_mode, set_store_rev, store


@app.cell
def _():
    preset_radio = mo.ui.radio(
        options=list(STRATEGY_PRESETS.keys()),
        value="Nới lỏng Săn Gem (3/4+)",
        label="Bộ luật lọc",
    )
    window_dropdown = mo.ui.dropdown(
        options={
            "180 ngày gần nhất": 180,
            "90 ngày gần nhất": 90,
            "365 ngày gần nhất": 365,
            "Toàn bộ lịch sử": 0,
        },
        value="180 ngày gần nhất",
        label="Cửa sổ kiểm toán (chống cắt cụt ví kỳ cựu)",
        full_width=True,
    )
    workers_slider = mo.ui.slider(
        start=8,
        stop=40,
        step=4,
        value=24,
        show_value=True,
        label="Độ đồng thời Async HTTP/2",
        full_width=True,
    )
    backtest_url_input = mo.ui.text(
        value=os.getenv("BACKTEST_APP_URL", "http://127.0.0.1:27182"),
        placeholder="https://... hoặc http://127.0.0.1:27182",
        label="🔗 URL Tab Backtest (mở 1-click)",
        full_width=True,
    )
    clear_cache_btn = mo.ui.run_button(label="🧹 Xóa Cache", kind="warn", full_width=True)
    receipts_btn = mo.ui.run_button(label="🧾 Receipts OOS (30d)", kind="neutral", full_width=True)
    return (
        backtest_url_input,
        clear_cache_btn,
        preset_radio,
        receipts_btn,
        window_dropdown,
        workers_slider,
    )


@app.cell
def _(preset_radio, window_dropdown):
    active_cfg = dict(STRATEGY_PRESETS[preset_radio.value])
    active_cfg["window_days"] = int(window_dropdown.value)
    return (active_cfg,)


@app.cell
def _(
    active_cfg,
    backtest_url_input,
    clear_cache_btn,
    get_store_rev,
    preset_radio,
    receipts_btn,
    store,
    window_dropdown,
    workers_slider,
):
    _ = get_store_rev()
    st_stats = store.stats()
    proto_lbl = "HTTP/2" if HAS_HTTP2 else "HTTP/1.1"

    rules_md = mo.md(
        f"""
### 🔒 Bộ lọc v{CORE_VERSION}
- **Bề mặt:** PnL ≥ `${active_cfg['min_net_pnl']:,.0f}` • P/V ≥ `{active_cfg['min_pv_pct']}%`
- **Tầng 1:** Nghỉ ≤ `{int(active_cfg['max_inactive_days'])}d` • Diệt bán non sớm
- **Cửa sổ:** `{active_cfg['window_days'] or 'All'}d` (`CLOSED` sort `TIMESTAMP DESC`)
- **Lưới 1:** Weather ≥ `${active_cfg['min_med_pos_weather']:.0f}` • Khác ≥ `${active_cfg['min_med_pos_other']:.0f}` • Hold ≥ `{active_cfg['min_hold_hours']}h`
- **Lưới 2:** Zero-Sell ≥ `{active_cfg['min_zero_sell_pct']:.0f}%` & REDEEM ≥ `{active_cfg['min_hold_redeem']:.0f}%`
- **Lưới 3:** ROI ≥ `{active_cfg['min_true_roi']}%` • Edge ≥ `+{active_cfg['min_cap_edge']}%` • **Event-Clustered Z**
- **Lưới 4:** Dải `20–80¢` ≥ `{active_cfg['min_core_band']:.0f}%` • Chặn `≥85¢`, Hedge, `exTop5 ≤ 0`

---
💾 **{store.backend_label}** ({proto_lbl})
Ví đã sync: **{st_stats['wallets_synced']:,}** • Kèo: **{st_stats['positions']:,}** • Snapshots: **{st_stats['snapshots']:,}**
"""
    )

    mo.sidebar(
        [
            mo.md(f"## ⚡ Finder v{CORE_VERSION}"),
            preset_radio,
            window_dropdown,
            workers_slider,
            backtest_url_input,
            mo.hstack([clear_cache_btn, receipts_btn], widths="equal"),
            rules_md,
        ]
    )
    return


@app.cell
def _(clear_cache_btn, set_store_rev, store):
    mo.stop(not clear_cache_btn.value)
    store.clear_cache()
    set_store_rev(lambda n: n + 1)
    mo.callout(mo.md("✅ Đã dọn sạch SQLite WAL Cache."), kind="success")
    return


@app.cell
def _():
    cat_dropdown = mo.ui.dropdown(
        options=CATEGORY_OPTIONS,
        value="Weather (Thời tiết & Nhiệt độ)",
        label="Category",
        full_width=True,
    )
    rng_dropdown = mo.ui.dropdown(
        options=RANGE_OPTIONS,
        value="Gộp chéo (Month + All)",
        label="Range",
        full_width=True,
    )
    order_dropdown = mo.ui.dropdown(
        options=["PNL", "VOL"],
        value="PNL",
        label="Xếp hạng",
        full_width=True,
    )
    top_n_input = mo.ui.number(
        start=20,
        stop=1000,
        step=20,
        value=200,
        label="Top N",
        full_width=True,
    )
    merge_vol_cb = mo.ui.checkbox(value=False, label="Gộp PNL+VOL")
    scan_btn = mo.ui.run_button(label="🚀 QUÉT NHANH", kind="success", full_width=True)
    return (
        cat_dropdown,
        merge_vol_cb,
        order_dropdown,
        rng_dropdown,
        scan_btn,
        top_n_input,
    )


@app.cell
def _(
    active_cfg,
    cat_dropdown,
    merge_vol_cb,
    order_dropdown,
    rng_dropdown,
    scan_btn,
    top_n_input,
):
    z_preview, em_preview = calc_dynamic_z_min(
        int(top_n_input.value), strict=bool(active_cfg["z_strict"])
    )
    arch_info = mo.accordion(
        {
            "📖 Kiến trúc Marimo v9.0 (Native Async Streaming + Anti-Hollow-Twin)": mo.hstack(
                [
                    mo.md(
                        "**1. Nhanh 5–25×**\n- Leaderboard `limit=500`\n- Native `async def` HTTP/2\n- `asyncio.Queue` streaming + resume cursor"
                    ),
                    mo.md(
                        "**2. Sạch Thiên Lệch**\n- `CLOSED` sort `TIMESTAMP DESC`\n- Khôi phục vốn `total_size × avg_price`\n- Chặn lỗ hổng `Hold=NaN`"
                    ),
                    mo.md(
                        "**3. Event-Clustered Z**\n- Gom cụm theo `event_id` thực\n- Chặn thổi Z kèo nhiều nhánh\n- Quét trọn lịch sử `side=SELL`"
                    ),
                    mo.md(
                        "**4. 1-Click & Agent-Ready**\n- Chọn dòng để mở thẳng Tab 2\n- Xuất JSON chuẩn schema\n- Đối soát `Receipts OOS`"
                    ),
                ],
                widths="equal",
            )
        }
    )

    controls_bar = mo.hstack(
        [
            cat_dropdown,
            rng_dropdown,
            order_dropdown,
            top_n_input,
            merge_vol_cb,
            scan_btn,
        ],
        widths=[2.0, 1.4, 0.9, 1.0, 1.0, 1.4],
        align="end",
    )

    header_view = mo.vstack(
        [
            mo.md(f"# ⚡ Polymarket Pro Wallet Finder v{CORE_VERSION} (Marimo Native)"),
            arch_info,
            controls_bar,
            mo.md(
                f"📐 **Ngưỡng chống Overfit cho Top {int(top_n_input.value)}:** "
                f"`E[max Z] = {em_preview:.2f}` ➔ Sàn **Event-Clustered `Z ≥ {z_preview:.2f}`**"
            ),
        ]
    )
    header_view
    return


@app.cell
async def _(
    active_cfg,
    cat_dropdown,
    client,
    is_script_mode,
    merge_vol_cb,
    order_dropdown,
    rng_dropdown,
    scan_btn,
    set_store_rev,
    store,
    top_n_input,
    workers_slider,
):
    mo.stop(
        not is_script_mode and not scan_btn.value,
        mo.callout(
            mo.md("Chọn tham số phía trên và bấm **🚀 QUÉT NHANH** để chạy Streaming Async Finder."),
            kind="info",
        ),
    )

    eff_top = min(int(top_n_input.value), 20) if is_script_mode else int(top_n_input.value)
    eff_rng = "month" if is_script_mode else str(rng_dropdown.value)
    progress_state = [0]

    with mo.status.progress_bar(
        total=100,
        title="Streaming Async Finder",
        subtitle="Đang kéo Leaderboard...",
        remove_on_exit=True,
        disabled=is_script_mode,
    ) as bar:
        def on_progress(pct: float, msg: str) -> None:
            cur = max(0, min(100, int(pct * 100)))
            delta = cur - progress_state[0]
            if delta > 0:
                progress_state[0] = cur
                bar.update(increment=delta, subtitle=msg)

        scan_pack = await run_finder_scan(
            client=client,
            store=store,
            cat_code=str(cat_dropdown.value),
            rng_code=eff_rng,
            order_by=str(order_dropdown.value),
            top_n=eff_top,
            include_vol_merge=bool(merge_vol_cb.value),
            cfg=active_cfg,
            workers=int(workers_slider.value),
            progress_cb=on_progress,
        )

    set_store_rev(lambda n: n + 1)

    if "error" in scan_pack:
        scan_status = mo.callout(mo.md(f"❌ {scan_pack['error']}"), kind="danger")
    else:
        meta = scan_pack["meta"]
        cands = scan_pack["candidates"]
        pro_cnt = sum(1 for c in cands if c["gates_passed"] == 4)
        near_cnt = sum(1 for c in cands if c["gates_passed"] == 3)
        scan_status = mo.vstack(
            [
                mo.hstack(
                    [
                        mo.stat(label="🏆 Đạt Chuẩn 4/4", value=f"{pro_cnt} ví", bordered=True),
                        mo.stat(label="🟡 Sát Chuẩn 3/4", value=f"{near_cnt} ví", bordered=True),
                        mo.stat(
                            label="📋 Đã quét / EventZ sàn",
                            value=f"{meta['total_lb']} ví",
                            caption=f"EZ ≥ {meta['z_min_dyn']:.2f} (E[max]={meta['evt_max_z']:.2f})",
                            bordered=True,
                        ),
                        mo.stat(
                            label="⚡ Thời gian",
                            value=f"{meta['elapsed']}s",
                            caption=f"{meta['scanned_at']} • 429s: {meta['rate_limit_hits']}",
                            bordered=True,
                        ),
                    ],
                    widths="equal",
                ),
                mo.md(
                    f"**Phễu Streaming ({meta['window_days'] or 'All'}d):** "
                    f"Tổng LB `{meta['total_lb']}` ➔ Rớt Bề mặt `-{meta['drop_s1']}` ➔ "
                    f"Tầng 1 `-{meta['drop_t1']}` ➔ Tầng 2 `-{meta['drop_t2']}` ➔ "
                    f"Kiểm toán Tầng 3 `{meta['t3_audited']}` ví ➔ "
                    f"**🏆 Đạt 4/4: `{pro_cnt}`** *(Sát chuẩn 3/4: {near_cnt})*"
                ),
            ]
        )

    scan_status
    return (scan_pack,)


@app.cell
def _(backtest_url_input, scan_pack):
    mo.stop("error" in scan_pack)
    candidates = scan_pack["candidates"]
    bt_url = backtest_url_input.value.strip()

    disp_rows = []
    for c in candidates:
        hold_s = f"{c['med_hold_hours']:.1f}h" if c["med_hold_hours"] is not None else "—"
        disp_rows.append(
            {
                "Hạng": c["rank"],
                "Kết luận": format_verdict(c["verdict_code"], c["gates_passed"]),
                "Độ dày": format_maturity(c["maturity_code"], c["pos_months"], c["n_months"]),
                "Tên ví": c["user_name"],
                "wallet": c["wallet"],
                "Size 30d ($)": c["med_pos_usd"],
                "Kèo đóng": c["n_settled"],
                "Hold • ZS • REDEEM": f"{hold_s} • ZS {c['zero_sell_pct']:.0f}% • RD {c['redeem_pnl_pct']:.0f}%",
                "Net PnL (ROI)": f"${c['net_pnl_usd']:+,.0f} ({c['roi_pct']:+.1f}%)",
                "Edge | EventZ (Δ)": f"{c['cap_edge_pct']:+.1f}% | EZ={c['event_z']:.2f} (Δ{c['deflated_z']:+.2f})",
                "Phủ (%)": c["coverage_pct"],
            }
        )

    disp_df = pd.DataFrame(disp_rows)
    candidate_table = (
        mo.ui.table(
            disp_df,
            selection="single",
            pagination=True,
            page_size=20,
            show_search=True,
            show_download=True,
            label=f"🏆 Ứng Viên Copy-Trade ({len(candidates)} ví đạt 3/4 – 4/4 • Chọn 1 dòng để mở Tab Backtest)",
        )
        if not disp_df.empty
        else None
    )

    compare_banner = (
        mo.md(
            f"🔗 **[So sánh chéo Top {min(len(candidates), 8)} ví trên Tab Backtest ↗]"
            f"({build_compare_link(bt_url, [c['wallet'] for c in candidates[:8]])})**"
        )
        if bt_url and len(candidates) >= 2
        else mo.md("")
    )

    table_block = (
        mo.vstack([compare_banner, candidate_table])
        if candidate_table is not None
        else mo.callout(mo.md("Không có ví nào đạt chuẩn 3/4 – 4/4 trong tập quét này."), kind="info")
    )
    table_block
    return candidate_table, candidates


@app.cell
def _(backtest_url_input, candidate_table, candidates, scan_pack):
    mo.stop("error" in scan_pack)
    bt_base = backtest_url_input.value.strip()

    handoff_panel = mo.md("")
    if candidate_table is not None and candidate_table.value is not None and len(candidate_table.value) > 0:
        sel = candidate_table.value.iloc[0]
        sel_wallet = str(sel["wallet"])
        sel_name = str(sel["Tên ví"])
        audit_href = build_backtest_link(bt_base, sel_wallet, sel_name)
        handoff_panel = mo.callout(mo.Html(render_handoff_html(sel_name, sel_wallet, audit_href)), kind="success")

    near_rows = [
        {"Tên ví": c["user_name"], "wallet": c["wallet"], "Lưới thiếu": " • ".join(c["failed_rules"])}
        for c in candidates
        if c["gates_passed"] == 3
    ]
    agent_payload = {"schema_version": "1.0", "meta": scan_pack["meta"], "candidates": candidates}
    agent_json_str = json_dumps(agent_payload)
    wallet_lines = "\n".join(c["wallet"] for c in candidates)

    skipped_df = scan_pack["skipped_df"]
    skipped_view = (
        mo.ui.table(
            skipped_df[["rank", "gate", "user_name", "wallet", "reason"]],
            selection=None,
            pagination=True,
            page_size=25,
            show_search=True,
        )
        if not skipped_df.empty
        else mo.md("Không có ví bị loại.")
    )

    acc_items = {
        "🤖 Xuất JSON chuẩn Schema cho Agent / Danh sách 0x": mo.ui.tabs(
            {
                "JSON Tree": mo.json(agent_payload),
                "Tải JSON": mo.download(
                    data=agent_json_str.encode("utf-8"),
                    filename="finder_candidates.json",
                    mimetype="application/json",
                    label="📥 Tải finder_candidates.json",
                ),
                "Danh sách 0x": mo.md(f"```text\n{wallet_lines or '(trống)'}\n```"),
            }
        ),
        f"⚪ Chi tiết toàn bộ {len(skipped_df)} ví bị loại": skipped_view,
    }
    if near_rows:
        acc_items[f"🔍 Xem lưới bị thiếu của {len(near_rows)} ví Sát Chuẩn (3/4)"] = mo.ui.table(
            pd.DataFrame(near_rows), selection=None, pagination=True, page_size=20
        )

    extras_view = mo.vstack([handoff_panel, mo.accordion(acc_items)])
    extras_view
    return


@app.cell
async def _(client, receipts_btn, store):
    mo.stop(not receipts_btn.value)
    with mo.status.spinner(title="Đang đối soát forward OOS 30 ngày...", remove_on_exit=True):
        receipts_pack = await run_receipts_check(client=client, store=store, since_days=30, min_gates=3)

    r_body = (
        mo.ui.table(pd.DataFrame(receipts_pack["receipts"]), selection=None, pagination=True)
        if receipts_pack["receipts"]
        else mo.callout(mo.md("Chưa có snapshot cũ hơn 12 giờ để kiểm chứng forward OOS."), kind="info")
    )
    receipts_view = mo.vstack(
        [
            mo.md(
                f"### 🧾 Forward OOS Receipts ({receipts_pack['wallets_tracked']} ví • "
                f"Forward PnL `${receipts_pack['total_forward_pnl_usd']:+,.2f}` • "
                f"ROI `{receipts_pack['aggregate_forward_roi_pct']:+.2f}%`)"
            ),
            r_body,
        ]
    )
    receipts_view
    return


@app.cell
def test_finder_helpers():
    z_req, em = calc_dynamic_z_min(200, strict=True)
    assert z_req >= 1.65 and em > 0
    url = build_backtest_link("https://bt.example.com/", "0xabc", "Whale1")
    assert url == "https://bt.example.com/?wallet=0xabc&autorun=1&name=Whale1"
    cmp_url = build_compare_link("https://bt.example.com", ["0x1", "0x2"])
    assert "wallets=0x1%2C0x2" in cmp_url and "autorun=1" in cmp_url
    assert format_verdict("PASS_4_OF_4", 4).startswith("🟢")
    banner = render_handoff_html("<script>alert(1)</script>Whale", "0xabc", "javascript:alert(1)")
    assert "<script>" not in banner
    assert "javascript:" not in banner
    assert "**" not in banner
    assert "streamlit" not in sys.modules
    return


if __name__ == "__main__":
    app.run()
