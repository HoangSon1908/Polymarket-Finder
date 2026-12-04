"""Tab 1: Polymarket Pro Wallet Finder v9.0 — Thin Streamlit UI over poly_core."""

from __future__ import annotations

import os
from urllib.parse import urlencode

import pandas as pd
import streamlit as st

from poly_core import (
    CATEGORY_OPTIONS,
    CORE_VERSION,
    HAS_HTTP2,
    RANGE_OPTIONS,
    STRATEGY_PRESETS,
    AsyncRunner,
    IntelStore,
    PolymarketClient,
    calc_dynamic_z_min,
    json_dumps,
    run_finder_scan,
    run_receipts_check,
)

st.set_page_config(
    page_title=f"Polymarket Pro Wallet Finder (v{CORE_VERSION})",
    page_icon="⚡",
    layout="wide",
)


def _get_secret(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key)
        if val:
            return str(val).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


@st.cache_resource(show_spinner=False)
def get_runtime() -> tuple[AsyncRunner, PolymarketClient, IntelStore]:
    runner = AsyncRunner()
    client = PolymarketClient(max_concurrency=24)
    store = IntelStore(
        db_path=_get_secret("POLY_CACHE_DB") or None,
        turso_url=_get_secret("TURSO_DATABASE_URL") or None,
        turso_token=_get_secret("TURSO_AUTH_TOKEN") or None,
    )
    return runner, client, store


def _build_backtest_link(base_url: str, wallet: str, name: str = "") -> str:
    base = base_url.strip().rstrip("/")
    if not base:
        return ""
    params = {"wallet": wallet, "autorun": "1"}
    if name:
        params["name"] = name
    return f"{base}/?{urlencode(params)}"


def _build_compare_link(base_url: str, wallets: list[str]) -> str:
    base = base_url.strip().rstrip("/")
    if not base or len(wallets) < 2:
        return ""
    return f"{base}/?{urlencode({'wallets': ','.join(wallets[:10]), 'autorun': '1'})}"


def _format_verdict(code: str, gates: int) -> str:
    if code == "PASS_4_OF_4":
        return "🟢 ĐẠT CHUẨN 4/4"
    if code == "NEAR_3_OF_4":
        return "🟡 SÁT CHUẨN 3/4"
    return f"⚪ RỚT ({gates}/4)"


def _format_maturity(code: str, pos_m: int, n_m: int) -> str:
    icon = {"MATURE": "🏆 Mature", "GROWING": "🌿 Growing"}.get(code, "🌱 Rising")
    return f"{icon} ({pos_m}/{n_m}T)" if n_m > 0 else f"{icon} (?T)"


runner, client, store = get_runtime()

if "scan_pack_v9" not in st.session_state:
    st.session_state["scan_pack_v9"] = None
if "receipts_pack_v9" not in st.session_state:
    st.session_state["receipts_pack_v9"] = None
if "backtest_url" not in st.session_state:
    st.session_state["backtest_url"] = _get_secret("BACKTEST_APP_URL", "")

with st.sidebar:
    st.header(f"🔒 Chế Độ Lọc (v{CORE_VERSION})")
    preset_name = st.radio("Bộ luật lọc:", options=list(STRATEGY_PRESETS.keys()), index=1)
    cfg = dict(STRATEGY_PRESETS[preset_name])

    window_opt = st.selectbox(
        "Cửa sổ kiểm toán (chống cắt cụt ví kỳ cựu)",
        options=[180, 90, 365, 0],
        format_func=lambda d: "Toàn bộ lịch sử" if d == 0 else f"{d} ngày gần nhất",
        index=0,
    )
    cfg["window_days"] = int(window_opt)

    workers_in = st.slider(
        "Độ đồng thời Async HTTP/2",
        min_value=8,
        max_value=40,
        value=24,
        step=4,
        help="Tự điều tiết AIMD khi gặp HTTP 429.",
    )

    st.divider()
    backtest_url = st.text_input(
        "🔗 URL Tab Backtest (mở 1-click)",
        value=st.session_state["backtest_url"],
        placeholder="https://polymarket-backtest.streamlit.app",
        help="Đặt sẵn trong st.secrets['BACKTEST_APP_URL'] hoặc dán 1 lần tại đây để mở Backtest thẳng sang tab mới.",
    )
    st.session_state["backtest_url"] = backtest_url.strip()

    st.divider()
    st.markdown(
        f"""
* **Bề mặt:** PnL ≥ `${cfg['min_net_pnl']:,.0f}` • P/V ≥ `{cfg['min_pv_pct']}%`
* **Tầng 1 (Fail-Fast):** Nghỉ ≤ `{int(cfg['max_inactive_days'])}d` • Diệt bán non sớm
* **Cửa sổ:** `{window_opt}d` (CLOSED sort `TIMESTAMP DESC`, không thiên lệch thắng)
* **Lưới 1 (Size 30d & Hold):** Weather ≥ `${cfg['min_med_pos_weather']:.0f}` • Khác ≥ `${cfg['min_med_pos_other']:.0f}` • Hold ≥ `{cfg['min_hold_hours']}h` *(thiếu Hold = Rớt)*
* **Lưới 2 (Hold 100%):** Zero-Sell ≥ `{cfg['min_zero_sell_pct']:.0f}%` **VÀ** REDEEM ≥ `{cfg['min_hold_redeem']:.0f}%`
* **Lưới 3 (Edge):** ROI ≥ `{cfg['min_true_roi']}%` • Edge ≥ `+{cfg['min_cap_edge']}%` • **Event-Clustered Z**
* **Lưới 4 (Rủi ro):** Dải `20–80¢` ≥ `{cfg['min_core_band']:.0f}%` • Chặn `≥85¢`, Hedge, `exTop5 ≤ 0`
        """
    )

    st.divider()
    st_stats = store.stats()
    proto_lbl = "HTTP/2" if HAS_HTTP2 else "HTTP/1.1"
    st.caption(
        f"💾 **{store.backend_label}** ({proto_lbl})\n\n"
        f"Ví đã sync: **{st_stats['wallets_synced']:,}** • "
        f"Kèo: **{st_stats['positions']:,}** • "
        f"Snapshots: **{st_stats['snapshots']:,}**"
    )
    c_b1, c_b2 = st.columns(2)
    if c_b1.button("🧹 Xóa Cache", use_container_width=True):
        store.clear_cache()
        st.toast("Đã dọn sạch SQLite WAL Cache!")
        st.rerun()
    if c_b2.button("🧾 Receipts OOS", use_container_width=True, help="Kiểm tra lãi thực tế sau khi quét của các ví 3/4-4/4 đã lưu"):
        with st.spinner("Đang đối soát forward OOS..."):
            st.session_state["receipts_pack_v9"] = runner.run(
                run_receipts_check(client=client, store=store, since_days=30, min_gates=3)
            )

st.title(f"⚡ Polymarket Pro Wallet Finder v{CORE_VERSION} (Async Streaming)")

with st.expander("📖 Nâng cấp Lõi v9.0 (Fast + Agent-Ready)", expanded=False):
    g1, g2, g3, g4 = st.columns(4)
    g1.markdown(
        "**1. Nhanh 5–25×**\n"
        "- Leaderboard `limit=500` (1 gọi thay vì 25)\n"
        "- 1 kết nối Async HTTP/2 ấm xuyên suốt\n"
        "- Pipeline streaming `asyncio.Queue` + resume cursor"
    )
    g2.markdown(
        "**2. Sạch Thiên Lệch**\n"
        "- `CLOSED` sort `TIMESTAMP DESC` (không mất kèo thua)\n"
        "- Khôi phục vốn gốc `total_size × avg_price`\n"
        "- Chặn lỗ hổng `Hold=NaN` tự động qua"
    )
    g3.markdown(
        "**3. Event-Clustered Z**\n"
        "- Gom cụm phương sai theo `event_id` thực\n"
        "- Chặn thổi phồng Z ở kèo nhiều nhánh\n"
        "- Quét trọn lịch sử `side=SELL` chống bias đuôi"
    )
    g4.markdown(
        "**4. 1-Click & Agent-Ready**\n"
        "- Bấm `Audit ↗` mở thẳng Tab Backtest tự chạy\n"
        "- Xuất JSON chuẩn schema cho Agent\n"
        "- Lưu Snapshot để kiểm chứng `Receipts OOS`"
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
    f"📐 **Ngưỡng chống Overfit cho Top {int(top_n)}:** "
    f"`E[max Z] = {em_preview:.2f}` ➔ Sàn **Event-Clustered `Z ≥ {z_preview:.2f}`**"
)

if run_btn:
    cat_code = CATEGORY_OPTIONS[cat_lbl]
    rng_code = RANGE_OPTIONS[rng_lbl]
    pbar = st.progress(0.02, text="Khởi động Streaming Async Pipeline...")

    def _ui_progress(pct: float, msg: str) -> None:
        pbar.progress(min(0.99, max(0.01, pct)), text=msg)

    try:
        pack = runner.run(
            run_finder_scan(
                client=client,
                store=store,
                cat_code=cat_code,
                rng_code=rng_code,
                order_by=order_by,
                top_n=int(top_n),
                include_vol_merge=merge_vol,
                cfg=cfg,
                workers=int(workers_in),
                progress_cb=_ui_progress,
            )
        )
        pbar.empty()
        if "error" in pack:
            st.error(pack["error"])
        else:
            st.session_state["scan_pack_v9"] = pack
            st.rerun()
    except Exception as exc:
        pbar.empty()
        st.error(f"Lỗi thực thi: {exc}")

if st.session_state["receipts_pack_v9"]:
    rp = st.session_state["receipts_pack_v9"]
    with st.expander(
        f"🧾 Forward OOS Receipts ({rp['wallets_tracked']} ví • "
        f"Forward PnL ${rp['total_forward_pnl_usd']:+,.2f} • ROI {rp['aggregate_forward_roi_pct']:+.2f}%)",
        expanded=True,
    ):
        if rp["receipts"]:
            st.dataframe(pd.DataFrame(rp["receipts"]), use_container_width=True, hide_index=True)
        else:
            st.info("Chưa có snapshot cũ hơn 12 giờ để kiểm chứng forward OOS.")

pack = st.session_state["scan_pack_v9"]
if pack:
    candidates: list[dict] = pack["candidates"]
    skipped_df: pd.DataFrame = pack["skipped_df"]
    m = pack["meta"]

    pro_cnt = sum(1 for c in candidates if c["gates_passed"] == 4)
    near_cnt = sum(1 for c in candidates if c["gates_passed"] == 3)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🏆 Đạt Chuẩn 4/4", f"{pro_cnt} ví")
    m2.metric("🟡 Sát Chuẩn 3/4", f"{near_cnt} ví")
    m3.metric("📋 Đã quét / Z sàn", f"{m['total_lb']} ví", f"EventZ ≥ {m['z_min_dyn']:.2f} (E[max]={m['evt_max_z']:.2f})")
    m4.metric("⚡ Thời gian", f"{m['elapsed']}s", f"{m['scanned_at']} • 429s: {m['rate_limit_hits']}")

    st.caption(
        f"**Phễu Streaming ({m['window_days'] or 'All'}d):** Tổng LB `{m['total_lb']}` ➔ "
        f"Rớt Bề mặt `-{m['drop_s1']}` ➔ "
        f"Tầng 1 `-{m['drop_t1']}` ➔ "
        f"Tầng 2 `-{m['drop_t2']}` ➔ "
        f"Kiểm toán sâu Tầng 3 `{m['t3_audited']}` ví ➔ "
        f"**🏆 Đạt 4/4: `{pro_cnt}`** *(Sát chuẩn 3/4: {near_cnt})*"
    )

    st.subheader(f"🏆 Ứng Viên Copy-Trade ({len(candidates)} ví đạt 3/4 – 4/4 • Xếp theo Deflated Event-Z)")
    if not candidates:
        st.info("Không có ví nào đạt chuẩn 3/4 – 4/4 trong tập quét này.")
    else:
        bt_url = st.session_state["backtest_url"]
        if bt_url and len(candidates) >= 2:
            cmp_link = _build_compare_link(bt_url, [c["wallet"] for c in candidates[:8]])
            st.markdown(f"🔗 **[So sánh chéo Top {min(len(candidates), 8)} ví trên Tab Backtest ↗]({cmp_link})**")
        elif not bt_url:
            st.caption("💡 Dán URL app **Polymarket Backtest** ở thanh bên trái để bật nút mở thẳng sang Tab 2 (0 copy-paste).")

        disp_rows = []
        for c in candidates:
            hold_s = f"{c['med_hold_hours']:.1f}h" if c["med_hold_hours"] is not None else "—"
            disp_rows.append(
                {
                    "rank": c["rank"],
                    "verdict": _format_verdict(c["verdict_code"], c["gates_passed"]),
                    "maturity": _format_maturity(c["maturity_code"], c["pos_months"], c["n_months"]),
                    "user_name": c["user_name"],
                    "wallet": c["wallet"],
                    "med_pos": c["med_pos_usd"],
                    "n_settled": c["n_settled"],
                    "hold_redeem": f"{hold_s} • ZS {c['zero_sell_pct']:.0f}% • RD {c['redeem_pnl_pct']:.0f}%",
                    "pnl_disp": f"${c['net_pnl_usd']:+,.0f} ({c['roi_pct']:+.1f}%)",
                    "edge_z": f"{c['cap_edge_pct']:+.1f}% | EZ={c['event_z']:.2f} (Δ{c['deflated_z']:+.2f})",
                    "coverage": f"{c['coverage_pct']:.0f}%",
                    "audit_url": _build_backtest_link(bt_url, c["wallet"], c["user_name"]),
                    "profile_url": c["profile_url"],
                }
            )
        disp_df = pd.DataFrame(disp_rows)

        col_cfg = {
            "rank": st.column_config.NumberColumn("Hạng", format="#%d", width="small"),
            "verdict": st.column_config.TextColumn("Kết luận", width="small"),
            "maturity": st.column_config.TextColumn("Độ dày", width="small"),
            "user_name": st.column_config.TextColumn("Tên ví", width="medium"),
            "wallet": st.column_config.TextColumn("Địa chỉ 0x", width="medium"),
            "med_pos": st.column_config.NumberColumn("Size 30d", format="$%,.0f", width="small"),
            "n_settled": st.column_config.NumberColumn("Kèo đóng", format="%d", width="small"),
            "hold_redeem": st.column_config.TextColumn("Hold • ZS • REDEEM", width="medium"),
            "pnl_disp": st.column_config.TextColumn("Net PnL (ROI)", width="small"),
            "edge_z": st.column_config.TextColumn("Edge | EventZ (Δ)", width="medium"),
            "coverage": st.column_config.TextColumn("Phủ dữ liệu", width="small"),
            "profile_url": st.column_config.LinkColumn("Profile", display_text="Mở ↗", width="small"),
        }
        cols_to_show = [
            "rank", "verdict", "maturity", "user_name", "wallet",
            "med_pos", "n_settled", "hold_redeem", "pnl_disp", "edge_z", "coverage",
        ]
        if bt_url:
            cols_to_show.append("audit_url")
            col_cfg["audit_url"] = st.column_config.LinkColumn("Backtest", display_text="Audit ↗", width="small")
        cols_to_show.append("profile_url")

        st.dataframe(disp_df[cols_to_show], use_container_width=True, hide_index=True, column_config=col_cfg)

        if near_cnt > 0:
            near_rows = [
                {
                    "user_name": c["user_name"],
                    "wallet": c["wallet"],
                    "failed_rules": " • ".join(c["failed_rules"]),
                }
                for c in candidates
                if c["gates_passed"] == 3
            ]
            with st.expander(f"🔍 Xem lưới bị thiếu của {near_cnt} ví Sát Chuẩn (3/4)", expanded=False):
                st.dataframe(pd.DataFrame(near_rows), use_container_width=True, hide_index=True)

        with st.expander("🤖 Xuất JSON chuẩn Schema cho Agent / Danh sách địa chỉ 0x", expanded=False):
            t_j, t_w = st.tabs(["JSON Ứng Viên", "Danh sách 0x (Dán vào Batch Compare)"])
            agent_payload = {"schema_version": "1.0", "meta": m, "candidates": candidates}
            t_j.code(json_dumps(agent_payload), language="json")
            t_w.code("\n".join(c["wallet"] for c in candidates), language="text")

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
