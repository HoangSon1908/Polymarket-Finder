_LOCAL = threading.local()

    def get_http_session() -> requests.Session:
        sess = getattr(_LOCAL, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=24, pool_maxsize=24)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            sess.headers.update(
                {"Accept": "application/json", "User-Agent": "Polymarket-Wallet-Finder/8.3"}
            )
            _LOCAL.session = sess
        return sess

    def sf(val: Any, default: float = 0.0) -> float:
        if val is None or val == "":
            return default
        try:
            v = float(val)
            return default if math.isnan(v) or math.isinf(v) else v
        except (TypeError, ValueError):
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
        n = max(int(n_scanned), 2)
        a = math.sqrt(2.0 * math.log(n))
        return max(
            0.0,
            a - (math.log(max(math.log(n), 1.0001)) + math.log(4.0 * math.pi)) / (2.0 * a),
        )

    def calc_dynamic_z_min(n_scanned: int, strict: bool = True) -> tuple[float, float]:
        em = calc_evt_max_z(n_scanned)
        z_req = max(1.65, round(0.75 * em, 2)) if strict else max(1.45, round(0.65 * em, 2))
        return z_req, round(em, 2)

    class DiskCache:
        def __init__(self, db_path: str = CACHE_DB_PATH, ttl_sec: int = CACHE_TTL_SEC):
            self.db_path = db_path
            self.ttl_sec = ttl_sec
            self._init_db()

        def _connect(self) -> sqlite3.Connection:
            return sqlite3.connect(self.db_path, timeout=15)

        def _init_db(self) -> None:
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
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
                (
                    k,
                    now,
                    zlib.compress(json.dumps(v, separators=(",", ":")).encode("utf-8"), level=5),
                )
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

    def fetch_v2_cursor(
        endpoint: str,
        base_params: dict[str, Any],
        max_pages: int = 10,
        max_items: int | None = None,
        diag_out: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        sess = get_http_session()
        params = dict(base_params)
        params["limit"] = min(int(params.get("limit", 500)), 500)
        anchor_keys = [
            k
            for k in ("user", "status", "category", "time_period", "timePeriod", "order_by", "orderBy")
            if k in params
        ]
        rows: list[dict[str, Any]] = []
        seen_cursors: set[str] = set()
        has_more_left = False

        for _ in range(max_pages):
            payload = None
            for attempt in range(4):
                try:
                    resp = sess.get(endpoint, params=params, timeout=15)
                    if resp.status_code == 429:
                        time.sleep(1.2 * (attempt + 1))
                        continue
                    if resp.status_code >= 500:
                        time.sleep(0.8 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    payload = resp.json()
                    break
                except Exception as exc:
                    if attempt == 3 and diag_out is not None:
                        diag_out.append(str(exc))
                    time.sleep(0.6 * (attempt + 1))

            if payload is None:
                break

            if isinstance(payload, list):
                rows.extend(payload)
                if max_items is not None and len(rows) >= max_items:
                    has_more_left = True
                break

            batch = payload.get("data") or []
            rows.extend(batch)
            pag = payload.get("pagination") or {}
            nxt = pag.get("next_cursor") or payload.get("next_cursor")
            more = bool(pag.get("has_more", bool(nxt)))

            if max_items is not None and len(rows) >= max_items:
                has_more_left = more or (len(rows) > max_items)
                break

            if not nxt or not more or nxt in seen_cursors or not batch:
                has_more_left = False
                break

            has_more_left = True
            seen_cursors.add(nxt)
            params = {k: base_params[k] for k in anchor_keys}
            params["cursor"] = nxt

        return rows, has_more_left

    def _extract_wallet_addr(item: dict[str, Any]) -> str:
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
        cat_code: str,
        rng_code: str,
        order_by: str,
        top_n: int,
        include_vol_merge: bool,
        workers: int,
    ) -> tuple[pd.DataFrame, str]:
        ranges = ["month", "all"] if rng_code == "CROSS_MA" else [rng_code]
        orders = ["PNL", "VOL"] if include_vol_merge else [order_by]
        tasks = [(r, o) for r in ranges for o in orders]
        pages_needed = max(1, math.ceil(top_n / 100))

        def _pull(r_val: str, o_val: str) -> tuple[list[dict[str, Any]], list[str]]:
            diag: list[str] = []
            items, _ = fetch_v2_cursor(
                LEADERBOARD_URL,
                {
                    "category": cat_code,
                    "time_period": r_val,
                    "order_by": o_val,
                    "limit": min(100, top_n),
                },
                max_pages=pages_needed,
                max_items=top_n,
                diag_out=diag,
            )
            return items[:top_n], diag

        merged: dict[str, dict[str, Any]] = {}
        diags: list[str] = []
        with ThreadPoolExecutor(max_workers=min(len(tasks), max(2, workers))) as ex:
            futs = [ex.submit(_pull, r, o) for r, o in tasks]
            for fut in as_completed(futs):
                items, d = fut.result()
                diags.extend(d)
                for idx, item in enumerate(items, start=1):
                    w = _extract_wallet_addr(item)
                    if not w:
                        continue
                    pnl_v = sf(item.get("pnl") or item.get("pnl_usdc") or item.get("profit"))
                    vol_v = sf(item.get("vol") or item.get("volume") or item.get("vol_usdc"))
                    uname = ""
                    for uk in ("user_name", "userName", "name", "pseudonym"):
                        cand = str(item.get(uk) or "").strip()
                        if cand and not cand.lower().startswith("0x"):
                            uname = cand
                            break
                    if not uname:
                        uname = f"{w[:6]}...{w[-4:]}"
                    rk = int(sf(item.get("rank"), idx))
                    pv_pct = (pnl_v / vol_v * 100.0) if vol_v > 0 else 0.0

                    if w not in merged or pnl_v > merged[w]["pnl_usdc"]:
                        merged[w] = {
                            "rank": rk,
                            "user_name": uname,
                            "wallet": w,
                            "pnl_usdc": pnl_v,
                            "vol_usdc": vol_v,
                            "pnl_to_ui_vol_pct": pv_pct,
                            "profile_url": f"https://polymarket.com/profile/{w}",
                        }

        if not merged:
            return pd.DataFrame(), "; ".join(diags[:2]) or "Empty response"

        df = pd.DataFrame(list(merged.values())).sort_values("rank", ascending=True).reset_index(drop=True)
        return df, ""

    def _worker_tier1(wallet: str) -> tuple[str, list[dict[str, Any]]]:
        acts, _ = fetch_v2_cursor(
            ACTIVITY_URL,
            {"user": wallet, "limit": 200},
            max_pages=2,
            max_items=300,
        )
        return wallet, acts

    def _worker_tier2(wallet: str) -> tuple[str, dict[str, Any]]:
        snap: dict[str, Any] = {}
        for st_code in ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST"):
            rows, more = fetch_v2_cursor(
                POSITIONS_URL,
                {"user": wallet, "status": st_code, "limit": 500},
                max_pages=1,
            )
            snap[st_code] = {"rows": rows, "has_more": more}
        return wallet, snap

    def _worker_tier3(
        wallet: str,
        snap: dict[str, Any],
        max_act_pages: int,
        max_markets: int,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], bool]:
        full_pos: list[dict[str, Any]] = []
        is_truncated = False

        for st_code in ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST"):
            info = snap.get(st_code, {})
            if info and not info.get("has_more", False):
                full_pos.extend(info.get("rows", []))
            else:
                rows, more = fetch_v2_cursor(
                    POSITIONS_URL,
                    {"user": wallet, "status": st_code, "limit": 500},
                    max_pages=12,
                    max_items=max_markets + 50,
                )
                full_pos.extend(rows)
                if more:
                    is_truncated = True

        for st_code in ("OPEN", "MERGEABLE"):
            rows, _ = fetch_v2_cursor(
                POSITIONS_URL,
                {"user": wallet, "status": st_code, "limit": 500},
                max_pages=4,
            )
            full_pos.extend(rows)

        full_act, _ = fetch_v2_cursor(
            ACTIVITY_URL,
            {"user": wallet, "limit": 500},
            max_pages=max_act_pages,
        )
        return wallet, full_pos, full_act, is_truncated

    def _build_ledger(full_pos: list[dict[str, Any]], full_act: list[dict[str, Any]]) -> pd.DataFrame:
        act_by_cid: dict[str, dict[str, Any]] = {}
        for a in full_act:
            cid = str(a.get("condition_id") or a.get("conditionId") or "").strip()
            if not cid:
                continue
            rec = act_by_cid.setdefault(
                cid, {"first_buy": None, "last_ts": None, "sell_count": 0}
            )
            ts = to_epoch(a.get("timestamp") or a.get("created_at") or a.get("createdAt"))
            if ts is not None:
                if rec["last_ts"] is None or ts > rec["last_ts"]:
                    rec["last_ts"] = ts
            atype = str(a.get("type") or "").upper()
            side = str(a.get("side") or "").upper()
            if atype == "TRADE" and side == "BUY" and ts is not None:
                if rec["first_buy"] is None or ts < rec["first_buy"]:
                    rec["first_buy"] = ts
            elif atype == "TRADE" and side == "SELL":
                rec["sell_count"] += 1

        records: list[dict[str, Any]] = []
        cid_outcomes: dict[str, set[str]] = {}

        for p in full_pos:
            st_code = str(p.get("status") or "OPEN").upper()
            cid = str(p.get("condition_id") or p.get("conditionId") or "").strip()
            outcome = str(p.get("outcome") or "").strip().lower()
            avg_p = sf(p.get("avg_price") or p.get("avgPrice"))
            realized = sf(p.get("realized_pnl") or p.get("realizedPnl"))
            unrealized = sf(p.get("unrealized_pnl") or p.get("unrealizedPnl"))
            total_pnl = realized + unrealized

            entry_cost = sf(
                p.get("entry_cost_usdc") or p.get("initial_value") or p.get("initialValue")
            )
            cur_sz = sf(p.get("current_size") or p.get("size"))
            true_cost = (
                entry_cost
                if entry_cost > 0
                else (cur_sz * avg_p if cur_sz > 0 and avg_p > 0 else abs(total_pnl))
            )

            if cid and outcome and true_cost >= 10.0:
                cid_outcomes.setdefault(cid, set()).add(outcome)

            end_ts = to_epoch(
                p.get("end_date")
                or p.get("endDate")
                or p.get("closed_at")
                or p.get("updated_at")
            )
            act_info = act_by_cid.get(cid)
            has_match = act_info is not None
            sell_cnt = int(act_info["sell_count"]) if act_info else 0
            first_buy = act_info["first_buy"] if act_info else None
            last_act = act_info["last_ts"] if act_info else None
            event_ts = end_ts if end_ts is not None else last_act

            hold_h = np.nan
            if first_buy is not None:
                ref_end = end_ts if (end_ts is not None and end_ts >= first_buy) else last_act
                if ref_end is not None and ref_end >= first_buy:
                    hold_h = (ref_end - first_buy) / 3600.0

            records.append(
                {
                    "condition_id": cid or f"no_cid_{len(records)}",
                    "status": st_code,
                    "avg_price": avg_p,
                    "true_cost": true_cost,
                    "total_pnl": total_pnl,
                    "real_win": total_pnl > 0,
                    "event_ts": event_ts if event_ts is not None else np.nan,
                    "has_act_match": has_match,
                    "hold_hours": hold_h,
                    "sell_count": sell_cnt,
                    "exit_style": "HOLD_TO_EXPIRY" if sell_cnt == 0 else "SOLD_EARLY",
                    "is_hedged": False,
                }
            )

        df = pd.DataFrame(records)
        if not df.empty:
            hedged_cids = {c for c, outs in cid_outcomes.items() if len(outs) >= 2}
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
        min_size_req = float(
            cfg["min_med_pos_weather"] if cat_code == "WEATHER" else cfg["min_med_pos_other"]
        )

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
