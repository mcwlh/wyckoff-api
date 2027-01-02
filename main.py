import os
import json
import time
from pathlib import Path
from datetime import timedelta
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException  # auto-patch ok
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from data_fetcher import (
    HIST_DAY_CACHE, BASE_DF_CACHE, MARKET_CACHE, NAME_CACHE, FETCH_POOL, FREQ_LABELS,
    get_beijing_now, is_cn_trading_time, get_dynamic_cache_ttl, normalize_code,
    lock_tdx_prices, fetch_index_benchmark, fetch_recent_intraday_extrema, fetch_realtime_quote,
    fetch_from_tencent_qfq, fetch_from_eastmoney_tdx, fetch_from_baostock
)
from indicators import (
    MODE_LABELS, analyze_wyckoff_chain, analyze_dow_structure,
    analyze_elliott_candidates, analyze_obv_joint, evaluate_leader_profile,
    compute_synthesis_engine, compute_backtest_recap, compute_recent_winrate_fast,
    compute_relative_strength, compute_pct_levels, compute_ma_trend_score,
    compute_niuxiong_line, build_unified_core_observation, compute_zt_zb_stats,
    build_confluence_payload, compute_multi_horizon_hitrate, analyze_multi_box_breakout
)
from llm_service import (
    LLM_MODEL, LLM_FALLBACK_MODEL, CONCISE_SYNTHESIS_PROMPT,
    render_modular_evidence_html, call_llm, stream_llm
)

APP_VERSION = "7.9.4.55"
CACHE_VER = "v79455"

app = FastAPI(title="A股研判终端", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

ACCESS_CODE = os.getenv("ACCESS_CODE", "")
INDEX_HTML = (Path(__file__).parent / "templates" / "index.html").read_text(encoding="utf-8")


@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {
        "status": "ok",
        "version": APP_VERSION,
        "model": LLM_MODEL,
        "fallback_model": LLM_FALLBACK_MODEL,
        "trading_time": is_cn_trading_time()
    }


@app.get("/api/diag_sources")
def diag_sources():
    import requests
    tests = [
        ("腾讯前复权", "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh600980,day,2026-01-01,2026-12-25,10,qfq", {"Referer": "https://gu.qq.com/"}),
        ("东财前复权", "https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.600980&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53&klt=101&fqt=1&lmt=10", {"Referer": "https://quote.eastmoney.com/"}),
        ("腾讯实时", "http://qt.gtimg.cn/q=sh600980", {}),
        ("新浪实时", "http://hq.sinajs.cn/list=sh600980", {"Referer": "https://finance.sina.com.cn"}),
    ]
    results = []
    for name, url, hdr in tests:
        t0 = time.time()
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0", **hdr}, timeout=8)
            results.append({
                "source": name,
                "status": r.status_code,
                "elapsed_sec": round(time.time() - t0, 2),
                "length": len(r.text),
                "preview": r.text[:120]
            })
        except Exception as e:
            results.append({
                "source": name,
                "error": f"{type(e).__name__}: {str(e)[:120]}",
                "elapsed_sec": round(time.time() - t0, 2)
            })
    return {"version": APP_VERSION, "results": results}


def _enrich_indicators(df: pd.DataFrame, ts_code: str) -> pd.DataFrame:
    df = lock_tdx_prices(df, ts_code)
    df = compute_ma_trend_score(df)
    df = compute_niuxiong_line(df)
    df["vol_ma5"] = df["vol"].rolling(5).mean()
    df["vol_ma89"] = df["vol"].rolling(89).mean()
    df["vol_ratio"] = (df["vol"] / df["vol_ma5"]).round(2)
    df["vol_ratio89"] = (df["vol"] / df["vol_ma89"]).round(2)
    df["body_pct"] = ((df["close"] - df["open"]) / df["open"].replace(0, np.nan) * 100.0).fillna(0.0).round(2)
    df["upper_shadow"] = ((df["high"] - np.maximum(df["open"], df["close"])) / df["close"].replace(0, np.nan) * 100.0).fillna(0.0).round(2)
    df["lower_shadow"] = ((np.minimum(df["open"], df["close"]) - df["low"]) / df["close"].replace(0, np.nan) * 100.0).fillna(0.0).round(2)
    p_diff = df["close"].diff().fillna(0)
    df["obv"] = ((np.where(p_diff > 0, 1, np.where(p_diff < 0, -1, 0)) * df["vol"]).cumsum() / 10000.0).round(2)
    df["obv_ma10"] = df["obv"].rolling(10).mean().round(2)
    return df


def _get_or_build_base_df(
    ts_code: str,
    bs_code: str,
    sina_code: str,
    freq: str,
    client_klines: Optional[List[Dict[str, Any]]] = None,
    client_name: str = "",
    client_source: str = "前端东财直连"
) -> tuple:
    base_key = (ts_code, freq, CACHE_VER)
    now_ts = time.time()
    ttl = get_dynamic_cache_ttl()
    end_dt = get_beijing_now()
    today_str = end_dt.strftime("%Y%m%d")
    trading_now = is_cn_trading_time(end_dt)

    if freq == "d" and client_klines and len(client_klines) >= 30:
        try:
            if client_name and client_name.strip():
                NAME_CACHE[ts_code] = client_name.strip()
            df = pd.DataFrame(client_klines)
            df["trade_date"] = df["trade_date"].astype(str).str.replace("-", "")
            for col in ["open", "high", "low", "close", "vol", "amount", "pct_chg"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df[df["vol"] > 0].sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
            if "pct_chg" not in df.columns or df["pct_chg"].isna().all():
                df["pct_chg"] = (df["close"].pct_change().fillna(0.0) * 100.0).round(2)
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col].round(4)
            df["pct_chg"] = df["pct_chg"].round(2)
            df = df[["trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg"]]
            source = client_source or "前端东财直连"
            df = _enrich_indicators(df, ts_code)
            BASE_DF_CACHE[base_key] = (now_ts, df, source, trading_now)
            return df, source, trading_now
        except Exception as e:
            print(f"[v{APP_VERSION}] client_klines parse failed for {ts_code}: {e}")

    if base_key in BASE_DF_CACHE:
        cached_ts, cached_df, cached_source, cached_rt = BASE_DF_CACHE[base_key]
        last_d = str(cached_df.iloc[-1]["trade_date"]) if (freq == "d" and not cached_df.empty) else today_str
        eff_ttl = ttl if last_d >= today_str else min(ttl, 30)
        if now_ts - cached_ts < eff_ttl:
            return cached_df, cached_source + " · 缓存", cached_rt

    is_rt = False

    if freq == "d":
        s_str = "20210101"
        hist_key = (ts_code, today_str, trading_now)
        rt_future = FETCH_POOL.submit(fetch_realtime_quote, ts_code, sina_code)
        hist_df, source = None, ""

        if hist_key in HIST_DAY_CACHE:
            c_ts, c_df, c_src = HIST_DAY_CACHE[hist_key]
            has_today = (not c_df.empty and str(c_df.iloc[-1]["trade_date"]) == today_str)
            if trading_now or has_today or (now_ts - c_ts < 60):
                hist_df, source = c_df, c_src

        if hist_df is None:
            for fn, label in [
                (lambda: fetch_from_tencent_qfq(ts_code, sina_code, s_str, today_str), "腾讯前复权"),
                (lambda: fetch_from_eastmoney_tdx(ts_code, s_str, today_str), "通达信同源"),
                (lambda: fetch_from_baostock(bs_code, s_str, today_str, "d"), "Baostock前复权")
            ]:
                try:
                    hist_df, source = fn(), label
                    break
                except Exception:
                    continue
            if hist_df is None:
                raise HTTPException(status_code=502, detail="前复权行情获取失败")
            if trading_now:
                settled = hist_df[hist_df["trade_date"].astype(str) < today_str].reset_index(drop=True)
                to_cache = settled if not settled.empty else hist_df.copy()
                HIST_DAY_CACHE[hist_key] = (now_ts, to_cache, source)
                hist_df = to_cache
            else:
                HIST_DAY_CACHE[hist_key] = (now_ts, hist_df.copy(), source)

        df = hist_df.copy()
        if rt_future is not None:
            rt_q = rt_future.result()
            if rt_q and not df.empty and str(rt_q["trade_date"]) > str(df.iloc[-1]["trade_date"]):
                df = pd.concat(
                    [df, pd.DataFrame([{k: rt_q[k] for k in ["trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg"]}])],
                    ignore_index=True
                )
                source = f"{source}+{rt_q['rt_source']}"
                is_rt = True
    else:
        s_str = (end_dt - timedelta(days=90)).strftime("%Y%m%d")
        df = fetch_from_baostock(bs_code, s_str, today_str, freq=freq)
        source = f"Baostock({FREQ_LABELS[freq]})"

    df = _enrich_indicators(df, ts_code)
    BASE_DF_CACHE[base_key] = (now_ts, df, source, is_rt)
    return df, source, is_rt


@app.get("/api/wyckoff_data")
def get_wyckoff_data(
    symbol: str,
    days: int = 120,
    freq: str = "d",
    anchor: str = "",
    mode: str = "emotion",
    asof_date: str = "",
    client_klines: Optional[List[Dict[str, Any]]] = None,
    client_name: str = "",
    client_source: str = "前端东财直连"
):
    mode = mode if mode in MODE_LABELS else "emotion"
    clean_asof = asof_date.strip().replace("-", "").replace("/", "")[:8]
    if clean_asof and (len(clean_asof) != 8 or not clean_asof.isdigit()):
        clean_asof = ""
    ts_code, bs_code, sina_code = normalize_code(symbol)
    if freq not in FREQ_LABELS:
        raise HTTPException(status_code=400, detail="不支持的周期类型")
    cache_key = (ts_code, days, freq, anchor.strip(), mode, clean_asof, CACHE_VER)
    now_ts = time.time()
    if not client_klines and cache_key in MARKET_CACHE:
        m_ts, m_res = MARKET_CACHE[cache_key]
        m_last_d = str((m_res.get("latest_bar") or {}).get("trade_date", ""))
        today_check = get_beijing_now().strftime("%Y%m%d")
        m_ttl = get_dynamic_cache_ttl()
        eff_m_ttl = m_ttl if (clean_asof or freq != "d" or m_last_d >= today_check) else min(m_ttl, 30)
        if now_ts - m_ts < eff_m_ttl:
            return m_res

    idx_future = FETCH_POOL.submit(fetch_index_benchmark) if (freq == "d" and not clean_asof) else None

    df, source, is_rt = _get_or_build_base_df(
        ts_code, bs_code, sina_code, freq,
        client_klines=client_klines,
        client_name=client_name,
        client_source=client_source
    )
    if clean_asof and freq == "d":
        df = df[df["trade_date"].astype(str).str.slice(0, 8) <= clean_asof].reset_index(drop=True)
        if len(df) < 30:
            raise HTTPException(status_code=400, detail=f"截止 {clean_asof} 的历史K线样本不足（{len(df)}根）")
        source = f"{source} · 历史回放({clean_asof})"
        is_rt = False
    name = NAME_CACHE.get(ts_code, "")
    display_title = f"{ts_code} {name}".strip()

    core_obs = build_unified_core_observation(df)
    pct_info = compute_pct_levels(df, anchor_input=anchor.strip(), trough_pct=45.0 if freq == "d" else 12.0)
    wyckoff = analyze_wyckoff_chain(df, bars=45)
    dow = analyze_dow_structure(df, freq=freq)
    wave = analyze_elliott_candidates(df, freq=freq)
    obv = analyze_obv_joint(df, dow.get("pivots", []))
    zt_zb_stats = compute_zt_zb_stats(df, freq=freq, window=30)
    idx_bench = idx_future.result() if idx_future else {"ok": False, "desc": "分钟级无大盘对照"}
    winrate_info = compute_recent_winrate_fast(df, window=60, horizon=5) if freq == "d" else {"ok": False, "summary": "分钟级不统计"}
    rs_info = compute_relative_strength(df, idx_bench) if freq == "d" else {"ok": False, "summary": "分钟级不统计"}
    leader = evaluate_leader_profile(df, freq=freq, zt_zb_stats=zt_zb_stats, rs_info=rs_info, idx_bench=idx_bench)
    syn = compute_synthesis_engine(wyckoff, dow, wave, obv, core_obs, pct_info, mode=mode, leader=leader)
    # 极速补充近 5 日威科夫事件的分时极值时间（带缓存+2s超时，失败不影响主流程）
    intraday_map = {}
    if not clean_asof:
        try:
            intraday_map = fetch_recent_intraday_extrema(ts_code, sina_code)
        except Exception:
            intraday_map = {}
    if intraday_map and isinstance(syn.get("confluence"), dict):
        for p in syn["confluence"].get("pairs", []):
            d_key = str(p.get("date", "")).replace("-", "")
            if d_key in intraday_map:
                pt = p.get("price_type", "收盘价")
                if pt == "最低价":
                    p["intraday_time"] = intraday_map[d_key]["low"]["t"]
                elif pt == "最高价":
                    p["intraday_time"] = intraday_map[d_key]["high"]["t"]
                elif pt == "收盘价":
                    p["intraday_time"] = "15:00"
    confluence_data = build_confluence_payload(wyckoff, pct_info, syn)
    box_breakout = analyze_multi_box_breakout(df, pct_info, freq=freq)
    if freq == "d":
        confluence_data["hitrate"] = compute_multi_horizon_hitrate(df, horizons=[5, 10, 20, 30, 60], lookback=120)
    recaps = compute_backtest_recap(df, freq=freq, anchor_input=anchor.strip(), mode=mode)

    quant_tables_html = render_modular_evidence_html(wyckoff, dow, wave, obv, syn, pct_info, core_obs, recaps, winrate_info, rs_info, leader)
    latest_bar = {k: (None if pd.isna(v) else v) for k, v in df.iloc[-1].to_dict().items()}
    enhanced_banner = f"{core_obs['ui_core_banner']} ｜ ⚖️ 净证据分:{syn['net_score']:+d} ｜ 👑 {leader['tier']}"
    degraded_banner = f"🛑 龙头身份降级熔断：{leader['summary']}（已收回情绪模式宽松R/R，禁止沿用前次龙头话术）" if leader["degraded"] else ""

    res = {
        "symbol": ts_code, "name": name, "display_title": display_title,
        "freq": freq, "freq_label": FREQ_LABELS[freq], "mode": mode, "mode_label": MODE_LABELS[mode],
        "data_source": source, "is_realtime_patched": is_rt, "latest_bar": latest_bar,
        "pct_info": pct_info, "core_obs": {**core_obs, "ui_core_banner": enhanced_banner},
        "wyckoff": wyckoff, "dow": dow, "wave": wave, "obv": obv, "leader": leader, "syn": syn,
        "confluence_data": confluence_data,
        "box_breakout": box_breakout,
        "zt_zb_stats": zt_zb_stats, "idx_bench": idx_bench,
        "recaps": recaps, "winrate_info": winrate_info, "rs_info": rs_info,
        "degraded_banner": degraded_banner, "quant_tables_html": quant_tables_html
    }
    MARKET_CACHE[cache_key] = (now_ts, res)
    return res


class AnalyzeReq(BaseModel):
    symbol: str
    days: int = 120
    freq: str = "d"
    mode: str = "emotion"
    anchor: str = ""
    asof_date: str = ""
    question: str = ""
    code: str = ""
    memory_summary: str = ""
    client_klines: Optional[List[Dict[str, Any]]] = None
    client_name: str = ""
    client_source: str = ""


def _build_ctx(req: AnalyzeReq) -> tuple:
    data = get_wyckoff_data(
        req.symbol, req.days, req.freq, req.anchor, req.mode,
        asof_date=req.asof_date,
        client_klines=req.client_klines,
        client_name=req.client_name,
        client_source=req.client_source or "前端东财直连"
    )
    lb, syn, leader = data["latest_bar"], data["syn"], data["leader"]
    recap_txt = " ｜ ".join([
        f"{r['label']}({r['date']})净分{r['net_score']:+d}→次日实际{r['next_pct']:+.2f}%({r['hit_next']})"
        for r in data.get("recaps", [])
    ]) or "样本不足"
    mem_block = f"\n【历史记忆(仅供核验，防锚定)】{req.memory_summary.strip()}" if req.memory_summary.strip() else ""

    init_prompt = f"""标的：**{data['display_title']}**（前复权 {lb['trade_date']} 收 **{lb['close']}元**, {lb['pct_chg']}%）｜ 模式：{syn['mode_label']}
综合评分：净分 {syn['net_score']:+d}（毛分 {syn['gross_score']:+d}，冲突惩罚 -{syn['penalty']}）｜ {syn['bias_label']}
龙头检验：{leader['summary']}
盈亏比与大盘：{syn['rr_label']} ｜ {data['idx_bench'].get('desc', '')} ｜ {data['rs_info']['summary']}
【历史胜率与涨停】{data['winrate_info']['summary']} ｜ {data['zt_zb_stats']['summary']}
【近2日回溯验证】{recap_txt}{mem_block}
【威科夫事件链】{data['wyckoff']['prompt_block']}
【威科夫×台阶线共振】{syn['confluence_tag']}：{syn['confluence_note']}
【道氏结构演变】{data['dow']['prompt_block']}
【波浪候选与排除】{data['wave']['prompt_block']}
【OBV联合验证】{data['obv']['prompt_block']}
【台阶线与指标】{data['pct_info']['prompt_block']} ｜ {data['core_obs']['prompt_text']}
【冲突原因】{'；'.join([c['reason'] for c in syn['conflicts']]) if syn['conflicts'] else '无显著冲突'}
【多空情景】多:{syn['bull_scenario']} ｜ 空:{syn['bear_scenario']} ｜ 失效:{syn['invalidation']}
用户关注：{req.question or '请给出精炼卡位审计与买卖执行要点'}

【极简输出要求】严格控制在 150–220 字，禁止画表格、禁止复述指标长串，只输出以下 3 行：
1. **结论与仓位**：一句话给出当前定性与仓位动作（观望/轻仓试探/持有/减仓）。
2. **关键价位**：突破确认价 / 低吸支撑位 / 失效止损位（必须注明对应指标角色，严禁把高于现价写成支撑）。
3. **一句话理由**：点明最核心的矛盾或共振依据。"""
    msgs = [
        {"role": "system", "content": "你是A股强势情绪与量化风控操盘手。页面已渲染全部模块化证据卡，你只输出150-220字极简三段式实战裁决（结论+关键价位+一句话理由），不画表格、不废话。"},
        {"role": "user", "content": init_prompt}
    ]
    return data, init_prompt, msgs


@app.post("/api/analyze_stream")
def analyze_stock_stream(req: AnalyzeReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    data, init_prompt, msgs = _build_ctx(req)
    lb, syn, leader = data["latest_bar"], data["syn"], data["leader"]

    def gen():
        meta_payload = {
            "type": "meta", "symbol": data["symbol"], "display_title": data["display_title"],
            "freq": req.freq, "mode": data["mode"], "mode_label": data["mode_label"],
            "tier": leader["tier"], "tier_code": leader["tier_code"], "degraded": leader["degraded"],
            "degraded_banner": data["degraded_banner"],
            "data_source": data["data_source"], "latest_date": str(lb["trade_date"]),
            "latest_close": lb["close"], "latest_pct": lb.get("pct_chg"), "net_score": syn["net_score"], "inval_price": syn["inval_price"],
            "bias_short": syn["bias_label"].split("（")[0], "zt_zb_summary": data["zt_zb_stats"]["summary"],
            "pct_banner": data["pct_info"]["ui_banner"], "core_banner": data["core_obs"]["ui_core_banner"],
            "confluence_data": data["confluence_data"],
            "box_breakout": data["box_breakout"],
            "quant_tables_html": data["quant_tables_html"], "init_prompt": init_prompt,
            "data_elapsed_sec": round(time.time() - t0, 2)
        }
        yield f"data: {json.dumps(meta_payload, ensure_ascii=False)}\n\n"
        full = []
        llm_t0 = time.time()
        ttft_sec = None
        try:
            for chunk in stream_llm(msgs, max_tokens=320):
                if ttft_sec is None:
                    ttft_sec = round(time.time() - llm_t0, 2)
                tok = chunk["content"]
                full.append(tok)
                yield f"data: {json.dumps({'type':'delta','content':tok}, ensure_ascii=False)}\n\n"
        except Exception as e:
            err_detail = getattr(e, "detail", str(e))
            fallback_msg = f"⚠️ 上游调用异常（{str(err_detail)[:180]}），已自动保留下方全部量化证据卡、回溯验证与熔断横幅；请稍后重试或直接追问。"
            yield f"data: {json.dumps({'type':'delta','content':fallback_msg}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type':'done','analysis':fallback_msg,'degraded_llm':True,'ttft_sec':ttft_sec,'elapsed_sec':round(time.time()-t0,1)}, ensure_ascii=False)}\n\n"
            return
        yield f"data: {json.dumps({'type':'done','analysis':''.join(full),'ttft_sec':ttft_sec,'elapsed_sec':round(time.time()-t0,1)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/analyze")
def analyze_stock(req: AnalyzeReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    data, init_prompt, msgs = _build_ctx(req)
    lb = data["latest_bar"]
    ans = call_llm(msgs, max_tokens=320)
    return {
        "symbol": data["symbol"], "display_title": data["display_title"], "freq": req.freq,
        "mode": data["mode"], "mode_label": data["mode_label"], "leader": data["leader"],
        "degraded_banner": data["degraded_banner"], "data_source": data["data_source"],
        "latest_date": str(lb["trade_date"]), "latest_close": lb["close"], "latest_pct": lb.get("pct_chg"),
        "zt_zb_summary": data["zt_zb_stats"]["summary"], "pct_banner": data["pct_info"]["ui_banner"],
        "core_banner": data["core_obs"]["ui_core_banner"],
        "confluence_data": data["confluence_data"],
        "quant_tables_html": data["quant_tables_html"],
        "init_prompt": init_prompt, "analysis": ans, "elapsed_sec": round(time.time() - t0, 1)
    }


class CompareReq(BaseModel):
    symbols: List[str]
    days: int = 120
    freq: str = "d"
    mode: str = "emotion"
    code: str = ""


def _calc_compare_score(d: Dict[str, Any]) -> Dict[str, Any]:
    syn = d.get("syn") or {}
    leader = d.get("leader") or {}
    wr = d.get("winrate_info") or {}
    net_score = int(syn.get("net_score") or 0)
    penalty = int(syn.get("penalty") or 0)
    degraded = bool(leader.get("degraded"))
    tier_code = str(leader.get("tier_code") or "").lower()

    tier_bonus = 0
    if "leader" in tier_code or "dragon" in tier_code:
        tier_bonus = 8
    elif "core" in tier_code or "sub" in tier_code:
        tier_bonus = 4

    if degraded:
        tier_bonus -= 10

    wr_bonus = 0.0
    if wr.get("ok"):
        rate = wr.get("win_rate")
        if isinstance(rate, (int, float)):
            wr_bonus = round((rate - 50.0) * 0.1, 1)

    total = round(net_score + tier_bonus + wr_bonus - penalty * 0.1, 1)
    return {
        "compare_score": total,
        "net_score": net_score,
        "tier_bonus": tier_bonus,
        "wr_bonus": wr_bonus,
        "degraded": degraded,
    }


@app.post("/api/compare")
def compare_stocks(req: CompareReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")

    clean_syms = []
    for s in (req.symbols or []):
        ss = str(s).strip()
        if ss and ss not in clean_syms:
            clean_syms.append(ss)
    clean_syms = clean_syms[:3]
    if len(clean_syms) < 2:
        raise HTTPException(status_code=400, detail="请至少输入 2 只不同的股票代码进行对比（最多 3 只）")

    futs = {
        sym: FETCH_POOL.submit(get_wyckoff_data, sym, req.days, req.freq, "", req.mode)
        for sym in clean_syms
    }

    items = []
    errors = []
    for sym, fut in futs.items():
        try:
            d = fut.result(timeout=25)
            lb = d.get("latest_bar") or {}
            syn = d.get("syn") or {}
            leader = d.get("leader") or {}
            sc = _calc_compare_score(d)
            items.append({
                "symbol": d.get("symbol", sym),
                "display_title": d.get("display_title", sym),
                "data_source": d.get("data_source", ""),
                "latest_date": str(lb.get("trade_date", "")),
                "latest_close": lb.get("close"),
                "latest_pct": lb.get("pct_chg"),
                "net_score": sc["net_score"],
                "gross_score": syn.get("gross_score", 0),
                "penalty": syn.get("penalty", 0),
                "compare_score": sc["compare_score"],
                "bias_label": syn.get("bias_label", ""),
                "bias_short": str(syn.get("bias_label", "")).split("（")[0],
                "rr_label": syn.get("rr_label", ""),
                "confluence_tag": syn.get("confluence_tag", ""),
                "confluence_note": syn.get("confluence_note", ""),
                "invalidation": syn.get("invalidation", ""),
                "inval_price": syn.get("inval_price"),
                "tier": leader.get("tier", ""),
                "tier_code": leader.get("tier_code", ""),
                "degraded": sc["degraded"],
                "leader_summary": leader.get("summary", ""),
                "winrate_summary": (d.get("winrate_info") or {}).get("summary", "暂无"),
                "rs_summary": (d.get("rs_info") or {}).get("summary", "暂无"),
                "zt_zb_summary": (d.get("zt_zb_stats") or {}).get("summary", "暂无"),
                "conflicts_count": len(syn.get("conflicts") or []),
                "box_tag": (d.get("box_breakout") or {}).get("tag", "-"),
            })
        except Exception as e:
            errors.append({"symbol": sym, "error": str(e)[:120]})

    if not items:
        raise HTTPException(status_code=502, detail=f"所有对比标的获取失败: {errors}")

    items.sort(key=lambda x: (x["compare_score"], x["net_score"], not x["degraded"]), reverse=True)
    for idx, it in enumerate(items):
        it["rank"] = idx + 1
        it["is_winner"] = (idx == 0)

    winner = items[0]
    runner_up = items[1] if len(items) > 1 else None
    diff_score = round(winner["compare_score"] - runner_up["compare_score"], 1) if runner_up else 0.0
    reason_parts = [f"净证据分 {winner['net_score']:+d}"]
    if winner["tier"]:
        reason_parts.append(f"身份 {winner['tier']}")
    if winner["confluence_tag"]:
        reason_parts.append(f"共振 {winner['confluence_tag']}")
    if winner["degraded"]:
        reason_parts.append("注意已触发降级熔断")
    else:
        reason_parts.append("未触发熔断")

    return {
        "freq": req.freq,
        "days": req.days,
        "mode": req.mode,
        "elapsed_sec": round(time.time() - t0, 2),
        "winner": {
            "symbol": winner["symbol"],
            "display_title": winner["display_title"],
            "compare_score": winner["compare_score"],
            "diff_from_second": diff_score,
            "reason": " ｜ ".join(reason_parts),
        },
        "items": items,
        "errors": errors,
    }


class ChatReq(BaseModel):
    symbol: str
    days: int = 120
    freq: str = "d"
    mode: str = "emotion"
    anchor: str = ""
    asof_date: str = ""
    code: str = ""
    em_ff_summary: str = ""
    messages: List[Dict[str, str]]


@app.post("/api/chat")
def chat_followup(req: ChatReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    d = get_wyckoff_data(req.symbol, req.days, req.freq, req.anchor, req.mode, asof_date=req.asof_date)
    trimmed = [dict(m) for m in req.messages[-8:]]
    if trimmed and trimmed[-1]["role"] == "user":
        em_part = f"，东方财富超大单资金:{req.em_ff_summary}" if req.em_ff_summary else ""
        deg_part = "，⚠️已触发龙头掉队熔断" if d["leader"]["degraded"] else ""
        trimmed[-1]["content"] += f"\n\n【最新状态】{d['mode_label']}·{d['leader']['tier']}{deg_part}·净证据分{d['syn']['net_score']:+d}，威科夫×台阶线:{d['syn']['confluence_tag']}，盈亏比{d['syn']['rr_label']}{em_part}，失效位:{d['syn']['invalidation']}。用200-300字大白话直接回答，不画表格。"
    reply = call_llm([{"role": "system", "content": "你是A股强势情绪与量化风控操盘手，回答精炼直接，严禁把高于现价写成支撑。"}] + trimmed, max_tokens=450)
    return {"reply": reply, "elapsed_sec": round(time.time() - t0, 1), "pct_banner": d["pct_info"]["ui_banner"], "core_banner": d["core_obs"]["ui_core_banner"], "confluence_data": d["confluence_data"], "quant_tables_html": d["quant_tables_html"]}


@app.get("/", response_class=HTMLResponse)
def index_page():
    return INDEX_HTML
