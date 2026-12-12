import os
import time
import requests
import pandas as pd
import numpy as np
import baostock as bs
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="A股四维量价结构与真假突破研判终端 (V4.9.0 实时增强版)", version="4.9.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN", "")
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")
ACCESS_CODE = os.getenv("ACCESS_CODE", "")

MARKET_CACHE: Dict[tuple, tuple] = {}
NAME_CACHE: Dict[str, str] = {}

BJ_TZ = timezone(timedelta(hours=8))

def get_beijing_now() -> datetime:
    return datetime.now(BJ_TZ)

def get_dynamic_cache_ttl() -> int:
    now = get_beijing_now()
    if now.weekday() < 5 and (915 <= now.hour * 100 + now.minute <= 1505):
        return 30
    return 180

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "4.9.0"}

def normalize_code(symbol: str):
    code = symbol.strip().upper().split(".")[0]
    if code.startswith(("60", "68")):
        return f"{code}.SH", f"sh.{code}", f"sh{code}"
    elif code.startswith(("00", "30")):
        return f"{code}.SZ", f"sz.{code}", f"sz{code}"
    elif code.startswith(("8", "4", "92")):
        return f"{code}.BJ", f"bj.{code}", f"bj{code}"
    raise ValueError(f"无法识别的A股代码格式: {symbol}")

def fetch_realtime_quote(ts_code: str, sina_code: str) -> Optional[Dict[str, Any]]:
    """
    云端直连腾讯/新浪轻量实时行情接口（毫秒级，无需本地挂载）。
    返回当日实时 OHLCV 与中文简称，用于补全盘中及 15:00-17:30 Baostock 未更新空窗期。
    """
    # 1. 优先腾讯财经接口 (qt.gtimg.cn)
    try:
        resp = requests.get(f"http://qt.gtimg.cn/q={sina_code}", timeout=3.5)
        resp.encoding = "gbk"
        parts = resp.text.split("~")
        if len(parts) > 37 and parts[1].strip():
            name = parts[1].strip()
            NAME_CACHE[ts_code] = name
            close_p = float(parts[3])
            prev_close = float(parts[4])
            open_p = float(parts[5])
            vol_hand = float(parts[6])  # 腾讯成交量单位为“手”
            high_p = float(parts[33])
            low_p = float(parts[34])
            amount_wan = float(parts[37])  # 成交额（万元）
            raw_time = parts[30].strip()  # 格式如 20261211150003
            trade_date = raw_time[:8] if len(raw_time) >= 8 else get_beijing_now().strftime("%Y%m%d")
            pct_chg = round((close_p - prev_close) / prev_close * 100, 2) if prev_close > 0 else 0.0
            if close_p > 0 and open_p > 0 and vol_hand > 0:
                return {
                    "name": name,
                    "trade_date": trade_date,
                    "open": round(open_p, 2),
                    "high": round(high_p, 2),
                    "low": round(low_p, 2),
                    "close": round(close_p, 2),
                    "vol": vol_hand * 100.0,  # 统一转换为“股”，与 Baostock 对齐
                    "amount": amount_wan * 10000.0,
                    "pct_chg": pct_chg,
                    "rt_source": "腾讯实时"
                }
    except Exception:
        pass

    # 2. 容错回退新浪财经接口 (hq.sinajs.cn)
    try:
        headers = {"Referer": "https://finance.sina.com.cn"}
        resp = requests.get(f"http://hq.sinajs.cn/list={sina_code}", headers=headers, timeout=3.5)
        resp.encoding = "gbk"
        if '="' in resp.text:
            body = resp.text.split('="')[1].split('"')[0]
            parts = body.split(",")
            if len(parts) > 30 and parts[0].strip():
                name = parts[0].strip()
                NAME_CACHE[ts_code] = name
                open_p = float(parts[1])
                prev_close = float(parts[2])
                close_p = float(parts[3])
                high_p = float(parts[4])
                low_p = float(parts[5])
                vol_shares = float(parts[8])  # 新浪成交量单位为“股”
                amount_yuan = float(parts[9])
                trade_date = parts[30].strip().replace("-", "")
                pct_chg = round((close_p - prev_close) / prev_close * 100, 2) if prev_close > 0 else 0.0
                if close_p > 0 and open_p > 0 and vol_shares > 0:
                    return {
                        "name": name,
                        "trade_date": trade_date,
                        "open": round(open_p, 2),
                        "high": round(high_p, 2),
                        "low": round(low_p, 2),
                        "close": round(close_p, 2),
                        "vol": vol_shares,
                        "amount": amount_yuan,
                        "pct_chg": pct_chg,
                        "rt_source": "新浪实时"
                    }
    except Exception:
        pass

    return None

def get_stock_name(ts_code: str, bs_code: str, rt_quote: Optional[Dict[str, Any]]) -> str:
    if rt_quote and rt_quote.get("name"):
        return rt_quote["name"]
    if ts_code in NAME_CACHE:
        return NAME_CACHE[ts_code]
    try:
        lg = bs.login()
        if lg.error_code == '0':
            rs = bs.query_stock_basic(code=bs_code)
            while (rs.error_code == '0') & rs.next():
                row = rs.get_row_data()
                if len(row) > 1 and row[1].strip():
                    name = row[1].strip()
                    NAME_CACHE[ts_code] = name
                    bs.logout()
                    return name
            bs.logout()
    except Exception:
        pass
    return ""

def fetch_from_tushare(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    if not TUSHARE_TOKEN:
        raise ValueError("未配置 TUSHARE_TOKEN")
    url = "http://api.tushare.pro"
    payload = {
        "api_name": "daily",
        "token": TUSHARE_TOKEN,
        "params": {"ts_code": ts_code, "start_date": start_date, "end_date": end_date},
        "fields": "trade_date,open,high,low,close,vol,amount,pct_chg"
    }
    resp = requests.post(url, json=payload, timeout=6).json()
    if resp.get("code") != 0 or not resp.get("data", {}).get("items"):
        raise RuntimeError(f"Tushare 返回异常: {resp.get('msg')}")
    cols = resp["data"]["fields"]
    df = pd.DataFrame(resp["data"]["items"], columns=cols)
    df["vol"] = pd.to_numeric(df["vol"], errors="coerce") * 100.0  # Tushare vol 为手，转为股
    return df.sort_values("trade_date").reset_index(drop=True)

def fetch_from_baostock(bs_code: str, start_date: str, end_date: str, freq: str = "d") -> pd.DataFrame:
    s_fmt = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}"
    e_fmt = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"
    lg = bs.login()
    if lg.error_code != '0':
        raise RuntimeError(f"Baostock 登录失败: {lg.error_msg}")
    try:
        if freq == "d":
            fields = "date,open,high,low,close,volume,amount,pctChg"
        else:
            fields = "date,time,open,high,low,close,volume,amount"
        rs = bs.query_history_k_data_plus(
            bs_code, fields,
            start_date=s_fmt, end_date=e_fmt,
            frequency=freq, adjustflag="2"
        )
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        if not data_list:
            raise RuntimeError("Baostock 返回数据为空")
        if freq == "d":
            df = pd.DataFrame(data_list, columns=["trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg"])
            df["trade_date"] = df["trade_date"].str.replace("-", "")
        else:
            df = pd.DataFrame(data_list, columns=["date", "time", "open", "high", "low", "close", "vol", "amount"])
            t_str = df["time"].str.slice(0, 12)
            df["trade_date"] = t_str.str.slice(0, 4) + "-" + t_str.str.slice(4, 6) + "-" + t_str.str.slice(6, 8) + " " + t_str.str.slice(8, 10) + ":" + t_str.str.slice(10, 12)
            df["pct_chg"] = 0.0

        for col in ["open", "high", "low", "close", "vol", "amount", "pct_chg"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df[df["vol"] > 0].reset_index(drop=True)
        if freq != "d":
            df["pct_chg"] = (df["close"].pct_change().fillna(0) * 100).round(2)
        for col in ["open", "high", "low", "close", "pct_chg"]:
            df[col] = df[col].round(2)
        return df
    finally:
        bs.logout()

FREQ_LABELS = {
    "d": "日线",
    "15": "15分钟线",
    "30": "30分钟线",
    "60": "60分钟线"
}

@app.get("/api/wyckoff_data")
def get_wyckoff_data(symbol: str, days: int = 5, freq: str = "d"):
    try:
        ts_code, bs_code, sina_code = normalize_code(symbol)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if freq not in FREQ_LABELS:
        raise HTTPException(status_code=400, detail=f"不支持的周期类型: {freq}")

    cache_key = (ts_code, days, freq)
    now_ts = time.time()
    ttl = get_dynamic_cache_ttl()
    if cache_key in MARKET_CACHE:
        cached_ts, cached_res = MARKET_CACHE[cache_key]
        if now_ts - cached_ts < ttl:
            res_copy = dict(cached_res)
            res_copy["data_source"] = cached_res["data_source"] + " · 极速缓存"
            return res_copy

    # 先拉取腾讯/新浪实时行情快照（既能拿中文简称，又能用于日线盘中/盘后空窗补全）
    rt_quote = fetch_realtime_quote(ts_code, sina_code)
    stock_name = get_stock_name(ts_code, bs_code, rt_quote)
    display_title = f"{ts_code} {stock_name}".strip()

    end_dt = get_beijing_now()
    is_realtime_patched = False

    if freq == "d":
        lookback_cal_days = max(int(days * 1.6) + 90, 110)
        start_dt = end_dt - timedelta(days=lookback_cal_days)
        s_str, e_str = start_dt.strftime("%Y%m%d"), end_dt.strftime("%Y%m%d")
        if TUSHARE_TOKEN:
            source = "Tushare Pro"
            try:
                df = fetch_from_tushare(ts_code, s_str, e_str)
            except Exception:
                source = "Baostock"
                df = fetch_from_baostock(bs_code, s_str, e_str, freq="d")
        else:
            source = "Baostock"
            try:
                df = fetch_from_baostock(bs_code, s_str, e_str, freq="d")
            except Exception as e2:
                raise HTTPException(status_code=502, detail=f"行情获取失败: {str(e2)}")

        # 若实时行情日期晚于历史底库最后一条日期，自动拼接今日实时K线
        if rt_quote and not df.empty:
            last_hist_date = str(df.iloc[-1]["trade_date"]).strip()
            rt_date = str(rt_quote["trade_date"]).strip()
            if rt_date > last_hist_date:
                new_row = pd.DataFrame([{
                    "trade_date": rt_date,
                    "open": rt_quote["open"],
                    "high": rt_quote["high"],
                    "low": rt_quote["low"],
                    "close": rt_quote["close"],
                    "vol": rt_quote["vol"],
                    "amount": rt_quote["amount"],
                    "pct_chg": rt_quote["pct_chg"]
                }])
                df = pd.concat([df, new_row], ignore_index=True)
                source = f"{source}+{rt_quote['rt_source']}"
                is_realtime_patched = True
    else:
        start_dt = end_dt - timedelta(days=45)
        s_str, e_str = start_dt.strftime("%Y%m%d"), end_dt.strftime("%Y%m%d")
        source = f"Baostock ({FREQ_LABELS[freq]})"
        try:
            df = fetch_from_baostock(bs_code, s_str, e_str, freq=freq)
        except Exception as e2:
            raise HTTPException(status_code=502, detail=f"分钟级行情获取失败: {str(e2)}")

    # 基于拼接后的完整序列动态重算均线、量比、OBV
    df["ma20"] = df["close"].rolling(20).mean().round(2)
    df["ma50"] = df["close"].rolling(50).mean().round(2)
    df["vol_ma5"] = df["vol"].rolling(5).mean()
    df["vol_ratio"] = (df["vol"] / df["vol_ma5"]).round(2)

    price_diff = df["close"].diff().fillna(0)
    direction = np.where(price_diff > 0, 1, np.where(price_diff < 0, -1, 0))
    df["obv"] = ((direction * df["vol"]).cumsum() / 10000.0).round(2)
    df["obv_ma10"] = df["obv"].rolling(10).mean().round(2)

    df_recent = df.tail(days).copy()
    cols_out = ["trade_date", "open", "high", "low", "close", "pct_chg", "vol", "vol_ratio", "obv", "obv_ma10", "ma20", "ma50"]
    csv_data = df_recent[cols_out].to_csv(index=False)

    raw_last = df_recent.iloc[-1].to_dict()
    latest_bar = {k: (None if pd.isna(v) else v) for k, v in raw_last.items()}

    result: Dict[str, Any] = {
        "symbol": ts_code,
        "name": stock_name,
        "display_title": display_title,
        "freq": freq,
        "freq_label": FREQ_LABELS[freq],
        "data_source": source,
        "is_realtime_patched": is_realtime_patched,
        "bars_count": len(df_recent),
        "latest_bar": latest_bar,
        "ohlcv_csv": csv_data
    }
    MARKET_CACHE[cache_key] = (now_ts, result)
    return result

def call_zhipu(messages: List[Dict[str, str]], max_tokens: int = 2200) -> str:
    if not ZHIPU_API_KEY:
        raise HTTPException(status_code=500, detail="未在 Render 环境变量中配置 ZHIPU_API_KEY")
    zhipu_url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    headers = {
        "Authorization": f"Bearer {ZHIPU_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "glm-4-flash",
        "messages": messages,
        "temperature": 0.25,
        "max_tokens": max_tokens
    }
    resp = requests.post(zhipu_url, headers=headers, json=payload, timeout=58)
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"智谱 API 调用失败 ({resp.status_code}): {resp.text}")
    resp_json = resp.json()
    try:
        return resp_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise HTTPException(status_code=502, detail=f"智谱返回内容异常: {resp_json}")

ACTION_CARD_SPEC = """
【大白话交易参考卡】（严格锚定最新K线）：
- **真假突破定性**：【真突破可跟 / 假突破诱多陷阱 / 突破前蓄势观望 / 破位走弱】四选一 + 一句话理由
- **直接操作建议**：【空仓观望 / 回踩低吸 / 放量追进 / 逢高减仓】四选一
- **买点触发条件**：跌到 **XX.XX元** 企稳缩量可低吸，或放量突破 **XX.XX元**（量比 > 1.3）确认真突破再进
- **硬止损与目标位**：收盘跌破 **XX.XX元** 无条件止损离场；往上第一目标先看 **XX.XX元**"""

DUAL_OUTPUT_SPEC = f"""
【严格双段输出格式要求】
你必须在一次回复中输出两个独立部分，中间用独占一行的 `===PRO_DETAIL===` 严格分隔：

第一部分（放在 `===PRO_DETAIL===` 之前）：【大白话速览与交易参考卡】
- 必须说通俗大白话！所有专业词直接翻译成主力在干嘛（吸筹/洗盘/诱多出货/真突破），不讲空话。
- 包含：
  1. **一句话核心结论**：当前主力意图、是真突破还是假动作、散户该怎么应对。
  2. **四维核心要点速览**：用 4 条简短大白话概括主力动作（威科夫）、资金是否跟上（OBV背离与否）、高低点趋势（道氏）、波浪动力位置。
  3. {ACTION_CARD_SPEC}

===PRO_DETAIL===

第二部分（放在 `===PRO_DETAIL===` 之后）：【专业四维量价与逐日/逐K线深度研判】
- 面向专业操盘手，使用严谨的技术分析语言（引用具体日期/时间、开高低收价格、vol_ratio、OBV数值、MA20/MA50）：
  1. **逐日/逐根K线微观量价拆解**：按时间顺序逐条剖析近期（尤其是最近 5～10 根）K线的开盘强弱、盘中承接、上下影线博弈、尾盘收盘位置及量比变化。
  2. **威科夫结构与关键事件定位**：精准标注 SC/BC、AR、ST、Spring、UT/UTAD、SOS/LPS 的具体日期与价格边界，分析“努力与结果”背离。
  3. **OBV 能量潮定量验证**：对比股价波段峰值与 `obv`、`obv_ma10` 的同步性，剖析资金流向与背离细节。
  4. **道氏高低点序列与艾略特波浪推演**：完整梳理波段 Peak/Trough 序列与浪型划分（3浪推动 vs 5浪衰竭 vs B浪/楔形诱多），给出专业风控推演。"""

class AnalyzeReq(BaseModel):
    symbol: str
    days: int = 5
    freq: str = "d"
    question: str = ""
    code: str = ""

@app.post("/api/analyze")
def analyze_stock(req: AnalyzeReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    
    data = get_wyckoff_data(req.symbol, req.days, req.freq)
    lb = data["latest_bar"]
    unit_name = "个交易日" if req.freq == "d" else f"根{data['freq_label']}"
    rt_note = "（含最新实时行情快照拼接）" if data.get("is_realtime_patched") else ""

    init_prompt = f"""你是精通**威科夫操盘法、OBV能量潮、道氏理论与艾略特波浪理论**的A股实战派分析专家。
标的：**{data['display_title']}**，最近 {data['bars_count']} {unit_name}量价与指标数据{rt_note}（CSV格式）：

{data['ohlcv_csv']}

最新一根K线（{lb['trade_date']}）快照：开 {lb['open']}，高 {lb['high']}，低 {lb['low']}，收 {lb['close']}（{lb['pct_chg']}%），量比 {lb['vol_ratio']}，OBV={lb['obv']}（10周期均线={lb['obv_ma10']}），MA20={lb['ma20']}，MA50={lb['ma50']}。
用户关注点：{req.question if req.question else '全面拆解当前走势，重点验证关键边界的真假突破并给出买卖参考'}

{DUAL_OUTPUT_SPEC}"""

    messages = [
        {"role": "system", "content": "你是一位兼顾通俗直白表达与专业量化盘口拆解的A股实战操盘专家，严格遵守 `===PRO_DETAIL===` 双段输出格式。"},
        {"role": "user", "content": init_prompt}
    ]
    result_text = call_zhipu(messages, max_tokens=2200)
    elapsed = round(time.time() - t0, 1)

    return {
        "symbol": data["symbol"],
        "name": data["name"],
        "display_title": data["display_title"],
        "freq": req.freq,
        "freq_label": data["freq_label"],
        "data_source": data["data_source"],
        "latest_date": str(lb["trade_date"]),
        "latest_close": lb["close"],
        "elapsed_sec": elapsed,
        "init_prompt": init_prompt,
        "analysis": result_text
    }

class ChatReq(BaseModel):
    symbol: str
    freq: str = "d"
    code: str = ""
    messages: List[Dict[str, str]]

@app.post("/api/chat")
def chat_followup(req: ChatReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    
    latest_snippet = ""
    try:
        fresh_data = get_wyckoff_data(req.symbol, days=15, freq=req.freq)
        lb = fresh_data["latest_bar"]
        latest_snippet = (
            f"\n\n【同步最新15根{fresh_data['freq_label']} ({fresh_data['display_title']}，数据源 {fresh_data['data_source']}，最新 {lb['trade_date']} 收 {lb['close']}，量比 {lb['vol_ratio']}，OBV={lb['obv']}，OBV_MA10={lb['obv_ma10']})】\n"
            f"{fresh_data['ohlcv_csv']}\n"
            f"【追问回答铁律】本次为多轮追问，**不需要**再写专业版逐日分析，也**不要**输出 `===PRO_DETAIL===`！只用通俗直白的大白话直接回答用户问题，给出明确买卖价位，并在末尾更新紧凑的{ACTION_CARD_SPEC}"
        )
    except Exception:
        latest_snippet = f"\n\n（注：基于历史上下文最新K线推演，不需要再写专业版逐日分析，也不要输出 `===PRO_DETAIL===`，直接大白话解答并在末尾更新{ACTION_CARD_SPEC}）"

    patched_messages = [dict(m) for m in req.messages]
    if patched_messages and patched_messages[-1]["role"] == "user":
        patched_messages[-1]["content"] += latest_snippet

    full_messages = [
        {"role": "system", "content": "你是一位说话直白、实战派的A股操盘手。回答用户追问时，绝对不要重复输出专业版逐日拆解，只给通俗易懂的直接解答和明确的买卖止损价位卡。"}
    ] + patched_messages

    reply = call_zhipu(full_messages, max_tokens=1100)
    elapsed = round(time.time() - t0, 1)
    return {"reply": reply, "elapsed_sec": elapsed}

@app.get("/", response_class=HTMLResponse)
def index_page():
    return r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<title>A股四维量价与真假突破研判终端</title>
<style>
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; max-width: 920px; margin: 0 auto; padding: 12px 12px calc(86px + env(safe-area-inset-bottom)); line-height: 1.5; font-size: 15px; }
  h1 { color: #38bdf8; font-size: 1.18rem; margin: 0 0 10px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 6px; }
  .badge { font-size: 0.74rem; background: #1e3a8a; color: #93c5fd; padding: 2px 8px; border-radius: 999px; font-weight: normal; }
  .card { background: #1e293b; padding: 12px 14px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); margin-bottom: 12px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }
  input, select, button { min-height: 42px; padding: 8px 12px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; font-size: 16px; touch-action: manipulation; }
  input { flex: 1; min-width: 110px; }
  button { background: #0284c7; border: none; font-weight: bold; cursor: pointer; transition: 0.2s; white-space: nowrap; }
  button:hover { background: #0369a1; }
  button:disabled { background: #475569; cursor: not-allowed; opacity: 0.8; }
  .btn-sec { background: #334155; font-weight: normal; font-size: 0.85rem; min-height: 36px; padding: 6px 12px; }
  .btn-sec:hover { background: #475569; }
  .btn-guide { background: #1e3a8a; color: #93c5fd; border: 1px solid #2563eb; font-weight: bold; font-size: 0.85rem; min-height: 36px; padding: 6px 12px; }
  .btn-guide:hover { background: #1d4ed8; color: #fff; }
  .btn-danger { background: #7f1d1d; font-weight: normal; font-size: 0.85rem; min-height: 36px; padding: 6px 12px; }
  .btn-danger:hover { background: #991b1b; }
  .history-bar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; padding-top: 8px; border-top: 1px dashed #334155; margin-top: 8px; }
  .history-bar select { flex: 1; min-width: 180px; font-size: 16px; min-height: 38px; padding: 6px 8px; background: #0f172a; }
  .guide-drawer { display: none; margin-top: 10px; padding: 10px 12px; background: #0f172a; border: 1px solid #2563eb; border-radius: 8px; font-size: 0.88rem; line-height: 1.52; }
  .guide-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 8px; margin-top: 6px; }
  .guide-item { background: #1e293b; padding: 8px 10px; border-radius: 6px; border-left: 3px solid #38bdf8; }
  .guide-item strong { color: #fbbf44; display: block; margin-bottom: 2px; font-size: 0.9rem; }
  .guide-item span { color: #cbd5e1; font-size: 0.84rem; }
  .meta { font-size: 0.82rem; color: #94a3b8; margin-bottom: 10px; border-bottom: 1px solid #334155; padding-bottom: 6px; display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; }
  .progress-box { background: #1e293b; border: 1px solid #0284c7; border-radius: 8px; padding: 10px 14px; margin-bottom: 12px; display: none; }
  .progress-head { display: flex; justify-content: space-between; align-items: center; font-size: 0.88rem; color: #38bdf8; margin-bottom: 6px; font-weight: bold; }
  .progress-track { width: 100%; height: 5px; background: #0f172a; border-radius: 999px; overflow: hidden; }
  .progress-fill { height: 100%; width: 5%; background: linear-gradient(90deg, #0284c7, #38bdf8); transition: width 0.4s ease; }
  .progress-sub { font-size: 0.78rem; color: #94a3b8; margin-top: 4px; }
  .msg-box { margin-bottom: 12px; padding: 12px 14px; border-radius: 10px; }
  .msg-ai { background: #1e293b; border-left: 3px solid #38bdf8; }
  .msg-user { background: #172554; border-right: 3px solid #60a5fa; margin-left: 20px; }
  .msg-header { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; padding-bottom: 6px; border-bottom: 1px dashed #334155; }
  .msg-role { font-size: 0.8rem; color: #94a3b8; font-weight: bold; }
  .pro-toggle-btn { background: #1e3a8a; color: #93c5fd; border: 1px solid #2563eb; font-size: 0.82rem; min-height: 36px; padding: 6px 12px; border-radius: 6px; font-weight: bold; cursor: pointer; }
  .pro-toggle-btn:hover { background: #1d4ed8; color: #ffffff; }
  .pro-panel { display: none; margin-top: 10px; padding: 10px 12px; background: #0f172a; border: 1px solid #334155; border-left: 3px solid #f59e0b; border-radius: 8px; }
  .pro-panel-title { font-size: 0.82rem; color: #fbbf44; font-weight: bold; margin-bottom: 6px; }
  .msg-body h2, .msg-body h3, .msg-body h4 { color: #7dd3fc; margin: 9px 0 4px; font-size: 1.0rem; border-bottom: 1px solid #334155; padding-bottom: 2px; }
  .msg-body h2:first-child, .msg-body h3:first-child { margin-top: 2px; }
  .msg-body p { margin: 4px 0; }
  .msg-body strong { color: #fbbf44; }
  .msg-body ul, .msg-body ol { padding-left: 18px; margin: 3px 0; }
  .msg-body li { margin-bottom: 3px; }
  #chat-bar { position: fixed; bottom: 0; left: 0; right: 0; background: #0b1120; border-top: 1px solid #334155; padding: 8px 12px calc(8px + env(safe-area-inset-bottom)); z-index: 100; box-shadow: 0 -4px 12px rgba(0,0,0,0.4); }
  #chat-inner { max-width: 920px; margin: 0 auto; display: flex; gap: 8px; }
  @media (max-width: 600px) {
    #btn { width: 100%; }
    #timeframe { width: 100%; }
  }
</style>
</head>
<body>
  <h1>
    <span>📈 A股四维量价与真假突破研判终端</span>
    <span class="badge">全天候实时拼接 · 电脑/手机双端 · 大白话买卖卡</span>
  </h1>
  <div class="card">
    <div class="row">
      <input id="symbol" type="text" inputmode="numeric" placeholder="股票代码 (如 600519)" value="600519">
      <select id="timeframe">
        <optgroup label="── 短线微观日线 (自动拼接当日实时) ──">
          <option value="d:3">近 3 交易日 (超短试盘/异动)</option>
          <option value="d:5" selected>近 5 交易日 (周线级微观量价)</option>
          <option value="d:10">近 10 交易日 (双周启动验证)</option>
        </optgroup>
        <optgroup label="── 中大周期日线 (自动拼接当日实时) ──">
          <option value="d:60">近 60 交易日 (季度波段突破)</option>
          <option value="d:120">近 120 交易日 (半年标准结构)</option>
          <option value="d:250">近 250 交易日 (年线大浪背景)</option>
        </optgroup>
        <optgroup label="── 分钟级分时结构 (盘后历史数据) ──">
          <option value="15:80">15分钟线 · 近80根 (约5日分时)</option>
          <option value="30:80">30分钟线 · 近80根 (约10日分时)</option>
          <option value="60:80">60分钟线 · 近80根 (约20日分时)</option>
        </optgroup>
      </select>
      <input id="code" type="password" placeholder="访问密码 (若未设可留空)">
      <button id="btn" onclick="startAnalysis()">开始四维研判</button>
    </div>
    <input id="question" type="text" style="width: 100%;" placeholder="可选：补充关注点（如：成本1480被套怎么办？或昨日放量突破能追吗？）">
    
    <div class="history-bar">
      <span style="font-size:0.84rem; color:#94a3b8;">📂 档案：</span>
      <select id="history-select" onchange="loadSelectedHistory()">
        <option value="">-- 暂无保存的研判记录 --</option>
      </select>
      <button class="btn-guide" id="guide-btn" onclick="toggleGuideDrawer()">📖 指标用法速查</button>
      <button class="btn-sec" onclick="exportMarkdown()">导出MD</button>
      <button class="btn-danger" onclick="deleteCurrentHistory()">删除</button>
    </div>

    <div id="guide-drawer" class="guide-drawer">
      <div style="color:#38bdf8; font-weight:bold; display:flex; justify-content:space-between; align-items:center;">
        <span>💡 四维量价指标大白话用法速查（看懂主力真假动作）</span>
        <span style="font-size:0.78rem; color:#94a3b8; font-weight:normal;">核心口诀：价涨量增才算数，背离放量要小心</span>
      </div>
      <div class="guide-grid">
        <div class="guide-item">
          <strong>1. 威科夫量价（抓主力意图）</strong>
          <span>看成交量和K线实体是否匹配。<b>真突破</b>必须放量长阳站稳；如果<b>成交量暴增但股价不涨（放量滞涨/长上影）</b>，往往是主力借机派发出货；<b>缩量回踩不破前低</b>则是主力洗盘。</span>
        </div>
        <div class="guide-item">
          <strong>2. OBV 能量潮（验资金真伪）</strong>
          <span>把上涨日成交量累加、下跌日减去，反映真金白银流向。<b>OBV 同步创新高</b>说明资金真流入；若<b>股价创新高但 OBV 没创新高（顶背离）</b>，说明是虚拉诱多，极易假突破回落。</span>
        </div>
        <div class="guide-item">
          <strong>3. 道氏结构（辨多空趋势）</strong>
          <span>只看波段高低点排列。<b>高点越来越高、低点也越来越高</b>就是多头趋势（回踩前高不破可低吸）；一旦<b>有效跌破前一个波段低点</b>，上升结构破坏，必须果断止损。</span>
        </div>
        <div class="guide-item">
          <strong>4. 波浪理论（判动力阶段）</strong>
          <span>区分行情走到第几步：<b>3浪主升浪</b>力度最强、突破最可靠；<b>5浪末端</b>往往伴随量价背离，追高风险大；下跌途中的反弹多为 <b>B浪诱多</b>，只宜短线高抛不宜恋战。</span>
        </div>
        <div class="guide-item">
          <strong>5. 量比与均线（卡买卖节奏）</strong>
          <span><b>量比 &gt; 1.3～1.5</b> 代表当天资金明显活跃，突破才有效；<b>MA20（20日线）</b>是短线强弱生命线，线上回踩企稳看多，跌破且3天收不回来则转弱。</span>
        </div>
      </div>
    </div>
  </div>

  <div id="progress-box" class="progress-box">
    <div class="progress-head">
      <span id="progress-stage">⏳ 正在获取实时行情、历史K线与计算指标...</span>
      <span id="progress-timer">已耗时 0.0s / 预计 ~12s</span>
    </div>
    <div class="progress-track">
      <div id="progress-fill" class="progress-fill"></div>
    </div>
    <div id="progress-sub" class="progress-sub">正在同步最新实时价格、5日量比、OBV能量潮，并同时生成大白话参考卡与专业逐日拆解...</div>
  </div>

  <div id="status-bar" class="meta" style="display:none;">
    <span id="meta-text"></span>
    <button class="btn-sec" onclick="clearCurrentView()">清空屏幕</button>
  </div>

  <div id="chat-stream"></div>

  <div id="chat-bar">
    <div id="chat-inner">
      <input id="followup-input" type="text" disabled placeholder="先点上方「开始四维研判」或载入档案，即可多轮追问..." onkeydown="if(event.key==='Enter') sendFollowup()">
      <button id="send-btn" disabled onclick="sendFollowup()">同步追问</button>
    </div>
  </div>

<script>
const STORAGE_KEY = 'wyckoff_4d_records_v5';
let chatHistory = [];
let currentSymbol = "";
let currentDisplayTitle = "";
let currentFreq = "d";
let currentRecordId = null;
let timerInterval = null;
let proPanelCounter = 0;

function toggleGuideDrawer() {
  const drawer = document.getElementById('guide-drawer');
  const btn = document.getElementById('guide-btn');
  const isHidden = drawer.style.display === 'none' || drawer.style.display === '';
  drawer.style.display = isHidden ? 'block' : 'none';
  btn.innerText = isHidden ? '🔼 收起指标速查' : '📖 指标用法速查';
}

function startTimer(isFollowup = false) {
  stopTimer();
  const startTime = Date.now();
  const pBox = document.getElementById('progress-box');
  const pStage = document.getElementById('progress-stage');
  const pTimer = document.getElementById('progress-timer');
  const pFill = document.getElementById('progress-fill');
  const pSub = document.getElementById('progress-sub');
  const sendBtn = document.getElementById('send-btn');

  if (!isFollowup) {
    pBox.style.display = 'block';
    pFill.style.width = '8%';
  }

  timerInterval = setInterval(() => {
    const sec = ((Date.now() - startTime) / 1000).toFixed(1);
    const numSec = parseFloat(sec);

    if (isFollowup) {
      sendBtn.innerText = `推演(${sec}s)`;
      return;
    }

    if (numSec <= 3.0) {
      pStage.innerText = '📡 阶段 1/3：同步腾讯/新浪实时快照与历史K线...';
      pTimer.innerText = `已耗时 ${sec}s / 预计 ~12s`;
      pFill.style.width = Math.min(25, 8 + numSec * 6) + '%';
      pSub.innerText = '正在拼接最新开高低收、5日量比、OBV_MA10 与 MA20/MA50...';
    } else if (numSec <= 14.0) {
      pStage.innerText = '🧠 阶段 2/3：生成【大白话交易卡】与【专业逐日拆解】...';
      pTimer.innerText = `已耗时 ${sec}s / 预计 ~14s`;
      pFill.style.width = Math.min(84, 25 + (numSec - 3) * 5.5) + '%';
      pSub.innerText = '正在交叉验证威科夫、OBV、道氏与波浪信号...';
    } else {
      const remain = Math.max(0, (50 - numSec)).toFixed(0);
      pStage.innerText = '⚡ 阶段 3/3：云端实例冷启动唤醒中（15分钟未用会自动休眠）...';
      pTimer.innerText = `已耗时 ${sec}s ｜ 唤醒约剩 ${remain}s`;
      pFill.style.width = Math.min(96, 84 + (numSec - 14) * 0.35) + '%';
      pSub.innerText = '容器唤醒后将自动输出结果，请稍候...';
    }
  }, 200);
}

function stopTimer() {
  if (timerInterval) {
    clearInterval(timerInterval);
    timerInterval = null;
  }
  const pBox = document.getElementById('progress-box');
  if (pBox) pBox.style.display = 'none';
}

function renderCompactMarkdown(md) {
  if (!md) return '';
  let clean = md.trim().replace(/\n{3,}/g, '\n\n');
  let html = clean
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  html = html.replace(/^#### (.*$)/gim, '<h4>$1</h4>');
  html = html.replace(/^### (.*$)/gim, '<h3>$1</h3>');
  html = html.replace(/^## (.*$)/gim, '<h2>$1</h2>');
  html = html.replace(/^# (.*$)/gim, '<h2>$1</h2>');
  html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/`([^`]+)`/g, '<code style="background:#0f172a;padding:1px 4px;border-radius:3px;color:#38bdf8;">$1</code>');
  html = html.replace(/^\s*[-*]\s+(.*$)/gim, '<li>$1</li>');
  html = html.replace(/(<li>.*<\/li>\n?)+/g, '<ul>$&</ul>');
  html = html.replace(/\n\n/g, '<br>');
  html = html.replace(/\n/g, '<br>');
  html = html.replace(/(<\/h[234]>)<br>/g, '$1');
  html = html.replace(/<br>(<h[234]>)/g, '$1');
  html = html.replace(/(<\/ul>)<br>/g, '$1');
  html = html.replace(/<br>(<ul>)/g, '$1');
  return html;
}

function toggleProPanel(panelId, btnEl) {
  const panel = document.getElementById(panelId);
  if (!panel) return;
  const isHidden = panel.style.display === 'none' || panel.style.display === '';
  panel.style.display = isHidden ? 'block' : 'none';
  btnEl.innerText = isHidden ? '🔼 收起专业逐日分析' : '📊 点开查看专业四维+逐日分析';
}

function setChatEnabled(enabled) {
  const input = document.getElementById('followup-input');
  const sendBtn = document.getElementById('send-btn');
  input.disabled = !enabled;
  sendBtn.disabled = !enabled;
  input.placeholder = enabled
    ? '输入追问（自动同步最新实时价，如：成本XX元怎么操作？）...'
    : '先点上方「开始四维研判」或载入档案，即可多轮追问...';
}

window.onload = () => {
  const savedCode = localStorage.getItem('wyckoff_code');
  if (savedCode) document.getElementById('code').value = savedCode;
  renderHistoryDropdown();
};

function getRecords() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');
  } catch {
    return [];
  }
}

function saveRecords(records) {
  const trimmed = records.slice(0, 50);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
  renderHistoryDropdown();
}

function renderHistoryDropdown() {
  const records = getRecords();
  const sel = document.getElementById('history-select');
  if (records.length === 0) {
    sel.innerHTML = '<option value="">-- 暂无保存的研判记录 --</option>';
    return;
  }
  sel.innerHTML = '<option value="">-- 历史记录恢复 (' + records.length + '条) --</option>' +
    records.map(r => {
      const selected = r.id === currentRecordId ? 'selected' : '';
      const turnCount = Math.floor(r.messages.length / 2);
      const tfTag = r.freq === 'd' ? `${r.days}日` : `${r.freq}分`;
      const labelTitle = r.displayTitle || r.symbol;
      return `<option value="${r.id}" ${selected}>[${r.updatedAt}] ${labelTitle} (${tfTag}·收${r.latestClose}·${turnCount}轮)</option>`;
    }).join('');
}

function upsertCurrentRecord(symbol, displayTitle, freq, days, dataSource, latestDate, latestClose, messages) {
  const records = getRecords();
  const nowStr = new Date().toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
  if (!currentRecordId) {
    currentRecordId = 'rec_' + Date.now();
  }
  const idx = records.findIndex(r => r.id === currentRecordId);
  const recordObj = {
    id: currentRecordId,
    symbol,
    displayTitle,
    freq,
    days,
    dataSource,
    latestDate,
    latestClose,
    updatedAt: nowStr,
    messages
  };
  if (idx >= 0) {
    records.splice(idx, 1);
  }
  records.unshift(recordObj);
  saveRecords(records);
}

function loadSelectedHistory() {
  const sel = document.getElementById('history-select');
  const id = sel.value;
  if (!id) return;
  const records = getRecords();
  const rec = records.find(r => r.id === id);
  if (!rec) return;

  currentRecordId = rec.id;
  currentSymbol = rec.symbol;
  currentDisplayTitle = rec.displayTitle || rec.symbol;
  currentFreq = rec.freq || 'd';
  chatHistory = rec.messages;

  document.getElementById('symbol').value = rec.symbol.split('.')[0];
  document.getElementById('timeframe').value = `${currentFreq}:${rec.days}`;

  const statusBar = document.getElementById('status-bar');
  const metaText = document.getElementById('meta-text');
  const stream = document.getElementById('chat-stream');

  statusBar.style.display = 'flex';
  metaText.innerText = `档案：${currentDisplayTitle} ｜ 基准：${rec.latestDate} (收 ${rec.latestClose})`;
  stream.innerHTML = '';

  for (let i = 1; i < chatHistory.length; i++) {
    const msg = chatHistory[i];
    appendMessage(msg.role, msg.content, false);
  }
  setChatEnabled(true);
}

function deleteCurrentHistory() {
  if (!currentRecordId) return alert('当前没有选中的历史记录');
  const records = getRecords().filter(r => r.id !== currentRecordId);
  saveRecords(records);
  clearCurrentView();
}

function exportMarkdown() {
  if (chatHistory.length < 2) return alert('当前没有可导出的研判内容');
  const records = getRecords();
  const rec = records.find(r => r.id === currentRecordId);
  const cleanTitle = (rec ? (rec.displayTitle || rec.symbol) : currentDisplayTitle).replace(/\s+/g, '_');
  const title = rec ? `${cleanTitle}_四维复盘_${rec.latestDate.replace(/[: ]/g, '-')}` : `${cleanTitle}_四维复盘`;
  let md = `# ${title}\n\n`;
  for (let i = 1; i < chatHistory.length; i++) {
    const m = chatHistory[i];
    const cleanText = m.content.replace('===PRO_DETAIL===', '\n\n---\n### 📊 专业四维与逐日深度拆解\n');
    md += m.role === 'user' ? `## 🧑‍💻 追问\n${cleanText}\n\n---\n\n` : `## 🤖 研判结论\n${cleanText}\n\n---\n\n`;
  }
  const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${title}.md`;
  a.click();
}

function appendMessage(role, rawText, autoScroll = true, footerNote = "") {
  const stream = document.getElementById('chat-stream');
  const div = document.createElement('div');
  div.className = role === 'user' ? 'msg-box msg-user' : 'msg-box msg-ai';

  if (role === 'user') {
    div.innerHTML = `<div class="msg-role" style="margin-bottom:4px;">🧑‍💻 你的追问</div><div class="msg-body">${renderCompactMarkdown(rawText)}</div>`;
  } else {
    const parts = rawText.split('===PRO_DETAIL===');
    const simplePart = parts[0] ? parts[0].trim() : rawText;
    const proPart = parts.length > 1 ? parts.slice(1).join('\n').trim() : '';

    proPanelCounter += 1;
    const panelId = `pro-panel-${proPanelCounter}`;
    const toggleBtnHtml = proPart
      ? `<button class="pro-toggle-btn" onclick="toggleProPanel('${panelId}', this)">📊 点开查看专业四维+逐日分析</button>`
      : '';
    const proPanelHtml = proPart
      ? `<div id="${panelId}" class="pro-panel"><div class="pro-panel-title">🔬 专业四维量化与逐日/逐K线深度拆解</div><div class="msg-body">${renderCompactMarkdown(proPart)}</div></div>`
      : '';
    const noteHtml = footerNote ? `<div style="font-size:0.76rem;color:#64748b;margin-top:6px;">${footerNote}</div>` : '';

    div.innerHTML = `
      <div class="msg-header">
        <span class="msg-role">🤖 大白话实战研判 · ${currentDisplayTitle || currentSymbol}</span>
        ${toggleBtnHtml}
      </div>
      <div class="msg-body">${renderCompactMarkdown(simplePart)}</div>
      ${proPanelHtml}
      ${noteHtml}
    `;
  }

  stream.appendChild(div);
  if (autoScroll) {
    window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
  }
}

function clearCurrentView() {
  stopTimer();
  chatHistory = [];
  currentSymbol = "";
  currentDisplayTitle = "";
  currentRecordId = null;
  document.getElementById('chat-stream').innerHTML = '';
  document.getElementById('status-bar').style.display = 'none';
  document.getElementById('history-select').value = '';
  setChatEnabled(false);
}

async function startAnalysis() {
  const symbol = document.getElementById('symbol').value.trim();
  const tfVal = document.getElementById('timeframe').value;
  const [freq, daysStr] = tfVal.split(':');
  const days = parseInt(daysStr);
  const question = document.getElementById('question').value.trim();
  const code = document.getElementById('code').value.trim();
  const btn = document.getElementById('btn');
  const statusBar = document.getElementById('status-bar');
  const metaText = document.getElementById('meta-text');
  const stream = document.getElementById('chat-stream');

  if (!symbol) return alert('请输入股票代码');
  if (code) localStorage.setItem('wyckoff_code', code);

  btn.disabled = true;
  btn.innerText = '研判中...';
  stream.innerHTML = '';
  chatHistory = [];
  currentRecordId = null;
  currentSymbol = symbol;
  currentDisplayTitle = symbol;
  currentFreq = freq;
  setChatEnabled(false);
  statusBar.style.display = 'none';
  startTimer(false);

  try {
    const resp = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol, days, freq, question, code })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || '请求失败');

    stopTimer();
    currentSymbol = data.symbol;
    currentDisplayTitle = data.display_title || data.symbol;
    currentFreq = data.freq;
    statusBar.style.display = 'flex';
    metaText.innerText = `标的：${currentDisplayTitle} ｜ ${data.data_source} ｜ 最新：${data.latest_date} (收 ${data.latest_close}) ｜ ${data.elapsed_sec}s`;
    chatHistory = [
      { role: 'user', content: data.init_prompt },
      { role: 'assistant', content: data.analysis }
    ];
    upsertCurrentRecord(data.symbol, currentDisplayTitle, data.freq, days, data.data_source, data.latest_date, data.latest_close, chatHistory);
    appendMessage('assistant', data.analysis);
    setChatEnabled(true);
    document.getElementById('followup-input').focus();
  } catch (e) {
    stopTimer();
    statusBar.style.display = 'flex';
    metaText.innerText = '分析出错';
    stream.innerHTML = `<div class="msg-box msg-ai"><p style="color:#f87171;">错误详情：${e.message}</p></div>`;
  } finally {
    btn.disabled = false;
    btn.innerText = '开始四维研判';
  }
}

async function sendFollowup() {
  const input = document.getElementById('followup-input');
  const sendBtn = document.getElementById('send-btn');
  const code = document.getElementById('code').value.trim();
  const text = input.value.trim();

  if (!text || chatHistory.length === 0 || !currentSymbol) return;

  input.value = '';
  input.disabled = true;
  sendBtn.disabled = true;
  startTimer(true);

  appendMessage('user', text);
  chatHistory.push({ role: 'user', content: text });

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol: currentSymbol, freq: currentFreq, code, messages: chatHistory })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || '追问失败');

    stopTimer();
    chatHistory.push({ role: 'assistant', content: data.reply });
    
    const records = getRecords();
    const existing = records.find(r => r.id === currentRecordId);
    if (existing) {
      upsertCurrentRecord(existing.symbol, existing.displayTitle || currentDisplayTitle, existing.freq, existing.days, existing.dataSource, existing.latestDate, existing.latestClose, chatHistory);
    }

    appendMessage('assistant', data.reply, true, `本轮同步最新实时K线推演耗时 ${data.elapsed_sec}s`);
  } catch (e) {
    stopTimer();
    chatHistory.pop();
    appendMessage('assistant', `<span style="color:#f87171;">追问出错：${e.message}</span>`);
  } finally {
    input.disabled = false;
    sendBtn.disabled = false;
    sendBtn.innerText = '同步追问';
    input.focus();
  }
}
</script>
</body>
</html>"""