import os
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor
import requests
from requests.adapters import HTTPAdapter
import pandas as pd
import numpy as np
import baostock as bs
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional, Generator
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="A股研判终端", version="7.6.3")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN", "")
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "") or ZHIPU_API_KEY
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/chat/completions")
LLM_MODEL = os.getenv("LLM_MODEL", "glm-4-flash")
ACCESS_CODE = os.getenv("ACCESS_CODE", "")

HTTP_SESSION = requests.Session()
_adapter = HTTPAdapter(pool_connections=20, pool_maxsize=20, max_retries=1)
HTTP_SESSION.mount("http://", _adapter)
HTTP_SESSION.mount("https://", _adapter)

TDX_PRICE_LOCK: Dict[tuple, Dict[str, float]] = {}

HIST_DAY_CACHE: Dict[tuple, tuple] = {}
RT_QUOTE_CACHE: Dict[str, tuple] = {}
BASE_DF_CACHE: Dict[tuple, tuple] = {}
MARKET_CACHE: Dict[tuple, tuple] = {}
NAME_CACHE: Dict[str, str] = {}
INDEX_BENCHMARK_CACHE: Dict[str, tuple] = {}
FUND_FLOW_CACHE: Dict[str, tuple] = {}
BS_LOCK = threading.Lock()
FETCH_POOL = ThreadPoolExecutor(max_workers=12)

BJ_TZ = timezone(timedelta(hours=8))

def get_beijing_now() -> datetime:
    return datetime.now(BJ_TZ)

def is_cn_trading_time(now: Optional[datetime] = None) -> bool:
    dt = now or get_beijing_now()
    if dt.weekday() >= 5:
        return False
    hm = dt.hour * 100 + dt.minute
    return 915 <= hm <= 1510

def get_dynamic_cache_ttl() -> int:
    return 10 if is_cn_trading_time() else 600

@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {
        "status": "ok",
        "version": "7.6.3",
        "model": LLM_MODEL,
        "trading_time": is_cn_trading_time()
    }

def normalize_code(symbol: str):
    code = symbol.strip().upper().split(".")[0]
    if code.startswith(("60", "68")):
        return f"{code}.SH", f"sh.{code}", f"sh{code}"
    elif code.startswith(("00", "30")):
        return f"{code}.SZ", f"sz.{code}", f"sz{code}"
    elif code.startswith(("8", "4", "92")):
        return f"{code}.BJ", f"bj.{code}", f"bj{code}"
    raise ValueError(f"无法识别的A股代码格式: {symbol}")

def lock_tdx_prices(df: pd.DataFrame, ts_code: str) -> pd.DataFrame:
    if df.empty or not TDX_PRICE_LOCK:
        return df
    df = df.copy()
    for (code, tdate), overrides in TDX_PRICE_LOCK.items():
        if code == ts_code:
            mask = df["trade_date"].astype(str) == str(tdate)
            if mask.any():
                for col, val in overrides.items():
                    if col in df.columns:
                        df.loc[mask, col] = float(val)
    return df

def fetch_index_benchmark() -> Dict[str, Any]:
    now_ts = time.time()
    if "sh000001" in INDEX_BENCHMARK_CACHE:
        c_ts, c_data = INDEX_BENCHMARK_CACHE["sh000001"]
        if now_ts - c_ts < 60.0:
            return c_data

    try:
        end_dt = get_beijing_now()
        start_dt = end_dt - timedelta(days=50)
        url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
        params = {
            "param": f"sh000001,day,{start_dt.strftime('%Y-%m-%d')},{end_dt.strftime('%Y-%m-%d')},40,qfq"
        }
        resp = HTTP_SESSION.get(url, params=params, timeout=2.5).json()
        klines = ((resp.get("data") or {}).get("sh000001") or {}).get("day") or []
        if len(klines) >= 21:
            closes = [float(k[2]) for k in klines]
            c_now, c_1, c_5, c_20 = closes[-1], closes[-2], closes[-6], closes[-21]
            pct_1d = round((c_now - c_1) / c_1 * 100.0, 2)
            pct_5d = round((c_now - c_5) / c_5 * 100.0, 2)
            pct_20d = round((c_now - c_20) / c_20 * 100.0, 2)
            res = {
                "ok": True,
                "index_close": round(c_now, 2),
                "pct_1d": pct_1d,
                "pct_5d": pct_5d,
                "pct_20d": pct_20d,
                "desc": f"上证指数{round(c_now, 2)}点(当日{pct_1d:+.2f}%, 5日{pct_5d:+.2f}%, 20日{pct_20d:+.2f}%)"
            }
            INDEX_BENCHMARK_CACHE["sh000001"] = (now_ts, res)
            return res
    except Exception:
        pass
    return {"ok": False, "pct_1d": 0.0, "pct_5d": 0.0, "pct_20d": 0.0, "desc": "上证指数参照暂缺"}

def _build_ff_result(rows: List[Dict[str, Any]], source_name: str) -> Dict[str, Any]:
    recent_5 = rows[-5:]
    recent_10 = rows[-10:]
    recent_20 = rows[-20:]
    sum_5 = round(sum(x["net_yi"] for x in recent_5), 2)
    sum_10 = round(sum(x["net_yi"] for x in recent_10), 2)
    sum_20 = round(sum(x["net_yi"] for x in recent_20), 2)
    total_net_1 = round(rows[-1].get("total_net_yi", rows[-1]["net_yi"]), 2)
    total_net_5 = round(sum(x.get("total_net_yi", x["net_yi"]) for x in recent_5), 2)
    latest_d = rows[-1]
    def _fmt(v): return f"{v:+.2f}亿"
    return {
        "ok": True,
        "source": source_name,
        "latest_date": latest_d["date"],
        "latest_yi": round(latest_d["net_yi"], 2),
        "latest_pct": round(latest_d.get("pct", 0.0), 2),
        "sum_5": sum_5,
        "sum_10": sum_10,
        "sum_20": sum_20,
        "total_net_1": total_net_1,
        "total_net_5": total_net_5,
        "summary_line": f"主力(r0+r1) 当日:{_fmt(latest_d['net_yi'])} ｜ 5日:{_fmt(sum_5)} ｜ 10日:{_fmt(sum_10)} ｜ 20日:{_fmt(sum_20)} ｜ 全口径总净额(当日/5日):{_fmt(total_net_1)}/{_fmt(total_net_5)}",
        "prompt_block": f"主力资金净流入({source_name}): 当日{_fmt(latest_d['net_yi'])}({latest_d.get('pct',0.0):+.2f}%), 近5日{_fmt(sum_5)}, 近10日{_fmt(sum_10)}, 近20日{_fmt(sum_20)} | 全口径净额当日{_fmt(total_net_1)}/5日{_fmt(total_net_5)}"
    }

def compute_local_money_flow(df: pd.DataFrame) -> Dict[str, Any]:
    """本地确定性量价资金流：MFI(14) + CLV(资金流乘数法)估算净流入"""
    if len(df) < 20:
        return {"ok": False, "error": "K线样本不足20根", "summary_line": "本地量价资金流样本不足", "prompt_block": ""}

    sub = df.tail(35).copy().reset_index(drop=True)
    tp = (sub["high"] + sub["low"] + sub["close"]) / 3.0
    raw_mf = tp * sub["vol"]
    tp_diff = tp.diff().fillna(0.0)
    pos_mf = np.where(tp_diff > 0, raw_mf, 0.0)
    neg_mf = np.where(tp_diff < 0, raw_mf, 0.0)
    pos_sum = pd.Series(pos_mf).rolling(14).sum()
    neg_sum = pd.Series(neg_mf).rolling(14).sum().replace(0, np.nan)
    mfi_series = 100.0 - (100.0 / (1.0 + pos_sum / neg_sum))
    mfi_14 = round(float(mfi_series.iloc[-1]), 1) if pd.notna(mfi_series.iloc[-1]) else 50.0
    mfi_prev = round(float(mfi_series.iloc[-6]), 1) if len(mfi_series) >= 6 and pd.notna(mfi_series.iloc[-6]) else mfi_14

    if mfi_14 >= 80:
        mfi_tag = "超买过热(防兑现)"
    elif mfi_14 >= 50:
        mfi_tag = "资金偏强(多头控盘)"
    elif mfi_14 <= 20:
        mfi_tag = "超卖冰点(盯反抽)"
    else:
        mfi_tag = "资金偏弱(空头占优)"

    # CLV 资金流乘数法: ((C-L)-(H-C))/(H-L) * 成交额 (转换为亿元)
    hl_range = (sub["high"] - sub["low"]).replace(0, np.nan)
    clv = ((sub["close"] - sub["low"]) - (sub["high"] - sub["close"])) / hl_range
    clv = clv.fillna(0.0).clip(-1.0, 1.0)
    est_net_yi = (clv * sub["amount"]) / 1e8

    d1 = round(float(est_net_yi.iloc[-1]), 2)
    s5 = round(float(est_net_yi.tail(5).sum()), 2)
    s10 = round(float(est_net_yi.tail(10).sum()), 2)
    s20 = round(float(est_net_yi.tail(20).sum()), 2)

    def _fmt(v): return f"{v:+.2f}亿"
    return {
        "ok": True,
        "latest_date": str(sub.iloc[-1]["trade_date"]),
        "mfi_14": mfi_14,
        "mfi_prev": mfi_prev,
        "mfi_tag": mfi_tag,
        "latest_yi": d1,
        "sum_5": s5,
        "sum_10": s10,
        "sum_20": s20,
        "summary_line": f"MFI(14):{mfi_14}({mfi_tag}) ｜ 估算净流入 当日:{_fmt(d1)} ｜ 5日:{_fmt(s5)} ｜ 10日:{_fmt(s10)} ｜ 20日:{_fmt(s20)}",
        "prompt_block": f"本地量价资金流(100%确定性): MFI(14)={mfi_14}(5日前{mfi_prev}, {mfi_tag}), CLV估算净流入 当日{_fmt(d1)} / 5日{_fmt(s5)} / 10日{_fmt(s10)} / 20日{_fmt(s20)}"
    }

def fetch_fund_flow(ts_code: str) -> Dict[str, Any]:
    """拉取主力资金净流入：新浪财经MoneyFlow(r0_net+r1_net对齐超大+大单) -> Tushare moneyflow兜底"""
    now_ts = time.time()
    if ts_code in FUND_FLOW_CACHE:
        c_ts, c_data = FUND_FLOW_CACHE[ts_code]
        if now_ts - c_ts < 60.0 and c_data.get("ok"):
            return c_data

    code_num, suffix = ts_code.split(".")
    sina_symbol = f"{suffix.lower()}{code_num}"
    errors: List[str] = []

    # 源 1：新浪财经历史资金流向接口（修正口径：主力 = r0_net特大单 + r1_net大单）
    try:
        url = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_lscjfb"
        params = {
            "page": "1",
            "num": "25",
            "sort": "opendate",
            "asc": "0",
            "daima": sina_symbol
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://vip.stock.finance.sina.com.cn/moneyflow/"
        }
        resp = HTTP_SESSION.get(url, params=params, headers=headers, timeout=6.0)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")
        data_list = resp.json()
        if isinstance(data_list, list) and data_list:
            rows = []
            for item in data_list:
                dt_str = str(item.get("opendate") or "").strip()
                if not dt_str:
                    continue
                r0_net = float(item.get("r0_net") or 0.0)       # 特大单净额（元）
                r1_net = float(item.get("r1_net") or 0.0)       # 大单净额（元）
                net_total = float(item.get("netamount") or 0.0) # 全口径净额（元）
                chg_ratio = float(item.get("changeratio") or 0.0) * 100.0
                rows.append({
                    "date": dt_str,
                    "net_yi": (r0_net + r1_net) / 1e8,
                    "total_net_yi": net_total / 1e8,
                    "pct": chg_ratio
                })
            if rows:
                rows.sort(key=lambda x: x["date"])
                res = _build_ff_result(rows, "新浪财经 r0特大+r1大单")
                FUND_FLOW_CACHE[ts_code] = (now_ts, res)
                return res
            else:
                errors.append("新浪财经: 字段解析为空")
        else:
            errors.append("新浪财经: 返回空列表")
    except Exception as e:
        msg = f"新浪财经: {type(e).__name__}({str(e)[:80]})"
        errors.append(msg)
        print(f"[FUND_FLOW_ERR] {ts_code} {msg}", flush=True)

    # 源 2：Tushare moneyflow 兜底（若配置了 TUSHARE_TOKEN 且有积分）
    if TUSHARE_TOKEN:
        try:
            end_dt = get_beijing_now()
            start_dt = end_dt - timedelta(days=45)
            resp = HTTP_SESSION.post(
                "http://api.tushare.pro",
                json={
                    "api_name": "moneyflow",
                    "token": TUSHARE_TOKEN,
                    "params": {
                        "ts_code": ts_code,
                        "start_date": start_dt.strftime("%Y%m%d"),
                        "end_date": end_dt.strftime("%Y%m%d"),
                    },
                    "fields": "trade_date,buy_elg_amount,sell_elg_amount,buy_lg_amount,sell_lg_amount,net_mf_amount"
                },
                timeout=6.0
            ).json()
            items = (resp.get("data") or {}).get("items") or []
            fields = (resp.get("data") or {}).get("fields") or []
            if items and fields:
                df_mf = pd.DataFrame(items, columns=fields).sort_values("trade_date")
                rows = []
                for _, r in df_mf.iterrows():
                    net_wan = (
                        float(r["buy_elg_amount"] or 0) - float(r["sell_elg_amount"] or 0) +
                        float(r["buy_lg_amount"] or 0) - float(r["sell_lg_amount"] or 0)
                    )
                    total_wan = float(r.get("net_mf_amount") or net_wan)
                    d_str = str(r["trade_date"])
                    d_fmt = f"{d_str[:4]}-{d_str[4:6]}-{d_str[6:]}" if len(d_str) == 8 else d_str
                    rows.append({
                        "date": d_fmt,
                        "net_yi": net_wan / 10000.0,
                        "total_net_yi": total_wan / 10000.0,
                        "pct": 0.0
                    })
                if rows:
                    res = _build_ff_result(rows, "Tushare主力(超大+大单)")
                    FUND_FLOW_CACHE[ts_code] = (now_ts, res)
                    return res
            else:
                msg = f"Tushare: {resp.get('msg') or '返回空数据'}"
                errors.append(msg)
                print(f"[FUND_FLOW_ERR] {ts_code} {msg}", flush=True)
        except Exception as e:
            msg = f"Tushare: {type(e).__name__}({str(e)[:80]})"
            errors.append(msg)
            print(f"[FUND_FLOW_ERR] {ts_code} {msg}", flush=True)

    err_summary = " ｜ ".join(errors) if errors else "未知原因"
    return {
        "ok": False,
        "error": err_summary,
        "summary_line": f"主力资金拉取失败：{err_summary}",
        "prompt_block": f"主力资金净流入: 暂不可用({err_summary})"
    }

def fetch_realtime_quote(ts_code: str, sina_code: str) -> Optional[Dict[str, Any]]:
    now_ts = time.time()
    if ts_code in RT_QUOTE_CACHE:
        c_ts, c_q = RT_QUOTE_CACHE[ts_code]
        if now_ts - c_ts < 3.0:
            return c_q

    result = None
    try:
        resp = HTTP_SESSION.get(f"http://qt.gtimg.cn/q={sina_code}", timeout=1.8)
        resp.encoding = "gbk"
        parts = resp.text.split("~")
        if len(parts) > 37 and parts[1].strip():
            name = parts[1].strip()
            NAME_CACHE[ts_code] = name
            close_p, prev_close, open_p = float(parts[3]), float(parts[4]), float(parts[5])
            vol_hand, high_p, low_p, amount_wan = float(parts[6]), float(parts[33]), float(parts[34]), float(parts[37])
            raw_time = parts[30].strip()
            trade_date = raw_time[:8] if len(raw_time) >= 8 else get_beijing_now().strftime("%Y%m%d")
            pct_chg = round((close_p - prev_close) / prev_close * 100, 2) if prev_close > 0 else 0.0
            if close_p > 0 and open_p > 0 and vol_hand > 0:
                result = {
                    "name": name, "trade_date": trade_date,
                    "open": round(open_p, 4), "high": round(high_p, 4),
                    "low": round(low_p, 4), "close": round(close_p, 4),
                    "vol": vol_hand * 100.0, "amount": amount_wan * 10000.0,
                    "pct_chg": pct_chg, "rt_source": "腾讯实时"
                }
    except Exception:
        pass

    if result is None:
        try:
            headers = {"Referer": "https://finance.sina.com.cn"}
            resp = HTTP_SESSION.get(f"http://hq.sinajs.cn/list={sina_code}", headers=headers, timeout=1.8)
            resp.encoding = "gbk"
            if '="' in resp.text:
                body = resp.text.split('="')[1].split('"')[0]
                parts = body.split(",")
                if len(parts) > 30 and parts[0].strip():
                    name = parts[0].strip()
                    NAME_CACHE[ts_code] = name
                    open_p, prev_close, close_p = float(parts[1]), float(parts[2]), float(parts[3])
                    high_p, low_p, vol_shares, amount_yuan = float(parts[4]), float(parts[5]), float(parts[8]), float(parts[9])
                    trade_date = parts[30].strip().replace("-", "")
                    pct_chg = round((close_p - prev_close) / prev_close * 100, 2) if prev_close > 0 else 0.0
                    if close_p > 0 and open_p > 0 and vol_shares > 0:
                        result = {
                            "name": name, "trade_date": trade_date,
                            "open": round(open_p, 4), "high": round(high_p, 4),
                            "low": round(low_p, 4), "close": round(close_p, 4),
                            "vol": vol_shares, "amount": amount_yuan,
                            "pct_chg": pct_chg, "rt_source": "新浪实时"
                        }
        except Exception:
            pass

    if result is not None:
        RT_QUOTE_CACHE[ts_code] = (now_ts, result)
    return result

def fetch_from_tencent_qfq(ts_code: str, sina_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    s_fmt = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}"
    e_fmt = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    params = {"param": f"{sina_code},day,{s_fmt},{e_fmt},2000,qfq"}
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"}
    resp = HTTP_SESSION.get(url, params=params, headers=headers, timeout=4.0).json()
    stock_node = (resp.get("data") or {}).get(sina_code) or {}
    qt_info = (stock_node.get("qt") or {}).get(sina_code)
    if isinstance(qt_info, list) and len(qt_info) > 1 and str(qt_info[1]).strip():
        NAME_CACHE[ts_code] = str(qt_info[1]).strip()
    klines = stock_node.get("qfqday") or stock_node.get("day") or []
    if not klines:
        raise RuntimeError("腾讯前复权日线返回为空")
    rows = []
    for item in klines:
        if len(item) >= 6:
            vol_hand = float(item[5])
            if vol_hand <= 0:
                continue
            close_p = float(item[2])
            rows.append({
                "trade_date": str(item[0]).replace("-", ""),
                "open": float(item[1]), "close": close_p,
                "high": float(item[3]), "low": float(item[4]),
                "vol": vol_hand * 100.0, "amount": round(vol_hand * 100.0 * close_p, 2)
            })
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("腾讯前复权日线解析为空")
    df = df.sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].round(4)
    df["pct_chg"] = (df["close"].pct_change().fillna(0.0) * 100.0).round(2)
    return df[["trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg"]]

def fetch_from_eastmoney_tdx(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    code_num, suffix = ts_code.split(".")
    secid = f"1.{code_num}" if suffix == "SH" else f"0.{code_num}"
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "secid": secid, "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101", "fqt": "1", "beg": start_date, "end": end_date, "lmt": "10000"
    }
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}
    resp = HTTP_SESSION.get(url, params=params, headers=headers, timeout=3.0).json()
    data_obj = resp.get("data") or {}
    klines = data_obj.get("klines") or []
    if not klines:
        raise RuntimeError("东方财富前复权日线返回为空")
    if data_obj.get("name"):
        NAME_CACHE[ts_code] = str(data_obj["name"]).strip()
    rows = []
    for item in klines:
        parts = item.split(",")
        if len(parts) >= 9:
            rows.append({
                "trade_date": parts[0].replace("-", ""),
                "open": float(parts[1]), "close": float(parts[2]),
                "high": float(parts[3]), "low": float(parts[4]),
                "vol": float(parts[5]) * 100.0, "amount": float(parts[6]),
                "pct_chg": float(parts[8])
            })
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("东方财富前复权日线解析为空")
    df = df[df["vol"] > 0].sort_values("trade_date").reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].round(4)
    df["pct_chg"] = df["pct_chg"].round(2)
    return df[["trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg"]]

def fetch_from_tushare(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    if not TUSHARE_TOKEN:
        raise ValueError("未配置 TUSHARE_TOKEN")
    url = "http://api.tushare.pro"
    resp = HTTP_SESSION.post(url, json={
        "api_name": "daily", "token": TUSHARE_TOKEN,
        "params": {"ts_code": ts_code, "start_date": start_date, "end_date": end_date},
        "fields": "trade_date,open,high,low,close,vol,amount,pct_chg"
    }, timeout=5).json()
    if resp.get("code") != 0 or not resp.get("data", {}).get("items"):
        raise RuntimeError(f"Tushare 返回异常: {resp.get('msg')}")
    df = pd.DataFrame(resp["data"]["items"], columns=resp["data"]["fields"])
    resp_adj = HTTP_SESSION.post(url, json={
        "api_name": "adj_factor", "token": TUSHARE_TOKEN,
        "params": {"ts_code": ts_code, "start_date": start_date, "end_date": end_date},
        "fields": "trade_date,adj_factor"
    }, timeout=5).json()
    if resp_adj.get("code") != 0 or not resp_adj.get("data", {}).get("items"):
        raise RuntimeError("Tushare 复权因子获取失败")
    df_adj = pd.DataFrame(resp_adj["data"]["items"], columns=resp_adj["data"]["fields"])
    df = pd.merge(df, df_adj, on="trade_date", how="inner").sort_values("trade_date").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "vol", "amount", "pct_chg", "adj_factor"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    latest_factor = float(df["adj_factor"].iloc[-1])
    ratio = df["adj_factor"] / latest_factor
    for col in ["open", "high", "low", "close"]:
        df[col] = (df[col] * ratio).round(4)
    df["pct_chg"] = df["pct_chg"].round(2)
    df["vol"] = df["vol"] * 100.0
    return df[["trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg"]]

def fetch_from_baostock(bs_code: str, start_date: str, end_date: str, freq: str = "d") -> pd.DataFrame:
    s_fmt = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}"
    e_fmt = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"
    with BS_LOCK:
        lg = bs.login()
        if lg.error_code != '0':
            raise RuntimeError(f"Baostock 登录失败: {lg.error_msg}")
        try:
            fields = "date,open,high,low,close,volume,amount,pctChg" if freq == "d" else "date,time,open,high,low,close,volume,amount"
            rs = bs.query_history_k_data_plus(bs_code, fields, start_date=s_fmt, end_date=e_fmt, frequency=freq, adjustflag="2")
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
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col].round(4)
            return df
        finally:
            bs.logout()

def find_zigzag_pivots(df: pd.DataFrame, zigzag_pct: float) -> List[Dict[str, Any]]:
    highs = df["high"].values
    lows = df["low"].values
    dates = df["trade_date"].astype(str).values
    obvs = df["obv"].values
    n = len(df)
    if n < 5:
        return []
    pivots: List[Dict[str, Any]] = []
    trend = 0
    pivot_idx = 0
    pivot_price = highs[0]
    for i in range(1, n):
        h, l = highs[i], lows[i]
        if trend == 0:
            if (h - lows[0]) / lows[0] * 100.0 >= zigzag_pct:
                pivots.append({"type": "L", "idx": 0, "date": dates[0], "price": float(lows[0]), "obv": float(obvs[0])})
                trend, pivot_idx, pivot_price = 1, i, h
            elif (highs[0] - l) / highs[0] * 100.0 >= zigzag_pct:
                pivots.append({"type": "H", "idx": 0, "date": dates[0], "price": float(highs[0]), "obv": float(obvs[0])})
                trend, pivot_idx, pivot_price = -1, i, l
        elif trend == 1:
            if h >= pivot_price:
                pivot_idx, pivot_price = i, h
            elif (pivot_price - l) / pivot_price * 100.0 >= zigzag_pct:
                pivots.append({"type": "H", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
                trend, pivot_idx, pivot_price = -1, i, l
        elif trend == -1:
            if l <= pivot_price:
                pivot_idx, pivot_price = i, l
            elif (h - pivot_price) / pivot_price * 100.0 >= zigzag_pct:
                pivots.append({"type": "L", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
                trend, pivot_idx, pivot_price = 1, i, h
    if trend == 1:
        pivots.append({"type": "H_CUR", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
    elif trend == -1:
        pivots.append({"type": "L_CUR", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
    return pivots

# ============================================================
# 模块一：威科夫区间事件链与后续确认引擎
# ============================================================
def analyze_wyckoff_chain(df: pd.DataFrame, bars: int = 45) -> Dict[str, Any]:
    sub = df.tail(bars).reset_index(drop=True)
    n = len(sub)
    if n < 15:
        return {
            "score": 0, "phase": "样本不足", "tr_low": 0.0, "tr_high": 0.0,
            "events": [], "latest_status": "K线样本不足，暂无法构建区间事件链",
            "prompt_block": "【威科夫事件链】样本不足"
        }

    base_len = max(12, int(n * 0.65))
    tr_slice = sub.iloc[:base_len]
    tr_high = round(float(tr_slice["high"].quantile(0.95)), 2)
    tr_low = round(float(tr_slice["low"].quantile(0.05)), 2)
    tr_mid = round((tr_high + tr_low) / 2.0, 2)
    cur_close = round(float(sub.iloc[-1]["close"]), 2)

    events: List[Dict[str, Any]] = []
    for i in range(5, n):
        row = sub.iloc[i]
        d = str(row["trade_date"])
        c, o, h, l = float(row["close"]), float(row["open"]), float(row["high"]), float(row["low"])
        vr = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 1.0
        up_sh = float(row["upper_shadow"]) if pd.notna(row["upper_shadow"]) else 0.0
        lo_sh = float(row["lower_shadow"]) if pd.notna(row["lower_shadow"]) else 0.0
        pct = float(row["pct_chg"]) if pd.notna(row["pct_chg"]) else 0.0

        after_df = sub.iloc[i + 1: min(n, i + 5)]
        has_follow = len(after_df) >= 2
        after_closes = after_df["close"].values if len(after_df) > 0 else np.array([])

        if l < tr_low * 0.995 and c >= tr_low * 0.998 and (lo_sh >= 1.5 or c > o):
            if has_follow and np.all(after_closes >= tr_low * 0.995):
                conf, ev_score = "已确认(后续未破低点)", 18
            elif has_follow and np.any(after_closes < l):
                conf, ev_score = "失效(后续再破震仓低)", -15
            else:
                conf, ev_score = "待确认(观察后续2日是否守住下沿)", 6
            events.append({"date": d, "type": "Spring(震仓)", "detail": f"探低{l:.2f}收回{c:.2f}(下影{lo_sh:.1f}%, 量比{vr:.2f})", "confirm": conf, "score": ev_score, "idx": i})

        elif c > tr_high * 1.005 and pct >= 2.0 and vr >= 1.25:
            if has_follow and np.all(after_closes >= tr_high * 0.99):
                conf, ev_score = "已确认(回踩不破上沿)", 22
            elif has_follow and after_closes[-1] < tr_high * 0.985:
                conf, ev_score = "假突破(后续跌回区间内)", -16
            else:
                conf, ev_score = "待确认(看是否站稳上沿)", 10
            events.append({"date": d, "type": "SOS(强势突破)", "detail": f"放量+{pct:.1f}%收{c:.2f}(量比{vr:.2f})", "confirm": conf, "score": ev_score, "idx": i})

        elif h > tr_high * 1.002 and c < tr_high and (up_sh >= 1.8 or c < o) and vr >= 1.1:
            if has_follow and after_closes[-1] < tr_high * 0.97:
                conf, ev_score = "已确认(后续连续回落)", -20
            elif has_follow and after_closes[-1] > h:
                conf, ev_score = "失效(被强力反包创新高)", 12
            else:
                conf, ev_score = "待确认(警惕次日低走)", -10
            events.append({"date": d, "type": "UT(上冲回落)", "detail": f"冲高{h:.2f}回落{c:.2f}(上影{up_sh:.1f}%, 量比{vr:.2f})", "confirm": conf, "score": ev_score, "idx": i})

        elif c < tr_low * 0.99 and pct <= -2.0 and vr >= 1.15:
            if has_follow and np.all(after_closes <= tr_low * 1.005):
                conf, ev_score = "已确认(反抽无力)", -22
            elif has_follow and after_closes[-1] > tr_low * 1.01:
                conf, ev_score = "修复(快速拉回区间)", 8
            else:
                conf, ev_score = "待确认(观察反抽能否收复)", -12
            events.append({"date": d, "type": "SOW(弱势破位)", "detail": f"放量{pct:.1f}%收{c:.2f}(量比{vr:.2f})", "confirm": conf, "score": ev_score, "idx": i})

        elif i >= n - 12 and l <= tr_mid and c >= tr_low and vr <= 0.78 and pct > -1.0:
            events.append({"date": d, "type": "ST/LPS(缩量测试)", "detail": f"缩量回踩{c:.2f}(量比{vr:.2f})", "confirm": "良性洗盘信号" if c >= o else "观察放量阳线", "score": 8, "idx": i})

    chain = events[-4:]
    raw_score = sum(e["score"] for e in chain)
    if cur_close > tr_high:
        raw_score += 8
        phase = "区间上沿突破/Markup观察"
    elif cur_close < tr_low:
        raw_score -= 10
        phase = "区间下沿破位/Markdown警戒"
    elif cur_close >= tr_mid:
        phase = "交易区间上半部(偏强蓄势/派发博弈)"
    else:
        phase = "交易区间下半部(偏弱测试/吸筹博弈)"

    score = max(-30, min(30, raw_score))
    chain_str = " → ".join([f"{e['date']} {e['type']}[{e['confirm']}]" for e in chain]) if chain else "近45日未触发极端刺穿/突破事件，处于区间内常规换手"
    prompt_block = f"交易区间TR:[{tr_low:.2f} ~ {tr_high:.2f}元](中枢{tr_mid:.2f}元) ｜ 当前相位:{phase} ｜ 事件链:{chain_str} ｜ 威科夫证据分:{score:+d}"

    return {
        "score": score, "phase": phase, "tr_low": tr_low, "tr_high": tr_high,
        "tr_mid": tr_mid, "events": chain, "chain_str": chain_str, "prompt_block": prompt_block
    }

# ============================================================
# 模块二：道氏结构演变、突破状态与防守位引擎
# ============================================================
def analyze_dow_structure(df: pd.DataFrame, freq: str = "d") -> Dict[str, Any]:
    zz_pct = 9.0 if freq == "d" else 3.0
    sub = df.tail(360 if freq == "d" else 160).reset_index(drop=True)
    pivots = find_zigzag_pivots(sub, zigzag_pct=zz_pct)
    cur_close = round(float(sub.iloc[-1]["close"]), 2)
    prev_close = round(float(sub.iloc[-2]["close"]), 2) if len(sub) >= 2 else cur_close

    if len(pivots) < 4:
        return {
            "score": 0, "state": "样本较短/趋势酝酿", "evolution": "波段拐点不足",
            "breakout_status": "待观察", "defense_main": cur_close, "defense_sub": cur_close,
            "neck_high": cur_close, "vol_verify": "样本不足",
            "prompt_block": "【道氏结构】波段拐点较少，暂按均线与台阶线主导"
        }

    hs = [p for p in pivots if p["type"].startswith("H")]
    ls = [p for p in pivots if p["type"].startswith("L")]
    conf_hs = [p for p in pivots if p["type"] == "H"]
    conf_ls = [p for p in pivots if p["type"] == "L"]

    h_tags = []
    for i in range(1, min(len(hs), 4)):
        p1, p2 = hs[-len(hs) + i - 1], hs[-len(hs) + i]
        h_tags.append("HH" if p2["price"] > p1["price"] * 1.005 else ("LH" if p2["price"] < p1["price"] * 0.995 else "EH"))
    l_tags = []
    for i in range(1, min(len(ls), 4)):
        p1, p2 = ls[-len(ls) + i - 1], ls[-len(ls) + i]
        l_tags.append("HL" if p2["price"] > p1["price"] * 1.005 else ("LL" if p2["price"] < p1["price"] * 0.995 else "EL"))

    last_h_tag = h_tags[-1] if h_tags else "EH"
    last_l_tag = l_tags[-1] if l_tags else "EL"
    prev_h_tag = h_tags[-2] if len(h_tags) >= 2 else last_h_tag

    defense_main = round(conf_ls[-1]["price"], 2) if conf_ls else round(ls[-1]["price"], 2)
    defense_main_dt = conf_ls[-1]["date"] if conf_ls else ls[-1]["date"]
    defense_sub = round(conf_ls[-2]["price"], 2) if len(conf_ls) >= 2 else defense_main
    neck_high = round(conf_hs[-1]["price"], 2) if conf_hs else round(hs[-1]["price"], 2)
    neck_high_dt = conf_hs[-1]["date"] if conf_hs else hs[-1]["date"]

    if cur_close > neck_high * 1.005:
        if prev_close <= neck_high:
            breakout_status, bo_score = f"⚡刚突破前高颈线({neck_high}元)", 10
        else:
            breakout_status, bo_score = f"✅站稳前高颈线({neck_high}元上方)", 12
    elif cur_close < defense_main * 0.995:
        breakout_status, bo_score = f"❌跌破核心防守低点({defense_main}元)", -18
    else:
        breakout_status, bo_score = f"⏳运行于防守({defense_main}元)~颈线({neck_high}元)箱体内", 0

    if cur_close < defense_main:
        state, evolution, base_score = "多头破位/空头主导", f"序列演变({''.join(h_tags[-2:])}/{''.join(l_tags[-2:])}) → 已击穿最近有效波谷", -12
    elif last_h_tag == "HH" and last_l_tag == "HL":
        if prev_h_tag == "HH":
            state, evolution, base_score = "标准多头延续(HH+HL)", "连续抬高序列 → 多头结构完整", 16
        else:
            state, evolution, base_score = "由震荡/偏空转多确认", f"高点由{prev_h_tag}转HH且低点抬高HL", 12
    elif last_h_tag == "LH" and last_l_tag == "LL":
        state, evolution, base_score = "标准空头延续(LH+LL)", "连续下移序列 → 空头结构压制", -16
    elif last_h_tag == "LH" and last_l_tag == "HL":
        state, evolution, base_score = "收敛蓄势/方向抉择(LH+HL)", "波动率收窄，等待放量突破颈线或跌破下沿", 0
    else:
        state, evolution, base_score = "宽幅震荡过渡", f"峰谷交错({'/'.join(h_tags[-2:])} · {'/'.join(l_tags[-2:])})", 0

    segs = []
    for i in range(len(pivots) - 1):
        ps, pe = pivots[i], pivots[i + 1]
        if pe["price"] > ps["price"]:
            segs.append(float(sub.iloc[ps["idx"]:pe["idx"] + 1]["vol"].mean()))
    if len(segs) >= 2 and segs[-2] > 0:
        v_chg = round((segs[-1] - segs[-2]) / segs[-2] * 100.0, 1)
        if v_chg >= 10:
            vol_verify, v_score = f"✅量随势增({v_chg:+.1f}%)", 6
        elif v_chg <= -15:
            vol_verify, v_score = f"⚠️量能衰减({v_chg:+.1f}%)", -6
        else:
            vol_verify, v_score = f"量能持平({v_chg:+.1f}%)", 0
    else:
        vol_verify, v_score = "上升段量能样本不足", 0

    score = max(-30, min(30, base_score + bo_score + v_score))
    prompt_block = (
        f"结构状态:{state} ｜ 演变:{evolution} ｜ 突破状态:{breakout_status} ｜ "
        f"主防守位:{defense_main}元({defense_main_dt})/次防守位:{defense_sub}元 ｜ 颈线:{neck_high}元({neck_high_dt}) ｜ "
        f"量能验证:{vol_verify} ｜ 道氏证据分:{score:+d}"
    )

    return {
        "score": score, "state": state, "evolution": evolution, "breakout_status": breakout_status,
        "defense_main": defense_main, "defense_main_dt": defense_main_dt, "defense_sub": defense_sub,
        "neck_high": neck_high, "neck_high_dt": neck_high_dt, "vol_verify": vol_verify,
        "pivots": pivots, "prompt_block": prompt_block
    }

# ============================================================
# 模块三：波浪候选比较、比例约束与排除规则引擎
# ============================================================
def analyze_elliott_candidates(df: pd.DataFrame, freq: str = "d") -> Dict[str, Any]:
    zz_pct = 10.0 if freq == "d" else 3.5
    sub = df.tail(360 if freq == "d" else 160).reset_index(drop=True)
    pivots = find_zigzag_pivots(sub, zigzag_pct=zz_pct)

    if len(pivots) < 5:
        return {
            "score": 0, "best_name": "样本不足/非标准波段", "best_conf": 0,
            "candidates": [], "fib_notes": "样本不足",
            "prompt_block": "【波浪候选】波段样本不足，排除机械数浪"
        }

    segs = []
    for i in range(len(pivots) - 1):
        ps, pe = pivots[i], pivots[i + 1]
        bars = max(1, pe["idx"] - ps["idx"])
        avg_v = round(float(sub.iloc[ps["idx"]:pe["idx"] + 1]["vol"].mean()) / 10000.0, 2)
        chg = round((pe["price"] - ps["price"]) / ps["price"] * 100.0, 2)
        segs.append({
            "dir": "升" if pe["price"] >= ps["price"] else "跌",
            "sp": round(ps["price"], 2), "ep": round(pe["price"], 2),
            "chg": chg, "diff": round(abs(pe["price"] - ps["price"]), 2),
            "bars": bars, "avg_v": avg_v
        })

    recent = segs[-5:]
    candidates = []

    if len(recent) == 5 and recent[0]["dir"] == "升" and recent[2]["dir"] == "升" and recent[4]["dir"] == "升":
        w1, w2, w3, w4, w5 = recent
        fails = []
        r2 = round(w2["diff"] / w1["diff"] * 100, 1) if w1["diff"] > 0 else 999
        if w2["ep"] <= w1["sp"]: fails.append("违反铁律1:浪2跌破浪1起点")
        if w3["diff"] < min(w1["diff"], w5["diff"]): fails.append("违反铁律2:浪3为最短推动浪")
        if w4["ep"] < w1["ep"]: fails.append("违反铁律3:浪4重叠浪1高点(排除标准推动，降级为楔形/震荡)")
        vol_fade = w5["avg_v"] < w3["avg_v"] * 0.85
        conf = max(10, 82 - len(fails) * 28 - (10 if vol_fade else 0))
        note = f"浪2回撤{r2}%；浪3/浪1={round(w3['diff']/max(0.01,w1['diff']),2)}x" + ("；⚠️浪5量能低于浪3" if vol_fade else "")
        candidates.append({
            "name": "候选A: 5浪推动末端" if not fails else "候选A: 非标准5浪(已触排除)",
            "status": "优先参考" if not fails else "降级/排除",
            "conf": conf, "rule_check": note,
            "exclude_reason": "；".join(fails) if fails else "通过三大铁律基础校验",
            "bias_score": 4 if (not fails and not vol_fade) else -6
        })

    if len(recent) >= 4:
        s1, s2, s3, s4 = recent[-4:]
        if s1["dir"] == "升" and s2["dir"] == "跌" and s3["dir"] == "升" and s4["dir"] == "跌":
            fails = []
            r2 = round(s2["diff"] / s1["diff"] * 100, 1) if s1["diff"] > 0 else 999
            r4 = round(s4["diff"] / s3["diff"] * 100, 1) if s3["diff"] > 0 else 999
            if s2["ep"] <= s1["sp"]: fails.append("浪2破浪1起点")
            if s4["ep"] < s1["ep"]: fails.append("浪4破浪1高点(非标准4浪)")
            if r4 > 61.8: fails.append(f"回撤过深({r4}%>61.8%)")
            conf = max(15, 85 - len(fails) * 25)
            candidates.append({
                "name": "候选B: 4浪回调蓄势/切入5浪起点",
                "status": "优先参考" if not fails else "降级/排除",
                "conf": conf, "rule_check": f"浪2回撤{r2}%；当前回撤浪3的{r4}%",
                "exclude_reason": "；".join(fails) if fails else "守住1浪高点与0.618黄金分割",
                "bias_score": 12 if not fails else -4
            })
        elif s2["dir"] == "升" and s3["dir"] == "跌" and s4["dir"] == "升":
            r2 = round(s3["diff"] / s2["diff"] * 100, 1) if s2["diff"] > 0 else 999
            is_bo = s4["ep"] > s2["ep"]
            candidates.append({
                "name": "候选B: 3浪主升推进" if is_bo else "候选B: B浪反抽(未过前高)",
                "status": "优先参考" if is_bo else "次要候选",
                "conf": 80 if is_bo else 55,
                "rule_check": f"前浪回撤{r2}%；{'已突破' if is_bo else '暂未突破'}前高{s2['ep']}元",
                "exclude_reason": "无铁律冲突" if is_bo else "未过前高暂不排除B浪反抽陷阱",
                "bias_score": 18 if is_bo else -2
            })

    last_up = next((s for s in reversed(recent) if s["dir"] == "升"), recent[-1])
    fib_382 = round(last_up["ep"] - last_up["diff"] * 0.382, 2)
    fib_500 = round(last_up["ep"] - last_up["diff"] * 0.500, 2)
    fib_618 = round(last_up["ep"] - last_up["diff"] * 0.618, 2)
    fib_ext = round(last_up["ep"] + last_up["diff"] * 0.382, 2)
    fib_notes = f"0.382={fib_382} / 0.500={fib_500} / 0.618={fib_618} / 扩展={fib_ext}"

    candidates.append({
        "name": "候选C: 复合调整/箱体震荡浪",
        "status": "备选对照", "conf": 50 if len(candidates) == 0 else 45,
        "rule_check": f"以最近升浪({last_up['sp']}→{last_up['ep']})做斐波那契约束",
        "exclude_reason": "仅当放量有效突破前高且量价齐升时排除", "bias_score": 0
    })

    candidates.sort(key=lambda x: x["conf"], reverse=True)
    best = candidates[0]
    score = max(-20, min(20, best["bias_score"]))
    cand_str = " ｜ ".join([f"{c['name']}({c['conf']}%, {c['status']}, 校验:{c['rule_check']}, 排除:{c['exclude_reason']})" for c in candidates[:3]])
    prompt_block = f"首选:{best['name']}({best['conf']}%) ｜ 候选对照:{cand_str} ｜ 斐波那契:{fib_notes} ｜ 波浪证据分:{score:+d}"

    return {
        "score": score, "best_name": best["name"], "best_conf": best["conf"],
        "candidates": candidates[:3], "fib_notes": fib_notes,
        "fib_382": fib_382, "fib_500": fib_500, "fib_618": fib_618, "prompt_block": prompt_block
    }

# ============================================================
# 模块四：OBV 摆动级背离、量能趋势与价格结构联合验证
# ============================================================
def analyze_obv_joint(df: pd.DataFrame, dow_pivots: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(df) < 25:
        return {"score": 0, "verdict": "样本不足", "swing_div": "无", "vol_trend": "平", "prompt_block": "【OBV】样本不足"}

    cur_obv = float(df.iloc[-1]["obv"])
    obv_ma10 = float(df.iloc[-1]["obv_ma10"])
    obv_ma10_prev = float(df.iloc[-6]["obv_ma10"]) if pd.notna(df.iloc[-6]["obv_ma10"]) else obv_ma10
    obv_slope = "向上" if obv_ma10 > obv_ma10_prev * 1.002 else ("向下" if obv_ma10 < obv_ma10_prev * 0.998 else "走平")

    hs = [p for p in dow_pivots if p["type"].startswith("H")]
    ls = [p for p in dow_pivots if p["type"].startswith("L")]
    swing_div, div_score = "摆动级未见显著背离", 0

    if len(hs) >= 2:
        h1, h2 = hs[-2], hs[-1]
        if h2["price"] > h1["price"] * 1.01 and h2["obv"] < h1["obv"]:
            swing_div, div_score = f"⚠️摆动级顶背离(高点{h1['price']:.2f}→{h2['price']:.2f}抬高，但OBV由{h1['obv']:.0f}降至{h2['obv']:.0f})", -16
        elif h2["price"] > h1["price"] * 1.01 and h2["obv"] > h1["obv"]:
            swing_div, div_score = "✅摆动级量价同步新高(高点与OBV双升)", 12

    if div_score == 0 and len(ls) >= 2:
        l1, l2 = ls[-2], ls[-1]
        if l2["price"] < l1["price"] * 0.99 and l2["obv"] > l1["obv"]:
            swing_div, div_score = f"🔥摆动级底背离(低点{l1['price']:.2f}→{l2['price']:.2f}下移，但OBV由{l1['obv']:.0f}抬高至{l2['obv']:.0f})", 14
        elif l2["price"] < l1["price"] * 0.99 and l2["obv"] < l1["obv"]:
            swing_div, div_score = "❌摆动级价跌量潮新低(空头资金共振)", -12

    ma5_v = float(df["vol"].tail(5).mean())
    ma20_v = float(df["vol"].tail(20).mean())
    vol_trend = "放量推进" if ma5_v > ma20_v * 1.15 else ("缩量整理" if ma5_v < ma20_v * 0.85 else "量能平稳")
    above_obv_ma = cur_obv >= obv_ma10

    trend_score = (6 if above_obv_ma else -6) + (4 if obv_slope == "向上" else (-4 if obv_slope == "向下" else 0))
    score = max(-25, min(25, div_score + trend_score))
    verdict = "OBV资金共振偏多" if score >= 10 else ("OBV顶背离/资金流出预警" if score <= -10 else "OBV多空拉锯/中性")
    prompt_block = f"联合结论:{verdict} ｜ {swing_div} ｜ OBV均线趋势:{obv_slope}({'站上10日OBV' if above_obv_ma else '跌破10日OBV'}) ｜ 5/20均量结构:{vol_trend} ｜ OBV证据分:{score:+d}"

    return {"score": score, "verdict": verdict, "swing_div": swing_div, "obv_slope": obv_slope, "above_obv_ma": above_obv_ma, "vol_trend": vol_trend, "prompt_block": prompt_block}

# ============================================================
# 模块五：综合证据强度评分、冲突惩罚与多空情景引擎
# ============================================================
def compute_synthesis_engine(wyckoff, dow, wave, obv, core_obs, pct_info) -> Dict[str, Any]:
    raw_sum = wyckoff["score"] + dow["score"] + wave["score"] + obv["score"]
    pos_score = (8 if core_obs["above_niuxiong"] else -8) + (6 if core_obs["juece_info"]["is_above"] else -6)
    gross_score = raw_sum + pos_score

    conflicts, penalty = [], 0
    if dow["score"] >= 8 and obv["score"] <= -10:
        conflicts.append({"reason": "道氏多头结构 vs OBV摆动顶背离/资金流出（防虚拉诱多）", "penalty": -18}); penalty += 18
    if dow["score"] <= -8 and obv["score"] >= 10:
        conflicts.append({"reason": "道氏偏空破位 vs OBV底背离/资金暗吸（左侧博弈分歧）", "penalty": -12}); penalty += 12
    if wave["score"] >= 8 and wyckoff["score"] <= -10:
        conflicts.append({"reason": "波浪候选偏多 vs 威科夫区间出现UT/SOW确认偏空", "penalty": -15}); penalty += 15
    if core_obs["above_niuxiong"] and not core_obs["juece_info"]["is_above"]:
        conflicts.append({"reason": "站上牛熊线但受制于顶格量决策线下方（套牢盘压制）", "penalty": -8}); penalty += 8

    net_score = max(-100, gross_score - penalty) if gross_score > 0 else (min(100, gross_score + penalty) if gross_score < 0 else 0)
    if net_score >= 30: bias_label = "🟢 多头共振占优（右侧进攻/逢回踩低吸）"
    elif net_score >= 10: bias_label = "🟡 温和偏多（控仓试错，等放量确认）"
    elif net_score <= -30: bias_label = "🔴 空头压制占优（严控风险/逢反抽减仓）"
    elif net_score <= -10: bias_label = "🟠 偏弱防守（多看少动，等企稳信号）"
    else: bias_label = "⚪ 多空分歧/高冲突（观望为主，等方向突破）"

    ns_p, nr_p, jc_p, def_p = pct_info["nearest_support"]["price"], pct_info["nearest_resistance"]["price"], core_obs["juece_info"]["juece_price"], dow["defense_main"]
    inval_price = min(def_p, ns_p) if core_obs["cur_close"] >= def_p else ns_p
    bull_scenario = f"放量(≥5均量)收盘站稳 {max(nr_p, jc_p):.2f}元（或突破道氏颈线 {dow['neck_high']:.2f}元），且 OBV 保持 10日均线上方，确认多头主升延续。"
    bear_scenario = f"反弹无量受阻于 {nr_p:.2f}元，或收盘有效跌破核心防守位 {def_p:.2f}元 / 下方台阶 {ns_p:.2f}元，确认多头结构破坏、转入防守。"
    invalidation = f"若收盘价有效跌破 {inval_price:.2f}元（且次日不能迅速收复），当前偏多假设即告失效，无条件止损。"

    return {
        "gross_score": gross_score, "penalty": penalty, "net_score": net_score,
        "pos_score": pos_score, "bias_label": bias_label, "conflicts": conflicts,
        "bull_scenario": bull_scenario, "bear_scenario": bear_scenario,
        "invalidation": invalidation, "inval_price": inval_price
    }

def find_tdx_troughbars_low(df: pd.DataFrame, zigzag_pct: float = 45.0) -> Optional[Dict[str, Any]]:
    lows = df["low"].astype(np.float32).values
    dates = df["trade_date"].astype(str).values
    n = len(df)
    if n < 2: return None
    pct_thresh = float(zigzag_pct) - 1e-3
    troughs, state, cand_min_idx, cand_min_val, cand_max_idx, cand_max_val = [], 0, 0, float(lows[0]), 0, float(lows[0])
    ext_idx, ext_val = 0, float(lows[0])
    for i in range(1, n):
        v = float(lows[i])
        if state == 0:
            if v <= cand_min_val: cand_min_val, cand_min_idx = v, i
            if v >= cand_max_val: cand_max_val, cand_max_idx = v, i
            if (v - cand_min_val) / max(1e-6, cand_min_val) * 100.0 >= pct_thresh and cand_min_idx < i:
                troughs.append({"idx": cand_min_idx, "price": round(float(df["low"].iloc[cand_min_idx]), 2), "date": dates[cand_min_idx], "bars_ago": (n - 1) - cand_min_idx, "confirmed": True})
                state, ext_idx, ext_val = 1, i, v
            elif (cand_max_val - v) / max(1e-6, cand_max_val) * 100.0 >= pct_thresh and cand_max_idx < i:
                state, ext_idx, ext_val = -1, i, v
        elif state == 1:
            if v >= ext_val: ext_val, ext_idx = v, i
            elif (ext_val - v) / max(1e-6, ext_val) * 100.0 >= pct_thresh: state, ext_val, ext_idx = -1, v, i
        elif state == -1:
            if v <= ext_val: ext_val, ext_idx = v, i
            elif (v - ext_val) / max(1e-6, ext_val) * 100.0 >= pct_thresh:
                troughs.append({"idx": ext_idx, "price": round(float(df["low"].iloc[ext_idx]), 2), "date": dates[ext_idx], "bars_ago": (n - 1) - ext_idx, "confirmed": True})
                state, ext_val, ext_idx = 1, v, i
    if state == -1: troughs.append({"idx": ext_idx, "price": round(float(df["low"].iloc[ext_idx]), 2), "date": dates[ext_idx], "bars_ago": (n - 1) - ext_idx, "confirmed": False})
    elif state == 0: troughs.append({"idx": cand_min_idx, "price": round(float(df["low"].iloc[cand_min_idx]), 2), "date": dates[cand_min_idx], "bars_ago": (n - 1) - cand_min_idx, "confirmed": False})
    return troughs[-1] if troughs else None

PCT_LEVEL_SPECS = [
    (1.000, "0%(波谷低价基准)"), (1.035, "+3.5%(03％首道突破)"), (1.160, "+16%(16％台阶)"),
    (1.250, "+25%(25％台阶)"), (1.340, "+34%(34％台阶)"), (1.500, "+50%(50％半倍台阶)"),
    (1.670, "+67%(67％台阶)"), (1.870, "+87%(87％台阶)"), (2.116, "+111.6%(公式翻倍线)"),
    (2.280, "+128%(128％台阶)"), (3.280, "+228%(228％台阶)"), (3.470, "+247%(247％台阶)"),
    (4.230, "+323%(323％台阶)"), (5.570, "+457%(457％台阶)"), (6.890, "+589%(589％台阶)"),
    (7.360, "+636%(636％台阶)"), (8.720, "+772%(772％台阶)"), (9.230, "+823%(823％台阶)"),
    (10.350, "+935%(935％台阶)")
]

def fmt_diff_pct(latest_close: float, target_price: float) -> str:
    if target_price <= 0: return "0.00%"
    diff = (latest_close - target_price) / target_price * 100.0
    sign = "+" if diff > 0 else ""
    return f"{'高于支撑' if diff >= 0 else '距压力差'}{sign}{diff:.2f}%"

def compute_pct_levels(df: pd.DataFrame, anchor_input: str = "", trough_pct: float = 45.0) -> Dict[str, Any]:
    lows, highs, closes = df["low"].values, df["high"].values, df["close"].values
    dates = df["trade_date"].astype(str).values
    n = len(df)
    latest_close = round(float(closes[-1]), 2)

    trough_res = find_tdx_troughbars_low(df, zigzag_pct=trough_pct)
    if trough_res is not None:
        base_low, base_date, bars_ago = trough_res["price"], trough_res["date"], trough_res["bars_ago"]
    else:
        tb_idx = int(np.argmin(lows))
        base_low, base_date, bars_ago = round(float(lows[tb_idx]), 2), dates[tb_idx], (n - 1) - tb_idx
    anchor_mode = "波谷低价"

    clean_anchor = anchor_input.strip().replace("-", "").replace("/", "")
    if clean_anchor:
        if len(clean_anchor) == 8 and clean_anchor.isdigit():
            matched = [i for i, d in enumerate(dates) if d.replace("-", "")[:8] >= clean_anchor]
            if matched:
                idx = matched[0]
                base_low, base_date, bars_ago = round(float(lows[idx]), 2), dates[idx], (n - 1) - idx
                anchor_mode = f"波谷低价(指定{clean_anchor})"
        else:
            try:
                val = float(anchor_input.strip())
                if val > 0:
                    base_low, base_date, bars_ago = round(val, 2), "手动前复权价", -1
                    anchor_mode = f"波谷低价(手动{base_low}元)"
            except ValueError:
                pass

    cur_gain_pct = round((latest_close - base_low) / base_low * 100.0, 2)
    mid_step = round(base_low - (base_low * 0.876), 4)
    double_target = round(base_low + mid_step * 9.0, 2)
    levels = []
    for m, lbl in PCT_LEVEL_SPECS:
        p = double_target if abs(m - 2.116) < 1e-6 else round(base_low * m, 2)
        levels.append({"mult": m, "label": lbl, "price": p, "role": "下方支撑" if p <= latest_close else "上方压力", "diff_desc": fmt_diff_pct(latest_close, p)})
    below = [lv for lv in levels if lv["price"] <= latest_close]
    above = [lv for lv in levels if lv["price"] > latest_close]
    ns = below[-1] if below else levels[0]
    nr = above[0] if above else levels[-1]

    ui_banner = f"📐 [波谷低价·前复权] {base_low}元 ({base_date} · +{cur_gain_pct}%) ｜ 下方支撑 {ns['price']}元 ｜ 上方压力 {nr['price']}元"
    prompt_block = f"波谷低价基准:{base_low}元({base_date}, +{cur_gain_pct}%) ｜ 紧邻支撑:{ns['price']}元({ns['diff_desc']}) ｜ 紧邻压力:{nr['price']}元({nr['diff_desc']})"
    return {
        "base_low": base_low, "base_date": base_date, "anchor_mode": anchor_mode,
        "cur_gain_pct": cur_gain_pct, "mid_step": mid_step, "double_target": double_target,
        "nearest_support": ns, "nearest_resistance": nr,
        "support_nearby": below[-3:] if below else [], "resistance_nearby": above[:3] if above else [],
        "ui_banner": ui_banner, "prompt_block": prompt_block
    }

def compute_ma_trend_score(df: pd.DataFrame) -> pd.DataFrame:
    total = pd.Series(0, index=df.index, dtype="int64")
    for p, w in [(5, 10), (10, 10), (20, 10), (60, 20), (120, 20), (250, 30)]:
        df[f"ma{p}"] = df["close"].rolling(p).mean().round(2)
        df[f"cc_{p}"] = np.where((df[f"ma{p}"] > df[f"ma{p}"].shift(1)).fillna(False), w, 0)
        total = total + df[f"cc_{p}"]
    df["ma_score"] = total
    return df

def compute_niuxiong_line(df: pd.DataFrame) -> pd.DataFrame:
    ahc1 = df["close"] * df["vol"]
    terms = [(ahc1.ewm(span=p, adjust=False).mean() / df["vol"].ewm(span=p, adjust=False).mean().replace(0, np.nan)) for p in (23, 54, 108, 316)]
    df["niuxiong"] = (1.06 * (sum(terms) / 4.0).ewm(span=34, adjust=False).mean()).round(2)
    return df

def compute_juece_line(df: pd.DataFrame, window: int = 120) -> Dict[str, Any]:
    sub = df.tail(window).reset_index(drop=True)
    max_vol = float(sub["vol"].max())
    matched = sub.index[sub["vol"] == max_vol].tolist()
    peak_pos = matched[-1] if matched else len(sub) - 1
    peak_row = sub.iloc[peak_pos]
    juece_price = round(float(peak_row["close"]), 2)
    cur_close = round(float(df.iloc[-1]["close"]), 2)
    diff_pct = round((cur_close - juece_price) / juece_price * 100.0, 2) if juece_price > 0 else 0.0
    is_above = cur_close >= juece_price
    return {
        "juece_price": juece_price, "peak_date": str(peak_row["trade_date"]),
        "peak_vol_wan": round(max_vol / 10000.0, 2), "is_above": is_above,
        "diff_pct": diff_pct, "diff_str": f"{'+' if diff_pct > 0 else ''}{diff_pct}%",
        "signal_str": f"{'✅站稳线上' if is_above else '❌位于线下'}({'+' if diff_pct > 0 else ''}{diff_pct}%)"
    }

def build_unified_core_observation(df: pd.DataFrame) -> Dict[str, Any]:
    latest = df.iloc[-1]
    cur_close = round(float(latest["close"]), 2)
    cur_vol = float(latest["vol"]) if pd.notna(latest["vol"]) else 0.0
    ma5_vol = float(latest["vol_ma5"]) if pd.notna(latest["vol_ma5"]) else 0.0
    ma89_vol = float(latest["vol_ma89"]) if pd.notna(latest["vol_ma89"]) else 0.0
    ratio_5 = round(cur_vol / ma5_vol, 2) if ma5_vol > 0 else None
    ratio_89 = round(cur_vol / ma89_vol, 2) if ma89_vol > 0 else None
    today_score = int(latest["ma_score"])
    five_days_ago_score = int(df.iloc[-5]["ma_score"]) if len(df) >= 5 else today_score
    nx_price = float(latest["niuxiong"]) if pd.notna(latest["niuxiong"]) else 0.0
    nx_diff_pct = round((cur_close - nx_price) / nx_price * 100.0, 2) if nx_price > 0 else 0.0
    above_nx = cur_close >= nx_price
    nx_pos_label = f"{'线上走牛' if above_nx else '线下偏熊'}({'+' if nx_diff_pct > 0 else ''}{nx_diff_pct}%)"
    jc_info = compute_juece_line(df, 120)

    ui_core_banner = (
        f"🐂🐻 牛熊线:{nx_price}元({nx_pos_label}) ｜ "
        f"🧭 决策线:{jc_info['juece_price']}元({'站上' if jc_info['is_above'] else '线下'}) ｜ "
        f"🎯 评分:{today_score}分(5日前{five_days_ago_score}) ｜ "
        f"📊 5量比:{ratio_5}x · 89量比:{ratio_89}x"
    )
    prompt_text = f"牛熊线:{nx_price}元({nx_pos_label}) ｜ 决策线:{jc_info['juece_price']}元({jc_info['signal_str']}) ｜ 均线评分:{today_score}/{five_days_ago_score} ｜ 5均量比:{ratio_5}x, 89均量比:{ratio_89}x"
    return {
        "cur_close": cur_close, "ratio_5": ratio_5, "ratio_89": ratio_89,
        "today_score": today_score, "five_days_ago_score": five_days_ago_score,
        "niuxiong_price": nx_price, "above_niuxiong": above_nx, "niuxiong_pos_label": nx_pos_label,
        "juece_info": jc_info, "ui_core_banner": ui_core_banner, "prompt_text": prompt_text
    }

def render_modular_evidence_html(wyckoff, dow, wave, obv, syn, pct_info, core_obs, fund_flow, local_mf) -> str:
    ev_items = "".join([
        f"<div class='ev-row'><b>{e['date']} {e['type']}</b> · {e['detail']} → <span class='ev-conf'>{e['confirm']}</span></div>"
        for e in wyckoff.get("events", [])
    ]) or "<div class='ev-row' style='color:#94a3b8;'>近45日未出现极端刺穿/突破事件，属常规区间换手。</div>"

    cand_items = "".join([
        f"<div class='ev-row'><b>{c['name']}</b> ({c['conf']}% · {c['status']}) ｜ {c['rule_check']} ｜ <span style='color:#fbbf44;'>校验/排除：{c['exclude_reason']}</span></div>"
        for c in wave.get("candidates", [])
    ])

    conflict_html = "".join([
        f"<div class='conf-row'>⚠️ {c['reason']} <b>({-c['penalty']}分惩罚)</b></div>"
        for c in syn["conflicts"]
    ]) if syn["conflicts"] else "<div style='color:#34d399;font-size:0.82rem;'>✅ 当前各维度方向基本一致，未触发显著冲突扣分。</div>"

    def _ff_col(v): return "#f87171" if v > 0 else ("#34d399" if v < 0 else "#cbd5e1")
    if fund_flow.get("ok"):
        ff_html = f"""
        <div class="py-quant-card" style="border-color:#0ea5e9;">
          <div class="py-quant-title" style="color:#38bdf8;">💰 口径①：{fund_flow.get('source','新浪财经')}（截止 {fund_flow['latest_date']} · 全口径总净额 当日 {fund_flow['total_net_1']:+.2f}亿 / 5日 {fund_flow['total_net_5']:+.2f}亿）</div>
          <div class="ff-grid">
            <div class="ff-box"><div class="ff-lbl">当日主力 ({fund_flow['latest_pct']:+.2f}%)</div><b style="color:{_ff_col(fund_flow['latest_yi'])};">{fund_flow['latest_yi']:+.2f}亿</b></div>
            <div class="ff-box"><div class="ff-lbl">近 5 日累计</div><b style="color:{_ff_col(fund_flow['sum_5'])};">{fund_flow['sum_5']:+.2f}亿</b></div>
            <div class="ff-box"><div class="ff-lbl">近 10 日累计</div><b style="color:{_ff_col(fund_flow['sum_10'])};">{fund_flow['sum_10']:+.2f}亿</b></div>
            <div class="ff-box"><div class="ff-lbl">近 20 日累计</div><b style="color:{_ff_col(fund_flow['sum_20'])};">{fund_flow['sum_20']:+.2f}亿</b></div>
          </div>
        </div>
        """
    else:
        ff_err = fund_flow.get("error") or fund_flow.get("summary_line") or "暂不可用"
        ff_html = f"""
        <div class="py-quant-card" style="border-color:#64748b;">
          <div class="py-quant-title" style="color:#94a3b8;">💰 口径①：新浪财经主力资金（暂未获取到）</div>
          <div style="font-size:0.8rem;color:#fca5a5;">原因：{ff_err}</div>
        </div>
        """

    if local_mf.get("ok"):
        mf_col = "#f87171" if local_mf["mfi_14"] >= 50 else "#34d399"
        lmf_html = f"""
        <div class="py-quant-card" style="border-color:#10b981;">
          <div class="py-quant-title" style="color:#34d399;">🧮 口径②：本地量价资金流（MFI14 + CLV估算净流入 · 截止 {local_mf['latest_date']} · 100%确定性）</div>
          <div class="ff-grid" style="grid-template-columns: repeat(5, 1fr);">
            <div class="ff-box"><div class="ff-lbl">MFI(14) {local_mf['mfi_tag']}</div><b style="color:{mf_col};">{local_mf['mfi_14']} <small style="color:#94a3b8;font-weight:normal;">(5日前{local_mf['mfi_prev']})</small></b></div>
            <div class="ff-box"><div class="ff-lbl">当日估算</div><b style="color:{_ff_col(local_mf['latest_yi'])};">{local_mf['latest_yi']:+.2f}亿</b></div>
            <div class="ff-box"><div class="ff-lbl">近 5 日估算</div><b style="color:{_ff_col(local_mf['sum_5'])};">{local_mf['sum_5']:+.2f}亿</b></div>
            <div class="ff-box"><div class="ff-lbl">近 10 日估算</div><b style="color:{_ff_col(local_mf['sum_10'])};">{local_mf['sum_10']:+.2f}亿</b></div>
            <div class="ff-box"><div class="ff-lbl">近 20 日估算</div><b style="color:{_ff_col(local_mf['sum_20'])};">{local_mf['sum_20']:+.2f}亿</b></div>
          </div>
        </div>
        """
    else:
        lmf_html = ""

    cur_close = core_obs["cur_close"]
    ns, nr = pct_info["nearest_support"], pct_info["nearest_resistance"]
    lvl_rows = []
    for lv in reversed(pct_info.get("resistance_nearby", [])):
        lvl_rows.append(f"<tr><td><span class='q-badge q-res'>上方压力</span></td><td>{lv['label']}</td><td class='q-num q-red'>{lv['price']:.2f}</td><td>{lv['diff_desc']}</td></tr>")
    lvl_rows.append(f"<tr class='q-cur-row'><td><span class='q-badge q-cur'>现价</span></td><td>波谷低价 {pct_info['base_low']:.2f} ({pct_info['base_date']})</td><td class='q-num'>{cur_close:.2f}</td><td>+{pct_info['cur_gain_pct']}%</td></tr>")
    for lv in reversed(pct_info.get("support_nearby", [])):
        lvl_rows.append(f"<tr><td><span class='q-badge q-sup'>下方支撑</span></td><td>{lv['label']}</td><td class='q-num q-green'>{lv['price']:.2f}</td><td>{lv['diff_desc']}</td></tr>")

    return f"""
    <div class="syn-card">
      <div class="syn-head">
        <span>⚖️ 综合证据强度评分 & 冲突惩罚看板</span>
        <span class="syn-score">净分 <b>{syn['net_score']:+d}</b> / 100（毛分 {syn['gross_score']:+d} · 冲突扣 -{syn['penalty']}）</span>
      </div>
      <div class="syn-bias">{syn['bias_label']}</div>
      <div class="syn-conf-box">
        <div style="font-size:0.8rem;color:#fca5a5;font-weight:bold;margin-bottom:3px;">冲突检测与扣分原因：</div>
        {conflict_html}
      </div>
      <div class="scen-grid">
        <div class="scen-box scen-bull"><b>📈 多头触发情景：</b>{syn['bull_scenario']}</div>
        <div class="scen-box scen-bear"><b>📉 空头走弱情景：</b>{syn['bear_scenario']}</div>
      </div>
      <div class="inval-bar">🛑 <b>明确失效条件：</b>{syn['invalidation']}</div>
    </div>

    {ff_html}
    {lmf_html}

    <div class="mod-grid">
      <div class="mod-card">
        <div class="mod-title"><span>📦 威科夫区间事件链</span><span class="mod-s">分 {wyckoff['score']:+d}</span></div>
        <div class="mod-sub">TR区间: <b>{wyckoff['tr_low']:.2f} ~ {wyckoff['tr_high']:.2f}元</b> ｜ 相位: {wyckoff['phase']}</div>
        {ev_items}
      </div>
      <div class="mod-card">
        <div class="mod-title"><span>🌊 道氏结构演变与防守</span><span class="mod-s">分 {dow['score']:+d}</span></div>
        <div class="mod-sub">状态: <b>{dow['state']}</b> ｜ {dow['vol_verify']}</div>
        <div class="ev-row"><b>突破状态：</b>{dow['breakout_status']}</div>
        <div class="ev-row"><b>演变逻辑：</b>{dow['evolution']}</div>
        <div class="ev-row"><b>防守红线：</b>主防守 <b>{dow['defense_main']:.2f}元</b> / 次防守 {dow['defense_sub']:.2f}元 / 颈线 {dow['neck_high']:.2f}元</div>
      </div>
      <div class="mod-card">
        <div class="mod-title"><span>📐 波浪候选比较与排除</span><span class="mod-s">分 {wave['score']:+d}</span></div>
        <div class="mod-sub">斐波那契约束: {wave['fib_notes']}</div>
        {cand_items}
      </div>
      <div class="mod-card">
        <div class="mod-title"><span>💡 OBV 摆动级联合验证</span><span class="mod-s">分 {obv['score']:+d}</span></div>
        <div class="mod-sub">结论: <b>{obv['verdict']}</b> ｜ 量能趋势: {obv['vol_trend']}</div>
        <div class="ev-row"><b>摆动背离：</b>{obv['swing_div']}</div>
        <div class="ev-row"><b>均线关系：</b>OBV均线{obv['obv_slope']}（{'站上' if obv['above_obv_ma'] else '跌破'}10日OBV）</div>
      </div>
    </div>

    <div class="py-quant-card">
      <div class="py-quant-title">📍 关键台阶线位（{pct_info['anchor_mode']} · 紧邻支撑 {ns['price']:.2f} / 压力 {nr['price']:.2f}）</div>
      <table class="q-table">
        <thead><tr><th>方向</th><th>百分比台阶</th><th>前复权价</th><th>与现价差值</th></tr></thead>
        <tbody>{''.join(lvl_rows)}</tbody>
      </table>
    </div>
    """

FREQ_LABELS = {"d": "日线", "15": "15分钟线", "30": "30分钟线", "60": "60分钟线"}

def _get_or_build_base_df(ts_code: str, bs_code: str, sina_code: str, freq: str) -> tuple:
    base_key = (ts_code, freq, "v763")
    now_ts = time.time()
    ttl = get_dynamic_cache_ttl()
    if base_key in BASE_DF_CACHE:
        cached_ts, cached_df, cached_source, cached_rt = BASE_DF_CACHE[base_key]
        if now_ts - cached_ts < ttl:
            return cached_df, cached_source + " · 缓存", cached_rt

    end_dt = get_beijing_now()
    today_str = end_dt.strftime("%Y%m%d")
    trading_now = is_cn_trading_time(end_dt)
    is_rt = False

    if freq == "d":
        s_str = "20210101"
        hist_key = (ts_code, today_str)
        rt_future = FETCH_POOL.submit(fetch_realtime_quote, ts_code, sina_code) if trading_now else None
        hist_df, source = None, ""
        if hist_key in HIST_DAY_CACHE:
            hist_df, source = HIST_DAY_CACHE[hist_key]
        else:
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
                HIST_DAY_CACHE[hist_key] = (settled if not settled.empty else hist_df.copy(), source)
                hist_df = settled if not settled.empty else hist_df.copy()
            else:
                HIST_DAY_CACHE[hist_key] = (hist_df.copy(), source)

        df = hist_df.copy()
        if rt_future is not None:
            rt_q = rt_future.result()
            if rt_q and not df.empty and str(rt_q["trade_date"]) > str(df.iloc[-1]["trade_date"]):
                df = pd.concat([df, pd.DataFrame([{k: rt_q[k] for k in ["trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg"]}])], ignore_index=True)
                source = f"{source}+{rt_q['rt_source']}"
                is_rt = True
    else:
        s_str = (end_dt - timedelta(days=90)).strftime("%Y%m%d")
        df = fetch_from_baostock(bs_code, s_str, today_str, freq=freq)
        source = f"Baostock({FREQ_LABELS[freq]})"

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
    BASE_DF_CACHE[base_key] = (now_ts, df, source, is_rt)
    return df, source, is_rt

@app.get("/api/wyckoff_data")
def get_wyckoff_data(symbol: str, days: int = 120, freq: str = "d", anchor: str = ""):
    ts_code, bs_code, sina_code = normalize_code(symbol)
    if freq not in FREQ_LABELS:
        raise HTTPException(status_code=400, detail="不支持的周期类型")
    cache_key = (ts_code, days, freq, anchor.strip(), "v763")
    now_ts = time.time()
    if cache_key in MARKET_CACHE and now_ts - MARKET_CACHE[cache_key][0] < get_dynamic_cache_ttl():
        return MARKET_CACHE[cache_key][1]

    idx_future = FETCH_POOL.submit(fetch_index_benchmark) if freq == "d" else None
    ff_future = FETCH_POOL.submit(fetch_fund_flow, ts_code) if freq == "d" else None

    df, source, is_rt = _get_or_build_base_df(ts_code, bs_code, sina_code, freq)
    name = NAME_CACHE.get(ts_code, "")
    display_title = f"{ts_code} {name}".strip()

    core_obs = build_unified_core_observation(df)
    pct_info = compute_pct_levels(df, anchor_input=anchor.strip(), trough_pct=45.0 if freq == "d" else 12.0)
    wyckoff = analyze_wyckoff_chain(df, bars=45)
    dow = analyze_dow_structure(df, freq=freq)
    wave = analyze_elliott_candidates(df, freq=freq)
    obv = analyze_obv_joint(df, dow.get("pivots", []))
    syn = compute_synthesis_engine(wyckoff, dow, wave, obv, core_obs, pct_info)
    local_mf = compute_local_money_flow(df)
    idx_bench = idx_future.result() if idx_future else {"ok": False, "desc": "分钟级无大盘对照"}
    fund_flow = ff_future.result() if ff_future else {"ok": False, "error": "分钟级无资金流向统计", "summary_line": "分钟级无资金流向统计", "prompt_block": ""}

    quant_tables_html = render_modular_evidence_html(wyckoff, dow, wave, obv, syn, pct_info, core_obs, fund_flow, local_mf)
    latest_bar = {k: (None if pd.isna(v) else v) for k, v in df.iloc[-1].to_dict().items()}
    enhanced_banner = f"{core_obs['ui_core_banner']} ｜ ⚖️ 净证据分:{syn['net_score']:+d}"

    res = {
        "symbol": ts_code, "name": name, "display_title": display_title,
        "freq": freq, "freq_label": FREQ_LABELS[freq], "data_source": source,
        "is_realtime_patched": is_rt, "latest_bar": latest_bar,
        "pct_info": pct_info, "core_obs": {**core_obs, "ui_core_banner": enhanced_banner},
        "wyckoff": wyckoff, "dow": dow, "wave": wave, "obv": obv, "syn": syn,
        "idx_bench": idx_bench, "fund_flow": fund_flow, "local_mf": local_mf,
        "quant_tables_html": quant_tables_html
    }
    MARKET_CACHE[cache_key] = (now_ts, res)
    return res

def call_llm(messages: List[Dict[str, str]], max_tokens: int = 750) -> str:
    if not LLM_API_KEY:
        raise HTTPException(status_code=500, detail="未配置 LLM_API_KEY / ZHIPU_API_KEY")
    resp = HTTP_SESSION.post(LLM_BASE_URL, headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
                             json={"model": LLM_MODEL, "messages": messages, "temperature": 0.15, "max_tokens": max_tokens}, timeout=35)
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"大模型 API 调用失败: {resp.text}")
    return resp.json()["choices"][0]["message"]["content"]

def stream_llm(messages: List[Dict[str, str]], max_tokens: int = 750) -> Generator[str, None, None]:
    if not LLM_API_KEY:
        raise HTTPException(status_code=500, detail="未配置 LLM_API_KEY / ZHIPU_API_KEY")
    with HTTP_SESSION.post(LLM_BASE_URL, headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
                           json={"model": LLM_MODEL, "messages": messages, "temperature": 0.15, "max_tokens": max_tokens, "stream": True},
                           timeout=35, stream=True) as resp:
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"流式调用失败: {resp.text}")
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.strip().startswith("data:"):
                continue
            ds = raw_line.strip()[5:].strip()
            if ds == "[DONE]":
                break
            try:
                delta = json.loads(ds)["choices"][0].get("delta", {}).get("content", "")
                if delta:
                    yield delta
            except Exception:
                continue

CONCISE_SYNTHESIS_PROMPT = """【精炼实战解读规范（320–450字，拒绝堆砌数据）】
页面下方已由 Python 精确渲染《综合证据强度评分、冲突惩罚、双口径资金流(新浪r0+r1主力 vs 本地MFI14+CLV估算)、四维模块证据卡、多空情景与台阶线位》，你**绝对不要**画表格、**不要**逐条复述已知数字。
请直接用实战操盘手口吻输出 3 点精炼点评：
1. **核心矛盾与裁决**：一针见血指出当前最大的共振点或冲突点（对比新浪主力资金、本地MFI14/CLV估算与OBV是否一致，为什么净证据分是这个值）。
2. **关键攻防与仓位建议**：结合当前盈亏比与大盘强弱，明确给出【空仓等待 / 轻仓试探 / 回踩低吸 / 逢高减仓】建议及分批节奏。
3. **盯盘执行锚点**：只写最核心的 1 个右侧确认价、1 个低吸参考价和 1 个绝对失效止损价（严格遵守：低于现价才是支撑，高于现价才是压力）。"""

class AnalyzeReq(BaseModel):
    symbol: str
    days: int = 120
    freq: str = "d"
    anchor: str = ""
    question: str = ""
    code: str = ""

def _build_ctx(req: AnalyzeReq) -> tuple:
    data = get_wyckoff_data(req.symbol, req.days, req.freq, req.anchor)
    lb, syn = data["latest_bar"], data["syn"]
    init_prompt = f"""标的：**{data['display_title']}**（前复权 {lb['trade_date']} 收 **{lb['close']}元**, {lb['pct_chg']}%）
综合评分：净分 {syn['net_score']:+d}（毛分 {syn['gross_score']:+d}，冲突惩罚 -{syn['penalty']}）｜ {syn['bias_label']}
大盘对照：{data['idx_bench'].get('desc', '')}
【主力资金-口径①】{data['fund_flow'].get('prompt_block', '')}
【量价资金-口径②】{data['local_mf'].get('prompt_block', '')}
【威科夫事件链】{data['wyckoff']['prompt_block']}
【道氏结构演变】{data['dow']['prompt_block']}
【波浪候选与排除】{data['wave']['prompt_block']}
【OBV联合验证】{data['obv']['prompt_block']}
【台阶线与指标】{data['pct_info']['prompt_block']} ｜ {data['core_obs']['prompt_text']}
【冲突原因】{'；'.join([c['reason'] for c in syn['conflicts']]) if syn['conflicts'] else '无显著冲突'}
【多空情景】多:{syn['bull_scenario']} ｜ 空:{syn['bear_scenario']} ｜ 失效:{syn['invalidation']}
用户关注：{req.question or '请给出精炼冲突裁决与买卖执行要点'}

{CONCISE_SYNTHESIS_PROMPT}"""
    msgs = [
        {"role": "system", "content": "你是A股实战派量化操盘手。页面已渲染全部模块化证据卡与关键位，你只输出320-450字精炼实战裁决，不画表格、不重复抄数字。"},
        {"role": "user", "content": init_prompt}
    ]
    return data, init_prompt, msgs

@app.post("/api/analyze_stream")
def analyze_stock_stream(req: AnalyzeReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    data, init_prompt, msgs = _build_ctx(req)
    lb = data["latest_bar"]
    def gen():
        yield f"data: {json.dumps({'type':'meta','symbol':data['symbol'],'display_title':data['display_title'],'freq':req.freq,'data_source':data['data_source'],'latest_date':str(lb['trade_date']),'latest_close':lb['close'],'pct_banner':data['pct_info']['ui_banner'],'core_banner':data['core_obs']['ui_core_banner'],'quant_tables_html':data['quant_tables_html'],'init_prompt':init_prompt,'data_elapsed_sec':round(time.time()-t0,2)}, ensure_ascii=False)}\n\n"
        full = []
        try:
            for tok in stream_llm(msgs, max_tokens=750):
                full.append(tok)
                yield f"data: {json.dumps({'type':'delta','content':tok}, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type':'error','detail':str(e)}, ensure_ascii=False)}\n\n"
            return
        yield f"data: {json.dumps({'type':'done','analysis':''.join(full),'elapsed_sec':round(time.time()-t0,1)}, ensure_ascii=False)}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.post("/api/analyze")
def analyze_stock(req: AnalyzeReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    data, init_prompt, msgs = _build_ctx(req)
    lb = data["latest_bar"]
    ans = call_llm(msgs, max_tokens=750)
    return {
        "symbol": data["symbol"], "display_title": data["display_title"], "freq": req.freq,
        "data_source": data["data_source"], "latest_date": str(lb["trade_date"]),
        "latest_close": lb["close"], "pct_banner": data["pct_info"]["ui_banner"],
        "core_banner": data["core_obs"]["ui_core_banner"], "quant_tables_html": data["quant_tables_html"],
        "init_prompt": init_prompt, "analysis": ans, "elapsed_sec": round(time.time() - t0, 1)
    }

class ChatReq(BaseModel):
    symbol: str
    days: int = 120
    freq: str = "d"
    anchor: str = ""
    code: str = ""
    messages: List[Dict[str, str]]

@app.post("/api/chat")
def chat_followup(req: ChatReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    d = get_wyckoff_data(req.symbol, req.days, req.freq, req.anchor)
    patched = [dict(m) for m in req.messages]
    if patched and patched[-1]["role"] == "user":
        patched[-1]["content"] += f"\n\n【最新状态】净证据分{d['syn']['net_score']:+d}，{d['fund_flow'].get('summary_line','')}，{d['local_mf'].get('summary_line','')}，失效位:{d['syn']['invalidation']}。用200-300字大白话直接回答，不画表格。"
    reply = call_llm([{"role": "system", "content": "你是A股实战派操盘手，回答精炼直接，严禁把高于现价写成支撑。"}] + patched, max_tokens=550)
    return {"reply": reply, "elapsed_sec": round(time.time() - t0, 1), "pct_banner": d["pct_info"]["ui_banner"], "core_banner": d["core_obs"]["ui_core_banner"], "quant_tables_html": d["quant_tables_html"]}

@app.get("/", response_class=HTMLResponse)
def index_page():
    return r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<title>A股研判终端 v7.6.3</title>
<style>
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; max-width: 980px; margin: 0 auto; padding: 12px 12px calc(86px + env(safe-area-inset-bottom)); line-height: 1.5; font-size: 14.5px; }
  h1 { color: #38bdf8; font-size: 1.15rem; margin: 0 0 10px; display: flex; align-items: center; justify-content: space-between; }
  .card { background: #1e293b; padding: 12px; border-radius: 10px; margin-bottom: 12px; }
  .control-grid { display: grid; grid-template-columns: 135px 1fr 140px 135px; gap: 8px; margin-bottom: 8px; }
  .sub-inputs { display: grid; grid-template-columns: 230px 1fr; gap: 8px; }
  input, select, button { min-height: 40px; padding: 7px 10px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; font-size: 15px; width: 100%; }
  button { background: #0284c7; border: none; font-weight: bold; cursor: pointer; }
  button:disabled { background: #475569; opacity: 0.75; }
  .btn-sec { background: #334155; font-weight: normal; font-size: 0.84rem; min-height: 36px; width: auto; }
  .status-wrap { display: none; margin-bottom: 10px; }
  .meta { font-size: 0.8rem; color: #94a3b8; display: flex; justify-content: space-between; align-items: center; padding-bottom: 6px; border-bottom: 1px solid #334155; }
  .pct-ruler { background: #172554; border: 1px solid #1d4ed8; color: #93c5fd; padding: 6px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: bold; margin-top: 6px; }
  .core-ruler { background: #064e3b; border: 1px solid #059669; color: #a7f3d0; padding: 6px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: bold; margin-top: 6px; }

  .syn-card { background: #162032; border: 1px solid #2563eb; border-radius: 10px; padding: 12px; margin-bottom: 10px; }
  .syn-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; color: #7dd3fc; font-weight: bold; font-size: 0.92rem; }
  .syn-score b { color: #fbbf44; font-size: 1.05rem; }
  .syn-bias { margin: 6px 0 8px; font-weight: bold; font-size: 0.95rem; color: #f8fafc; }
  .syn-conf-box { background: rgba(127, 29, 29, 0.25); border: 1px solid #7f1d1d; border-radius: 6px; padding: 7px 10px; margin-bottom: 8px; }
  .conf-row { font-size: 0.82rem; color: #fca5a5; margin-top: 2px; }
  .scen-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px; }
  .scen-box { padding: 8px 10px; border-radius: 6px; font-size: 0.82rem; line-height: 1.45; }
  .scen-bull { background: rgba(6, 78, 59, 0.35); border-left: 3px solid #10b981; color: #d1fae5; }
  .scen-bear { background: rgba(127, 29, 29, 0.35); border-left: 3px solid #ef4444; color: #fee2e2; }
  .inval-bar { background: #0f172a; border: 1px dashed #f59e0b; border-radius: 6px; padding: 6px 10px; font-size: 0.82rem; color: #fcd34d; }

  .ff-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; text-align: center; font-size: 0.88rem; }
  .ff-box { background: #1e293b; padding: 8px 6px; border-radius: 6px; }
  .ff-lbl { color: #94a3b8; font-size: 0.74rem; margin-bottom: 2px; }

  .mod-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }
  .mod-card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; }
  .mod-title { display: flex; justify-content: space-between; align-items: center; color: #38bdf8; font-weight: bold; font-size: 0.88rem; border-bottom: 1px solid #334155; padding-bottom: 4px; margin-bottom: 6px; }
  .mod-s { background: #0f172a; color: #fbbf44; padding: 1px 6px; border-radius: 4px; font-size: 0.78rem; }
  .mod-sub { font-size: 0.79rem; color: #94a3b8; margin-bottom: 5px; }
  .ev-row { font-size: 0.81rem; color: #e2e8f0; margin-bottom: 4px; line-height: 1.42; }
  .ev-conf { color: #34d399; font-weight: bold; }

  .py-quant-card { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px; margin-bottom: 10px; overflow-x: auto; }
  .py-quant-title { font-size: 0.85rem; color: #93c5fd; font-weight: bold; margin-bottom: 6px; }
  .q-table { width: 100%; border-collapse: collapse; font-size: 0.81rem; }
  .q-table th { background: #1e293b; color: #94a3b8; text-align: left; padding: 5px 8px; }
  .q-table td { padding: 5px 8px; border-bottom: 1px solid #1e293b; }
  .q-num { font-family: ui-monospace, monospace; font-weight: bold; }
  .q-red { color: #f87171; } .q-green { color: #34d399; }
  .q-cur-row { background: rgba(56, 189, 248, 0.14); font-weight: bold; }
  .q-badge { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 0.73rem; font-weight: bold; }
  .q-res { background: rgba(239,68,68,0.22); color: #fca5a5; } .q-sup { background: rgba(16,185,129,0.22); color: #6ee7b7; } .q-cur { background: #0284c7; color: #fff; }

  .llm-panel { background: #1e293b; border-left: 3px solid #38bdf8; border-radius: 8px; padding: 11px 13px; margin-bottom: 12px; }
  .llm-title { font-size: 0.88rem; color: #38bdf8; font-weight: bold; margin-bottom: 6px; display: flex; justify-content: space-between; }
  .msg-body strong { color: #fbbf44; }
  .msg-user { background: #172554; padding: 9px 12px; border-radius: 8px; margin: 0 0 10px 24px; border-right: 3px solid #60a5fa; }
  #chat-bar { position: fixed; bottom: 0; left: 0; right: 0; background: #0b1120; border-top: 1px solid #334155; padding: 8px 12px calc(8px + env(safe-area-inset-bottom)); }
  #chat-inner { max-width: 980px; margin: 0 auto; display: grid; grid-template-columns: 1fr 100px; gap: 8px; }

  #back-top-btn {
    position: fixed; right: 14px; bottom: calc(68px + env(safe-area-inset-bottom));
    z-index: 999; width: 42px; height: 42px; border-radius: 50%;
    background: rgba(2, 132, 199, 0.92); color: #fff; border: 1px solid #38bdf8;
    font-size: 17px; font-weight: bold; box-shadow: 0 4px 12px rgba(0,0,0,0.4);
    cursor: pointer; opacity: 0; pointer-events: none; transition: opacity 0.2s;
    display: flex; align-items: center; justify-content: center; padding: 0; min-height: 42px;
  }
  #back-top-btn.show { opacity: 1; pointer-events: auto; }

  @media (max-width: 720px) {
    .control-grid, .sub-inputs, .mod-grid, .scen-grid { grid-template-columns: 1fr; }
    .ff-grid { grid-template-columns: repeat(2, 1fr) !important; }
  }
</style>
</head>
<body>
  <h1><span>📈 A股研判终端 <small style="font-size:0.76rem;color:#34d399;font-weight:normal;">v7.6.3 双口径资金对比版</small></span></h1>
  <div class="card">
    <div class="control-grid">
      <input id="symbol" type="text" inputmode="numeric" placeholder="代码 (如002119)" value="002119">
      <select id="timeframe">
        <option value="d:120" selected>日线 · 近120交易日（推荐）</option>
        <option value="d:60">日线 · 近60交易日</option>
        <option value="d:250">日线 · 近250交易日</option>
        <option value="60:80">60分钟线 · 近80根</option>
        <option value="30:80">30分钟线 · 近80根</option>
      </select>
      <input id="code" type="password" placeholder="访问密码">
      <button id="btn" onclick="startAnalysis()">开始研判</button>
    </div>
    <div class="sub-inputs">
      <input id="anchor" type="text" placeholder="可选覆盖波谷低价: 20260409 或 低价">
      <input id="question" type="text" placeholder="可选关注点（如：成本XX元，看回踩还是破位？）">
    </div>
  </div>

  <div id="status-wrap" class="status-wrap">
    <div class="meta"><span id="meta-text"></span><button class="btn-sec" onclick="clearView()">清空</button></div>
    <div id="pct-ruler" class="pct-ruler"></div>
    <div id="core-ruler" class="core-ruler"></div>
  </div>

  <div id="evidence-area"></div>
  <div id="chat-stream"></div>

  <button id="back-top-btn" title="回到顶部" onclick="window.scrollTo({top:0,behavior:'smooth'})">↑</button>

  <div id="chat-bar">
    <div id="chat-inner">
      <input id="followup-input" type="text" disabled placeholder="先点击「开始研判」后可多轮追问..." onkeydown="if(event.key==='Enter') sendFollowup()">
      <button id="send-btn" disabled onclick="sendFollowup()">追问</button>
    </div>
  </div>

<script>
let chatHistory = [], currentSymbol = "", currentFreq = "d", currentDays = 120, currentAnchor = "";

window.addEventListener('scroll', () => {
  const bt = document.getElementById('back-top-btn');
  if (bt) bt.classList.toggle('show', window.scrollY > 200);
}, {passive: true});

function md2html(md) {
  if (!md) return '';
  return md.trim()
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/^\s*[-*]\s+(.*)$/gm, '• $1')
    .replace(/\n/g, '<br>');
}

function setChat(on) {
  document.getElementById('followup-input').disabled = !on;
  document.getElementById('send-btn').disabled = !on;
}

function clearView() {
  chatHistory = []; currentSymbol = "";
  document.getElementById('evidence-area').innerHTML = '';
  document.getElementById('chat-stream').innerHTML = '';
  document.getElementById('status-wrap').style.display = 'none';
  setChat(false);
}

window.onload = () => {
  const c = localStorage.getItem('wyckoff_code');
  if (c) document.getElementById('code').value = c;
};

async function startAnalysis() {
  const symbol = document.getElementById('symbol').value.trim();
  const [freq, daysStr] = document.getElementById('timeframe').value.split(':');
  const days = parseInt(daysStr);
  const anchor = document.getElementById('anchor').value.trim();
  const question = document.getElementById('question').value.trim();
  const code = document.getElementById('code').value.trim();
  if (!symbol) return alert('请输入股票代码');
  if (code) localStorage.setItem('wyckoff_code', code);

  const btn = document.getElementById('btn');
  btn.disabled = true; btn.innerText = '计算与推演中...';
  setChat(false);
  document.getElementById('evidence-area').innerHTML = '';
  document.getElementById('chat-stream').innerHTML = '';

  try {
    const resp = await fetch('/api/analyze_stream', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({symbol, days, freq, anchor, question, code})
    });
    if (!resp.ok) throw new Error((await resp.json()).detail || '请求失败');

    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buf = '', meta = null, txt = '', llmEl = null;

    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      const parts = buf.split('\n\n');
      buf = parts.pop() || '';
      for (const blk of parts) {
        if (!blk.trim().startsWith('data:')) continue;
        const p = JSON.parse(blk.trim().slice(5));
        if (p.type === 'meta') {
          meta = p; currentSymbol = p.symbol; currentFreq = p.freq; currentDays = days; currentAnchor = anchor;
          document.getElementById('status-wrap').style.display = 'block';
          document.getElementById('meta-text').innerText = `${p.display_title} ｜ ${p.data_source} ｜ ${p.latest_date} 收 ${p.latest_close} ｜ 算表 ${p.data_elapsed_sec}s`;
          document.getElementById('pct-ruler').innerText = p.pct_banner;
          document.getElementById('core-ruler').innerText = p.core_banner;
          document.getElementById('evidence-area').innerHTML = p.quant_tables_html || '';
          const panel = document.createElement('div');
          panel.className = 'llm-panel';
          panel.innerHTML = `<div class="llm-title"><span>🎯 实战精炼点评与冲突裁决</span><span id="llm-badge" style="font-size:0.78rem;color:#94a3b8;">推演中...</span></div><div class="msg-body" id="llm-target"></div>`;
          document.getElementById('chat-stream').appendChild(panel);
          llmEl = document.getElementById('llm-target');
        } else if (p.type === 'delta') {
          txt += p.content;
          if (llmEl) llmEl.innerHTML = md2html(txt);
        } else if (p.type === 'done') {
          const b = document.getElementById('llm-badge');
          if (b) b.innerText = `✅ 总耗时 ${p.elapsed_sec}s`;
          chatHistory = [{role:'user', content:meta.init_prompt}, {role:'assistant', content:p.analysis || txt}];
          setChat(true);
        } else if (p.type === 'error') {
          throw new Error(p.detail);
        }
      }
    }
  } catch (e) {
    document.getElementById('chat-stream').innerHTML = `<div class="llm-panel" style="border-color:#ef4444;color:#fca5a5;">出错：${e.message}</div>`;
  } finally {
    btn.disabled = false; btn.innerText = '开始研判';
  }
}

async function sendFollowup() {
  const inp = document.getElementById('followup-input');
  const text = inp.value.trim();
  if (!text || !currentSymbol) return;
  inp.value = ''; setChat(false);
  const s = document.getElementById('chat-stream');
  s.innerHTML += `<div class="msg-user">🧑‍💻 ${md2html(text)}</div>`;
  chatHistory.push({role:'user', content:text});
  try {
    const resp = await fetch('/api/chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({symbol:currentSymbol, days:currentDays, freq:currentFreq, anchor:currentAnchor, code:document.getElementById('code').value.trim(), messages:chatHistory})
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.detail || '追问失败');
    chatHistory.push({role:'assistant', content:d.reply});
    s.innerHTML += `<div class="llm-panel"><div class="llm-title"><span>🤖 追问回复 (${d.elapsed_sec}s)</span></div><div class="msg-body">${md2html(d.reply)}</div></div>`;
    window.scrollTo({top: document.body.scrollHeight, behavior: 'smooth'});
  } catch (e) {
    chatHistory.pop();
    s.innerHTML += `<div class="llm-panel" style="color:#fca5a5;">追问失败：${e.message}</div>`;
  } finally {
    setChat(true);
  }
}
</script>
</body>
</html>"""
