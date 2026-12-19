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

app = FastAPI(title="A股研判终端", version="9.1.0")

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

# 全局 HTTP 连接池复用（减少重复 TCP/TLS 握手耗时）
HTTP_SESSION = requests.Session()
_adapter = HTTPAdapter(pool_connections=6, pool_maxsize=6, max_retries=1)
HTTP_SESSION.mount("http://", _adapter)
HTTP_SESSION.mount("https://", _adapter)

# 读取端前复权锁定表：key 为 (ts_code, "YYYYMMDD")，value 为要锁定的列字典
TDX_PRICE_LOCK: Dict[tuple, Dict[str, float]] = {}

# 分层缓存
HIST_DAY_CACHE: Dict[tuple, tuple] = {}
RT_QUOTE_CACHE: Dict[str, tuple] = {}
BASE_DF_CACHE: Dict[tuple, tuple] = {}
MARKET_CACHE: Dict[tuple, tuple] = {}
NAME_CACHE: Dict[str, str] = {}
INDEX_BENCHMARK_CACHE: Dict[str, tuple] = {}
BS_LOCK = threading.Lock()
FETCH_POOL = ThreadPoolExecutor(max_workers=4)

BJ_TZ = timezone(timedelta(hours=8))

def get_beijing_now() -> datetime:
    return datetime.now(BJ_TZ)

def is_cn_trading_time(now: Optional[datetime] = None) -> bool:
    """判断当前是否处于 A 股盘中交易时段（周一至周五 09:15 - 15:10）"""
    dt = now or get_beijing_now()
    if dt.weekday() >= 5:
        return False
    hm = dt.hour * 100 + dt.minute
    return 915 <= hm <= 1510

def get_dynamic_cache_ttl() -> int:
    if is_cn_trading_time():
        return 10
    return 600

@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {
        "status": "ok",
        "version": "9.1.0",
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
    """获取上证指数(sh000001)近5日/20日基准涨跌，用于个股相对强弱(Alpha)对照"""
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
        resp = HTTP_SESSION.get(url, params=params, timeout=2.0).json()
        klines = ((resp.get("data") or {}).get("sh000001") or {}).get("day") or []
        if len(klines) >= 21:
            closes = [float(k[2]) for k in klines]
            c_now = closes[-1]
            c_1 = closes[-2]
            c_5 = closes[-6]
            c_20 = closes[-21]
            pct_1d = round((c_now - c_1) / c_1 * 100.0, 2)
            pct_5d = round((c_now - c_5) / c_5 * 100.0, 2)
            pct_20d = round((c_now - c_20) / c_20 * 100.0, 2)
            res = {
                "ok": True,
                "index_close": round(c_now, 2),
                "pct_1d": pct_1d,
                "pct_5d": pct_5d,
                "pct_20d": pct_20d,
                "desc": f"上证指数{round(c_now, 2)}点(当日{pct_1d:+.2f}%, 近5日{pct_5d:+.2f}%, 近20日{pct_20d:+.2f}%)"
            }
            INDEX_BENCHMARK_CACHE["sh000001"] = (now_ts, res)
            return res
    except Exception:
        pass
    return {"ok": False, "pct_1d": 0.0, "pct_5d": 0.0, "pct_20d": 0.0, "desc": "上证指数参照暂缺"}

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
            close_p = float(parts[3])
            prev_close = float(parts[4])
            open_p = float(parts[5])
            vol_hand = float(parts[6])
            high_p = float(parts[33])
            low_p = float(parts[34])
            amount_wan = float(parts[37])
            raw_time = parts[30].strip()
            trade_date = raw_time[:8] if len(raw_time) >= 8 else get_beijing_now().strftime("%Y%m%d")
            pct_chg = round((close_p - prev_close) / prev_close * 100, 2) if prev_close > 0 else 0.0
            if close_p > 0 and open_p > 0 and vol_hand > 0:
                result = {
                    "name": name,
                    "trade_date": trade_date,
                    "open": round(open_p, 4),
                    "high": round(high_p, 4),
                    "low": round(low_p, 4),
                    "close": round(close_p, 4),
                    "vol": vol_hand * 100.0,
                    "amount": amount_wan * 10000.0,
                    "pct_chg": pct_chg,
                    "rt_source": "腾讯实时"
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
                    open_p = float(parts[1])
                    prev_close = float(parts[2])
                    close_p = float(parts[3])
                    high_p = float(parts[4])
                    low_p = float(parts[5])
                    vol_shares = float(parts[8])
                    amount_yuan = float(parts[9])
                    trade_date = parts[30].strip().replace("-", "")
                    pct_chg = round((close_p - prev_close) / prev_close * 100, 2) if prev_close > 0 else 0.0
                    if close_p > 0 and open_p > 0 and vol_shares > 0:
                        result = {
                            "name": name,
                            "trade_date": trade_date,
                            "open": round(open_p, 4),
                            "high": round(high_p, 4),
                            "low": round(low_p, 4),
                            "close": round(close_p, 4),
                            "vol": vol_shares,
                            "amount": amount_yuan,
                            "pct_chg": pct_chg,
                            "rt_source": "新浪实时"
                        }
        except Exception:
            pass

    if result is not None:
        RT_QUOTE_CACHE[ts_code] = (now_ts, result)
    return result

def fetch_from_tencent_qfq(ts_code: str, sina_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    海外服务器首选主数据源：腾讯前复权日线接口（0.2-0.5s 极速响应，无反爬阻断）
    拉取上限设为 2000 根，完整覆盖 20210101 至今全量日线，保障 TROUGHBARS(45) 基准点拾取完全一致。
    """
    s_fmt = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}"
    e_fmt = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    params = {
        "param": f"{sina_code},day,{s_fmt},{e_fmt},2000,qfq"
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://gu.qq.com/"
    }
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
                "open": float(item[1]),
                "close": close_p,
                "high": float(item[3]),
                "low": float(item[4]),
                "vol": vol_hand * 100.0,
                "amount": round(vol_hand * 100.0 * close_p, 2)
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
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",
        "fqt": "1",
        "beg": start_date,
        "end": end_date,
        "lmt": "10000"
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://quote.eastmoney.com/"
    }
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
                "open": float(parts[1]),
                "close": float(parts[2]),
                "high": float(parts[3]),
                "low": float(parts[4]),
                "vol": float(parts[5]) * 100.0,
                "amount": float(parts[6]),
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
    payload_daily = {
        "api_name": "daily",
        "token": TUSHARE_TOKEN,
        "params": {"ts_code": ts_code, "start_date": start_date, "end_date": end_date},
        "fields": "trade_date,open,high,low,close,vol,amount,pct_chg"
    }
    resp = HTTP_SESSION.post(url, json=payload_daily, timeout=5).json()
    if resp.get("code") != 0 or not resp.get("data", {}).get("items"):
        raise RuntimeError(f"Tushare 返回异常: {resp.get('msg')}")
    df = pd.DataFrame(resp["data"]["items"], columns=resp["data"]["fields"])

    payload_adj = {
        "api_name": "adj_factor",
        "token": TUSHARE_TOKEN,
        "params": {"ts_code": ts_code, "start_date": start_date, "end_date": end_date},
        "fields": "trade_date,adj_factor"
    }
    resp_adj = HTTP_SESSION.post(url, json=payload_adj, timeout=5).json()
    if resp_adj.get("code") != 0 or not resp_adj.get("data", {}).get("items"):
        raise RuntimeError("Tushare 复权因子获取失败，回退至 Baostock 前复权源")

    df_adj = pd.DataFrame(resp_adj["data"]["items"], columns=resp_adj["data"]["fields"])
    df = pd.merge(df, df_adj, on="trade_date", how="inner")
    if df.empty:
        raise RuntimeError("Tushare 前复权合并为空")

    df = df.sort_values("trade_date").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "vol", "amount", "pct_chg", "adj_factor"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    latest_factor = float(df["adj_factor"].iloc[-1])
    if latest_factor <= 0:
        raise RuntimeError("Tushare 最新复权因子异常")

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
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col].round(4)
            df["pct_chg"] = df["pct_chg"].round(2)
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
                trend = 1
                pivot_idx = i
                pivot_price = h
            elif (highs[0] - l) / highs[0] * 100.0 >= zigzag_pct:
                pivots.append({"type": "H", "idx": 0, "date": dates[0], "price": float(highs[0]), "obv": float(obvs[0])})
                trend = -1
                pivot_idx = i
                pivot_price = l
        elif trend == 1:
            if h >= pivot_price:
                pivot_idx = i
                pivot_price = h
            elif (pivot_price - l) / pivot_price * 100.0 >= zigzag_pct:
                pivots.append({"type": "H", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
                trend = -1
                pivot_idx = i
                pivot_price = l
        elif trend == -1:
            if l <= pivot_price:
                pivot_idx = i
                pivot_price = l
            elif (h - pivot_price) / pivot_price * 100.0 >= zigzag_pct:
                pivots.append({"type": "L", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
                trend = 1
                pivot_idx = i
                pivot_price = h

    if trend == 1:
        pivots.append({"type": "H_CUR", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
    elif trend == -1:
        pivots.append({"type": "L_CUR", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})

    return pivots

def analyze_dow_and_elliott(df: pd.DataFrame, freq: str = "d") -> Dict[str, Any]:
    """
    Python 毫秒级道氏理论与波浪理论全定量引擎：
    1. 道氏高低点序列 (HH/HL vs LH/LL)、趋势破坏红线、波段成交量验证
    2. 波浪最近5段量化拆解 (起止日期、涨跌幅%、运行天数、段均量)
    3. 波浪三大铁律自动校验 (浪2回撤率、浪3主升强度倍数、浪4重叠校验、浪5量能衰减背离)
    4. 斐波那契 0.382/0.500/0.618 回撤支撑 & 1.000/1.382/1.618 扩展目标位
    """
    zz_pct = 10.0 if freq == "d" else 3.5
    sub = df.tail(360 if freq == "d" else 160).reset_index(drop=True)
    pivots = find_zigzag_pivots(sub, zigzag_pct=zz_pct)
    cur_close = round(float(sub.iloc[-1]["close"]), 2)

    if len(pivots) < 4:
        return {
            "dow_label": "样本较短/单边酝酿",
            "dow_defense": cur_close,
            "wave_stage": "波段样本不足",
            "summary_short": "波段样本较短，暂按均线与台阶线主导",
            "prompt_block": "【道氏与波浪定量】中大级别波段拐点较少，暂按均线与百分比台阶线判别方向。"
        }

    # --- 1. 道氏高低点序列分析 ---
    high_pivots = [p for p in pivots if p["type"].startswith("H")]
    low_pivots = [p for p in pivots if p["type"].startswith("L")]

    dow_signals = []
    high_trend = "FLAT"
    if len(high_pivots) >= 2:
        h1, h2 = high_pivots[-2], high_pivots[-1]
        if h2["price"] > h1["price"] * 1.005:
            high_trend = "HH"
            dow_signals.append(f"波峰抬高({round(h1['price'],2)}→{round(h2['price'],2)})")
        elif h2["price"] < h1["price"] * 0.995:
            high_trend = "LH"
            dow_signals.append(f"波峰下移({round(h1['price'],2)}→{round(h2['price'],2)})")
        else:
            dow_signals.append(f"双顶持平({round(h1['price'],2)}≈{round(h2['price'],2)})")

    low_trend = "FLAT"
    if len(low_pivots) >= 2:
        l1, l2 = low_pivots[-2], low_pivots[-1]
        if l2["price"] > l1["price"] * 1.005:
            low_trend = "HL"
            dow_signals.append(f"波谷抬高({round(l1['price'],2)}→{round(l2['price'],2)})")
        elif l2["price"] < l1["price"] * 0.995:
            low_trend = "LL"
            dow_signals.append(f"波谷下移({round(l1['price'],2)}→{round(l2['price'],2)})")
        else:
            dow_signals.append(f"双底持平({round(l1['price'],2)}≈{round(l2['price'],2)})")

    # 锁定道氏防守红线（最近确认低点）与突破颈线（最近确认高点）
    confirmed_lows = [p for p in low_pivots if p["type"] == "L"]
    confirmed_highs = [p for p in high_pivots if p["type"] == "H"]
    dow_defense_p = round(confirmed_lows[-1]["price"], 2) if confirmed_lows else round(low_pivots[-1]["price"], 2)
    dow_defense_date = confirmed_lows[-1]["date"] if confirmed_lows else low_pivots[-1]["date"]
    dow_neck_p = round(confirmed_highs[-1]["price"], 2) if confirmed_highs else round(high_pivots[-1]["price"], 2)
    dow_neck_date = confirmed_highs[-1]["date"] if confirmed_highs else high_pivots[-1]["date"]

    if cur_close < dow_defense_p:
        dow_label = "⚠️道氏上升破位/偏空结构"
    elif high_trend == "HH" and low_trend == "HL":
        dow_label = "✅标准道氏多头结构(HH+HL)"
    elif high_trend == "LH" and low_trend == "LL":
        dow_label = "❌标准道氏空头结构(LH+LL)"
    elif high_trend == "LH" and low_trend == "HL":
        dow_label = "⏳道氏三角形收敛蓄势(LH+HL)"
    elif high_trend == "HH" and low_trend == "LL":
        dow_label = "⚡道氏喇叭口宽幅震荡(HH+LL)"
    else:
        dow_label = f"道氏震荡过渡({'+'.join(dow_signals)})"

    # --- 2. 波浪分段定量拆解（最近最多5段） ---
    segments: List[Dict[str, Any]] = []
    for i in range(len(pivots) - 1):
        p_start = pivots[i]
        p_end = pivots[i + 1]
        idx_s, idx_e = p_start["idx"], p_end["idx"]
        bars = max(1, idx_e - idx_s)
        slice_df = sub.iloc[idx_s:idx_e + 1]
        avg_vol_wan = round(float(slice_df["vol"].mean()) / 10000.0, 2)
        chg_pct = round((p_end["price"] - p_start["price"]) / p_start["price"] * 100.0, 2)
        direction = "上升" if p_end["price"] >= p_start["price"] else "回调"
        segments.append({
            "dir": direction,
            "start_date": p_start["date"],
            "end_date": p_end["date"],
            "start_p": round(p_start["price"], 2),
            "end_p": round(p_end["price"], 2),
            "chg_pct": chg_pct,
            "abs_diff": round(abs(p_end["price"] - p_start["price"]), 2),
            "bars": bars,
            "avg_vol_wan": avg_vol_wan,
            "is_cur": p_end["type"].endswith("_CUR")
        })

    recent_segs = segments[-5:]
    seg_lines = []
    for idx_s, seg in enumerate(recent_segs, start=1):
        cur_tag = "·运行中" if seg["is_cur"] else ""
        seg_lines.append(
            f"段{idx_s}({seg['dir']}{cur_tag}): {seg['start_p']}→{seg['end_p']}元({seg['chg_pct']:+.1f}%, {seg['bars']}K, 均量{seg['avg_vol_wan']}万)"
        )

    # 道氏第三公理：同向波段量能对比
    up_segs = [s for s in segments if s["dir"] == "上升"]
    vol_verify_txt = "同向波段量能样本不足"
    if len(up_segs) >= 2:
        u_prev, u_last = up_segs[-2], up_segs[-1]
        if u_prev["avg_vol_wan"] > 0:
            v_chg = round((u_last["avg_vol_wan"] - u_prev["avg_vol_wan"]) / u_prev["avg_vol_wan"] * 100.0, 1)
            if v_chg >= 10:
                vol_verify_txt = f"✅量随势增(最近上升段日均量较前浪放大{v_chg:+.1f}%)"
            elif v_chg <= -15:
                vol_verify_txt = f"⚠️量价背离预警(最近上升段日均量较前浪萎缩{v_chg:+.1f}%)"
            else:
                vol_verify_txt = f"量能平稳(最近上升段日均量较前浪变化{v_chg:+.1f}%)"

    # --- 3. 波浪结构定性与三大铁律校验 ---
    wave_stage = "震荡浪整理"
    wave_rules_notes = []
    fib_notes = ""

    if len(recent_segs) >= 4:
        # 尝试匹配 4~5 段推动浪模型 (升-跌-升-跌-[升])
        s1, s2, s3, s4 = recent_segs[-4], recent_segs[-3], recent_segs[-2], recent_segs[-1]
        if len(recent_segs) == 5 and recent_segs[0]["dir"] == "上升":
            w1, w2, w3, w4, w5 = recent_segs
            retrace_2 = round(w2["abs_diff"] / w1["abs_diff"] * 100.0, 1) if w1["abs_diff"] > 0 else 0.0
            ext_3 = round(w3["chg_pct"] / w1["chg_pct"], 2) if w1["chg_pct"] > 0 else 1.0
            overlap = w4["end_p"] < w1["end_p"]
            vol_fade_5 = w5["avg_vol_wan"] < w3["avg_vol_wan"] * 0.85

            wave_stage = "疑似第5浪推进中(防末端背离)" if cur_close >= w3["end_p"] * 0.95 else "5浪结构后段震荡"
            wave_rules_notes.append(f"浪2回撤浪1的{retrace_2}%")
            wave_rules_notes.append(f"浪3涨幅为浪1的{ext_3}倍({'主升特征强' if ext_3 >= 1.2 else '力度一般'})")
            wave_rules_notes.append("⚠️浪4跌破浪1高点(倾斜楔形/非标准推动)" if overlap else "✅浪4守住浪1高点(标准推动结构)")
            if vol_fade_5:
                wave_rules_notes.append("⚠️当前浪5均量低于浪3，谨防末端背离")

            # 基于浪4低点计算浪5扩展目标
            w4_low = w4["end_p"]
            w1_len = w1["abs_diff"]
            fib_100 = round(w4_low + w1_len * 1.0, 2)
            fib_1382 = round(w4_low + w1_len * 1.382, 2)
            fib_notes = f"浪5等长目标={fib_100}元 / 1.382扩展={fib_1382}元"

        elif s1["dir"] == "上升" and s2["dir"] == "回调" and s3["dir"] == "上升" and s4["dir"] == "回调":
            # 刚走完 1-2-3-4 浪，处于 4 浪回踩末端或切入 5 浪起点
            retrace_2 = round(s2["abs_diff"] / s1["abs_diff"] * 100.0, 1) if s1["abs_diff"] > 0 else 0.0
            retrace_4 = round(s4["abs_diff"] / s3["abs_diff"] * 100.0, 1) if s3["abs_diff"] > 0 else 0.0
            ext_3 = round(s3["chg_pct"] / s1["chg_pct"], 2) if s1["chg_pct"] > 0 else 1.0
            wave_stage = "处于4浪回调蓄势/切入5浪起点"
            wave_rules_notes.append(f"浪2回撤{retrace_2}%，浪3为浪1的{ext_3}倍，当前浪4回撤浪3的{retrace_4}%")
            fib_382 = round(s3["end_p"] - s3["abs_diff"] * 0.382, 2)
            fib_500 = round(s3["end_p"] - s3["abs_diff"] * 0.500, 2)
            fib_notes = f"浪3回调斐波那契支撑: 0.382={fib_382}元 / 0.500={fib_500}元"

        elif s2["dir"] == "上升" and s3["dir"] == "回调" and s4["dir"] == "上升":
            # 1-2-3 浪主升运行中
            retrace_2 = round(s3["abs_diff"] / s2["abs_diff"] * 100.0, 1) if s2["abs_diff"] > 0 else 0.0
            wave_stage = "处于3浪主升推进段" if s4["end_p"] > s2["end_p"] else "处于B浪反抽/3浪蓄势"
            wave_rules_notes.append(f"前浪回调幅度{retrace_2}%，突破前高{s2['end_p']}元确认主升3浪")
            fib_1382 = round(s3["end_p"] + s2["abs_diff"] * 1.382, 2)
            fib_1618 = round(s3["end_p"] + s2["abs_diff"] * 1.618, 2)
            fib_notes = f"3浪扩展理论目标: 1.382={fib_1382}元 / 1.618={fib_1618}元"

        elif s4["dir"] == "回调":
            # 当前处于回调浪
            prev_up = s3 if s3["dir"] == "上升" else s1
            retrace_cur = round(s4["abs_diff"] / prev_up["abs_diff"] * 100.0, 1) if prev_up["abs_diff"] > 0 else 0.0
            wave_stage = f"处于回调修正浪(已回撤前浪{retrace_cur}%)"
            fib_382 = round(prev_up["end_p"] - prev_up["abs_diff"] * 0.382, 2)
            fib_500 = round(prev_up["end_p"] - prev_up["abs_diff"] * 0.500, 2)
            fib_618 = round(prev_up["end_p"] - prev_up["abs_diff"] * 0.618, 2)
            fib_notes = f"斐波那契黄金回撤位: 0.382={fib_382}元 / 0.500={fib_500}元 / 0.618={fib_618}元"

    if not fib_notes and up_segs:
        last_u = up_segs[-1]
        f382 = round(last_u["end_p"] - last_u["abs_diff"] * 0.382, 2)
        f618 = round(last_u["end_p"] - last_u["abs_diff"] * 0.618, 2)
        fib_notes = f"最近升浪回撤参考: 0.382={f382}元 / 0.618={f618}元"

    rules_str = "；".join(wave_rules_notes) if wave_rules_notes else "按波段高低点与成交量配合确认浪型"
    prompt_block = (
        f"• 道氏结构定性：{dow_label}（{'，'.join(dow_signals)}）\n"
        f"• 道氏关键红线：结构防守底线(最近有效波谷)={dow_defense_p}元({dow_defense_date}) ｜ 突破确认颈线(最近波峰)={dow_neck_p}元({dow_neck_date})\n"
        f"• 道氏量能验证：{vol_verify_txt}\n"
        f"• 波浪阶段定位：【{wave_stage}】 ｜ 铁律校验：{rules_str}\n"
        f"• 近5段波浪拆解({'Zigzag ' + str(zz_pct) + '%'})：{' → '.join(seg_lines)}\n"
        f"• 斐波那契锚点：{fib_notes}"
    )

    summary_short = f"{dow_label} · {wave_stage} · 道氏底线{dow_defense_p}元"

    return {
        "dow_label": dow_label,
        "dow_defense": dow_defense_p,
        "dow_neck": dow_neck_p,
        "wave_stage": wave_stage,
        "fib_notes": fib_notes,
        "summary_short": summary_short,
        "prompt_block": prompt_block
    }

def find_tdx_troughbars_low(df: pd.DataFrame, zigzag_pct: float = 45.0) -> Optional[Dict[str, Any]]:
    lows = df["low"].astype(np.float32).values
    dates = df["trade_date"].astype(str).values
    n = len(df)
    if n < 2:
        return None

    pct_thresh = float(zigzag_pct) - 1e-3

    troughs: List[Dict[str, Any]] = []
    state = 0
    cand_min_idx = 0
    cand_min_val = float(lows[0])
    cand_max_idx = 0
    cand_max_val = float(lows[0])

    ext_idx = 0
    ext_val = float(lows[0])

    for i in range(1, n):
        v = float(lows[i])
        if state == 0:
            if v <= cand_min_val:
                cand_min_val = v
                cand_min_idx = i
            if v >= cand_max_val:
                cand_max_val = v
                cand_max_idx = i

            up_from_min = (v - cand_min_val) / cand_min_val * 100.0 if cand_min_val > 0 else 0.0
            dn_from_max = (cand_max_val - v) / cand_max_val * 100.0 if cand_max_val > 0 else 0.0

            if up_from_min >= pct_thresh and cand_min_idx < i:
                troughs.append({
                    "idx": cand_min_idx,
                    "price": round(float(df["low"].iloc[cand_min_idx]), 2),
                    "date": dates[cand_min_idx],
                    "bars_ago": (n - 1) - cand_min_idx,
                    "confirmed": True
                })
                state = 1
                ext_idx = i
                ext_val = v
            elif dn_from_max >= pct_thresh and cand_max_idx < i:
                state = -1
                ext_idx = i
                ext_val = v
        elif state == 1:
            if v >= ext_val:
                ext_val = v
                ext_idx = i
            elif ext_val > 0 and (ext_val - v) / ext_val * 100.0 >= pct_thresh:
                state = -1
                ext_val = v
                ext_idx = i
        elif state == -1:
            if v <= ext_val:
                ext_val = v
                ext_idx = i
            elif ext_val > 0 and (v - ext_val) / ext_val * 100.0 >= pct_thresh:
                troughs.append({
                    "idx": ext_idx,
                    "price": round(float(df["low"].iloc[ext_idx]), 2),
                    "date": dates[ext_idx],
                    "bars_ago": (n - 1) - ext_idx,
                    "confirmed": True
                })
                state = 1
                ext_val = v
                ext_idx = i

    if state == -1:
        troughs.append({
            "idx": ext_idx,
            "price": round(float(df["low"].iloc[ext_idx]), 2),
            "date": dates[ext_idx],
            "bars_ago": (n - 1) - ext_idx,
            "confirmed": False
        })
    elif state == 0:
        troughs.append({
            "idx": cand_min_idx,
            "price": round(float(df["low"].iloc[cand_min_idx]), 2),
            "date": dates[cand_min_idx],
            "bars_ago": (n - 1) - cand_min_idx,
            "confirmed": False
        })

    if troughs:
        return troughs[-1]
    return None

def extract_macro_swings(df: pd.DataFrame, lookback: int = 180, zigzag_pct: float = 8.0) -> str:
    sub = df.tail(lookback).reset_index(drop=True)
    n = len(sub)
    if n < 10:
        return "（历史样本较短）"

    highs = sub["high"].values
    lows = sub["low"].values
    dates = sub["trade_date"].astype(str).values
    pivots = find_zigzag_pivots(sub, zigzag_pct=zigzag_pct)

    period_high = round(float(np.max(highs)), 2)
    period_high_date = dates[int(np.argmax(highs))]
    period_low = round(float(np.min(lows)), 2)
    period_low_date = dates[int(np.argmin(lows))]

    label_map = {"L": "波谷", "H": "波峰", "L_CUR": "当前探底", "H_CUR": "当前冲高"}
    lines = [
        f"近{n}K区间最高:{period_high}元({period_high_date}) ｜ 最低:{period_low}元({period_low_date})",
    ]
    if pivots:
        recent_swings = pivots[-6:]
        seq_str = " → ".join([f"{label_map.get(p['type'], p['type'])}{p['date']}@{round(float(p['price']), 2)}(OBV:{p['obv']})" for p in recent_swings])
        lines.append(f"宏观拐点序列:{seq_str}")
    return "；".join(lines)

PCT_LEVEL_SPECS = [
    (1.000, "0%(波谷低点基准)"),
    (1.035, "+3.5%(03％首道突破)"),
    (1.160, "+16%(16％台阶)"),
    (1.250, "+25%(25％台阶)"),
    (1.340, "+34%(34％台阶)"),
    (1.500, "+50%(50％半倍台阶)"),
    (1.670, "+67%(67％台阶)"),
    (1.870, "+87%(87％台阶)"),
    (2.116, "+111.6%(公式翻倍线·低价+中间层×9)"),
    (2.280, "+128%(128％台阶)"),
    (3.280, "+228%(228％台阶)"),
    (3.470, "+247%(247％台阶)"),
    (4.230, "+323%(323％台阶)"),
    (5.570, "+457%(457％台阶)"),
    (6.890, "+589%(589％台阶)"),
    (7.360, "+636%(636％台阶)"),
    (8.720, "+772%(772％台阶)"),
    (9.230, "+823%(823％台阶)"),
    (10.350, "+935%(935％台阶)")
]

def fmt_diff_pct(latest_close: float, target_price: float) -> str:
    if target_price <= 0:
        return "0.00%"
    diff = (latest_close - target_price) / target_price * 100.0
    sign = "+" if diff > 0 else ""
    relation = "高于支撑" if diff >= 0 else "距压力差"
    return f"{relation}{sign}{diff:.2f}%"

def build_levels_for_base(base_low: float, latest_close: float, latest_low: float, latest_high: float, prev_close: float) -> Dict[str, Any]:
    cur_gain_pct = round((latest_close - base_low) / base_low * 100.0, 2)
    mid_step = round(base_low - (base_low * 0.876), 4)
    double_target = round(base_low + mid_step * 9.0, 2)

    levels = []
    for m, lbl in PCT_LEVEL_SPECS:
        p = double_target if abs(m - 2.116) < 1e-6 else round(base_low * m, 2)
        diff_pct = round((latest_close - p) / p * 100.0, 2) if p > 0 else 0.0
        role_tag = "下方支撑" if p <= latest_close else "上方压力"
        levels.append({
            "mult": m,
            "label": lbl,
            "price": p,
            "role": role_tag,
            "diff_pct": diff_pct,
            "diff_desc": fmt_diff_pct(latest_close, p)
        })

    below_levels = [lv for lv in levels if lv["price"] <= latest_close]
    above_levels = [lv for lv in levels if lv["price"] > latest_close]
    nearest_support = below_levels[-1] if below_levels else levels[0]
    nearest_resistance = above_levels[0] if above_levels else levels[-1]

    triggers = []
    for lv in levels:
        p = lv["price"]
        lbl = lv["label"]
        if prev_close < p <= latest_close:
            triggers.append(f"刚收盘站上 {lbl}({p}元，{lv['diff_desc']})")
        elif latest_low <= p * 1.012 and latest_close >= p and prev_close >= p * 0.99:
            triggers.append(f"回踩守住 {lbl}({p}元，{lv['diff_desc']})")
        elif latest_high > p and latest_close < p:
            triggers.append(f"冲高受阻 {lbl}({p}元，{lv['diff_desc']})")
        elif prev_close >= p > latest_close:
            triggers.append(f"收盘跌破 {lbl}({p}元，{lv['diff_desc']})")

    support_nearby = below_levels[-3:] if below_levels else []
    resistance_nearby = above_levels[:3] if above_levels else []
    relevant_levels = support_nearby + resistance_nearby

    return {
        "cur_gain_pct": cur_gain_pct,
        "mid_step": mid_step,
        "double_target": double_target,
        "nearest_support": nearest_support,
        "nearest_resistance": nearest_resistance,
        "support_nearby": support_nearby,
        "resistance_nearby": resistance_nearby,
        "triggers": triggers,
        "relevant_levels": relevant_levels
    }

def compute_pct_levels(
    df: pd.DataFrame,
    anchor_input: str = "",
    trough_pct: float = 45.0
) -> Dict[str, Any]:
    lows = df["low"].values
    highs = df["high"].values
    closes = df["close"].values
    dates = df["trade_date"].astype(str).values
    n = len(df)

    latest_close = round(float(closes[-1]), 2)
    latest_low = round(float(lows[-1]), 2)
    latest_high = round(float(highs[-1]), 2)
    prev_close = round(float(closes[-2]), 2) if n >= 2 else latest_close

    trough_res = find_tdx_troughbars_low(df, zigzag_pct=trough_pct)
    if trough_res is not None:
        tb_base_low = trough_res["price"]
        tb_base_date = trough_res["date"]
        tb_bars_ago = trough_res["bars_ago"]
        tb_mode_desc = f"通达信TROUGHBARS(L,{trough_pct:.0f},1)波谷低价"
    else:
        tb_idx = int(np.argmin(lows))
        tb_base_low = round(float(lows[tb_idx]), 2)
        tb_base_date = dates[tb_idx]
        tb_bars_ago = (n - 1) - tb_idx
        tb_mode_desc = f"TROUGHBARS({trough_pct:.0f}%)兜底低点"

    base_low = None
    base_date = ""
    bars_ago = 0
    anchor_mode = ""

    clean_anchor = anchor_input.strip().replace("-", "").replace("/", "")
    if clean_anchor:
        if len(clean_anchor) == 8 and clean_anchor.isdigit():
            matched_indices = [i for i, d in enumerate(dates) if d.replace("-", "")[:8] >= clean_anchor]
            if matched_indices:
                idx = matched_indices[0]
                base_low = round(float(lows[idx]), 2)
                base_date = dates[idx]
                bars_ago = (n - 1) - idx
                anchor_mode = f"手动指定日期({clean_anchor}·前复权)"
        if base_low is None:
            try:
                val = float(anchor_input.strip())
                if val > 0:
                    base_low = round(val, 2)
                    base_date = "手动设定前复权价"
                    bars_ago = -1
                    anchor_mode = f"手动指定前复权低价({base_low}元)"
            except ValueError:
                pass

    if base_low is None:
        base_low = tb_base_low
        base_date = tb_base_date
        bars_ago = tb_bars_ago
        anchor_mode = tb_mode_desc

    main_calc = build_levels_for_base(base_low, latest_close, latest_low, latest_high, prev_close)
    cur_gain_pct = main_calc["cur_gain_pct"]
    mid_step = main_calc["mid_step"]
    double_target = main_calc["double_target"]
    nearest_support = main_calc["nearest_support"]
    nearest_resistance = main_calc["nearest_resistance"]
    support_nearby = main_calc["support_nearby"]
    resistance_nearby = main_calc["resistance_nearby"]
    triggers = main_calc["triggers"]
    relevant_levels = main_calc["relevant_levels"]

    trigger_txt = "；".join(triggers) if triggers else f"运行在{nearest_support['price']}元支撑与{nearest_resistance['price']}元压力之间"
    prompt_block = (
        f"基准波谷低价:{base_low}元({base_date}，涨幅+{cur_gain_pct}%，翻倍线{double_target}元) ｜ "
        f"紧邻下方支撑:{nearest_support['label']}={nearest_support['price']}元({nearest_support['diff_desc']}) ｜ "
        f"紧邻上方压力:{nearest_resistance['label']}={nearest_resistance['price']}元({nearest_resistance['diff_desc']}) ｜ "
        f"台阶状态:{trigger_txt}"
    )

    ui_banner = (
        f"📐 [通达信TROUGHBARS(45)·前复权] 低价 {base_low}元 ({base_date} · +{cur_gain_pct}% · 翻倍线{double_target}元) ｜ "
        f"下方支撑 {nearest_support['price']}元 ({nearest_support['diff_desc']}) ｜ "
        f"上方压力 {nearest_resistance['price']}元 ({nearest_resistance['diff_desc']})"
    )

    return {
        "base_low": base_low,
        "base_date": base_date,
        "bars_ago": bars_ago,
        "anchor_mode": anchor_mode,
        "cur_gain_pct": cur_gain_pct,
        "mid_step": mid_step,
        "double_target": double_target,
        "nearest_support": nearest_support,
        "nearest_resistance": nearest_resistance,
        "support_nearby": support_nearby,
        "resistance_nearby": resistance_nearby,
        "triggers": triggers,
        "relevant_levels": relevant_levels,
        "ui_banner": ui_banner,
        "prompt_block": prompt_block
    }

def compute_ma_trend_score(df: pd.DataFrame) -> pd.DataFrame:
    ma_weights = [
        (5, 10),
        (10, 10),
        (20, 10),
        (60, 20),
        (120, 20),
        (250, 30),
    ]
    total_score = pd.Series(0, index=df.index, dtype="int64")
    for period, weight in ma_weights:
        ma_col = f"ma{period}"
        df[ma_col] = df["close"].rolling(period).mean().round(2)
        cond = (df[ma_col] > df[ma_col].shift(1)).fillna(False)
        cc_col = f"cc_{period}"
        df[cc_col] = np.where(cond, weight, 0)
        total_score = total_score + df[cc_col]
    df["ma_score"] = total_score
    return df

def compute_niuxiong_line(df: pd.DataFrame) -> pd.DataFrame:
    ahc1 = df["close"] * df["vol"]
    vwap_terms = []
    for period in (23, 54, 108, 316):
        ema_amt = ahc1.ewm(span=period, adjust=False).mean()
        ema_vol = df["vol"].ewm(span=period, adjust=False).mean().replace(0, np.nan)
        vwap_terms.append(ema_amt / ema_vol)
    avg_vwap = sum(vwap_terms) / 4.0
    ahc22 = avg_vwap.ewm(span=34, adjust=False).mean()
    df["niuxiong"] = (1.06 * ahc22).round(2)
    return df

def compute_juece_line(df: pd.DataFrame, window: int = 120) -> Dict[str, Any]:
    n = len(df)
    sub = df.tail(window).reset_index(drop=True)
    max_vol = float(sub["vol"].max())
    matched_indices = sub.index[sub["vol"] == max_vol].tolist()
    peak_pos = matched_indices[-1] if matched_indices else (len(sub) - 1)
    bars_ago = (len(sub) - 1) - peak_pos

    peak_row = sub.iloc[peak_pos]
    juece_price = round(float(peak_row["close"]), 2)
    peak_date = str(peak_row["trade_date"])
    peak_vol_wan = round(max_vol / 10000.0, 2)

    cur_close = round(float(df.iloc[-1]["close"]), 2)
    prev_close = round(float(df.iloc[-2]["close"]), 2) if n >= 2 else cur_close
    is_above = cur_close >= juece_price
    diff_pct = round((cur_close - juece_price) / juece_price * 100.0, 2) if juece_price > 0 else 0.0
    sign = "+" if diff_pct > 0 else ""

    if prev_close < juece_price <= cur_close:
        signal_str = f"⚡刚收盘突破({juece_price}元)"
    elif prev_close >= juece_price > cur_close:
        signal_str = f"⚠️收盘跌破({juece_price}元)"
    elif is_above:
        signal_str = f"✅站稳线上({sign}{diff_pct}%)"
    else:
        signal_str = f"❌位于线下({sign}{diff_pct}%)"

    return {
        "juece_price": juece_price,
        "peak_date": peak_date,
        "peak_vol_wan": peak_vol_wan,
        "bars_ago": bars_ago,
        "is_above": is_above,
        "diff_pct": diff_pct,
        "diff_str": f"{sign}{diff_pct}%",
        "signal_str": signal_str
    }



def analyze_four_core_modules(df: pd.DataFrame, freq: str = "d") -> Dict[str, Any]:
    """四大独立技术模块：威科夫量价、道氏结构、波浪/Fibonacci、OBV能量潮。轻量、规则透明，不把启发式结果包装成确定预测。"""
    n = len(df)
    if n < 8:
        msg = "样本不足（至少8根K线），暂不输出结构结论"
        return {"wyckoff": msg, "dow": msg, "wave_fib": msg, "obv": msg, "html": ""}
    d = df.tail(min(n, 180 if freq == "d" else 100)).reset_index(drop=True)
    last = d.iloc[-1]
    close = float(last["close"]); high = float(last["high"]); low = float(last["low"])
    vol_raw = pd.to_numeric(last.get("vol", 0), errors="coerce")
    vol = float(vol_raw) if pd.notna(vol_raw) else 0.0
    vma5 = float(d["vol"].tail(5).mean()) if float(d["vol"].tail(5).mean()) > 0 else 0
    vratio = vol / vma5 if vma5 else 0
    body = abs(float(last["close"])-float(last["open"])) / max(abs(float(last["open"])), 1e-9)
    upper = (high-max(float(last["open"]),close))/max(close,1e-9)
    lower = (min(float(last["open"]),close)-low)/max(close,1e-9)
    rng = max(high-low,1e-9)
    close_pos = (close-low)/rng

    # 1. Wyckoff: 45K range context + effort/result + candle location
    box = d.tail(min(45,len(d)))
    box_hi=float(box["high"].max()); box_lo=float(box["low"].min())
    box_pos=(close-box_lo)/max(box_hi-box_lo,1e-9)
    wyckoff="区间中部：供需暂时平衡，等待突破/跌破确认"
    if vratio >= 1.5 and body < 0.012 and upper > 0.025 and close_pos < 0.65:
        wyckoff="放量但涨幅有限/上影明显：疑似供给压制或派发，需后续K线确认"
    elif vratio >= 1.5 and close_pos > 0.78 and close > float(d.iloc[-2]["high"]):
        wyckoff="放量收于高位并越过前高：需求占优，候选SOS/有效突破（观察回踩）"
    elif vratio <= 0.75 and close >= float(d.iloc[-6:]["close"].min()) and lower > 0.018:
        wyckoff="缩量下探后收回、下影较长：候选Spring/测试供给，尚需反弹确认"
    elif vratio <= 0.75 and close < float(d.iloc[-2]["close"]):
        wyckoff="缩量回落：卖压暂缓，但不等同于底部反转"
    elif close < box_lo * 1.005:
        wyckoff="跌出近45K区间下沿：供给占优，关注回抽能否收复"
    elif close > box_hi * 0.995:
        wyckoff="逼近/突破近45K区间上沿：需求测试区，警惕假突破"
    wyckoff_detail=f"45K区间 {box_lo:.2f}–{box_hi:.2f}元，位置{box_pos*100:.1f}%；当日量/5均量={vratio:.2f}，实体={body*100:.2f}%，上/下影={upper*100:.1f}%/{lower*100:.1f}%"

    # 2. Dow: use swing highs/lows from a modest percentage threshold
    piv=find_zigzag_pivots(d, zigzag_pct=8.0 if freq=="d" else 3.0)
    hp=[x for x in piv if x.get("type","").startswith("H")]
    lp=[x for x in piv if x.get("type","").startswith("L")]
    ht="?"; lt="?"
    if len(hp)>=2: ht="HH" if hp[-1]["price"]>hp[-2]["price"]*1.003 else ("LH" if hp[-1]["price"]<hp[-2]["price"]*0.997 else "EQH")
    if len(lp)>=2: lt="HL" if lp[-1]["price"]>lp[-2]["price"]*1.003 else ("LL" if lp[-1]["price"]<lp[-2]["price"]*0.997 else "EQL")
    defense=round(float(lp[-1]["price"]),2) if lp else round(float(d["low"].tail(20).min()),2)
    ceiling=round(float(hp[-1]["price"]),2) if hp else round(float(d["high"].tail(20).max()),2)
    if ht=="HH" and lt=="HL": dow="上升结构（HH+HL）"
    elif ht=="LH" and lt=="LL": dow="下降结构（LH+LL）"
    elif ht=="LH" and lt=="HL": dow="收敛整理（LH+HL）"
    elif ht=="HH" and lt=="LL": dow="波动扩张（HH+LL），方向分歧"
    else: dow=f"结构过渡/未确认（波峰{ht}、波谷{lt}）"
    if close < defense: dow += f"；收盘跌破结构防守位{defense:.2f}元，结构转弱"
    elif close > ceiling: dow += f"；收盘突破最近波峰{ceiling:.2f}元，等待有效站稳"
    dow_detail=f"最近波峰序列：{hp[-2]['price']:.2f}→{hp[-1]['price']:.2f}（{ht}）" if len(hp)>=2 else "波峰样本不足"
    dow_detail += f"；最近波谷序列：{lp[-2]['price']:.2f}→{lp[-1]['price']:.2f}（{lt}）" if len(lp)>=2 else "；波谷样本不足"
    dow_detail += f"；结构防守位{defense:.2f}元 / 突破观察位{ceiling:.2f}元"

    # 3. Quantified Elliott/Fib: only score recent alternating pivots, explicitly probabilistic
    wave="波段拐点不足，浪型不强行标注"
    fib="暂无可靠锚点"
    if len(piv)>=4:
        legs=[]
        for a,b in zip(piv[-5:-1],piv[-4:]):
            legs.append({"dir":1 if b["price"]>a["price"] else -1,"a":float(a["price"]),"b":float(b["price"]),"move":abs(float(b["price"])-float(a["price"])),"date":str(b["date"])})
        ups=[x for x in legs if x["dir"]==1]
        if len(legs)>=3 and legs[-1]["dir"]==-1 and ups:
            impulse=ups[-1]; retr=(impulse["b"]-close)/max(impulse["move"],1e-9)
            r382=impulse["b"]-impulse["move"]*.382; r500=impulse["b"]-impulse["move"]*.5; r618=impulse["b"]-impulse["move"]*.618
            fib=f"最近上升波段 {impulse['a']:.2f}→{impulse['b']:.2f}；回撤参考0.382={r382:.2f}、0.500={r500:.2f}、0.618={r618:.2f}元；当前回撤约{retr*100:.1f}%"
            wave="最近波段呈上行后回调；仅作波浪候选结构，不足以确认浪级/完整1-5浪"
        elif ups:
            u=ups[-1]; wave="最近可识别上升波段，需更多拐点判断推动/修正浪"
            fib=f"上升波段 {u['a']:.2f}→{u['b']:.2f}；回撤位0.382={u['b']-u['move']*.382:.2f}、0.500={u['b']-u['move']*.5:.2f}、0.618={u['b']-u['move']*.618:.2f}元；扩展1.000={u['a']+u['move']:.2f}、1.618={u['a']+u['move']*1.618:.2f}元"
    wave += "；浪型置信度：低/中（ZigZag拐点受阈值影响）"

    # 4. OBV: normalized slope and price/OBV confirmation over 20 bars
    obv=d["obv"].astype(float) if "obv" in d else (np.sign(d["close"].diff().fillna(0))*d["vol"]).cumsum()/10000
    obv_slope=float(obv.iloc[-1]-obv.iloc[-min(20,len(obv))])
    p20=float(d["close"].iloc[-1]-d["close"].iloc[-min(20,len(d))])
    obv_signal="价格与OBV方向基本同步"
    if p20>0 and obv_slope<0: obv_signal="价格走高但OBV回落：资金确认偏弱，候选顶背离"
    elif p20<0 and obv_slope>0: obv_signal="价格走低但OBV抬升：候选底背离/吸收卖压"
    elif p20>0 and obv_slope>0: obv_signal="价格与OBV同步上行：量能确认偏多"
    elif p20<0 and obv_slope<0: obv_signal="价格与OBV同步下行：量能确认偏空"
    obv_detail=f"20根窗口价格变化{p20:+.2f}元，OBV变化{obv_slope:+.2f}万股；OBV10均线={float(d['obv_ma10'].iloc[-1]):.2f}（若字段可用）" if "obv_ma10" in d and pd.notna(d["obv_ma10"].iloc[-1]) else f"20根窗口价格变化{p20:+.2f}元，OBV变化{obv_slope:+.2f}万股"

    # Cross-check layer: score direction only when independent modules agree; disagreements remain explicitly neutral.
    scores = {
        "wyckoff": 1 if any(k in wyckoff for k in ("需求占优", "候选SOS", "Spring/测试供给")) else (-1 if any(k in wyckoff for k in ("供给占优", "供给压制", "派发")) else 0),
        "dow": 1 if "上升结构" in dow or "有效站稳" in dow else (-1 if "下降结构" in dow or "结构转弱" in dow else 0),
        "wave": 1 if "上行" in wave or "上升波段" in wave else (-1 if "下行" in wave else 0),
        "obv": 1 if "同步上行" in obv_signal or "量能确认偏多" in obv_signal else (-1 if "同步下行" in obv_signal or "量能确认偏空" in obv_signal else 0)
    }
    total_score = sum(scores.values())
    valid_count = sum(1 for v in scores.values() if v != 0)
    if valid_count < 2 or abs(total_score) <= 1:
        consensus = "多模块方向未形成有效共识：当前以观察为主，避免单一指标定方向"
        stance = "中性 / 等待确认"
    elif total_score >= 2:
        consensus = f"四模块交叉验证偏多（方向分 {total_score:+d}/4）：关注结构突破后的量价跟随与回踩确认"
        stance = "偏多观察"
    else:
        consensus = f"四模块交叉验证偏空（方向分 {total_score:+d}/4）：关注结构支撑失守及反弹量能是否不足"
        stance = "偏空观察"
    core_summary = f"【9.1四模块综合】{stance}。{consensus}。威科夫/道氏/波浪/OBV方向分={scores['wyckoff']}/{scores['dow']}/{scores['wave']}/{scores['obv']}；这是规则化辅助研判，不是价格预测。"
    rows=[("威科夫量价",wyckoff,wyckoff_detail),("道氏结构",dow,dow_detail),("波浪定量 / 斐波那契",wave,fib),("OBV能量潮",obv_signal,obv_detail),("四模块交叉验证",stance,consensus)]
    html='<div class="py-quant-card"><div class="py-quant-title">🧭 9.1 四大主分析模块（量价/结构/波浪/资金交叉验证）</div><table class="q-table"><thead><tr><th>模块</th><th>当前判读</th><th>定量依据 / 关键参考</th></tr></thead><tbody>'
    html+=''.join(f'<tr><td><b>{a}</b></td><td>{b}</td><td style="font-size:.78rem">{c}</td></tr>' for a,b,c in rows)
    html+='</tbody></table><div class="q-trig-muted">说明：波浪计数与威科夫事件属于规则启发式识别；关键位需用后续收盘、成交量和更高周期验证，不构成投资建议。</div></div>'
    return {"wyckoff":wyckoff+"；"+wyckoff_detail,"dow":dow+"；"+dow_detail,"wave_fib":wave+"；"+fib,"obv":obv_signal+"；"+obv_detail,"summary":core_summary,"html":html}


def build_deep_quant_signals(
    df: pd.DataFrame,
    pct_info: Dict[str, Any],
    core_obs: Dict[str, Any],
    idx_bench: Dict[str, Any],
    dow_wave: Dict[str, Any]
) -> str:
    """
    Python 毫秒级预计算深度量化逻辑标签：
    1. OBV 顶/底背离检测
    2. 近60/120日大箱体分位与活跃K线统计
    3. 实时盈亏比（上方空间 ÷ 下方止损空间）
    4. 相对大盘 Alpha 强弱对照
    5. 道氏结构与波浪定量全拆解
    """
    n = len(df)
    cur_close = core_obs["cur_close"]

    # 1. OBV 背离检测
    obv_signal = "OBV与股价同步运行，未见显著顶底背离"
    if n >= 60:
        recent_20 = df.tail(20)
        prior_40 = df.iloc[-60:-20]
        r_high, p_high = float(recent_20["high"].max()), float(prior_40["high"].max())
        r_obv_max, p_obv_max = float(recent_20["obv"].max()), float(prior_40["obv"].max())
        r_low, p_low = float(recent_20["low"].min()), float(prior_40["low"].min())
        r_obv_min, p_obv_min = float(recent_20["obv"].min()), float(prior_40["obv"].min())

        if r_high > p_high * 1.01 and r_obv_max < p_obv_max:
            obv_signal = "⚠️【OBV顶背离预警】近20日股价创60日新高但OBV未同步新高，谨防虚拉诱多"
        elif r_low < p_low * 0.99 and r_obv_min > p_obv_min:
            obv_signal = "🔥【OBV底背离信号】近20日股价下探新低但OBV重心抬高，主力暗中吸筹迹象"
        elif r_high >= p_high and r_obv_max >= p_obv_max:
            obv_signal = "✅【OBV量价齐升】近20日股价与OBV同步创60日新高，资金真金白银流入"

    # 2. 近120日箱体位置与近20日K线活度
    box_sub = df.tail(120)
    box_high = round(float(box_sub["high"].max()), 2)
    box_low = round(float(box_sub["low"].min()), 2)
    box_pos = round((cur_close - box_low) / (box_high - box_low) * 100.0, 1) if box_high > box_low else 50.0
    if box_pos >= 85:
        box_zone = f"近120日箱体顶部({box_pos}%分位，高点{box_high}元，谨防前高套牢抛压)"
    elif box_pos <= 25:
        box_zone = f"近120日箱体底部({box_pos}%分位，低点{box_low}元，处于超跌/筑底区)"
    else:
        box_zone = f"近120日箱体中枢({box_pos}%分位，区间{box_low}~{box_high}元)"

    sub_20 = df.tail(20)
    big_up_cnt = int((sub_20["pct_chg"] >= 5.0).sum())
    big_dn_cnt = int((sub_20["pct_chg"] <= -5.0).sum())
    vol_expand_cnt = int((sub_20["vol_ratio"] >= 1.2).sum())
    k_activity = f"近20日大阳(>=5%) {big_up_cnt}次 / 大阴(<=-5%) {big_dn_cnt}次 / 放量(>=1.2x) {vol_expand_cnt}天"

    # 3. 实时盈亏比测算
    ns_p = pct_info["nearest_support"]["price"]
    nr_p = pct_info["nearest_resistance"]["price"]
    up_room = max(0.5, round((nr_p - cur_close) / cur_close * 100.0, 2))
    dn_risk = max(0.8, round((cur_close - ns_p) / cur_close * 100.0, 2))
    rr_ratio = round(up_room / dn_risk, 2)
    rr_comment = "盈亏比优秀(适合博弈)" if rr_ratio >= 1.8 else ("盈亏比中性(宜等回踩)" if rr_ratio >= 1.1 else "盈亏比偏低(上方紧邻压力，切勿盲目追高)")

    # 4. 相对大盘强弱 (Alpha)
    alpha_desc = idx_bench.get("desc", "")
    if idx_bench.get("ok") and n >= 21:
        stk_5d = round((cur_close - float(df.iloc[-6]["close"])) / float(df.iloc[-6]["close"]) * 100.0, 2)
        stk_20d = round((cur_close - float(df.iloc[-21]["close"])) / float(df.iloc[-21]["close"]) * 100.0, 2)
        alpha_5d = round(stk_5d - idx_bench["pct_5d"], 2)
        alpha_20d = round(stk_20d - idx_bench["pct_20d"], 2)
        strength_tag = "明显强于大盘" if alpha_5d > 2.0 else ("弱于大盘" if alpha_5d < -2.0 else "同步大盘")
        alpha_desc = f"{idx_bench['desc']}；个股近5日{stk_5d:+.2f}%(超额{alpha_5d:+.2f}%)、近20日{stk_20d:+.2f}%(超额{alpha_20d:+.2f}%) → 【{strength_tag}】"

    return (
        f"• 背离诊断：{obv_signal}\n"
        f"• 箱体活度：{box_zone} ｜ {k_activity}\n"
        f"• 空间盈亏比：上方空间+{up_room}% vs 下方支撑风险-{dn_risk}% → 盈亏比 {rr_ratio}:1（{rr_comment}）\n"
        f"• 大盘对照：{alpha_desc}\n"
        f"{dow_wave['prompt_block']}"
    )

def build_unified_core_observation(df: pd.DataFrame, freq_label: str) -> Dict[str, Any]:
    latest = df.iloc[-1]
    cur_close = round(float(latest["close"]), 2)
    cur_low = round(float(latest["low"]), 2)
    cur_high = round(float(latest["high"]), 2)
    prev_close = round(float(df.iloc[-2]["close"]), 2) if len(df) >= 2 else cur_close

    cur_vol = float(latest["vol"]) if pd.notna(latest["vol"]) else 0.0
    ma5_vol = float(latest["vol_ma5"]) if pd.notna(latest["vol_ma5"]) else 0.0
    ma89_vol = float(latest["vol_ma89"]) if pd.notna(latest["vol_ma89"]) else 0.0

    if ma5_vol > 0:
        ratio_5 = round(cur_vol / ma5_vol, 2)
        diff_5_pct = round((cur_vol - ma5_vol) / ma5_vol * 100.0, 1)
        hit_5 = cur_vol >= ma5_vol
        status_5 = f"✅达标({ratio_5}x, +{diff_5_pct}%)" if hit_5 else f"❌未达({ratio_5}x, {diff_5_pct}%)"
    else:
        ratio_5 = None
        hit_5 = False
        status_5 = "⚠️样本不足"

    if ma89_vol > 0:
        ratio_89 = round(cur_vol / ma89_vol, 2)
        diff_89_pct = round((cur_vol - ma89_vol) / ma89_vol * 100.0, 1)
        hit_89 = cur_vol >= ma89_vol
        status_89 = f"✅达标({ratio_89}x, +{diff_89_pct}%)" if hit_89 else f"❌未达({ratio_89}x, {diff_89_pct}%)"
    else:
        ratio_89 = None
        hit_89 = False
        status_89 = "⚠️样本不足"

    cur_vol_wan = round(cur_vol / 10000.0, 2)
    ma5_wan = round(ma5_vol / 10000.0, 2) if ma5_vol > 0 else 0.0
    ma89_wan = round(ma89_vol / 10000.0, 2) if ma89_vol > 0 else 0.0

    today_score = int(latest["ma_score"])
    if len(df) >= 5:
        five_days_ago_row = df.iloc[-5]
        five_days_ago_score = int(five_days_ago_row["ma_score"])
        five_days_ago_date = str(five_days_ago_row["trade_date"])
    else:
        five_days_ago_score = today_score
        five_days_ago_date = str(latest["trade_date"])

    detail_items = []
    for p, w in [(5, 10), (10, 10), (20, 10), (60, 20), (120, 20), (250, 30)]:
        got = int(latest[f"cc_{p}"])
        ma_val = latest[f"ma{p}"]
        if pd.isna(ma_val):
            detail_items.append(f"MA{p}:0/{w}")
        else:
            arrow = "↑" if got > 0 else "↓"
            detail_items.append(f"MA{p}({ma_val}{arrow}):{got}/{w}")
    score_breakdown_str = " ｜ ".join(detail_items)

    nx_price = float(latest["niuxiong"]) if pd.notna(latest["niuxiong"]) else 0.0
    prev_nx = float(df.iloc[-2]["niuxiong"]) if len(df) >= 2 and pd.notna(df.iloc[-2]["niuxiong"]) else nx_price
    if nx_price > 0:
        nx_diff_pct = round((cur_close - nx_price) / nx_price * 100.0, 2)
        nx_sign = "+" if nx_diff_pct > 0 else ""
        above_nx = cur_close >= nx_price
        nx_slope = "向上" if nx_price >= prev_nx else "走平/向下"
        nx_pos_label = f"线上走牛({nx_sign}{nx_diff_pct}%)" if above_nx else f"线下偏熊({nx_sign}{nx_diff_pct}%)"

        if prev_close < prev_nx and cur_close >= nx_price:
            nx_signal = f"⚡刚收盘突破({nx_price}元)"
        elif prev_close >= prev_nx and cur_close < nx_price:
            nx_signal = f"⚠️刚收盘跌破({nx_price}元)"
        elif above_nx and cur_low <= nx_price * 1.015:
            nx_signal = f"🛡️回踩守住({nx_price}元)"
        elif not above_nx and cur_high >= nx_price:
            nx_signal = f"🚧冲高受阻({nx_price}元)"
        else:
            nx_signal = f"斜率{nx_slope}"
    else:
        nx_diff_pct = 0.0
        above_nx = False
        nx_pos_label = "样本不足"
        nx_signal = ""

    jc_info = compute_juece_line(df, window=120)

    prompt_text = (
        f"牛熊线:{nx_price}元({nx_pos_label},{nx_signal}) ｜ "
        f"决策线(近120K顶格量{jc_info['peak_date']}):{jc_info['juece_price']}元({jc_info['signal_str']}) ｜ "
        f"均线评分:今日{today_score}分/5日前{five_days_ago_score}分(差值{today_score - five_days_ago_score:+d}分) ｜ "
        f"量能:{cur_vol_wan}万股(5均量{status_5},89均量{status_89})"
    )

    tag_5 = f"5均量:{'达标' if hit_5 else '未达'}({ratio_5}x)" if ratio_5 is not None else "5均量:N/A"
    tag_89 = f"89均量:{'达标' if hit_89 else '未达'}({ratio_89}x)" if ratio_89 is not None else "89均量:N/A"
    jc_tag = f"决策线:{jc_info['juece_price']}元({'站上' if jc_info['is_above'] else '线下'}{jc_info['diff_str']})"

    ui_core_banner = (
        f"🐂🐻 牛熊线：{nx_price}元({nx_pos_label})  ｜  "
        f"🧭 {jc_tag}({jc_info['peak_date']})  ｜  "
        f"🎯 当天：{today_score}分 · 五天前：{five_days_ago_score}分  ｜  "
        f"📊 {tag_5} · {tag_89}"
    )

    return {
        "cur_close": cur_close,
        "cur_vol_wan": cur_vol_wan,
        "ma5_wan": ma5_wan,
        "ma89_wan": ma89_wan,
        "hit_5": hit_5,
        "ratio_5": ratio_5,
        "status_5": status_5,
        "hit_89": hit_89,
        "ratio_89": ratio_89,
        "status_89": status_89,
        "today_score": today_score,
        "five_days_ago_score": five_days_ago_score,
        "five_days_ago_date": five_days_ago_date,
        "score_breakdown_str": score_breakdown_str,
        "niuxiong_price": nx_price,
        "niuxiong_diff_pct": nx_diff_pct,
        "above_niuxiong": above_nx,
        "niuxiong_pos_label": nx_pos_label,
        "niuxiong_signal": nx_signal,
        "juece_info": jc_info,
        "ui_core_banner": ui_core_banner,
        "prompt_text": prompt_text
    }

def render_python_quant_tables(
    pct_info: Dict[str, Any],
    core_obs: Dict[str, Any],
    latest_bar: Dict[str, Any],
    dow_wave: Dict[str, Any]
) -> str:
    cur_close = core_obs["cur_close"]
    jc = core_obs["juece_info"]
    ns = pct_info["nearest_support"]
    nr = pct_info["nearest_resistance"]

    level_rows_html = []
    for lv in reversed(pct_info.get("resistance_nearby", [])):
        is_nearest = abs(lv["price"] - nr["price"]) < 1e-4
        tag = '<span class="q-badge q-res">紧邻上方压力</span>' if is_nearest else '<span class="q-badge q-res-sub">上方压力</span>'
        level_rows_html.append(
            f"<tr><td>{tag}</td><td>{lv['label']}</td><td class='q-num q-red'>{lv['price']:.2f}元</td><td>{lv['diff_desc']}</td></tr>"
        )

    level_rows_html.append(
        f"<tr class='q-cur-row'><td><span class='q-badge q-cur'>当前收盘</span></td>"
        f"<td>基准 {pct_info['base_low']:.2f}元 ({pct_info['base_date']} · +{pct_info['cur_gain_pct']}%)</td>"
        f"<td class='q-num'>{cur_close:.2f}元</td><td>翻倍线：{pct_info['double_target']:.2f}元</td></tr>"
    )

    for lv in reversed(pct_info.get("support_nearby", [])):
        is_nearest = abs(lv["price"] - ns["price"]) < 1e-4
        tag = '<span class="q-badge q-sup">紧邻下方支撑</span>' if is_nearest else '<span class="q-badge q-sup-sub">下方支撑</span>'
        level_rows_html.append(
            f"<tr><td>{tag}</td><td>{lv['label']}</td><td class='q-num q-green'>{lv['price']:.2f}元</td><td>{lv['diff_desc']}</td></tr>"
        )

    trig_list = pct_info.get("triggers") or []
    trig_html = (
        f"<div class='q-trig'>⚡ <b>最新K线触发信号：</b>{' ； '.join(trig_list)}</div>"
        if trig_list else
        f"<div class='q-trig-muted'>📍 <b>当前通道位置：</b>运行在下方支撑 <b>{ns['price']:.2f}元</b> 与上方压力 <b>{nr['price']:.2f}元</b> 之间</div>"
    )

    html = f"""
    <div class="py-quant-card">
      <div class="py-quant-title">⚡ 五维量化与台阶线对照矩阵（Python 毫秒级直算 · 全口径前复权）</div>
      <table class="q-table">
        <thead>
          <tr><th>核心维度</th><th>基准 / 关键价位</th><th>当前状态 / 差值</th><th>结构拆解明细</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><b>🌊 道氏与波浪定位</b></td>
            <td class="q-num">底线 {dow_wave['dow_defense']:.2f}元</td>
            <td>{dow_wave['dow_label']}</td>
            <td style="font-size:0.78rem;">{dow_wave['wave_stage']} ｜ {dow_wave['fib_notes']}</td>
          </tr>
          <tr>
            <td><b>🐂🐻 牛熊分界线</b></td>
            <td class="q-num">{core_obs['niuxiong_price']:.2f}元</td>
            <td>{core_obs['niuxiong_pos_label']}</td>
            <td>{core_obs['niuxiong_signal']}（1.06×AHC22）</td>
          </tr>
          <tr>
            <td><b>🧭 顶格量决策线</b></td>
            <td class="q-num">{jc['juece_price']:.2f}元</td>
            <td>{jc['signal_str']}</td>
            <td>近120K顶格量日 {jc['peak_date']}（{jc['peak_vol_wan']}万股）</td>
          </tr>
          <tr>
            <td><b>🎯 均线趋势评分</b></td>
            <td class="q-num">今日 {core_obs['today_score']}分 / 5日前 {core_obs['five_days_ago_score']}分</td>
            <td>差值 {core_obs['today_score'] - core_obs['five_days_ago_score']:+d}分</td>
            <td style="font-size:0.78rem;">{core_obs['score_breakdown_str']}</td>
          </tr>
          <tr>
            <td><b>📊 量能与OBV</b></td>
            <td class="q-num">{core_obs['cur_vol_wan']}万股</td>
            <td>5均量 {core_obs['status_5']}</td>
            <td>89均量 {core_obs['status_89']} ｜ OBV {latest_bar.get('obv')} (均线{latest_bar.get('obv_ma10')})</td>
          </tr>
        </tbody>
      </table>

      <div class="py-sub-title">📐 百分比台阶线对照表（标尺：{pct_info['anchor_mode']} · 中间层基准 {pct_info['mid_step']}元）</div>
      <table class="q-table">
        <thead>
          <tr><th style="width:96px;">多空方向</th><th>百分比台阶</th><th style="width:92px;">前复权价</th><th>与当前价差值</th></tr>
        </thead>
        <tbody>
          {''.join(level_rows_html)}
        </tbody>
      </table>
      {trig_html}
    </div>
    """
    return html



def _trim_cache(cache: dict, max_items: int = 24) -> None:
    """Bound process-local caches to avoid gradual memory growth on 512MB instances."""
    if len(cache) > max_items:
        # Dict insertion order is stable; remove oldest inserted entries.
        for key in list(cache.keys())[:len(cache) - max_items]:
            cache.pop(key, None)


def build_lightweight_market_insights(df: pd.DataFrame) -> Dict[str, Any]:
    """Low-cost technical context: stage, recent levels, trend alignment and risk plan."""
    if df is None or df.empty or len(df) < 20:
        return {"stage": "数据不足", "event": "等待更多K线", "score": 0,
                "supports": [], "resistances": [], "plan": "至少需要20根有效K线"}
    work = df.tail(180)
    close = float(work["close"].iloc[-1])
    low = float(work["low"].tail(30).min())
    high = float(work["high"].tail(30).max())
    ma20 = float(work["close"].rolling(20).mean().iloc[-1])
    ma50 = float(work["close"].rolling(50).mean().iloc[-1]) if len(work) >= 50 else ma20
    ma20_prev = float(work["close"].rolling(20).mean().iloc[-6]) if len(work) >= 26 else ma20
    vol = float(work["vol"].iloc[-1])
    vol5 = float(work["vol"].rolling(5).mean().iloc[-1] or 0)
    pct = float(work["pct_chg"].iloc[-1]) if "pct_chg" in work else 0.0

    score = 50
    score += 15 if close > ma20 else -10
    score += 15 if ma20 > ma50 else -10
    score += 10 if ma20 > ma20_prev else -5
    score += 10 if pct > 0 and vol5 > 0 and vol > vol5 * 1.3 else 0
    score = max(0, min(100, score))
    if close > ma20 > ma50 and ma20 > ma20_prev:
        stage = "偏上升 / 可能处于吸筹后推进阶段"
    elif close < ma20 < ma50 and ma20 < ma20_prev:
        stage = "偏下降 / 派发或下跌阶段风险较高"
    elif abs(close - ma20) / max(close, 0.01) < 0.04:
        stage = "区间整理 / 供需平衡待突破"
    else:
        stage = "趋势转换观察区"

    if vol5 > 0 and vol > vol5 * 1.8 and pct < 0:
        event = "放量下跌：关注供给增加与支撑失守"
    elif vol5 > 0 and vol < vol5 * 0.7 and low < float(work["low"].tail(10).min()) * 1.005:
        event = "缩量试探低位：需等待收复或反转确认"
    elif vol5 > 0 and vol > vol5 * 1.5 and pct > 2:
        event = "放量上攻：观察突破是否有效、后续能否守住"
    elif close > high * 0.995:
        event = "接近30根K线区间上沿，留意突破确认"
    else:
        event = "暂未出现强确认事件，继续观察量价与关键位"

    # Keep levels simple and grounded in recent observed bars.
    supports = sorted({round(low, 2), round(float(work["low"].tail(10).min()), 2)})
    resistances = sorted({round(high, 2), round(float(work["high"].tail(10).max()), 2)})
    stop = round(low * 0.97, 2)
    risk_pct = round((close - stop) / close * 100, 2) if close > 0 else 0
    plan = (f"观察价 {close:.2f}；近30根区间支撑约 {low:.2f}、压力约 {high:.2f}。"
            f"若突破压力需放量并收盘确认；跌破支撑应重新评估。参考风险线 {stop:.2f} "
            f"(约-{risk_pct:.1f}%)，不是个性化投资建议。")
    return {"stage": stage, "event": event, "score": score,
            "supports": supports, "resistances": resistances, "plan": plan,
            "close": round(close, 2), "ma20": round(ma20, 2), "ma50": round(ma50, 2)}


def run_light_backtest(df: pd.DataFrame, max_bars: int = 800) -> Dict[str, Any]:
    """On-demand, capped SMA trend-following test. No parameter sweep or parallel jobs."""
    if df is None or df.empty or len(df) < 60:
        return {"ok": False, "message": "历史K线不足60根，暂无法回测"}
    data = df.tail(max(60, min(int(max_bars), 800))).copy()
    close = pd.to_numeric(data["close"], errors="coerce")
    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()
    # Long-only: hold when MA20 > MA50; signal uses previous bar to avoid look-ahead.
    signal = (ma20 > ma50).shift(1).astype("boolean").fillna(False).astype(float)
    returns = close.pct_change().fillna(0)
    strategy_returns = signal * returns
    equity = (1 + strategy_returns).cumprod()
    buy_hold = (1 + returns).cumprod()
    peak = equity.cummax()
    drawdown = (equity / peak - 1.0)
    trades = int((signal.diff().fillna(signal.iloc[0]) > 0).sum())
    wins = int((strategy_returns[signal > 0] > 0).sum())
    active = int((signal > 0).sum())
    total_pct = float((equity.iloc[-1] - 1) * 100)
    bh_pct = float((buy_hold.iloc[-1] - 1) * 100)
    max_dd = float(drawdown.min() * 100)
    win_rate = round(wins / max(1, active) * 100, 1)
    return {"ok": True, "strategy": "20/50日均线趋势策略（多头持有、无做空）",
            "bars": len(data), "trade_entries": trades, "win_rate": win_rate,
            "strategy_return_pct": round(total_pct, 2),
            "buy_hold_return_pct": round(bh_pct, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "note": "简化历史统计，未计手续费、滑点、涨跌停及成交约束；不代表未来收益。"}

FREQ_LABELS = {
    "d": "日线",
    "15": "15分钟线",
    "30": "30分钟线",
    "60": "60分钟线"
}

def _get_or_build_base_df(ts_code: str, bs_code: str, sina_code: str, freq: str) -> tuple:
    base_key = (ts_code, freq, "v9.110")
    now_ts = time.time()
    ttl = get_dynamic_cache_ttl()
    if base_key in BASE_DF_CACHE:
        cached_ts, cached_df, cached_source, cached_rt = BASE_DF_CACHE[base_key]
        if now_ts - cached_ts < ttl:
            return cached_df, cached_source + " · 极速缓存", cached_rt

    end_dt = get_beijing_now()
    today_str = end_dt.strftime("%Y%m%d")
    trading_now = is_cn_trading_time(end_dt)
    is_realtime_patched = False

    if freq == "d":
        s_str = "20210101"
        hist_key = (ts_code, today_str)

        rt_future = FETCH_POOL.submit(fetch_realtime_quote, ts_code, sina_code) if trading_now else None

        hist_df = None
        source = ""
        if hist_key in HIST_DAY_CACHE:
            hist_df, source = HIST_DAY_CACHE[hist_key]
            source = source + "(全天日线缓存)"
        else:
            try:
                hist_df = fetch_from_tencent_qfq(ts_code, sina_code, s_str, today_str)
                source = "腾讯前复权"
            except Exception:
                hist_df = None

            if hist_df is None:
                try:
                    hist_df = fetch_from_eastmoney_tdx(ts_code, s_str, today_str)
                    source = "通达信同源前复权"
                except Exception:
                    hist_df = None

            if hist_df is None and TUSHARE_TOKEN:
                try:
                    hist_df = fetch_from_tushare(ts_code, s_str, today_str)
                    source = "Tushare前复权"
                except Exception:
                    hist_df = None

            if hist_df is None:
                try:
                    hist_df = fetch_from_baostock(bs_code, s_str, today_str, freq="d")
                    source = "Baostock前复权"
                except Exception as e2:
                    raise HTTPException(status_code=502, detail=f"前复权行情获取失败: {str(e2)}")

            if trading_now:
                settled_df = hist_df[hist_df["trade_date"].astype(str) < today_str].reset_index(drop=True)
                if settled_df.empty:
                    settled_df = hist_df.copy()
                HIST_DAY_CACHE[hist_key] = (settled_df, source)
                hist_df = settled_df
            else:
                HIST_DAY_CACHE[hist_key] = (hist_df.copy(), source)

        df = hist_df.copy()
        if rt_future is not None:
            rt_quote = rt_future.result()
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
        start_dt = end_dt - timedelta(days=90)
        s_str, e_str = start_dt.strftime("%Y%m%d"), today_str
        source = f"Baostock前复权({FREQ_LABELS[freq]})"
        try:
            df = fetch_from_baostock(bs_code, s_str, e_str, freq=freq)
        except Exception as e2:
            raise HTTPException(status_code=502, detail=f"分钟级前复权行情获取失败: {str(e2)}")

    df = lock_tdx_prices(df, ts_code)
    df = compute_ma_trend_score(df)
    df["ma50"] = df["close"].rolling(50).mean().round(2)
    df = compute_niuxiong_line(df)

    df["vol_ma5"] = df["vol"].rolling(5).mean()
    df["vol_ma89"] = df["vol"].rolling(89).mean()
    df["vol_ratio"] = (df["vol"] / df["vol_ma5"]).round(2)
    df["vol_ratio89"] = (df["vol"] / df["vol_ma89"]).round(2)

    df["body_pct"] = ((df["close"] - df["open"]) / df["open"].replace(0, np.nan) * 100.0).fillna(0.0).round(2)
    body_top = np.maximum(df["open"], df["close"])
    body_bot = np.minimum(df["open"], df["close"])
    df["upper_shadow"] = ((df["high"] - body_top) / df["close"].replace(0, np.nan) * 100.0).fillna(0.0).round(2)
    df["lower_shadow"] = ((body_bot - df["low"]) / df["close"].replace(0, np.nan) * 100.0).fillna(0.0).round(2)

    price_diff = df["close"].diff().fillna(0)
    direction = np.where(price_diff > 0, 1, np.where(price_diff < 0, -1, 0))
    df["obv"] = ((direction * df["vol"]).cumsum() / 10000.0).round(2)
    df["obv_ma10"] = df["obv"].rolling(10).mean().round(2)

    BASE_DF_CACHE[base_key] = (now_ts, df, source, is_realtime_patched)
    return df, source, is_realtime_patched



@app.get("/api/backtest")
def backtest_stock(symbol: str, freq: str = "d", max_bars: int = 800):
    """Optional historical backtest endpoint; called only when user enables/runs it."""
    if freq != "d":
        raise HTTPException(status_code=400, detail="轻量回测目前仅支持日线")
    try:
        ts_code, bs_code, sina_code = normalize_code(symbol)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    df, source, _ = _get_or_build_base_df(ts_code, bs_code, sina_code, "d")
    result = run_light_backtest(df, max_bars=max_bars)
    result.update({"symbol": ts_code, "data_source": source, "enabled_on_demand": True})
    return result

@app.get("/api/wyckoff_data")
def get_wyckoff_data(symbol: str, days: int = 120, freq: str = "d", anchor: str = ""):
    try:
        ts_code, bs_code, sina_code = normalize_code(symbol)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if freq not in FREQ_LABELS:
        raise HTTPException(status_code=400, detail=f"不支持的周期类型: {freq}")

    clean_anchor = anchor.strip()
    cache_key = (ts_code, days, freq, clean_anchor, "v9.110")
    now_ts = time.time()
    ttl = get_dynamic_cache_ttl()
    if cache_key in MARKET_CACHE:
        cached_ts, cached_res = MARKET_CACHE[cache_key]
        if now_ts - cached_ts < ttl:
            res_copy = dict(cached_res)
            res_copy["data_source"] = cached_res["data_source"] + " · 极速缓存"
            return res_copy

    idx_future = FETCH_POOL.submit(fetch_index_benchmark) if freq == "d" else None

    df, source, is_realtime_patched = _get_or_build_base_df(ts_code, bs_code, sina_code, freq)
    stock_name = NAME_CACHE.get(ts_code, "")
    display_title = f"{ts_code} {stock_name}".strip()

    core_obs = build_unified_core_observation(df, FREQ_LABELS[freq])
    dow_wave = analyze_dow_and_elliott(df, freq=freq)

    macro_lookback = max(days, 180) if freq == "d" else 150
    macro_block = extract_macro_swings(
        df,
        lookback=macro_lookback,
        zigzag_pct=8.0 if freq == "d" else 3.0
    )

    pct_info = compute_pct_levels(
        df,
        anchor_input=clean_anchor,
        trough_pct=45.0 if freq == "d" else 12.0
    )

    idx_bench = idx_future.result() if idx_future is not None else {"ok": False, "desc": "分钟级分时结构无需大盘对照"}
    # 9.1：四大模块成为主分析体系，不再把旧版重复的OBV/道氏/波浪提示叠加在主结论中。
    core_modules = analyze_four_core_modules(df, freq=freq)
    deep_signals_block = core_modules.get("summary", "四大模块样本不足，暂不形成综合结论")
    light_insights = build_lightweight_market_insights(df)

    # 补充道氏与波浪简报到顶部状态条
    enhanced_core_banner = f"{core_obs['ui_core_banner']}  ｜  🌊 {dow_wave['summary_short']}"

    micro_bars = min(days, 45)
    df_recent = df.tail(micro_bars).copy()
    for col in ["open", "high", "low", "close"]:
        df_recent[col] = df_recent[col].round(2)

    cols_out = [
        "trade_date", "open", "high", "low", "close", "pct_chg",
        "body_pct", "upper_shadow", "lower_shadow",
        "vol_ratio", "vol_ratio89", "obv", "obv_ma10", "ma20"
    ]
    csv_data = df_recent[cols_out].to_csv(index=False)

    raw_last = df_recent.iloc[-1].to_dict()
    latest_bar = {k: (None if pd.isna(v) else v) for k, v in raw_last.items()}
    quant_tables_html = render_python_quant_tables(pct_info, core_obs, latest_bar, dow_wave) + core_modules["html"]

    core_obs_out = dict(core_obs)
    core_obs_out["ui_core_banner"] = enhanced_core_banner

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
        "ohlcv_csv": csv_data,
        "macro_block": macro_block,
        "deep_signals_block": deep_signals_block,
        "dow_wave": dow_wave,
        "core_modules": {k:v for k,v in core_modules.items() if k != "html"},
        "pct_info": pct_info,
        "core_obs": core_obs_out,
        "quant_tables_html": quant_tables_html,
        "light_insights": light_insights
    }
    MARKET_CACHE[cache_key] = (now_ts, result)
    _trim_cache(BASE_DF_CACHE, 8)
    _trim_cache(HIST_DAY_CACHE, 12)
    _trim_cache(MARKET_CACHE, 12)
    _trim_cache(RT_QUOTE_CACHE, 80)
    _trim_cache(NAME_CACHE, 300)
    return result

def call_llm(messages: List[Dict[str, str]], max_tokens: int = 1150) -> str:
    if not LLM_API_KEY:
        raise HTTPException(status_code=500, detail="未在环境变量中配置 ZHIPU_API_KEY / LLM_API_KEY")
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": 0.15,
        "max_tokens": max_tokens
    }
    resp = HTTP_SESSION.post(LLM_BASE_URL, headers=headers, json=payload, timeout=35)
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"大模型 API 调用失败 ({resp.status_code}): {resp.text}")
    resp_json = resp.json()
    try:
        return resp_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise HTTPException(status_code=502, detail=f"大模型返回内容异常: {resp_json}")

def stream_llm(messages: List[Dict[str, str]], max_tokens: int = 1150) -> Generator[str, None, None]:
    if not LLM_API_KEY:
        raise HTTPException(status_code=500, detail="未在环境变量中配置 ZHIPU_API_KEY / LLM_API_KEY")
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": 0.15,
        "max_tokens": max_tokens,
        "stream": True
    }
    with HTTP_SESSION.post(LLM_BASE_URL, headers=headers, json=payload, timeout=35, stream=True) as resp:
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"大模型流式调用失败 ({resp.status_code}): {resp.text}")
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
                delta = obj["choices"][0].get("delta", {}).get("content", "")
                if delta:
                    yield delta
            except Exception:
                continue

LEAN_CORE_PROMPT_SPEC = """【充实实战版输出规范（全篇控制在 580–780 字，信息密度拉满）】
页面紧接着你的下方已由 Python 精确渲染《五维量化与台阶线对照矩阵》，你**绝对不要**画任何 Markdown 表格、**不要**罗列台阶线列表、**不要**重复抄写上方已有的指标数值表！
【五维冲突裁决铁律】：
- 方向底线以**道氏结构+牛熊线**为准（结构未破不轻易猜顶，结构已破不盲目抄底）；
- 若价格走势与量能打架（如道氏创新高/5浪冲高，但出现 OBV 顶背离或放量长上影），**威科夫量价+OBV背离拥有一票否决权**，果断定性为诱多派发；反之若道氏仍偏空但出现威科夫缩量长下影(Spring)+OBV底背离，定性为左侧震仓洗盘；
- 所有价位严格以前复权为准，低于或等于当前价才能叫支撑，高于当前价只能叫压力。

严格按以下 4 部分展开：
1. **威科夫主力行为与量价定性**：给出【真突破站稳 / 假突破诱多 / 回踩蓄势 / 破位走弱】核心定性；结合近 45 日波段演变及近几日实体涨跌、上下影线比例与 5/89 均量比，拆解主力是在放量抢筹（SOS/LPS）、缩量洗盘（ST），还是借大盘波动或长上影滞涨派发（UT/BC）。
2. **OBV 资金流向与道氏/波浪结构定位**：结合背离诊断、道氏高低点序列（HH/HL 或 LH/LL）、道氏量能验证及近 5 段波浪拆解，明确当前所处浪型阶段（如3浪主升、4浪蓄势或5浪背离风险）、道氏结构防守底线与斐波那契共振位，评估相对大盘的独立强弱。
3. **多空双剧本推演与操作定调**：结合实时盈亏比明确给出【空仓观望 / 回踩低吸 / 放量追进 / 逢高减仓】操作定调；分别推演**多头走强剧本**（需满足怎样的放量与站稳条件）与**空头走弱剧本**（出现何种缩量跌破或长上影信号需警惕）。
4. **精准分批买卖、仓位节奏与硬止损卡**：
   - **低吸买点**：回踩 **XX.XX元**（<=当前价的下方台阶/斐波那契支撑）附近缩量企稳分批低吸（给出试仓/加仓节奏）；
   - **突破追击**：放量（大于5均量）收盘站稳 **XX.XX元**（>当前价的上方台阶/道氏颈线/决策线）右侧确认加仓；
   - **硬止损防线**：有效跌破 **XX.XX元**（<=当前价的下方核心支撑/道氏防守底线）无条件止损离场，不抱幻想；
   - **阶段目标**：第一目标看 **XX.XX元**，放量突破后再看 **XX.XX元**。"""

def _build_analyze_context(req: "AnalyzeReq") -> tuple:
    data = get_wyckoff_data(req.symbol, req.days, req.freq, req.anchor)
    lb = data["latest_bar"]
    pct_info = data["pct_info"]
    core_obs = data["core_obs"]
    unit_name = "日" if req.freq == "d" else f"根{data['freq_label']}"

    init_prompt = f"""标的：**{data['display_title']}**（全前复权 · 最新 {lb['trade_date']} 收 **{lb['close']}元**，涨跌 {lb['pct_chg']}%）
宏观骨架：{data['macro_block']}
台阶锚点：{pct_info['prompt_block']}
核心指标：{core_obs['prompt_text']}
五维深度定量诊断（含道氏结构、近5段波浪、OBV背离、盈亏比与大盘对照）：
{data['deep_signals_block']}

近{data['bars_count']}{unit_name}前复权CSV（含实体涨跌body_pct、上下影线upper/lower_shadow、5/89均量比）：
{data['ohlcv_csv']}
用户关注点：{req.question if req.question else '结合45日威科夫量价、OBV背离与道氏波浪定量结构，给出冲突裁决、多空剧本与分批买卖止损'}

{LEAN_CORE_PROMPT_SPEC}"""

    messages = [
        {"role": "system", "content": "你是A股实战派量价操盘手。所有价格严格以前复权为准。页面已自动展示五维指标与台阶线表格，你只输出580-780字深度盘面推演与实战交易参考卡，不写表格、不写客套话、不重复罗列已知数据。严禁把高于当前价的价位写成支撑。"},
        {"role": "user", "content": init_prompt}
    ]
    return data, init_prompt, messages

class AnalyzeReq(BaseModel):
    symbol: str
    days: int = 120
    freq: str = "d"
    anchor: str = ""
    question: str = ""
    code: str = ""

@app.post("/api/analyze")
def analyze_stock(req: AnalyzeReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")

    data, init_prompt, messages = _build_analyze_context(req)
    lb = data["latest_bar"]
    pct_info = data["pct_info"]
    core_obs = data["core_obs"]

    result_text = call_llm(messages, max_tokens=1150)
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
        "pct_banner": pct_info["ui_banner"],
        "core_banner": core_obs["ui_core_banner"],
        "quant_tables_html": data["quant_tables_html"],
        "base_low": pct_info["base_low"],
        "base_date": pct_info["base_date"],
        "elapsed_sec": elapsed,
        "init_prompt": init_prompt,
        "analysis": result_text
    }

@app.post("/api/analyze_stream")
def analyze_stock_stream(req: AnalyzeReq):
    t0 = time.time()
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")

    data, init_prompt, messages = _build_analyze_context(req)
    lb = data["latest_bar"]
    pct_info = data["pct_info"]
    core_obs = data["core_obs"]
    data_elapsed = round(time.time() - t0, 2)

    def event_generator():
        meta_payload = {
            "type": "meta",
            "symbol": data["symbol"],
            "name": data["name"],
            "display_title": data["display_title"],
            "freq": req.freq,
            "freq_label": data["freq_label"],
            "data_source": data["data_source"],
            "latest_date": str(lb["trade_date"]),
            "latest_close": lb["close"],
            "pct_banner": pct_info["ui_banner"],
            "core_banner": core_obs["ui_core_banner"],
            "quant_tables_html": data["quant_tables_html"],
            "init_prompt": init_prompt,
            "data_elapsed_sec": data_elapsed
        }
        yield f"data: {json.dumps(meta_payload, ensure_ascii=False)}\n\n"

        full_chunks = []
        try:
            for token in stream_llm(messages, max_tokens=1150):
                full_chunks.append(token)
                yield f"data: {json.dumps({'type': 'delta', 'content': token}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return

        total_elapsed = round(time.time() - t0, 1)
        done_payload = {
            "type": "done",
            "analysis": "".join(full_chunks),
            "elapsed_sec": total_elapsed
        }
        yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )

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

    latest_snippet = ""
    updated_banner = ""
    updated_core_banner = ""
    updated_tables_html = ""
    try:
        fresh_data = get_wyckoff_data(
            req.symbol,
            days=req.days,
            freq=req.freq,
            anchor=req.anchor
        )
        lb = fresh_data["latest_bar"]
        pct_info = fresh_data["pct_info"]
        core_obs = fresh_data["core_obs"]
        updated_banner = pct_info["ui_banner"]
        updated_core_banner = core_obs["ui_core_banner"]
        updated_tables_html = fresh_data["quant_tables_html"]
        latest_snippet = (
            f"\n\n【最新前复权状态 ({fresh_data['display_title']}，{lb['trade_date']} 收 {lb['close']}元)】\n"
            f"{pct_info['prompt_block']} ｜ {core_obs['prompt_text']}\n"
            f"{fresh_data['deep_signals_block']}\n"
            f"【追问铁律】页面已展示台阶线与五维指标表格，**不要**输出任何表格，**不要**重复罗列指标，用 250–350 字实战大白话直接剖析用户问题，并给出具体的分批买卖触发位与硬止损位（低于当前价才是支撑，高于当前价才是压力）。"
        )
    except Exception:
        latest_snippet = "\n\n（全前复权推演：不写表格，直接250-350字大白话回答并给出买卖与止损价位）"

    patched_messages = [dict(m) for m in req.messages]
    if patched_messages and patched_messages[-1]["role"] == "user":
        patched_messages[-1]["content"] += latest_snippet

    full_messages = [
        {"role": "system", "content": "你是A股实战派操盘手。所有价格严格以前复权为准。低于当前价才是支撑，高于当前价只能叫压力。追问回答控制在250-350字，不画表格、不重复罗列状态栏数据，直接给出深度推演与买卖止损价。"}
    ] + patched_messages

    reply = call_llm(full_messages, max_tokens=700)
    elapsed = round(time.time() - t0, 1)
    return {
        "reply": reply,
        "elapsed_sec": elapsed,
        "pct_banner": updated_banner,
        "core_banner": updated_core_banner,
        "quant_tables_html": updated_tables_html
    }

@app.get("/", response_class=HTMLResponse)
def index_page():
    return r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<title>A股研判终端</title>
<style>
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; max-width: 940px; margin: 0 auto; padding: 12px 12px calc(94px + env(safe-area-inset-bottom)); line-height: 1.5; font-size: 15px; }
  h1 { color: #38bdf8; font-size: 1.15rem; margin: 0 0 10px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 6px; }
  .card { background: #1e293b; padding: 12px 14px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); margin-bottom: 12px; }
  .control-grid { display: grid; grid-template-columns: 140px 1fr 160px 140px; gap: 8px; margin-bottom: 8px; }
  .sub-inputs { display: grid; grid-template-columns: 245px 1fr; gap: 8px; }
  input, select, button, textarea { min-height: 42px; padding: 8px 10px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; font-size: 16px; touch-action: manipulation; width: 100%; min-width: 0; }
  button { background: #0284c7; border: none; font-weight: bold; cursor: pointer; transition: 0.2s; white-space: nowrap; }
  button:hover { background: #0369a1; }
  button:disabled { background: #475569; cursor: not-allowed; opacity: 0.8; }
  .btn-sec { background: #334155; font-weight: normal; font-size: 0.84rem; min-height: 36px; padding: 6px 10px; }
  .btn-sec:hover { background: #475569; }
  .btn-guide { background: #1e3a8a; color: #93c5fd; border: 1px solid #2563eb; font-weight: bold; font-size: 0.84rem; min-height: 36px; padding: 6px 10px; }
  .btn-guide:hover { background: #1d4ed8; color: #fff; }
  .btn-batch { background: #065f46; color: #a7f3d0; border: 1px solid #10b981; font-weight: bold; font-size: 0.84rem; min-height: 36px; padding: 6px 10px; }
  .btn-batch:hover { background: #047857; color: #fff; }
  .btn-danger { background: #7f1d1d; font-weight: normal; font-size: 0.84rem; min-height: 36px; padding: 6px 10px; }
  .btn-danger:hover { background: #991b1b; }
  .history-bar { display: grid; grid-template-columns: 1fr auto auto auto auto; gap: 6px; align-items: center; padding-top: 8px; border-top: 1px dashed #334155; margin-top: 8px; }
  .history-bar select { min-height: 36px; padding: 6px 8px; background: #0f172a; }
  .guide-drawer { display: none; margin-top: 10px; padding: 10px 12px; background: #0f172a; border: 1px solid #2563eb; border-radius: 8px; font-size: 0.88rem; line-height: 1.52; }
  .guide-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 8px; margin-top: 6px; }
  .guide-item { background: #1e293b; padding: 8px 10px; border-radius: 6px; border-left: 3px solid #38bdf8; }
  .guide-item strong { color: #fbbf44; display: block; margin-bottom: 2px; font-size: 0.9rem; }
  .guide-item span { color: #cbd5e1; font-size: 0.84rem; }
  .batch-panel { display: none; background: #1e293b; border: 1px solid #10b981; border-radius: 10px; padding: 10px 14px; margin-bottom: 12px; }
  .batch-header { display: flex; justify-content: space-between; align-items: center; font-size: 0.88rem; color: #6ee7b7; font-weight: bold; margin-bottom: 8px; flex-wrap: wrap; gap: 6px; }
  .batch-pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .batch-pill { background: #0f172a; border: 1px solid #334155; color: #cbd5e1; border-radius: 6px; padding: 5px 10px; font-size: 0.82rem; cursor: pointer; display: inline-flex; align-items: center; gap: 5px; width: auto; min-height: 32px; font-weight: normal; }
  .batch-pill.active { border-color: #38bdf8; background: #172554; color: #fff; font-weight: bold; }
  .batch-pill.done { border-color: #10b981; }
  .batch-pill.err { border-color: #ef4444; color: #fca5a5; }
  .modal-mask { display: none; position: fixed; inset: 0; background: rgba(2, 6, 23, 0.78); z-index: 200; align-items: center; justify-content: center; padding: 14px; }
  .modal-card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; max-width: 520px; width: 100%; padding: 16px; box-shadow: 0 12px 30px rgba(0,0,0,0.5); }
  .modal-title { font-size: 1.02rem; font-weight: bold; color: #38bdf8; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
  .modal-textarea { min-height: 110px; resize: vertical; font-family: monospace; font-size: 15px; margin: 8px 0; }
  .modal-actions { display: flex; gap: 8px; justify-content: flex-end; margin-top: 10px; flex-wrap: wrap; }
  .status-wrap { margin-bottom: 10px; display: none; }
  .meta { font-size: 0.82rem; color: #94a3b8; border-bottom: 1px solid #334155; padding-bottom: 6px; display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; }
  .pct-ruler { background: #172554; border: 1px solid #1d4ed8; color: #93c5fd; padding: 7px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: bold; margin-top: 6px; display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }
  .core-ruler { background: #064e3b; border: 1px solid #059669; color: #a7f3d0; padding: 7px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: bold; margin-top: 6px; display: flex; align-items: center; flex-wrap: wrap; gap: 6px; line-height: 1.55; }
  .progress-box { background: #1e293b; border: 1px solid #0284c7; border-radius: 8px; padding: 10px 14px; margin-bottom: 12px; display: none; }
  .progress-head { display: flex; justify-content: space-between; align-items: center; font-size: 0.88rem; color: #38bdf8; margin-bottom: 6px; font-weight: bold; }
  .progress-track { width: 100%; height: 5px; background: #0f172a; border-radius: 999px; overflow: hidden; }
  .progress-fill { height: 100%; width: 5%; background: linear-gradient(90deg, #0284c7, #38bdf8); transition: width 0.25s ease; }
  .progress-sub { font-size: 0.78rem; color: #94a3b8; margin-top: 4px; }
  .msg-box { margin-bottom: 12px; padding: 12px 14px; border-radius: 10px; }
  .msg-ai { background: #1e293b; border-left: 3px solid #38bdf8; }
  .msg-user { background: #172554; border-right: 3px solid #60a5fa; margin-left: 20px; }
  .msg-header { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px dashed #334155; }
  .msg-role { font-size: 0.82rem; color: #94a3b8; font-weight: bold; }

  /* 核心研判与交易参考卡（置于实战研判第一段） */
  .simple-panel { padding: 11px 13px; background: #162032; border: 1px solid #1e3a8a; border-left: 3px solid #38bdf8; border-radius: 8px; margin-bottom: 12px; }
  .simple-panel-title { font-size: 0.9rem; color: #38bdf8; font-weight: bold; margin-bottom: 7px; padding-bottom: 5px; border-bottom: 1px solid #1e293b; display: flex; justify-content: space-between; align-items: center; }

  /* Python 直算量化表格样式（置于实战研判第二段） */
  .py-quant-card { background: #0f172a; border: 1px solid #334155; border-left: 3px solid #10b981; border-radius: 8px; padding: 10px 12px; margin-bottom: 4px; overflow-x: auto; }
  .py-quant-title { font-size: 0.88rem; color: #34d399; font-weight: bold; margin-bottom: 8px; }
  .py-sub-title { font-size: 0.84rem; color: #93c5fd; font-weight: bold; margin: 10px 0 6px; }
  .q-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; margin-bottom: 4px; }
  .q-table th { background: #1e293b; color: #94a3b8; text-align: left; padding: 6px 8px; border-bottom: 1px solid #334155; white-space: nowrap; }
  .q-table td { padding: 6px 8px; border-bottom: 1px solid #1e293b; color: #e2e8f0; vertical-align: middle; }
  .q-num { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: bold; white-space: nowrap; }
  .q-red { color: #f87171; }
  .q-green { color: #34d399; }
  .q-cur-row { background: rgba(56, 189, 248, 0.12); font-weight: bold; }
  .q-badge { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 0.74rem; font-weight: bold; white-space: nowrap; }
  .q-res { background: rgba(239, 68, 68, 0.22); color: #fca5a5; border: 1px solid #ef4444; }
  .q-res-sub { background: rgba(239, 68, 68, 0.1); color: #fca5a5; }
  .q-sup { background: rgba(16, 185, 129, 0.22); color: #6ee7b7; border: 1px solid #10b981; }
  .q-sup-sub { background: rgba(16, 185, 129, 0.1); color: #6ee7b7; }
  .q-cur { background: #0284c7; color: #fff; }
  .q-trig { margin-top: 6px; padding: 6px 8px; background: rgba(245, 158, 11, 0.14); border: 1px solid #d97706; border-radius: 6px; color: #fcd34d; font-size: 0.81rem; }
  .q-trig-muted { margin-top: 6px; padding: 5px 8px; background: #1e293b; border-radius: 6px; color: #94a3b8; font-size: 0.8rem; }

  .msg-body h2, .msg-body h3, .msg-body h4 { color: #7dd3fc; margin: 9px 0 4px; font-size: 1.0rem; border-bottom: 1px solid #334155; padding-bottom: 2px; }
  .msg-body h2:first-child, .msg-body h3:first-child { margin-top: 2px; }
  .msg-body p { margin: 4px 0; }
  .msg-body strong { color: #fbbf44; }
  .msg-body ul, .msg-body ol { padding-left: 18px; margin: 4px 0; }
  .msg-body li { margin-bottom: 6px; line-height: 1.58; }
  #chat-bar { position: fixed; bottom: 0; left: 0; right: 0; background: #0b1120; border-top: 1px solid #334155; padding: 8px 12px calc(8px + env(safe-area-inset-bottom)); z-index: 100; box-shadow: 0 -4px 12px rgba(0,0,0,0.4); }
  #chat-inner { max-width: 940px; margin: 0 auto; display: grid; grid-template-columns: 1fr 104px; gap: 8px; }

  @media (max-width: 640px) {
    .control-grid { grid-template-columns: 1fr 1fr; }
    #timeframe { grid-column: 1 / -1; }
    #btn { grid-column: 1 / -1; }
    .sub-inputs { grid-template-columns: 1fr; }
    .history-bar { grid-template-columns: 1fr 1fr; }
    .history-bar select { grid-column: 1 / -1; }
  }
</style>
</head>
<body>
  <h1>
    <span>📈 A股研判终端 <small style="font-size:0.75rem;color:#34d399;font-weight:normal;">⚡四大核心分析版 v9.1.0</small></span>
  </h1>
  <div class="card">
    <div class="control-grid">
      <input id="symbol" type="text" inputmode="numeric" placeholder="代码 (如600519)" value="600519" oninput="schedulePrefetch()">
      <select id="timeframe" onchange="schedulePrefetch()">
        <optgroup label="── 黄金推荐周期 (通达信TROUGHBARS 45%波谷基准) ──">
          <option value="d:120" selected>近 120 交易日 (半年观察窗·推荐)</option>
          <option value="d:60">近 60 交易日 (季度结构观察)</option>
          <option value="d:250">近 250 交易日 (年线大浪背景)</option>
        </optgroup>
        <optgroup label="── 短线微观盯盘 (自动锚定通达信45%波谷低价) ──">
          <option value="d:3">近 3 交易日 (超短异动)</option>
          <option value="d:5">近 5 交易日 (周线微观量价)</option>
          <option value="d:10">近 10 交易日 (双周启动验证)</option>
        </optgroup>
        <optgroup label="── 分钟级分时结构 (盘后历史数据) ──">
          <option value="15:80">15分钟线 · 近80根</option>
          <option value="30:80">30分钟线 · 近80根</option>
          <option value="60:80">60分钟线 · 近80根</option>
        </optgroup>
      </select>
      <input id="code" type="password" placeholder="访问密码">
      <button id="btn" onclick="startAnalysis()">开始四大模块研判</button>
    </div>
    <div class="sub-inputs">
      <input id="anchor" type="text" placeholder="可选覆盖基准: 日期20260409 或 前复权低价">
      <input id="question" type="text" placeholder="可选关注点（所有价格均以前复权为准，如：前复权成本1480被套怎么办？）">
    </div>
    
    <div class="history-bar">
      <select id="history-select" onchange="loadSelectedHistory()">
        <option value="">📂 历史档案：暂无保存记录</option>
      </select>
      <button class="btn-batch" id="batch-open-btn" onclick="openBatchModal()">📥 批量导入(≤5)</button>
      <button class="btn-guide" id="guide-btn" onclick="toggleGuideDrawer()">📖 指标速查</button>
      <button class="btn-sec" onclick="exportMarkdown()">导出MD</button>
      <button class="btn-danger" onclick="deleteCurrentHistory()">删除</button>
    </div>

    <div id="guide-drawer" class="guide-drawer">
      <div style="color:#38bdf8; font-weight:bold; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:4px;">
        <span>💡 五维量价、牛熊线、决策线与通达信 TROUGHBARS(45) 台阶线速查（全口径前复权）</span>
        <span style="font-size:0.78rem; color:#94a3b8; font-weight:normal;">口诀：站稳牛熊线与顶格量决策线，放量突破台阶线</span>
      </div>
      <div class="guide-grid">
        <div class="guide-item">
          <strong>1. 通达信 TROUGHBARS(L,45,1) 百分比台阶线</strong>
          <span>严格对齐通达信前复权递推 <b>TROUGHBARS(L,45,1)</b> 波谷低价（含中间层基准与翻倍线）；低于当前价为<b>下方支撑</b>，高于当前价为<b>上方压力</b>。</span>
        </div>
        <div class="guide-item">
          <strong>2. 牛熊线 & 顶格量决策线 & 评分 & 双均量</strong>
          <span><b>牛熊线(1.06×AHC22)</b>定中长线多空；<b>决策线</b>取近120周期最大成交量K线的收盘价，收盘站上即解放半年顶格套牢盘；<b>当天/五天前评分</b>看均线斜率；<b>5日/89日均量</b>看资金水位。</span>
        </div>
        <div class="guide-item">
          <strong>3. 威科夫量价（45K微观显微镜）</strong>
          <span>看成交量和K线实体/影线是否匹配。<b>真突破</b>必须放量长阳站稳；如果<b>成交量暴增但股价滞涨/长上影</b>，往往是主力派发出货；<b>缩量回踩不破前低</b>则是主力洗盘。</span>
        </div>
        <div class="guide-item">
          <strong>4. OBV 能量潮（资金测谎仪）</strong>
          <span><b>OBV 同步创新高</b>说明资金真流入；若<b>股价创新高但 OBV 没创新高（顶背离）</b>，拥有一票否决权，说明虚拉诱多，极易假突破回落。</span>
        </div>
        <div class="guide-item">
          <strong>5. 道氏结构（高低点序列+防守底线）</strong>
          <span>定量统计波峰(HH/LH)与波谷(HL/LL)序列及波段均量验证。<b>有效跌破最近波谷防守底线</b>即宣告上升结构破坏，必须果断止损。</span>
        </div>
        <div class="guide-item">
          <strong>6. 波浪定量（5段拆解+斐波那契）</strong>
          <span>定量校验浪2回撤率、浪3主升倍数、浪4重叠与浪5量能衰减，并自动算出 <b>0.382/0.500/0.618 回撤位</b>与 <b>1.382/1.618 扩展目标位</b>。</span>
        </div>
      </div>
    </div>
  </div>

  <!-- 批量队列看板 -->
  <div id="batch-panel" class="batch-panel">
    <div class="batch-header">
      <span id="batch-status-text">📦 批量队列（2并发稳态执行，点击标签切换对应个股研判）</span>
      <button class="btn-sec" style="width:auto;min-height:28px;padding:3px 8px;font-size:0.78rem;" onclick="closeBatchPanel()">关闭队列栏</button>
    </div>
    <div id="batch-pills" class="batch-pills"></div>
  </div>

  <!-- 批量导入弹窗 -->
  <div id="batch-modal" class="modal-mask" onclick="if(event.target===this) closeBatchModal()">
    <div class="modal-card">
      <div class="modal-title">
        <span>📥 批量导入股票代码（最多 5 只）</span>
        <span style="font-size:0.78rem;color:#94a3b8;font-weight:normal;">2并发稳态队列 · 自动去重</span>
      </div>
      <div style="font-size:0.84rem;color:#cbd5e1;">
        支持直接粘贴代码（换行、空格、逗号分隔，如 <code>600519, 002708, 301287</code>），或上传 <code>.txt</code> / <code>.csv</code> 文件（超出5只自动取前5只）：
      </div>
      <textarea id="batch-text" class="modal-textarea" placeholder="示例：&#10;600519&#10;002708&#10;301287, 688981, 000001"></textarea>
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
        <label style="font-size:0.82rem;color:#93c5fd;cursor:pointer;background:#0f172a;border:1px dashed #3b82f6;padding:6px 10px;border-radius:6px;">
          📄 选择 TXT / CSV 文件导入
          <input id="batch-file" type="file" accept=".txt,.csv,text/plain,text/csv" style="display:none;" onchange="handleBatchFile(event)">
        </label>
        <span id="batch-preview-hint" style="font-size:0.8rem;color:#fbbf44;">当前识别：0 只</span>
      </div>
      <div class="modal-actions">
        <button class="btn-sec" style="width:auto;" onclick="closeBatchModal()">取消</button>
        <button style="width:auto;background:#059669;" onclick="startBatchAnalysis()">开始批量研判 (≤5只)</button>
      </div>
    </div>
  </div>

  <div id="progress-box" class="progress-box">
    <div class="progress-head">
      <span id="progress-stage">⚡ 腾讯前复权直连 + 四大核心分析算表（威科夫/道氏/波浪Fib/OBV）...</span>
      <span id="progress-timer">已耗时 0.0s / 预计 ~2.8s</span>
    </div>
    <div class="progress-track">
      <div id="progress-fill" class="progress-fill"></div>
    </div>
    <div class="progress-sub" id="progress-sub">核心研判与交易参考卡置顶流式生成，下方同步附带五维量化对照矩阵...</div>
  </div>

  <div id="status-wrap" class="status-wrap">
    <div class="meta">
      <span id="meta-text"></span>
      <button class="btn-sec" style="width:auto;" onclick="clearCurrentView()">清空屏幕</button>
    </div>
    <div id="pct-ruler" class="pct-ruler" style="display:none;"></div>
    <div id="core-ruler" class="core-ruler" style="display:none;"></div>
  </div>


  <div class="card" id="insights-card" style="display:none;margin-top:12px;">
    <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
      <strong style="color:#38bdf8;">🧭 结构、关键位与交易风险提示</strong>
      <label style="font-size:.85rem;color:#cbd5e1;display:flex;align-items:center;gap:7px;">
        <input type="checkbox" id="backtest-toggle" onchange="toggleBacktest(this.checked)" style="width:auto;min-height:auto;">
        启用历史回测
      </label>
    </div>
    <div id="insights-content" style="margin-top:10px;color:#cbd5e1;line-height:1.8;"></div>
    <div id="backtest-box" style="display:none;margin-top:12px;border-top:1px solid #334155;padding-top:12px;">
      <button class="btn-sec" style="width:auto;" onclick="runBacktest()">▶ 执行轻量回测（日线最多800根）</button>
      <div id="backtest-result" style="margin-top:10px;color:#cbd5e1;line-height:1.8;"></div>
    </div>
  </div>

  <div id="chat-stream"></div>

  <div id="chat-bar">
    <div id="chat-inner">
      <input id="followup-input" type="text" disabled placeholder="先点上方「开始四大模块研判」或载入档案，即可多轮追问..." onkeydown="if(event.key==='Enter') sendFollowup()">
      <button id="send-btn" disabled onclick="sendFollowup()">同步追问</button>
    </div>
  </div>

<script>
const STORAGE_KEY = 'wyckoff_4d_records_v7';
const MAX_BATCH_COUNT = 5;
const BATCH_CONCURRENCY = 2;

let chatHistory = [];
let currentSymbol = "";
let currentDisplayTitle = "";
let currentFreq = "d";
let currentDays = 120;
let currentAnchor = "";
let currentRecordId = null;
let timerInterval = null;
let batchTasks = [];
let isBatchRunning = false;
let prefetchTimer = null;
let lastPrefetchKey = "";


let backtestEnabled = false;

function toggleBacktest(enabled) {
  backtestEnabled = !!enabled;
  document.getElementById('backtest-box').style.display = backtestEnabled ? 'block' : 'none';
  document.getElementById('backtest-result').innerHTML = backtestEnabled
    ? '回测已启用但尚未运行。点击执行后才会请求历史数据并计算，日线最多800根。'
    : '';
}

function renderLightInsights(info) {
  if (!info) return;
  const card = document.getElementById('insights-card');
  const content = document.getElementById('insights-content');
  card.style.display = 'block';
  content.innerHTML = `
    <div><b>阶段判断：</b>${escapeHtml(info.stage || '暂无')}</div>
    <div><b>量价事件：</b>${escapeHtml(info.event || '暂无')}</div>
    <div><b>趋势评分：</b>${Number(info.score || 0)}/100（技术条件评分，不是胜率）</div>
    <div><b>均线：</b>MA20 ${info.ma20 ?? '--'} ｜ MA50 ${info.ma50 ?? '--'} ｜ 现价 ${info.close ?? '--'}</div>
    <div><b>支撑参考：</b>${(info.supports || []).join(' / ') || '--'}　<b>压力参考：</b>${(info.resistances || []).join(' / ') || '--'}</div>
    <div><b>计划提示：</b>${escapeHtml(info.plan || '')}</div>`;
}
function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({
    '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
  }[ch]));
}
async function runBacktest() {
  if (!backtestEnabled) return;
  const symbol = document.getElementById('symbol').value.trim().split('.')[0];
  const resultEl = document.getElementById('backtest-result');
  resultEl.innerText = '正在执行轻量回测，请稍候…';
  try {
    const resp = await fetch(`/api/backtest?symbol=${encodeURIComponent(symbol)}&freq=d&max_bars=800`);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || '回测请求失败');
    if (!data.ok) { resultEl.innerText = data.message || '历史数据不足'; return; }
    resultEl.innerHTML = `
      <div><b>策略：</b>${escapeHtml(data.strategy)}</div>
      <div><b>样本K线：</b>${data.bars} ｜ <b>入场次数：</b>${data.trade_entries} ｜ <b>持仓日正收益占比：</b>${data.win_rate}%</div>
      <div><b>策略累计收益：</b>${data.strategy_return_pct}% ｜ <b>买入持有：</b>${data.buy_hold_return_pct}%</div>
      <div><b>最大回撤：</b>${data.max_drawdown_pct}%</div>
      <div style="color:#fbbf24;font-size:.82rem;">${escapeHtml(data.note)}</div>`;
  } catch (err) {
    resultEl.innerText = '回测失败：' + (err.message || '未知错误');
  }
}

function schedulePrefetch() {
  if (prefetchTimer) clearTimeout(prefetchTimer);
  prefetchTimer = setTimeout(() => {
    const raw = document.getElementById('symbol').value.trim().split('.')[0];
    if (!/^(?:60|68|00|30|8|4|92)\d{4}$/.test(raw)) return;
    const tfVal = document.getElementById('timeframe').value;
    const [freq, daysStr] = tfVal.split(':');
    const key = `${raw}:${freq}:${daysStr}`;
    if (key === lastPrefetchKey) return;
    lastPrefetchKey = key;
    fetch(`/api/wyckoff_data?symbol=${encodeURIComponent(raw)}&days=${daysStr}&freq=${encodeURIComponent(freq)}`)
      .then(r => r.ok ? r.json() : null).then(d => d && renderLightInsights(d.light_insights)).catch(() => {});
  }, 250);
}

function parseStockCodes(rawText) {
  if (!rawText) return [];
  const matches = rawText.match(/(?:60|68|00|30|8|4|92)\d{4}/g) || [];
  const seen = new Set();
  const unique = [];
  for (const c of matches) {
    if (!seen.has(c)) {
      seen.add(c);
      unique.push(c);
    }
  }
  return unique;
}

function updateBatchPreview() {
  const txt = document.getElementById('batch-text').value;
  const codes = parseStockCodes(txt);
  const hint = document.getElementById('batch-preview-hint');
  if (codes.length > MAX_BATCH_COUNT) {
    hint.innerText = `识别到 ${codes.length} 只（超限，将截取前 ${MAX_BATCH_COUNT} 只：${codes.slice(0, MAX_BATCH_COUNT).join(', ')}）`;
  } else {
    hint.innerText = `当前识别：${codes.length} 只${codes.length ? '（' + codes.join(', ') + '）' : ''}`;
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const ta = document.getElementById('batch-text');
  if (ta) ta.addEventListener('input', updateBatchPreview);
});

function openBatchModal() {
  if (isBatchRunning) return alert('当前批量队列正在运行中，请稍候...');
  document.getElementById('batch-modal').style.display = 'flex';
  updateBatchPreview();
  document.getElementById('batch-text').focus();
}

function closeBatchModal() {
  document.getElementById('batch-modal').style.display = 'none';
}

function handleBatchFile(evt) {
  const file = evt.target.files && evt.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    const content = String(e.target.result || '');
    const ta = document.getElementById('batch-text');
    ta.value = ta.value.trim() ? (ta.value.trim() + '\n' + content) : content;
    updateBatchPreview();
  };
  reader.readAsText(file, 'utf-8');
  evt.target.value = '';
}

function closeBatchPanel() {
  if (isBatchRunning) return alert('批量任务尚未完成，暂时无法关闭');
  document.getElementById('batch-panel').style.display = 'none';
}

function renderBatchPills() {
  const container = document.getElementById('batch-pills');
  const statusEl = document.getElementById('batch-status-text');
  const doneCnt = batchTasks.filter(t => t.status === 'done' || t.status === 'error').length;
  statusEl.innerText = isBatchRunning
    ? `📦 批量队列运行中 (${doneCnt}/${batchTasks.length} 完成 · 2并发稳态执行)`
    : `✅ 批量队列已完成 (${doneCnt}/${batchTasks.length} · 点击标签查看对应研判)`;

  container.innerHTML = batchTasks.map((t, idx) => {
    let icon = '⏳';
    let cls = 'batch-pill';
    if (t.status === 'running') { icon = '🔄'; cls += ' active'; }
    else if (t.status === 'done') { icon = '✅'; cls += ' done'; }
    else if (t.status === 'error') { icon = '❌'; cls += ' err'; }
    if (t.recordId && t.recordId === currentRecordId) cls += ' active';
    const label = t.displayTitle || t.code;
    return `<button type="button" class="${cls}" onclick="selectBatchTask(${idx})">${icon} ${label}</button>`;
  }).join('');
}

function selectBatchTask(idx) {
  const task = batchTasks[idx];
  if (!task || !task.recordId) return;
  const sel = document.getElementById('history-select');
  sel.value = task.recordId;
  loadSelectedHistory();
  renderBatchPills();
}

async function startBatchAnalysis() {
  const rawTxt = document.getElementById('batch-text').value;
  const allCodes = parseStockCodes(rawTxt);
  if (allCodes.length === 0) {
    return alert('未识别到有效的 6 位 A 股代码（支持 60/68/00/30/8/4/92 开头）');
  }
  const targetCodes = allCodes.slice(0, MAX_BATCH_COUNT);
  closeBatchModal();

  const tfVal = document.getElementById('timeframe').value;
  const [freq, daysStr] = tfVal.split(':');
  const days = parseInt(daysStr);
  const anchor = document.getElementById('anchor').value.trim();
  const question = document.getElementById('question').value.trim();
  const accessCode = document.getElementById('code').value.trim();
  if (accessCode) localStorage.setItem('wyckoff_code', accessCode);

  isBatchRunning = true;
  const mainBtn = document.getElementById('btn');
  const batchOpenBtn = document.getElementById('batch-open-btn');
  mainBtn.disabled = true;
  batchOpenBtn.disabled = true;
  setChatEnabled(false);

  batchTasks = targetCodes.map(c => ({
    code: c,
    displayTitle: c,
    status: 'pending',
    recordId: null,
    errorMsg: ''
  }));

  document.getElementById('batch-panel').style.display = 'block';
  renderBatchPills();

  let cursor = 0;
  let firstShown = false;

  async function worker() {
    while (cursor < batchTasks.length) {
      const idx = cursor++;
      const task = batchTasks[idx];
      task.status = 'running';
      renderBatchPills();
      try {
        const resp = await fetch('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            symbol: task.code,
            days,
            freq,
            anchor,
            question,
            code: accessCode
          })
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || '请求失败');

        const recId = 'rec_' + Date.now() + '_' + idx;
        const msgs = [
          { role: 'user', content: data.init_prompt },
          { role: 'assistant', content: data.analysis }
        ];
        saveRecordWithId(
          recId,
          data.symbol,
          data.display_title || data.symbol,
          data.freq,
          days,
          anchor,
          data.data_source,
          data.latest_date,
          data.latest_close,
          data.pct_banner,
          data.core_banner,
          data.quant_tables_html || '',
          msgs
        );

        task.status = 'done';
        task.displayTitle = data.display_title || data.symbol;
        task.recordId = recId;
        renderBatchPills();

        if (!firstShown) {
          firstShown = true;
          selectBatchTask(idx);
        }
      } catch (err) {
        task.status = 'error';
        task.errorMsg = err.message || '执行失败';
        renderBatchPills();
      }
    }
  }

  const workers = [];
  for (let w = 0; w < Math.min(BATCH_CONCURRENCY, batchTasks.length); w++) {
    workers.push(worker());
  }
  await Promise.all(workers);

  isBatchRunning = false;
  mainBtn.disabled = false;
  batchOpenBtn.disabled = false;
  renderBatchPills();
  if (currentRecordId) setChatEnabled(true);
}

function toggleGuideDrawer() {
  const drawer = document.getElementById('guide-drawer');
  const btn = document.getElementById('guide-btn');
  const isHidden = drawer.style.display === 'none' || drawer.style.display === '';
  drawer.style.display = isHidden ? 'block' : 'none';
  btn.innerText = isHidden ? '🔼 收起速查' : '📖 指标速查';
}

function startTimer(isFollowup = false) {
  stopTimer();
  const startTime = Date.now();
  const pBox = document.getElementById('progress-box');
  const pStage = document.getElementById('progress-stage');
  const pTimer = document.getElementById('progress-timer');
  const pFill = document.getElementById('progress-fill');
  const sendBtn = document.getElementById('send-btn');

  if (!isFollowup) {
    pBox.style.display = 'block';
    pFill.style.width = '25%';
  }

  timerInterval = setInterval(() => {
    const sec = ((Date.now() - startTime) / 1000).toFixed(1);
    const numSec = parseFloat(sec);

    if (isFollowup) {
      sendBtn.innerText = `推演(${sec}s)`;
      return;
    }

    if (numSec <= 0.6) {
      pStage.innerText = '⚡ 阶段 1/2：腾讯前复权直连 + 四大核心分析算表（威科夫/道氏/波浪Fib/OBV）...';
      pTimer.innerText = `已耗时 ${sec}s / 预计 ~2.8s`;
      pFill.style.width = Math.min(55, 25 + numSec * 50) + '%';
    } else {
      pStage.innerText = '🧠 阶段 2/2：多维冲突裁决与实战交易参考卡流式生成中...';
      pTimer.innerText = `已耗时 ${sec}s / 预计 ~3.0s`;
      pFill.style.width = Math.min(96, 55 + (numSec - 0.6) * 14) + '%';
    }
  }, 150);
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

function setChatEnabled(enabled) {
  const input = document.getElementById('followup-input');
  const sendBtn = document.getElementById('send-btn');
  input.disabled = !enabled;
  sendBtn.disabled = !enabled;
  input.placeholder = enabled
    ? '输入追问（如：前复权成本XX被套怎么办、明天怎么看）...'
    : '先点上方「开始四大模块研判」或载入档案，即可多轮追问...';
}

window.onload = () => {
  fetch('/health', { method: 'HEAD' }).catch(() => {});
  schedulePrefetch();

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
    sel.innerHTML = '<option value="">📂 历史档案：暂无保存记录</option>';
    return;
  }
  sel.innerHTML = '<option value="">📂 历史档案恢复 (' + records.length + '条)</option>' +
    records.map(r => {
      const selected = r.id === currentRecordId ? 'selected' : '';
      const turnCount = Math.floor(r.messages.length / 2);
      const tfTag = r.freq === 'd' ? `${r.days}日` : `${r.freq}分`;
      const labelTitle = r.displayTitle || r.symbol;
      return `<option value="${r.id}" ${selected}>[${r.updatedAt}] ${labelTitle} (${tfTag}·收${r.latestClose}·${turnCount}轮)</option>`;
    }).join('');
}

function saveRecordWithId(recId, symbol, displayTitle, freq, days, anchor, dataSource, latestDate, latestClose, pctBanner, coreBanner, quantTablesHtml, messages) {
  const records = getRecords();
  const nowStr = new Date().toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
  const idx = records.findIndex(r => r.id === recId);
  const recordObj = {
    id: recId,
    symbol,
    displayTitle,
    freq,
    days,
    anchor: anchor || "",
    dataSource,
    latestDate,
    latestClose,
    pctBanner: pctBanner || "",
    coreBanner: coreBanner || "",
    quantTablesHtml: quantTablesHtml || "",
    updatedAt: nowStr,
    messages
  };
  if (idx >= 0) {
    records.splice(idx, 1);
  }
  records.unshift(recordObj);
  saveRecords(records);
}

function upsertCurrentRecord(symbol, displayTitle, freq, days, anchor, dataSource, latestDate, latestClose, pctBanner, coreBanner, quantTablesHtml, messages) {
  if (!currentRecordId) {
    currentRecordId = 'rec_' + Date.now();
  }
  saveRecordWithId(currentRecordId, symbol, displayTitle, freq, days, anchor, dataSource, latestDate, latestClose, pctBanner, coreBanner, quantTablesHtml, messages);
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
  currentDays = rec.days || 120;
  currentAnchor = rec.anchor || "";
  chatHistory = rec.messages;

  document.getElementById('symbol').value = rec.symbol.split('.')[0];
  document.getElementById('anchor').value = currentAnchor;
  const tfSelect = document.getElementById('timeframe');
  const targetVal = `${currentFreq}:${rec.days}`;
  if ([...tfSelect.options].some(o => o.value === targetVal)) {
    tfSelect.value = targetVal;
  }

  const statusWrap = document.getElementById('status-wrap');
  const metaText = document.getElementById('meta-text');
  const pctRuler = document.getElementById('pct-ruler');
  const coreRuler = document.getElementById('core-ruler');
  const stream = document.getElementById('chat-stream');

  statusWrap.style.display = 'block';
  metaText.innerText = `档案：${currentDisplayTitle} ｜ 基准：${rec.latestDate} (前复权收 ${rec.latestClose})`;
  if (rec.pctBanner) {
    pctRuler.style.display = 'flex';
    pctRuler.innerText = rec.pctBanner;
  } else {
    pctRuler.style.display = 'none';
  }
  if (rec.coreBanner) {
    coreRuler.style.display = 'flex';
    coreRuler.innerText = rec.coreBanner;
  } else {
    coreRuler.style.display = 'none';
  }
  stream.innerHTML = '';

  for (let i = 1; i < chatHistory.length; i++) {
    const msg = chatHistory[i];
    const tablesHtml = (i === 1 && msg.role === 'assistant') ? (rec.quantTablesHtml || '') : '';
    appendMessage(msg.role, msg.content, false, "", tablesHtml);
  }
  if (!isBatchRunning) setChatEnabled(true);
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
  const title = rec ? `${cleanTitle}_前复权五维复盘_${rec.latestDate.replace(/[: ]/g, '-')}` : `${cleanTitle}_前复权五维复盘`;
  let md = `# ${title}\n\n`;
  if (rec && rec.pctBanner) {
    md += `> ${rec.pctBanner}\n`;
  }
  if (rec && rec.coreBanner) {
    md += `> ${rec.coreBanner}\n\n`;
  }
  for (let i = 1; i < chatHistory.length; i++) {
    const m = chatHistory[i];
    md += m.role === 'user' ? `## 🧑‍💻 追问\n${m.content}\n\n---\n\n` : `## 🤖 核心研判与交易参考卡\n${m.content}\n\n---\n\n`;
  }
  const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${title}.md`;
  a.click();
}

function createStreamingAssistantCard(quantTablesHtml) {
  const stream = document.getElementById('chat-stream');
  const div = document.createElement('div');
  div.className = 'msg-box msg-ai';
  div.innerHTML = `
    <div class="msg-header">
      <span class="msg-role">🤖 实战研判 · ${currentDisplayTitle || currentSymbol}（全前复权）</span>
      <span class="stream-badge" style="font-size:0.76rem;color:#38bdf8;">⚡ 流式推演中...</span>
    </div>
    <div class="simple-panel">
      <div class="simple-panel-title"><span>🎯 核心研判与交易参考卡</span></div>
      <div class="msg-body stream-target"></div>
    </div>
    ${quantTablesHtml || ''}
  `;
  stream.appendChild(div);
  return div;
}

function appendMessage(role, rawText, autoScroll = true, footerNote = "", quantTablesHtml = "") {
  const stream = document.getElementById('chat-stream');
  const div = document.createElement('div');
  div.className = role === 'user' ? 'msg-box msg-user' : 'msg-box msg-ai';

  if (role === 'user') {
    div.innerHTML = `<div class="msg-role" style="margin-bottom:4px;">🧑‍💻 你的追问</div><div class="msg-body">${renderCompactMarkdown(rawText)}</div>`;
  } else {
    const noteHtml = footerNote ? `<div style="font-size:0.76rem;color:#64748b;margin-top:6px;">${footerNote}</div>` : '';
    div.innerHTML = `
      <div class="msg-header">
        <span class="msg-role">🤖 实战研判 · ${currentDisplayTitle || currentSymbol}（全前复权）</span>
      </div>
      <div class="simple-panel">
        <div class="simple-panel-title"><span>🎯 核心研判与交易参考卡</span></div>
        <div class="msg-body">${renderCompactMarkdown(rawText)}</div>
      </div>
      ${quantTablesHtml || ''}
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
  document.getElementById('status-wrap').style.display = 'none';
  document.getElementById('pct-ruler').style.display = 'none';
  document.getElementById('core-ruler').style.display = 'none';
  document.getElementById('history-select').value = '';
  setChatEnabled(false);
}

async function startAnalysis() {
  if (isBatchRunning) return alert('批量任务正在执行中，请稍候...');
  const symbol = document.getElementById('symbol').value.trim();
  const tfVal = document.getElementById('timeframe').value;
  const [freq, daysStr] = tfVal.split(':');
  const days = parseInt(daysStr);
  const anchor = document.getElementById('anchor').value.trim();
  const question = document.getElementById('question').value.trim();
  const code = document.getElementById('code').value.trim();
  const btn = document.getElementById('btn');
  const statusWrap = document.getElementById('status-wrap');
  const metaText = document.getElementById('meta-text');
  const pctRuler = document.getElementById('pct-ruler');
  const coreRuler = document.getElementById('core-ruler');
  const stream = document.getElementById('chat-stream');

  if (!symbol) return alert('请输入股票代码');
  if (code) localStorage.setItem('wyckoff_code', code);

  btn.disabled = true;
  btn.innerText = '极速研判中...';
  stream.innerHTML = '';
  chatHistory = [];
  currentRecordId = null;
  currentSymbol = symbol;
  currentDisplayTitle = symbol;
  currentFreq = freq;
  currentDays = days;
  currentAnchor = anchor;
  setChatEnabled(false);
  statusWrap.style.display = 'none';
  pctRuler.style.display = 'none';
  coreRuler.style.display = 'none';
  startTimer(false);

  try {
    const resp = await fetch('/api/analyze_stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol, days, freq, anchor, question, code })
    });

    if (!resp.ok) {
      let errDetail = '请求失败';
      try {
        const errJson = await resp.json();
        errDetail = errJson.detail || errDetail;
      } catch {}
      throw new Error(errDetail);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let metaObj = null;
    let cardDiv = null;
    let targetEl = null;
    let accumulatedText = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n\n');
      buffer = lines.pop() || '';

      for (const block of lines) {
        const line = block.trim();
        if (!line.startsWith('data:')) continue;
        const payload = JSON.parse(line.slice(5).trim());

        if (payload.type === 'meta') {
          metaObj = payload;
          currentSymbol = payload.symbol;
          currentDisplayTitle = payload.display_title || payload.symbol;
          currentFreq = payload.freq;
          statusWrap.style.display = 'block';
          metaText.innerText = `标的：${currentDisplayTitle} ｜ ${payload.data_source} ｜ 最新：${payload.latest_date} (收 ${payload.latest_close}) ｜ 算表 ${payload.data_elapsed_sec}s`;
          if (payload.pct_banner) {
            pctRuler.style.display = 'flex';
            pctRuler.innerText = payload.pct_banner;
          }
          if (payload.core_banner) {
            coreRuler.style.display = 'flex';
            coreRuler.innerText = payload.core_banner;
          }
          cardDiv = createStreamingAssistantCard(payload.quant_tables_html || '');
          targetEl = cardDiv.querySelector('.stream-target');
        } else if (payload.type === 'delta') {
          accumulatedText += payload.content;
          if (targetEl) {
            targetEl.innerHTML = renderCompactMarkdown(accumulatedText);
          }
        } else if (payload.type === 'error') {
          throw new Error(payload.detail || '流式推演异常');
        } else if (payload.type === 'done') {
          stopTimer();
          const finalAnalysis = payload.analysis || accumulatedText;
          if (targetEl) {
            targetEl.innerHTML = renderCompactMarkdown(finalAnalysis);
          }
          if (cardDiv) {
            const badge = cardDiv.querySelector('.stream-badge');
            if (badge) badge.innerText = `✅ 总耗时 ${payload.elapsed_sec}s`;
          }
          if (metaObj) {
            metaText.innerText = `标的：${currentDisplayTitle} ｜ ${metaObj.data_source} ｜ 最新：${metaObj.latest_date} (收 ${metaObj.latest_close}) ｜ 总耗时 ${payload.elapsed_sec}s`;
            chatHistory = [
              { role: 'user', content: metaObj.init_prompt },
              { role: 'assistant', content: finalAnalysis }
            ];
            upsertCurrentRecord(
              metaObj.symbol,
              currentDisplayTitle,
              metaObj.freq,
              days,
              anchor,
              metaObj.data_source,
              metaObj.latest_date,
              metaObj.latest_close,
              metaObj.pct_banner,
              metaObj.core_banner,
              metaObj.quant_tables_html || '',
              chatHistory
            );
          }
        }
      }
    }

    stopTimer();
    setChatEnabled(true);
    document.getElementById('followup-input').focus();
  } catch (e) {
    stopTimer();
    statusWrap.style.display = 'block';
    metaText.innerText = '分析出错';
    stream.innerHTML = `<div class="msg-box msg-ai"><p style="color:#f87171;">错误详情：${e.message}</p></div>`;
  } finally {
    btn.disabled = false;
    btn.innerText = '开始四大模块研判';
  }
}

async function sendFollowup() {
  const input = document.getElementById('followup-input');
  const sendBtn = document.getElementById('send-btn');
  const code = document.getElementById('code').value.trim();
  const anchor = document.getElementById('anchor').value.trim();
  const text = input.value.trim();

  if (chatHistory.length === 0 || !currentSymbol || !text) return;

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
      body: JSON.stringify({
        symbol: currentSymbol,
        days: currentDays,
        freq: currentFreq,
        anchor,
        code,
        messages: chatHistory
      })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || '追问失败');

    stopTimer();
    chatHistory.push({ role: 'assistant', content: data.reply });

    if (data.pct_banner) {
      const pctRuler = document.getElementById('pct-ruler');
      pctRuler.style.display = 'flex';
      pctRuler.innerText = data.pct_banner;
    }
    if (data.core_banner) {
      const coreRuler = document.getElementById('core-ruler');
      coreRuler.style.display = 'flex';
      coreRuler.innerText = data.core_banner;
    }

    const records = getRecords();
    const existing = records.find(r => r.id === currentRecordId);
    if (existing) {
      upsertCurrentRecord(
        existing.symbol,
        existing.displayTitle || currentDisplayTitle,
        existing.freq,
        existing.days,
        anchor,
        existing.dataSource,
        existing.latestDate,
        existing.latestClose,
        data.pct_banner || existing.pctBanner,
        data.core_banner || existing.coreBanner,
        data.quant_tables_html || existing.quantTablesHtml || '',
        chatHistory
      );
    }

    appendMessage('assistant', data.reply, true, `本轮同步最新前复权推演耗时 ${data.elapsed_sec}s`);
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