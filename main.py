import os
import time
import threading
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

app = FastAPI(title="A股研判终端", version="6.2.3")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN", "")
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")
ACCESS_CODE = os.getenv("ACCESS_CODE", "")

# 读取端前复权锁定表：key 为 (ts_code, "YYYYMMDD")，value 为要锁定的列字典
# 示例：("600467.SH", "20240205"): {"low": 1.34}
TDX_PRICE_LOCK: Dict[tuple, Dict[str, float]] = {}

MARKET_CACHE: Dict[tuple, tuple] = {}
NAME_CACHE: Dict[str, str] = {}
BS_LOCK = threading.Lock()

BJ_TZ = timezone(timedelta(hours=8))

def get_beijing_now() -> datetime:
    return datetime.now(BJ_TZ)

def get_dynamic_cache_ttl() -> int:
    now = get_beijing_now()
    if now.weekday() < 5 and (915 <= now.hour * 100 + now.minute <= 1505):
        return 30
    return 180

@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {"status": "ok", "version": "6.2.3"}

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

def fetch_realtime_quote(ts_code: str, sina_code: str) -> Optional[Dict[str, Any]]:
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
            vol_hand = float(parts[6])
            high_p = float(parts[33])
            low_p = float(parts[34])
            amount_wan = float(parts[37])
            raw_time = parts[30].strip()
            trade_date = raw_time[:8] if len(raw_time) >= 8 else get_beijing_now().strftime("%Y%m%d")
            pct_chg = round((close_p - prev_close) / prev_close * 100, 2) if prev_close > 0 else 0.0
            if close_p > 0 and open_p > 0 and vol_hand > 0:
                return {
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
                vol_shares = float(parts[8])
                amount_yuan = float(parts[9])
                trade_date = parts[30].strip().replace("-", "")
                pct_chg = round((close_p - prev_close) / prev_close * 100, 2) if prev_close > 0 else 0.0
                if close_p > 0 and open_p > 0 and vol_shares > 0:
                    return {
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

    return None

def get_stock_name(ts_code: str, bs_code: str, rt_quote: Optional[Dict[str, Any]]) -> str:
    if rt_quote and rt_quote.get("name"):
        return rt_quote["name"]
    if ts_code in NAME_CACHE:
        return NAME_CACHE[ts_code]
    with BS_LOCK:
        try:
            lg = bs.login()
            if lg.error_code == '0':
                try:
                    rs = bs.query_stock_basic(code=bs_code)
                    while (rs.error_code == '0') & rs.next():
                        row = rs.get_row_data()
                        if len(row) > 1 and row[1].strip():
                            name = row[1].strip()
                            NAME_CACHE[ts_code] = name
                            return name
                finally:
                    bs.logout()
        except Exception:
            pass
    return ""

def fetch_from_eastmoney_tdx(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    与通达信客户端 100% 同源的前复权日线接口（fqt=1，精确除权除息乘法前复权）
    读取端保留 4 位小数做内部计算，减少低价股四舍五入进位偏差
    """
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
    resp = requests.get(url, params=params, headers=headers, timeout=8).json()
    data_obj = resp.get("data") or {}
    klines = data_obj.get("klines") or []
    if not klines:
        raise RuntimeError("东方财富前复权日线返回为空")

    if data_obj.get("name") and ts_code not in NAME_CACHE:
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
    resp = requests.post(url, json=payload_daily, timeout=10).json()
    if resp.get("code") != 0 or not resp.get("data", {}).get("items"):
        raise RuntimeError(f"Tushare 返回异常: {resp.get('msg')}")
    df = pd.DataFrame(resp["data"]["items"], columns=resp["data"]["fields"])

    payload_adj = {
        "api_name": "adj_factor",
        "token": TUSHARE_TOKEN,
        "params": {"ts_code": ts_code, "start_date": start_date, "end_date": end_date},
        "fields": "trade_date,adj_factor"
    }
    resp_adj = requests.post(url, json=payload_adj, timeout=10).json()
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

def find_tdx_troughbars_low(df: pd.DataFrame, zigzag_pct: float = 45.0) -> Optional[Dict[str, Any]]:
    """
    100% 严格复现通达信底层 ZIG(L, 45) + TROUGHBARS(L, 45, 1) 算法
    """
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
        return "（历史样本较短，暂未提取前复权波段高低点序列）"

    highs = sub["high"].values
    lows = sub["low"].values
    dates = sub["trade_date"].astype(str).values
    pivots = find_zigzag_pivots(sub, zigzag_pct=zigzag_pct)

    period_high = round(float(np.max(highs)), 2)
    period_high_date = dates[int(np.argmax(highs))]
    period_low = round(float(np.min(lows)), 2)
    period_low_date = dates[int(np.argmin(lows))]

    label_map = {"L": "波谷(L)", "H": "波峰(H)", "L_CUR": "当前探底(L)", "H_CUR": "当前冲高(H)"}
    lines = [
        f"【宏观大局视野：近 {n} 根K线前复权波段骨架】",
        f"- 区间最高(前复权)：{period_high}元 ({period_high_date}) ｜ 区间最低(前复权)：{period_low}元 ({period_low_date})",
    ]
    if pivots:
        recent_swings = pivots[-8:]
        seq_str = " → ".join([f"{label_map.get(p['type'], p['type'])} {p['date']} 价{round(float(p['price']), 2)}(OBV={p['obv']})" for p in recent_swings])
        lines.append(f"- 道氏/波浪核心拐点序列(前复权)：{seq_str}")
    return "\n".join(lines)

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
    relation = "当前价高于该支撑" if diff >= 0 else "距该压力还差"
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
            triggers.append(f"【刚收盘站上】昨收({prev_close})在 {lbl}({p}元) 下方，最新收盘({latest_close})已站上该线（{lv['diff_desc']}）！")
        elif latest_low <= p * 1.012 and latest_close >= p and prev_close >= p * 0.99:
            triggers.append(f"【回踩确认支撑】盘中最低({latest_low})回踩 {lbl}({p}元) 附近，收盘({latest_close})守住该线（{lv['diff_desc']}）！")
        elif latest_high > p and latest_close < p:
            triggers.append(f"【冲高回落受阻】盘中最高({latest_high})曾触及/突破 {lbl}({p}元)，但收盘({latest_close})跌回下方（{lv['diff_desc']}）！")
        elif prev_close >= p > latest_close:
            triggers.append(f"【收盘跌破防线】昨收({prev_close})在 {lbl}({p}元) 上方，最新收盘({latest_close})已跌破该线（{lv['diff_desc']}）！")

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
    lookback_bars: int = 120,
    anchor_input: str = "",
    trough_pct: float = 45.0,
    use_alt_llv: bool = False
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

    eff_n = max(lookback_bars, 20)
    start_idx = max(0, n - eff_n)
    rel_idx = int(np.argmin(lows[start_idx:]))
    llv_idx = start_idx + rel_idx
    llv_base_low = round(float(lows[llv_idx]), 2)
    llv_base_date = dates[llv_idx]
    llv_bars_ago = (n - 1) - llv_idx
    llv_mode_desc = f"近{min(n, eff_n)}周期LLV局部低点"
    llv_calc = build_levels_for_base(llv_base_low, latest_close, latest_low, latest_high, prev_close)

    base_low = None
    base_date = ""
    bars_ago = 0
    anchor_mode = ""

    if use_alt_llv:
        base_low = llv_base_low
        base_date = llv_base_date
        bars_ago = llv_bars_ago
        anchor_mode = f"追问切换·{llv_mode_desc}"
    else:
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

    ago_str = f"，距今 {bars_ago} 根K线" if bars_ago >= 0 else ""
    llv_ago_str = f"，距今 {llv_bars_ago} 根K线"

    sup_lines_str = "\n  * ".join([
        f"[下方支撑] {lv['label']} = **{lv['price']}元**（{lv['diff_desc']}）"
        for lv in reversed(support_nearby)
    ]) if support_nearby else "  * 当前处于基准低点附近，暂无更低台阶"

    res_lines_str = "\n  * ".join([
        f"[上方压力] {lv['label']} = **{lv['price']}元**（{lv['diff_desc']}）"
        for lv in resistance_nearby
    ]) if resistance_nearby else "  * 已突破所有预设台阶"

    llv_rel_str = " ｜ ".join([
        f"[{lv['role']}]{lv['label']}:{lv['price']}元({lv['diff_desc']})"
        for lv in llv_calc["relevant_levels"]
    ])

    summary_lines = [
        f"【波段低点百分比台阶公式测算 (当前启用主标尺：{anchor_mode} · 全前复权)】",
        f"- 基准波谷低价(前复权)：{base_low}元（{base_date}{ago_str}） ｜ 最新前复权收盘价：**{latest_close}元**（幅度 +{cur_gain_pct}%）",
        f"- 公式内置中间层参数：中间层基准 = `{mid_step}元`（低价 - 低价×0.876） ｜ 公式翻倍线(低价+中间层×9) = **{double_target}元**",
        f"- 【唯一紧邻下方支撑（必须 <= {latest_close}元）】：{nearest_support['label']} = **{nearest_support['price']}元**（{nearest_support['diff_desc']}）",
        f"- 【唯一紧邻上方压力（必须 > {latest_close}元）】：{nearest_resistance['label']} = **{nearest_resistance['price']}元**（{nearest_resistance['diff_desc']}）",
        f"- 当前价下方支撑台阶列表（严禁把上方高价台阶写成支撑）：\n  * {sup_lines_str}",
        f"- 当前价上方压力台阶列表（严禁把上方压力写成支撑）：\n  * {res_lines_str}",
        f"- 【备选参照 · {llv_mode_desc}】：{llv_base_low}元（{llv_base_date}{llv_ago_str}，累计 +{llv_calc['cur_gain_pct']}%；紧邻支撑 {llv_calc['nearest_support']['price']}元 / 紧邻压力 {llv_calc['nearest_resistance']['price']}元；台阶：{llv_rel_str}）"
    ]
    if triggers:
        summary_lines.append("- ⚡ 最新K线触发的百分比线信号：\n  * " + "\n  * ".join(triggers))
    else:
        summary_lines.append(
            f"- 当前价格位置状态：运行在下方支撑 {nearest_support['label']}({nearest_support['price']}元) 与 "
            f"上方压力 {nearest_resistance['label']}({nearest_resistance['price']}元) 之间的通道内。"
        )

    ui_banner = (
        f"📐 [通达信TROUGHBARS(45)·前复权] 低价 {base_low}元 ({base_date} · +{cur_gain_pct}% · 翻倍线{double_target}元) ｜ "
        f"下方支撑 {nearest_support['price']}元 ({nearest_support['diff_desc']}) ｜ "
        f"上方压力 {nearest_resistance['price']}元 ({nearest_resistance['diff_desc']})"
    )

    return {
        "base_low": base_low,
        "base_date": base_date,
        "anchor_mode": anchor_mode,
        "cur_gain_pct": cur_gain_pct,
        "mid_step": mid_step,
        "double_target": double_target,
        "nearest_support": nearest_support,
        "nearest_resistance": nearest_resistance,
        "triggers": triggers,
        "relevant_levels": relevant_levels,
        "alt_base_low": llv_base_low,
        "alt_base_date": llv_base_date,
        "alt_gain_pct": llv_calc["cur_gain_pct"],
        "alt_support": llv_calc["nearest_support"],
        "alt_resistance": llv_calc["nearest_resistance"],
        "ui_banner": ui_banner,
        "prompt_block": "\n".join(summary_lines)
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
        signal_str = f"⚡【刚收盘突破决策线】最新收盘({cur_close})站上顶格量收盘价({juece_price}元)！"
    elif prev_close >= juece_price > cur_close:
        signal_str = f"⚠️【收盘跌破决策线】最新收盘({cur_close})跌回顶格量收盘价({juece_price}元)下方！"
    elif is_above:
        signal_str = f"✅ 站稳决策线上方（高于{sign}{diff_pct}%），已消化半年顶格量成本"
    else:
        signal_str = f"❌ 位于决策线下方（距决策线差{sign}{diff_pct}%），受半年顶格量套牢压制"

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
        status_5 = f"✅ 达标5周期均量线({ratio_5}x, +{diff_5_pct}%)" if hit_5 else f"❌ 未达5周期均量线({ratio_5}x, {diff_5_pct}%)"
    else:
        ratio_5 = None
        hit_5 = False
        status_5 = "⚠️ 样本不足"

    if ma89_vol > 0:
        ratio_89 = round(cur_vol / ma89_vol, 2)
        diff_89_pct = round((cur_vol - ma89_vol) / ma89_vol * 100.0, 1)
        hit_89 = cur_vol >= ma89_vol
        status_89 = f"✅ 达标89周期均量线({ratio_89}x, +{diff_89_pct}%)" if hit_89 else f"❌ 未达89周期均量线({ratio_89}x, {diff_89_pct}%)"
    else:
        ratio_89 = None
        hit_89 = False
        status_89 = "⚠️ 样本不足"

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
            detail_items.append(f"MA{p}:0/{w}分")
        else:
            arrow = "↑" if got > 0 else "↓"
            detail_items.append(f"MA{p}({ma_val}{arrow}):{got}/{w}分")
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
            nx_signal = f"⚡【刚收盘突破牛熊线】站上{nx_price}元"
        elif prev_close >= prev_nx and cur_close < nx_price:
            nx_signal = f"⚠️【刚收盘跌破牛熊线】跌破{nx_price}元"
        elif above_nx and cur_low <= nx_price * 1.015:
            nx_signal = f"🛡️【回踩牛熊线守住】回踩{nx_price}元不破"
        elif not above_nx and cur_high >= nx_price:
            nx_signal = f"🚧【冲高受阻牛熊线】触及{nx_price}元回落"
        else:
            nx_signal = f"牛熊线斜率{nx_slope}"
    else:
        nx_diff_pct = 0.0
        above_nx = False
        nx_pos_label = "样本不足"
        nx_signal = ""

    jc_info = compute_juece_line(df, window=120)

    prompt_text = (
        f"【核心五合一观测区：牛熊线 ｜ 决策线 ｜ 当天分数 ｜ 五天前分数 ｜ 量能（周期：{freq_label}）】\n"
        f"1. 🐂🐻 **牛熊线(1.06×AHC22，前复权)**：**{nx_price}元** ｜ 当前收盘 {cur_close}元（**{nx_pos_label}**，{nx_signal}）\n"
        f"2. 🧭 **决策线(近120周期顶格量收盘价，前复权)**：**{jc_info['juece_price']}元**（顶格量日期 {jc_info['peak_date']}，距今 {jc_info['bars_ago']} 根K线，顶格量 {jc_info['peak_vol_wan']}万股）｜ 判定 `C>=决策线`：**{'达标/站上' if jc_info['is_above'] else '未达标/线下'}**（{jc_info['signal_str']}）\n"
        f"3. 🎯 **均线方向评分(满分100分)**：**当天分数：{today_score}分** ｜ **五天前分数({five_days_ago_date})：{five_days_ago_score}分**（各均线明细：{score_breakdown_str}）\n"
        f"4. 📊 **量能双均线观测**：最新成交量 {cur_vol_wan}万股 ｜ 5周期均量线 {ma5_wan}万股（{status_5}） ｜ 89周期均量线 {ma89_wan}万股（{status_89}）"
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
        "juece_info": jc_info,
        "ui_core_banner": ui_core_banner,
        "prompt_text": prompt_text
    }

FREQ_LABELS = {
    "d": "日线",
    "15": "15分钟线",
    "30": "30分钟线",
    "60": "60分钟线"
}

@app.get("/api/wyckoff_data")
def get_wyckoff_data(symbol: str, days: int = 120, freq: str = "d", anchor: str = "", use_alt_llv: bool = False):
    try:
        ts_code, bs_code, sina_code = normalize_code(symbol)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if freq not in FREQ_LABELS:
        raise HTTPException(status_code=400, detail=f"不支持的周期类型: {freq}")

    clean_anchor = anchor.strip()
    cache_key = (ts_code, days, freq, clean_anchor, use_alt_llv, "v623")
    now_ts = time.time()
    ttl = get_dynamic_cache_ttl()
    if cache_key in MARKET_CACHE:
        cached_ts, cached_res = MARKET_CACHE[cache_key]
        if now_ts - cached_ts < ttl:
            res_copy = dict(cached_res)
            res_copy["data_source"] = cached_res["data_source"] + " · 极速缓存"
            return res_copy

    rt_quote = fetch_realtime_quote(ts_code, sina_code)
    stock_name = get_stock_name(ts_code, bs_code, rt_quote)
    display_title = f"{ts_code} {stock_name}".strip()

    end_dt = get_beijing_now()
    is_realtime_patched = False

    if freq == "d":
        s_str, e_str = "19900101", end_dt.strftime("%Y%m%d")
        df = None
        source = ""

        try:
            df = fetch_from_eastmoney_tdx(ts_code, s_str, e_str)
            source = "通达信同源前复权"
        except Exception:
            df = None

        if df is None and TUSHARE_TOKEN:
            try:
                df = fetch_from_tushare(ts_code, s_str, e_str)
                source = "Tushare前复权"
            except Exception:
                df = None

        if df is None:
            try:
                df = fetch_from_baostock(bs_code, s_str, e_str, freq="d")
                source = "Baostock前复权"
            except Exception as e2:
                raise HTTPException(status_code=502, detail=f"前复权行情获取失败: {str(e2)}")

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
        s_str, e_str = start_dt.strftime("%Y%m%d"), end_dt.strftime("%Y%m%d")
        source = f"Baostock前复权({FREQ_LABELS[freq]})"
        try:
            df = fetch_from_baostock(bs_code, s_str, e_str, freq=freq)
        except Exception as e2:
            raise HTTPException(status_code=502, detail=f"分钟级前复权行情获取失败: {str(e2)}")

    # 读取端统一执行通达信复权校准/锁定（下游所有指标与台阶线自动联动）
    df = lock_tdx_prices(df, ts_code)

    df = compute_ma_trend_score(df)
    df["ma50"] = df["close"].rolling(50).mean().round(2)
    df = compute_niuxiong_line(df)

    df["vol_ma5"] = df["vol"].rolling(5).mean()
    df["vol_ma89"] = df["vol"].rolling(89).mean()
    df["vol_ratio"] = (df["vol"] / df["vol_ma5"]).round(2)
    df["vol_ratio89"] = (df["vol"] / df["vol_ma89"]).round(2)

    price_diff = df["close"].diff().fillna(0)
    direction = np.where(price_diff > 0, 1, np.where(price_diff < 0, -1, 0))
    df["obv"] = ((direction * df["vol"]).cumsum() / 10000.0).round(2)
    df["obv_ma10"] = df["obv"].rolling(10).mean().round(2)

    core_obs = build_unified_core_observation(df, FREQ_LABELS[freq])

    macro_lookback = max(days, 180) if freq == "d" else 150
    macro_block = extract_macro_swings(
        df,
        lookback=macro_lookback,
        zigzag_pct=8.0 if freq == "d" else 3.0
    )

    pct_lookback = max(days, 120) if freq == "d" else max(days, 80)
    pct_info = compute_pct_levels(
        df,
        lookback_bars=pct_lookback,
        anchor_input=clean_anchor,
        trough_pct=45.0 if freq == "d" else 12.0,
        use_alt_llv=use_alt_llv
    )

    micro_bars = min(max(days, 20), 25) if freq == "d" else min(days, 30)
    df_recent = df.tail(micro_bars).copy()
    for col in ["open", "high", "low", "close"]:
        df_recent[col] = df_recent[col].round(2)

    cols_out = [
        "trade_date", "open", "high", "low", "close", "pct_chg",
        "vol", "vol_ratio", "vol_ratio89", "ma_score", "niuxiong", "obv", "obv_ma10", "ma20", "ma50"
    ]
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
        "ohlcv_csv": csv_data,
        "macro_block": macro_block,
        "pct_info": pct_info,
        "core_obs": core_obs
    }
    MARKET_CACHE[cache_key] = (now_ts, result)
    return result

def call_zhipu(messages: List[Dict[str, str]], max_tokens: int = 2600) -> str:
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
        "temperature": 0.2,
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
【大白话交易参考卡】（所有价位严格采用前复权价格，锚定最新K线与当前选定基准的百分比台阶线、翻倍线、牛熊线及决策线）：
- **真假突破定性**：【真突破站稳台阶 / 假突破诱多陷阱 / 回踩台阶企稳蓄势 / 跌破台阶走弱】四选一 + 一句话理由（点明具体前复权台阶价位、牛熊线与决策线位置、量能达标状态）
- **直接操作建议**：【空仓观望 / 回踩低吸 / 放量追进 / 逢高减仓】四选一
- **买点触发条件**：回踩 **XX.XX元**（前复权，必须严格低于当前价的下方支撑台阶/牛熊线/决策线）缩量企稳可低吸，或放量收盘站上 **XX.XX元**（前复权，必须严格高于当前价的上方压力台阶/翻倍线/决策线，量能同步达标5日/89日均量线）确认突破再进
- **硬止损与目标位**：收盘跌破 **XX.XX元**（前复权，必须严格低于当前价的下方支撑位或波谷低价防线）无条件止损；往上第一目标先看 **XX.XX元**（前复权，必须严格高于当前价的上方压力位）"""

DUAL_OUTPUT_SPEC = f"""
【严格双段输出格式要求】
注意：所有历史与最新数据均已严格处理为**前复权价格**，你输出的所有价位必须严格基于前复权数据。
【重要空间逻辑铁律】：任何价格**高于**最新收盘价的台阶线，只能称为**上方压力**；任何价格**低于或等于**最新收盘价的台阶线，才能称为**下方支撑**！严禁把高于当前价的台阶写成支撑！
你必须在一次回复中输出两个独立部分，中间用独占一行的 `===PRO_DETAIL===` 严格分隔：

第一部分（放在 `===PRO_DETAIL===` 之前）：【专业五维量价与逐日/逐K线深度研判（全前复权）】
- 面向专业操盘手，使用严谨的技术分析语言（引用具体日期/时间、前复权开高低收价格、通达信TROUGHBARS(45)波谷低价、百分比台阶价位与差值百分比、公式翻倍线、牛熊线 `niuxiong`、决策线、`vol_ratio`、`vol_ratio89`、均线方向评分 `ma_score`、OBV数值、MA20/MA50）：
  1. **百分比台阶线、牛熊线与决策线博弈及近期逐K线微观拆解**：按时间顺序剖析近期 K 线对关键前复权百分比台阶线、牛熊分界线及半年顶格量决策线的试探、收盘站上或回踩动作，结合 5周期/89周期均量线验证突破/支撑有效性。
  2. **威科夫结构与关键事件定位**：结合宏观波段高低点与近期量价，定位 SC/BC、AR、ST、Spring、UT/UTAD、SOS/LPS，分析“努力与结果”背离。
  3. **OBV 能量潮定量验证**：对比宏观波段峰值与最新 `obv`、`obv_ma10` 的同步性，剖析资金流向与背离细节。
  4. **道氏高低点序列与艾略特波浪推演**：完整梳理前复权宏观拐点序列与浪型划分，给出专业风控推演。

===PRO_DETAIL===

第二部分（放在 `===PRO_DETAIL===` 之后）：【大白话速览与交易参考卡】
- 必须说通俗大白话！结合【宏观大局视野】定方向，结合【通达信TROUGHBARS(45)百分比台阶线】【牛熊线】【决策线】与【近期K线明细】定短线买卖点！
- 必须完整包含以下 5 个模块（**缺一不可**）：
  1. **一句话核心结论**：当前在哪个前复权百分比台阶、牛熊线与决策线附近博弈、结合大周期与量能是真突破还是诱多、散户该怎么应对。
  2. **核心五合一观测指标（牛熊线 · 决策线 · 当天分数 · 五天前分数 · 量能）**：
     - 严格将这 5 项集中放在同一板块内清晰展示：
       * **🐂🐻 牛熊线(1.06×AHC22)**：输出前复权价位(元)、当前收盘处于线上还是线下及差值百分比（几个点）。
       * **🧭 决策线(半年顶格量收盘价)**：输出前复权价位(元)、顶格量出现日期及距今K线数、当前是否满足 `C >= 决策线` 及差值百分比（几个点）。
       * **🎯 均线方向评分(100分制)**：直接并列展示 **当天分数：XX分** ｜ **五天前分数：XX分**（不要写 vs，附各均线得分明细）。
       * **📊 量能双均线观测**：输出最新成交量（万股），明确判断**是否达到 5日/5周期均量线**（附倍数与差值）以及**是否达到 89日/89周期均量线**（附倍数与差值）。
  3. **当前区间百分比台阶线对照表（严格区分下方支撑与上方压力）**：
     - 注明当前基准低价（含 `中间层基准` 与 `翻倍线` 价位），并严格分清方向：先列**上方压力台阶**（价格 > 当前收盘价，写明`台阶名称 + 前复权价 + 距该压力还差几个点`），再列**下方支撑台阶**（价格 <= 当前收盘价，写明`台阶名称 + 前复权价 + 当前价高于该支撑几个点`），并明确标出**唯一紧邻上方压力**与**唯一紧邻下方支撑**。
  4. **五维核心要点速览**：用 5 条简短大白话概括：
     - ① 百分比台阶线、牛熊线与决策线信号
     - ② 威科夫主力动作与量能配合（吸筹/洗盘/诱多）
     - ③ OBV资金真伪（对比宏观波峰是否同步新高或顶背离）
     - ④ 道氏高低点趋势（基于前复权宏观拐点序列）
     - ⑤ 波浪动力位置（基于前复权宏观拐点序列）
  5. {ACTION_CARD_SPEC}"""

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
    
    data = get_wyckoff_data(req.symbol, req.days, req.freq, req.anchor, use_alt_llv=False)
    lb = data["latest_bar"]
    pct_info = data["pct_info"]
    core_obs = data["core_obs"]
    jc_info = core_obs["juece_info"]
    pct_block = pct_info["prompt_block"]
    macro_block = data["macro_block"]
    unit_name = "个交易日" if req.freq == "d" else f"根{data['freq_label']}"
    rt_note = "（含最新实时行情快照拼接，全口径前复权）" if data.get("is_realtime_patched") else "（全口径前复权）"

    init_prompt = f"""你是精通**威科夫操盘法、OBV能量潮、道氏理论、艾略特波浪理论**以及**通达信TROUGHBARS(45)波谷百分比台阶线战法、牛熊分界线、顶格量决策线战法**的A股实战派分析专家。
标的：**{data['display_title']}**，双视野融合前复权数据如下{rt_note}：

{macro_block}

{pct_block}

{core_obs['prompt_text']}

【近期微观逐K线明细（最近 {data['bars_count']} {unit_name}，前复权CSV格式）】
{data['ohlcv_csv']}

最新一根K线（{lb['trade_date']}）前复权快照：开 {lb['open']}，高 {lb['high']}，低 {lb['low']}，收 {lb['close']}（{lb['pct_chg']}%），牛熊线 {core_obs['niuxiong_price']}元，决策线 {jc_info['juece_price']}元，5周期量比 {lb['vol_ratio']}，89周期量比 {lb['vol_ratio89']}，当天评分 {core_obs['today_score']}分，五天前评分 {core_obs['five_days_ago_score']}分，OBV={lb['obv']}（10周期均线={lb['obv_ma10']}），MA20={lb['ma20']}，MA50={lb['ma50']}。
用户关注点：{req.question if req.question else '结合前复权宏观波段背景与微观量价，基于通达信TROUGHBARS(45)波谷低价严格区分下方支撑与上方压力台阶并列出差值几个点，集中展示牛熊线、决策线、当天分数、五天前分数及5日/89日均量线观测，给出买卖参考'}

{DUAL_OUTPUT_SPEC}"""

    messages = [
        {"role": "system", "content": "你是一位兼顾专业量化盘口拆解与通俗直白表达的A股实战操盘专家，所有价格严格以前复权为准，严格遵守 `===PRO_DETAIL===` 双段输出格式。牢记空间逻辑铁律：高于当前收盘价的台阶只能叫压力，低于或等于当前收盘价的台阶才能叫支撑，绝不混淆！牛熊线、决策线、当天分数、五天前分数（不写vs）、量能（5日/89日均量线）集中放在一起展示。"},
        {"role": "user", "content": init_prompt}
    ]
    result_text = call_zhipu(messages, max_tokens=2600)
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
        "base_low": pct_info["base_low"],
        "base_date": pct_info["base_date"],
        "alt_base_low": pct_info["alt_base_low"],
        "alt_base_date": pct_info["alt_base_date"],
        "alt_gain_pct": pct_info["alt_gain_pct"],
        "alt_support": pct_info["alt_support"],
        "alt_resistance": pct_info["alt_resistance"],
        "elapsed_sec": elapsed,
        "init_prompt": init_prompt,
        "analysis": result_text
    }

class ChatReq(BaseModel):
    symbol: str
    days: int = 120
    freq: str = "d"
    anchor: str = ""
    use_alt_llv: bool = False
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
    try:
        fresh_data = get_wyckoff_data(
            req.symbol,
            days=req.days,
            freq=req.freq,
            anchor=req.anchor,
            use_alt_llv=req.use_alt_llv
        )
        lb = fresh_data["latest_bar"]
        pct_info = fresh_data["pct_info"]
        core_obs = fresh_data["core_obs"]
        jc_info = core_obs["juece_info"]
        pct_block = pct_info["prompt_block"]
        updated_banner = pct_info["ui_banner"]
        updated_core_banner = core_obs["ui_core_banner"]
        mode_hint = (
            f"【本轮追问已显式切换主标尺为局部 LLV 周期低点：{pct_info['base_low']}元（{pct_info['base_date']}），请严格按此基准低点对应的百分比台阶线重新评估当前突破/回踩与买卖止损价位！】\n"
            if req.use_alt_llv else ""
        )
        latest_snippet = (
            f"\n\n{mode_hint}【同步最新前复权{fresh_data['bars_count']}根{fresh_data['freq_label']} ({fresh_data['display_title']}，数据源 {fresh_data['data_source']}，最新 {lb['trade_date']} 前复权收 {lb['close']}，牛熊线 {core_obs['niuxiong_price']}元，决策线 {jc_info['juece_price']}元，当天评分 {core_obs['today_score']}分，五天前评分 {core_obs['five_days_ago_score']}分，5周期量比 {lb['vol_ratio']}，89周期量比 {lb['vol_ratio89']})】\n"
            f"{fresh_data['ohlcv_csv']}\n"
            f"{pct_block}\n"
            f"{core_obs['prompt_text']}\n"
            f"【追问回答铁律】所有价格严格以前复权为准！低于当前价才是支撑，高于当前价只能叫压力！本次为多轮追问，**不需要**再写专业版逐日分析，也**不要**输出 `===PRO_DETAIL===`！只用通俗直白的大白话直接回答用户问题，并必须包含：\n"
            f"1) **核心五合一观测指标**（牛熊线、决策线、当天分数、五天前分数（不写vs）、5日/89日均量线达标情况集中放一块展示）；\n"
            f"2) 当前启用基准下的**百分比台阶线明细**（严格区分下方支撑与上方压力，附对应前复权价格及当前差值百分比几个点）；\n"
            f"3) 末尾更新紧凑的{ACTION_CARD_SPEC}"
        )
    except Exception:
        latest_snippet = f"\n\n（注：所有价格严格以前复权为准，基于历史上下文最新K线推演，不需要再写专业版逐日分析，也不要输出 `===PRO_DETAIL===`，直接大白话解答并集中展示牛熊线、决策线、当天分数、五天前分数、量能，列出严格区分支撑与压力的台阶线及差值几个点，并在末尾更新{ACTION_CARD_SPEC}）"

    patched_messages = [dict(m) for m in req.messages]
    if patched_messages and patched_messages[-1]["role"] == "user":
        patched_messages[-1]["content"] += latest_snippet

    full_messages = [
        {"role": "system", "content": "你是一位说话直白、实战派的A股操盘手。所有价格严格以前复权为准。严禁把高于当前价的台阶线写成支撑！回答用户追问时，绝对不要重复输出专业版逐日拆解，只给通俗易懂的直接解答，将牛熊线、决策线、当天分数、五天前分数（不写vs）、5日/89日均量线集中放在一块展示，列出严格区分支撑与压力的百分比台阶线（附价格及当前差值几个点），以及买卖止损价位卡。"}
    ] + patched_messages

    reply = call_zhipu(full_messages, max_tokens=1450)
    elapsed = round(time.time() - t0, 1)
    return {
        "reply": reply,
        "elapsed_sec": elapsed,
        "pct_banner": updated_banner,
        "core_banner": updated_core_banner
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
  .ruler-grid { display: grid; grid-template-columns: 1fr auto; gap: 8px; margin-top: 6px; align-items: stretch; }
  .pct-ruler { background: #172554; border: 1px solid #1d4ed8; color: #93c5fd; padding: 7px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: bold; display: flex; align-items: center; }
  .core-ruler { background: #064e3b; border: 1px solid #059669; color: #a7f3d0; padding: 7px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: bold; margin-top: 6px; display: flex; align-items: center; flex-wrap: wrap; gap: 6px; line-height: 1.55; }
  .alt-ruler { background: #1e1b4b; border: 1px solid #6366f1; color: #c7d2fe; padding: 7px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: bold; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .alt-quick-btn { background: #4f46e5; color: #fff; border: none; border-radius: 5px; padding: 3px 8px; font-size: 0.76rem; min-height: 26px; width: auto; cursor: pointer; }
  .alt-quick-btn:hover { background: #4338ca; }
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
  .pro-toggle-btn { background: #1e3a8a; color: #93c5fd; border: 1px solid #2563eb; font-size: 0.82rem; min-height: 36px; padding: 6px 12px; border-radius: 6px; font-weight: bold; cursor: pointer; width: auto; }
  .pro-toggle-btn:hover { background: #1d4ed8; color: #ffffff; }
  .pro-panel { display: none; margin-bottom: 10px; padding: 10px 12px; background: #0f172a; border: 1px solid #334155; border-left: 3px solid #f59e0b; border-radius: 8px; }
  .pro-panel-title { font-size: 0.82rem; color: #fbbf44; font-weight: bold; margin-bottom: 6px; }
  .msg-body h2, .msg-body h3, .msg-body h4 { color: #7dd3fc; margin: 9px 0 4px; font-size: 1.0rem; border-bottom: 1px solid #334155; padding-bottom: 2px; }
  .msg-body h2:first-child, .msg-body h3:first-child { margin-top: 2px; }
  .msg-body p { margin: 4px 0; }
  .msg-body strong { color: #fbbf44; }
  .msg-body ul, .msg-body ol { padding-left: 18px; margin: 3px 0; }
  .msg-body li { margin-bottom: 3px; }
  #chat-bar { position: fixed; bottom: 0; left: 0; right: 0; background: #0b1120; border-top: 1px solid #334155; padding: 8px 12px calc(8px + env(safe-area-inset-bottom)); z-index: 100; box-shadow: 0 -4px 12px rgba(0,0,0,0.4); }
  #chat-inner { max-width: 940px; margin: 0 auto; display: grid; grid-template-columns: 225px 1fr 104px; gap: 8px; }
  #followup-anchor-mode { font-size: 0.85rem; padding: 6px 8px; background: #1e293b; border-color: #475569; color: #e2e8f0; }

  @media (max-width: 720px) {
    .ruler-grid { grid-template-columns: 1fr; }
    #chat-inner { grid-template-columns: 1fr 96px; }
    #followup-anchor-mode { grid-column: 1 / -1; min-height: 36px; }
    body { padding-bottom: calc(134px + env(safe-area-inset-bottom)); }
  }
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
    <span>📈 A股研判终端</span>
  </h1>
  <div class="card">
    <div class="control-grid">
      <input id="symbol" type="text" inputmode="numeric" placeholder="代码 (如600519)" value="600519">
      <select id="timeframe">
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
      <button id="btn" onclick="startAnalysis()">开始五维研判</button>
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
          <span>严格对齐通达信上市全量递推 <b>TROUGHBARS(L,45,1)</b> 波谷低价（含中间层基准与翻倍线）；低于当前价为<b>下方支撑</b>，高于当前价为<b>上方压力</b>，追问可切局部LLV低点重算。</span>
        </div>
        <div class="guide-item">
          <strong>2. 牛熊线 & 顶格量决策线 & 评分 & 双均量</strong>
          <span><b>牛熊线(1.06×AHC22)</b>定中长线多空；<b>决策线</b>取近120周期最大成交量K线的收盘价，收盘站上即解放半年顶格套牢盘；<b>当天/五天前评分</b>看均线斜率；<b>5日/89日均量</b>看资金水位。</span>
        </div>
        <div class="guide-item">
          <strong>3. 威科夫量价（抓主力意图）</strong>
          <span>看成交量和K线实体是否匹配。<b>真突破</b>必须放量长阳站稳；如果<b>成交量暴增但股价不涨（放量滞涨/长上影）</b>，往往是主力借机派发出货；<b>缩量回踩不破前低</b>则是主力洗盘。</span>
        </div>
        <div class="guide-item">
          <strong>4. OBV 能量潮（验资金真伪）</strong>
          <span>把上涨日成交量累加、下跌日减去，反映真金白银流向。<b>OBV 同步创新高</b>说明资金真流入；若<b>股价创新高但 OBV 没创新高（顶背离）</b>，说明是虚拉诱多，极易假突破回落。</span>
        </div>
        <div class="guide-item">
          <strong>5. 道氏结构（辨多空趋势）</strong>
          <span>只看波段高低点排列。<b>高点越来越高、低点也越来越高</b>就是多头趋势（回踩前高不破可低吸）；一旦<b>有效跌破前一个波段低点</b>，上升结构破坏，必须果断止损。</span>
        </div>
        <div class="guide-item">
          <strong>6. 波浪理论（判动力阶段）</strong>
          <span>区分行情走到第几步：<b>3浪主升浪</b>力度最强、突破最可靠；<b>5浪末端</b>往往伴随量价背离，追高风险大；下跌途中的反弹多为 <b>B浪诱多</b>，只宜短线高抛不宜恋战。</span>
        </div>
      </div>
    </div>
  </div>

  <!-- 批量队列看板 -->
  <div id="batch-panel" class="batch-panel">
    <div class="batch-header">
      <span id="batch-status-text">📦 批量队列（2并发安全执行，点击标签切换对应个股研判）</span>
      <button class="btn-sec" style="width:auto;min-height:28px;padding:3px 8px;font-size:0.78rem;" onclick="closeBatchPanel()">关闭队列栏</button>
    </div>
    <div id="batch-pills" class="batch-pills"></div>
  </div>

  <!-- 批量导入弹窗 -->
  <div id="batch-modal" class="modal-mask" onclick="if(event.target===this) closeBatchModal()">
    <div class="modal-card">
      <div class="modal-title">
        <span>📥 批量导入股票代码（最多 5 只）</span>
        <span style="font-size:0.78rem;color:#94a3b8;font-weight:normal;">2并发安全队列 · 自动去重</span>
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
      <span id="progress-stage">⏳ 正在获取前复权实时行情、通达信TROUGHBARS(45)波谷低价与波段骨架...</span>
      <span id="progress-timer">已耗时 0.0s / 预计 ~12s</span>
    </div>
    <div class="progress-track">
      <div id="progress-fill" class="progress-fill"></div>
    </div>
    <div class="progress-sub" id="progress-sub">正在测算台阶线支撑/压力价差、翻倍线、牛熊线、半年顶格量决策线、当天/五天前评分及5日/89日均量线...</div>
  </div>

  <div id="status-wrap" class="status-wrap">
    <div class="meta">
      <span id="meta-text"></span>
      <button class="btn-sec" style="width:auto;" onclick="clearCurrentView()">清空屏幕</button>
    </div>
    <div class="ruler-grid">
      <div id="pct-ruler" class="pct-ruler" style="display:none;"></div>
      <div id="alt-ruler" class="alt-ruler" style="display:none;">
        <span id="alt-ruler-text"></span>
        <button class="alt-quick-btn" onclick="quickFollowupWithAltLlv()" title="一键切换局部LLV窗口低点重算台阶并追问">以此局部底追问</button>
      </div>
    </div>
    <div id="core-ruler" class="core-ruler" style="display:none;"></div>
  </div>

  <div id="chat-stream"></div>

  <div id="chat-bar">
    <div id="chat-inner">
      <select id="followup-anchor-mode" disabled title="选择追问时使用的百分比台阶基准低点">
        <option value="default">📐 默认基准(通达信TROUGHBARS 45/手动)</option>
        <option value="alt_llv" id="opt-alt-anchor">📊 局部周期LLV基准</option>
      </select>
      <input id="followup-input" type="text" disabled placeholder="先点上方「开始五维研判」或载入档案，即可多轮追问..." onkeydown="if(event.key==='Enter') sendFollowup()">
      <button id="send-btn" disabled onclick="sendFollowup()">同步追问</button>
    </div>
  </div>

<script>
const STORAGE_KEY = 'wyckoff_4d_records_v6';
const MAX_BATCH_COUNT = 5;
const BATCH_CONCURRENCY = 2;

let chatHistory = [];
let currentSymbol = "";
let currentDisplayTitle = "";
let currentFreq = "d";
let currentDays = 120;
let currentAnchor = "";
let currentAltInfo = null;
let currentRecordId = null;
let timerInterval = null;
let proPanelCounter = 0;
let batchTasks = [];
let isBatchRunning = false;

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
    ? `📦 批量队列运行中 (${doneCnt}/${batchTasks.length} 完成 · 2并发安全执行)`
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
        const altInfo = {
          alt_base_low: data.alt_base_low,
          alt_base_date: data.alt_base_date,
          alt_gain_pct: data.alt_gain_pct
        };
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
          altInfo,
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

function updateAltDisplay(altInfo) {
  currentAltInfo = altInfo || null;
  const altRuler = document.getElementById('alt-ruler');
  const altText = document.getElementById('alt-ruler-text');
  const optAlt = document.getElementById('opt-alt-anchor');
  if (altInfo && altInfo.alt_base_low) {
    altRuler.style.display = 'flex';
    altText.innerText = `📊 局部LLV参照低点：${altInfo.alt_base_low}元 (${altInfo.alt_base_date} · +${altInfo.alt_gain_pct}%)`;
    optAlt.innerText = `📊 局部LLV(${altInfo.alt_base_low}元·${altInfo.alt_base_date})`;
  } else {
    altRuler.style.display = 'none';
    optAlt.innerText = '📊 局部周期LLV基准';
  }
}

function quickFollowupWithAltLlv() {
  const modeSel = document.getElementById('followup-anchor-mode');
  const input = document.getElementById('followup-input');
  if (modeSel.disabled) return;
  modeSel.value = 'alt_llv';
  if (!input.value.trim()) {
    const altLabel = currentAltInfo ? `${currentAltInfo.alt_base_low}元(${currentAltInfo.alt_base_date})` : '局部LLV低点';
    input.value = `请切换以局部周期LLV低点 ${altLabel} 重算百分比台阶线（严格区分下方支撑与上方压力），结合牛熊线、决策线、当天与五天前评分及5日/89日均量线评估最新买卖止损价位`;
  }
  sendFollowup();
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
      pStage.innerText = '📡 阶段 1/3：同步全量前复权快照、计算通达信TROUGHBARS(45)台阶线、牛熊线、决策线...';
      pTimer.innerText = `已耗时 ${sec}s / 预计 ~12s`;
      pFill.style.width = Math.min(25, 8 + numSec * 6) + '%';
      pSub.innerText = '正在测算台阶线支撑/压力价差、牛熊线、半年顶格量决策线、当天/五天前评分及5日/89日均量线...';
    } else if (numSec <= 14.0) {
      pStage.innerText = '🧠 阶段 2/3：生成【专业五维逐日拆解】与【大白话交易卡】...';
      pTimer.innerText = `已耗时 ${sec}s / 预计 ~14s`;
      pFill.style.width = Math.min(84, 25 + (numSec - 3) * 5.5) + '%';
      pSub.innerText = '正在交叉验证前复权宏观波段结构、台阶线支撑压力、牛熊线与决策线信号...';
    } else {
      const remain = Math.max(0, (50 - numSec)).toFixed(0);
      pStage.innerText = '⚡ 阶段 3/3：云端实例唤醒中...';
      pTimer.innerText = `已耗时 ${sec}s ｜ 约剩 ${remain}s`;
      pFill.style.width = Math.min(96, 84 + (numSec - 14) * 0.35) + '%';
      pSub.innerText = '即将输出结果，请稍候...';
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
  btnEl.innerText = isHidden ? '🔼 收起专业逐日分析' : '📊 点开查看专业五维+逐日分析';
}

function setChatEnabled(enabled) {
  const input = document.getElementById('followup-input');
  const sendBtn = document.getElementById('send-btn');
  const modeSel = document.getElementById('followup-anchor-mode');
  input.disabled = !enabled;
  sendBtn.disabled = !enabled;
  modeSel.disabled = !enabled;
  if (!enabled) modeSel.value = 'default';
  input.placeholder = enabled
    ? '输入追问（可在左侧切换通达信TROUGHBARS 45/局部LLV基准，留空点追问可一键切换重算）...'
    : '先点上方「开始五维研判」或载入档案，即可多轮追问...';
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

function saveRecordWithId(recId, symbol, displayTitle, freq, days, anchor, dataSource, latestDate, latestClose, pctBanner, coreBanner, altInfo, messages) {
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
    altInfo: altInfo || null,
    updatedAt: nowStr,
    messages
  };
  if (idx >= 0) {
    records.splice(idx, 1);
  }
  records.unshift(recordObj);
  saveRecords(records);
}

function upsertCurrentRecord(symbol, displayTitle, freq, days, anchor, dataSource, latestDate, latestClose, pctBanner, coreBanner, altInfo, messages) {
  if (!currentRecordId) {
    currentRecordId = 'rec_' + Date.now();
  }
  saveRecordWithId(currentRecordId, symbol, displayTitle, freq, days, anchor, dataSource, latestDate, latestClose, pctBanner, coreBanner, altInfo, messages);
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
  updateAltDisplay(rec.altInfo);
  stream.innerHTML = '';

  for (let i = 1; i < chatHistory.length; i++) {
    const msg = chatHistory[i];
    appendMessage(msg.role, msg.content, false);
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
    md += `> ${rec.coreBanner}\n`;
  }
  if (rec && rec.altInfo && rec.altInfo.alt_base_low) {
    md += `> 📊 局部周期LLV参照低点：${rec.altInfo.alt_base_low}元 (${rec.altInfo.alt_base_date} · +${rec.altInfo.alt_gain_pct}%)\n\n`;
  }
  for (let i = 1; i < chatHistory.length; i++) {
    const m = chatHistory[i];
    const cleanText = m.content.replace('===PRO_DETAIL===', '\n\n---\n### 💡 大白话速览与交易参考卡（全前复权）\n');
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
    let proPart = '';
    let simplePart = '';

    if (parts.length > 1) {
      const firstBlock = parts[0].trim();
      const secondBlock = parts.slice(1).join('\n').trim();
      if (firstBlock.includes('【大白话') && !secondBlock.includes('【大白话')) {
        simplePart = firstBlock;
        proPart = secondBlock;
      } else {
        proPart = firstBlock;
        simplePart = secondBlock;
      }
    } else {
      simplePart = rawText;
    }

    proPanelCounter += 1;
    const panelId = `pro-panel-${proPanelCounter}`;
    const toggleBtnHtml = proPart
      ? `<button class="pro-toggle-btn" onclick="toggleProPanel('${panelId}', this)">📊 点开查看专业五维+逐日分析</button>`
      : '';
    const proPanelHtml = proPart
      ? `<div id="${panelId}" class="pro-panel"><div class="pro-panel-title">🔬 专业五维量化与逐日/逐K线深度拆解（全前复权）</div><div class="msg-body">${renderCompactMarkdown(proPart)}</div></div>`
      : '';
    const noteHtml = footerNote ? `<div style="font-size:0.76rem;color:#64748b;margin-top:6px;">${footerNote}</div>` : '';

    div.innerHTML = `
      <div class="msg-header">
        <span class="msg-role">🤖 实战研判 · ${currentDisplayTitle || currentSymbol}（前复权）</span>
        ${toggleBtnHtml}
      </div>
      ${proPanelHtml}
      <div class="msg-body">${renderCompactMarkdown(simplePart)}</div>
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
  currentAltInfo = null;
  currentRecordId = null;
  document.getElementById('chat-stream').innerHTML = '';
  document.getElementById('status-wrap').style.display = 'none';
  document.getElementById('pct-ruler').style.display = 'none';
  document.getElementById('core-ruler').style.display = 'none';
  document.getElementById('alt-ruler').style.display = 'none';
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
  btn.innerText = '研判中...';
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
  updateAltDisplay(null);
  startTimer(false);

  try {
    const resp = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol, days, freq, anchor, question, code })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || '请求失败');

    stopTimer();
    currentSymbol = data.symbol;
    currentDisplayTitle = data.display_title || data.symbol;
    currentFreq = data.freq;
    statusWrap.style.display = 'block';
    metaText.innerText = `标的：${currentDisplayTitle} ｜ ${data.data_source} ｜ 最新：${data.latest_date} (收 ${data.latest_close}) ｜ ${data.elapsed_sec}s`;
    if (data.pct_banner) {
      pctRuler.style.display = 'flex';
      pctRuler.innerText = data.pct_banner;
    }
    if (data.core_banner) {
      coreRuler.style.display = 'flex';
      coreRuler.innerText = data.core_banner;
    }
    const altInfo = {
      alt_base_low: data.alt_base_low,
      alt_base_date: data.alt_base_date,
      alt_gain_pct: data.alt_gain_pct
    };
    updateAltDisplay(altInfo);

    chatHistory = [
      { role: 'user', content: data.init_prompt },
      { role: 'assistant', content: data.analysis }
    ];
    upsertCurrentRecord(data.symbol, currentDisplayTitle, data.freq, days, anchor, data.data_source, data.latest_date, data.latest_close, data.pct_banner, data.core_banner, altInfo, chatHistory);
    appendMessage('assistant', data.analysis);
    setChatEnabled(true);
    document.getElementById('followup-input').focus();
  } catch (e) {
    stopTimer();
    statusWrap.style.display = 'block';
    metaText.innerText = '分析出错';
    stream.innerHTML = `<div class="msg-box msg-ai"><p style="color:#f87171;">错误详情：${e.message}</p></div>`;
  } finally {
    btn.disabled = false;
    btn.innerText = '开始五维研判';
  }
}

async function sendFollowup() {
  const input = document.getElementById('followup-input');
  const sendBtn = document.getElementById('send-btn');
  const modeSel = document.getElementById('followup-anchor-mode');
  const code = document.getElementById('code').value.trim();
  const anchor = document.getElementById('anchor').value.trim();
  const useAltLlv = modeSel.value === 'alt_llv';
  let text = input.value.trim();

  if (chatHistory.length === 0 || !currentSymbol) return;
  if (!text) {
    if (useAltLlv) {
      const altLabel = currentAltInfo ? `${currentAltInfo.alt_base_low}元(${currentAltInfo.alt_base_date})` : '局部LLV低点';
      text = `请切换以局部周期LLV低点 ${altLabel} 重算百分比台阶线（严格区分下方支撑与上方压力），结合牛熊线、决策线、当天与五天前评分及5日/89日均量线评估最新买卖止损价位`;
    } else {
      return;
    }
  }

  const displayQuestion = useAltLlv ? `【使用局部周期LLV基准】${text}` : text;

  input.value = '';
  input.disabled = true;
  sendBtn.disabled = true;
  modeSel.disabled = true;
  startTimer(true);

  appendMessage('user', displayQuestion);
  chatHistory.push({ role: 'user', content: displayQuestion });

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        symbol: currentSymbol,
        days: currentDays,
        freq: currentFreq,
        anchor,
        use_alt_llv: useAltLlv,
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
        existing.altInfo || currentAltInfo,
        chatHistory
      );
    }

    const modeTag = useAltLlv ? '局部LLV基准' : '通达信TROUGHBARS(45)默认基准';
    appendMessage('assistant', data.reply, true, `本轮同步最新前复权K线（${modeTag}）推演耗时 ${data.elapsed_sec}s`);
  } catch (e) {
    stopTimer();
    chatHistory.pop();
    appendMessage('assistant', `<span style="color:#f87171;">追问出错：${e.message}</span>`);
  } finally {
    input.disabled = false;
    sendBtn.disabled = false;
    modeSel.disabled = false;
    sendBtn.innerText = '同步追问';
    input.focus();
  }
}
</script>
</body>
</html>"""
