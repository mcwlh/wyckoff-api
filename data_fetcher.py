import time
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional
import requests
from requests.adapters import HTTPAdapter
import pandas as pd
import baostock as bs

# v7.8.4: 放宽超时 + 缩减冗余历史K线 + 减少Baostock兜底频率
DATA_FETCHER_VERSION = "7.8.4"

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
TREND_CACHE: Dict[str, tuple] = {}
BS_LOCK = threading.Lock()
FETCH_POOL = ThreadPoolExecutor(max_workers=12)

BJ_TZ = timezone(timedelta(hours=8))
FREQ_LABELS = {"d": "日线", "15": "15分钟线", "30": "30分钟线", "60": "60分钟线"}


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
        resp = HTTP_SESSION.get(url, params=params, timeout=3.5).json()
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


def fetch_realtime_quote(ts_code: str, sina_code: str) -> Optional[Dict[str, Any]]:
    now_ts = time.time()
    if ts_code in RT_QUOTE_CACHE:
        c_ts, c_q = RT_QUOTE_CACHE[ts_code]
        if now_ts - c_ts < 3.0:
            return c_q

    result = None
    try:
        resp = HTTP_SESSION.get(f"http://qt.gtimg.cn/q={sina_code}", timeout=2.5)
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
            resp = HTTP_SESSION.get(f"http://hq.sinajs.cn/list={sina_code}", headers=headers, timeout=2.5)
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
    # 优化：最多拉取 800 根（足够覆盖 MA250 及回溯），大幅减小海外传输体积
    params = {"param": f"{sina_code},day,{s_fmt},{e_fmt},800,qfq"}
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"}

    last_err = None
    resp_json = None
    for attempt in range(2):
        try:
            r = HTTP_SESSION.get(url, params=params, headers=headers, timeout=6.0)
            resp_json = r.json()
            break
        except Exception as e:
            last_err = e
            time.sleep(0.2)
    if resp_json is None:
        raise RuntimeError(f"腾讯前复权请求失败: {last_err}")

    stock_node = (resp_json.get("data") or {}).get(sina_code) or {}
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
        "klt": "101", "fqt": "1", "beg": start_date, "end": end_date, "lmt": "800"
    }
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}

    last_err = None
    resp_json = None
    for attempt in range(2):
        try:
            r = HTTP_SESSION.get(url, params=params, headers=headers, timeout=5.0)
            resp_json = r.json()
            break
        except Exception as e:
            last_err = e
            time.sleep(0.2)
    if resp_json is None:
        raise RuntimeError(f"东方财富前复权请求失败: {last_err}")

    data_obj = resp_json.get("data") or {}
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


def fetch_from_baostock(bs_code: str, start_date: str, end_date: str, freq: str = "d") -> pd.DataFrame:
    print(f"[DATA_FETCHER v{DATA_FETCHER_VERSION}] Fallback to Baostock for {bs_code} ({freq})")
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


def fetch_recent_intraday_extrema(ts_code: str, sina_code: str) -> Dict[str, Dict[str, Any]]:
    """
    极速获取近 5 个交易日的分时极值时间（最高价时刻 / 最低价时刻 / 收盘 15:00）。
    返回: { "YYYYMMDD": {"high": {"p": float, "t": "HH:MM"}, "low": {"p": float, "t": "HH:MM"}} }
    主用腾讯 5 日分时接口，失败时静默降级到东方财富 trends2 接口；带缓存与 2s 短超时，保证速度。
    """
    now_ts = time.time()
    ttl = 60.0 if is_cn_trading_time() else 3600.0
    if ts_code in TREND_CACHE:
        c_ts, c_data = TREND_CACHE[ts_code]
        if now_ts - c_ts < ttl:
            return c_data

    result: Dict[str, Dict[str, Any]] = {}

    # 1. 主用：腾讯 5 日分时接口
    try:
        url = "https://web.ifzq.gtimg.cn/appstock/app/day/query"
        params = {"code": sina_code}
        headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"}
        resp = HTTP_SESSION.get(url, params=params, headers=headers, timeout=2.0).json()
        days_node = ((resp.get("data") or {}).get(sina_code) or {}).get("data") or []
        for day_item in days_node:
            d_str = str(day_item.get("date", "")).replace("-", "")
            rows = day_item.get("data") or []
            if not d_str or not rows:
                continue
            hi_p, hi_t = -1.0, ""
            lo_p, lo_t = 1e18, ""
            for r in rows:
                parts = str(r).split(" ")
                if len(parts) >= 2:
                    t_raw = parts[0]
                    t_fmt = f"{t_raw[:2]}:{t_raw[2:4]}" if len(t_raw) >= 4 else t_raw
                    try:
                        p = float(parts[1])
                    except ValueError:
                        continue
                    if p > hi_p:
                        hi_p, hi_t = p, t_fmt
                    if 0 < p < lo_p:
                        lo_p, lo_t = p, t_fmt
            if hi_p > 0 and lo_p < 1e17:
                result[d_str] = {
                    "high": {"p": round(hi_p, 2), "t": hi_t},
                    "low": {"p": round(lo_p, 2), "t": lo_t},
                }
    except Exception:
        pass

    # 2. 兜底：东方财富 trends2 近 5 日分时
    if not result:
        try:
            code_num, suffix = ts_code.split(".")
            secid = f"1.{code_num}" if suffix == "SH" else f"0.{code_num}"
            url = "https://push2his.eastmoney.com/api/qt/stock/trends2/get"
            params = {
                "secid": secid,
                "fields1": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                "ndays": "5",
                "iscr": "0",
            }
            headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}
            resp = HTTP_SESSION.get(url, params=params, headers=headers, timeout=2.0).json()
            trends = (resp.get("data") or {}).get("trends") or []
            for item in trends:
                parts = str(item).split(",")
                if len(parts) >= 4:
                    dt_str = parts[0]  # "YYYY-MM-DD HH:MM"
                    d_str = dt_str[:10].replace("-", "")
                    t_fmt = dt_str[11:16]
                    try:
                        p = float(parts[2])
                    except ValueError:
                        continue
                    slot = result.setdefault(
                        d_str,
                        {"high": {"p": -1.0, "t": ""}, "low": {"p": 1e18, "t": ""}},
                    )
                    if p > slot["high"]["p"]:
                        slot["high"] = {"p": round(p, 2), "t": t_fmt}
                    if 0 < p < slot["low"]["p"]:
                        slot["low"] = {"p": round(p, 2), "t": t_fmt}
        except Exception:
            pass

    if result:
        TREND_CACHE[ts_code] = (now_ts, result)
    return result
