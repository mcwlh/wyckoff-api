import os
import requests
import pandas as pd
import baostock as bs
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="A股威科夫量价数据云端接口", version="1.0.0")

# 允许跨域，方便 LobeChat / LibreChat 等云端前端直接调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN", "")

def normalize_code(symbol: str):
    """将 6 位数字代码标准化为 Tushare 和 Baostock 格式"""
    code = symbol.strip().upper().split(".")[0]
    if code.startswith(("60", "68")):
        return f"{code}.SH", f"sh.{code}"
    elif code.startswith(("00", "30")):
        return f"{code}.SZ", f"sz.{code}"
    elif code.startswith(("8", "4", "92")):
        return f"{code}.BJ", f"bj.{code}"
    raise ValueError(f"无法识别的A股代码格式: {symbol}")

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
    resp = requests.post(url, json=payload, timeout=10).json()
    if resp.get("code") != 0 or not resp.get("data", {}).get("items"):
        raise RuntimeError(f"Tushare 返回异常: {resp.get('msg')}")
    
    cols = resp["data"]["fields"]
    df = pd.DataFrame(resp["data"]["items"], columns=cols)
    df = df.sort_values("trade_date").reset_index(drop=True)
    return df

def fetch_from_baostock(bs_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    s_fmt = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}"
    e_fmt = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"
    lg = bs.login()
    if lg.error_code != '0':
        raise RuntimeError(f"Baostock 登录失败: {lg.error_msg}")
    try:
        rs = bs.query_history_k_data_plus(
            bs_code,
            "date,open,high,low,close,volume,amount,pctChg",
            start_date=s_fmt, end_date=e_fmt,
            frequency="d", adjustflag="2" # 2为前复权
        )
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        if not data_list:
            raise RuntimeError("Baostock 返回数据为空")
        df = pd.DataFrame(data_list, columns=["trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg"])
        df["trade_date"] = df["trade_date"].str.replace("-", "")
        for col in ["open", "high", "low", "close", "vol", "amount", "pct_chg"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    finally:
        bs.logout()

@app.get("/api/wyckoff_data")
def get_wyckoff_data(symbol: str, days: int = 120):
    """
    获取指定A股近N个交易日的量价数据（含MA20、MA50及5日量比），专用于威科夫分析
    """
    try:
        ts_code, bs_code = normalize_code(symbol)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    end_dt = datetime.now()
    # 多取 80 个自然日以保证剔除节假日后仍能准确计算 MA50
    start_dt = end_dt - timedelta(days=int(days * 1.6) + 80)
    s_str, e_str = start_dt.strftime("%Y%m%d"), end_dt.strftime("%Y%m%d")

    source = "Tushare Pro"
    try:
        df = fetch_from_tushare(ts_code, s_str, e_str)
    except Exception:
        source = "Baostock"
        try:
            df = fetch_from_baostock(bs_code, s_str, e_str)
        except Exception as e2:
            raise HTTPException(status_code=502, detail=f"双数据源均获取失败: {str(e2)}")

    # 计算威科夫分析所需的均线与量能异动倍数
    df["ma20"] = df["close"].rolling(20).mean().round(2)
    df["ma50"] = df["close"].rolling(50).mean().round(2)
    df["vol_ma5"] = df["vol"].rolling(5).mean()
    df["vol_ratio"] = (df["vol"] / df["vol_ma5"]).round(2)

    # 截取用户请求的最近 N 根 K 线并转为紧凑的 CSV 文本（极大节省 LLM Token）
    df_recent = df.tail(days).copy()
    cols_out = ["trade_date", "open", "high", "low", "close", "pct_chg", "vol", "vol_ratio", "ma20", "ma50"]
    csv_data = df_recent[cols_out].to_csv(index=False)

    return {
        "symbol": ts_code,
        "data_source": source,
        "bars_count": len(df_recent),
        "ohlcv_csv": csv_data
    }
