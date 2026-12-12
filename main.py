import os
import requests
import pandas as pd
import baostock as bs
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="A股威科夫操盘法云端分析终端", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
ACCESS_CODE = os.getenv("ACCESS_CODE", "")  # 可选：设置后前端需输入密码才可调用

def normalize_code(symbol: str):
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
    return df.sort_values("trade_date").reset_index(drop=True)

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
            frequency="d", adjustflag="2"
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
        # 剔除停牌或成交量为0的无效交易日
        df = df[df["vol"] > 0].reset_index(drop=True)
        for col in ["open", "high", "low", "close", "pct_chg"]:
            df[col] = df[col].round(2)
        return df
    finally:
        bs.logout()

@app.get("/api/wyckoff_data")
def get_wyckoff_data(symbol: str, days: int = 120):
    try:
        ts_code, bs_code = normalize_code(symbol)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=int(days * 1.6) + 80)
    s_str, e_str = start_dt.strftime("%Y%m%d"), end_dt.strftime("%Y%m
