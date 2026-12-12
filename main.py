import os
import time
import requests
import pandas as pd
import numpy as np
import baostock as bs
from datetime import datetime, timedelta
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="A股四维量价结构与真假突破研判终端 (极速版)", version="4.4.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN", "")
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")
ACCESS_CODE = os.getenv("ACCESS_CODE", "")

# 内存行情缓存: {(symbol, days, freq): (timestamp, data_dict)}，缓存 180 秒，多轮追问零延迟
MARKET_CACHE: Dict[tuple, tuple] = {}
CACHE_TTL_SECONDS = 180

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "4.4.0"}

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
    resp = requests.post(url, json=payload, timeout=6).json()
    if resp.get("code") != 0 or not resp.get("data", {}).get("items"):
        raise RuntimeError(f"Tushare 返回异常: {resp.get('msg')}")
    cols = resp["data"]["fields"]
    df = pd.DataFrame(resp["data"]["items"], columns=cols)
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
        ts_code, bs_code = normalize_code(symbol)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if freq not in FREQ_LABELS:
        raise HTTPException(status_code=400, detail=f"不支持的周期类型: {freq}")

    # 命中 3 分钟内存缓存直接秒回
    cache_key = (ts_code, days, freq)
    now_ts = time.time()
    if cache_key in MARKET_CACHE:
        cached_ts, cached_res = MARKET_CACHE[cache_key]
        if now_ts - cached_ts < CACHE_TTL_SECONDS:
            res_copy = dict(cached_res)
            res_copy["data_source"] = cached_res["data_source"] + " · 极速缓存"
            return res_copy

    end_dt = datetime.now()
    if freq == "d":
        lookback_cal_days = max(int(days * 1.6) + 90, 110)
        start_dt = end_dt - timedelta(days=lookback_cal_days)
        s_str, e_str = start_dt.strftime("%Y%m%d"), end_dt.strftime("%Y%m%d")
        if TUSHARE_TOKEN:
            source = "Tushare Pro (日线)"
            try:
                df = fetch_from_tushare(ts_code, s_str, e_str)
            except Exception:
                source = "Baostock (日线)"
                df = fetch_from_baostock(bs_code, s_str, e_str, freq="d")
        else:
            source = "Baostock (日线)"
            try:
                df = fetch_from_baostock(bs_code, s_str, e_str, freq="d")
            except Exception as e2:
                raise HTTPException(status_code=502, detail=f"行情获取失败: {str(e2)}")
    else:
        start_dt = end_dt - timedelta(days=45)
        s_str, e_str = start_dt.strftime("%Y%m%d"), end_dt.strftime("%Y%m%d")
        source = f"Baostock ({FREQ_LABELS[freq]})"
        try:
            df = fetch_from_baostock(bs_code, s_str, e_str, freq=freq)
        except Exception as e2:
            raise HTTPException(status_code=502, detail=f"分钟级行情获取失败: {str(e2)}")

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
        "freq": freq,
        "freq_label": FREQ_LABELS[freq],
        "data_source": source,
        "bars_count": len(df_recent),
        "latest_bar": latest_bar,
        "ohlcv_csv": csv_data
    }
    MARKET_CACHE[cache_key] = (now_ts, result)
    return result

def call_zhipu(messages: List[Dict[str, str]]) -> str:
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
        "max_tokens": 1600
    }
    resp = requests.post(zhipu_url, headers=headers, json=payload, timeout=55)
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"智谱 API 调用失败 ({resp.status_code}): {resp.text}")
    resp_json = resp.json()
    try:
        return resp_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise HTTPException(status_code=502, detail=f"智谱返回内容异常: {resp_json}")

ACTION_RULE_PROMPT = """
每次回答末尾必须单独列出【最新K线实战操作建议】模块，精炼直击重点，严格锚定最新一根K线（时间/日期、收盘价、量比、OBV）：
- **真假突破最终定性**：真突破确立 / 假突破诱多（UTAD/B浪陷阱） / 突破前夜蓄势 / 破位下跌（四选一，一句话说清核心量价证据）
- **当前操作指令**：观望 / 突破回踩确认低吸 / 放量突破跟随 / 减仓止损（四选一）
- **关键触发点位**：明确入场/加仓的精确价格阈值及量比（vol_ratio）要求
- **硬性止损边界**：跌破哪一具体价格必须离场，并给出上方第一目标位"""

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
    micro_hint = ""
    if req.freq == "d" and req.days <= 10:
        micro_hint = f"\n【短周期微观拆解要求】本次仅聚焦最近 {req.days} 个交易日，请逐日剖析这 {req.days} 根K线的开盘强弱、盘中承接、尾盘收盘位置及量比变化。"
    elif req.freq != "d":
        micro_hint = f"\n【分钟级分时结构要求】本次为 {data['freq_label']} 级别数据，请重点识别分时多空分水岭、放量异动及回踩承接。"

    init_prompt = f"""你是一位精通**威科夫操盘法、OBV能量潮、道氏理论与艾略特波浪理论**的A股实战派量价结构专家。请用高密度、精炼的语言直接输出结论，避免空泛理论科普。
以下是股票 {data['symbol']} 最近 {data['bars_count']} {unit_name}的量价数据（CSV格式）：

{data['ohlcv_csv']}

最新一根K线（{lb['trade_date']}）快照：开 {lb['open']}，高 {lb['high']}，低 {lb['low']}，收 {lb['close']}（{lb['pct_chg']}%），量比 {lb['vol_ratio']}，OBV={lb['obv']}（OBV_MA10={lb['obv_ma10']}），MA20={lb['ma20']}，MA50={lb['ma50']}。{micro_hint}
用户补充关注点：{req.question if req.question else '全面拆解当前结构，重点验证关键边界的真假突破'}

请严格按以下**四维共振框架**输出实战研判（引用具体日期/时间与价格）：
1. **威科夫量价与事件定位**：定性当前阶段；标注关键 SC/BC、AR、ST、Spring、UT/UTAD 或 SOS；评估突破位是否存在“放量滞涨”或“缩量回踩确认（LPS）”。
2. **OBV 能量潮验证**：对比股价高低点与 `obv`、`obv_ma10` 的同步性，排查顶底背离或主力提前吸筹抢跑迹象。
3. **道氏理论趋势结构**：梳理近期波段高低点序列，验证当前突破是否有效站稳前一波段高点。
4. **波浪理论浪型推演**：鉴别当前上涨/突破属于**第 3 浪主升推动浪**（真突破），还是**第 5 浪末期衰竭**、**B 浪反弹**或**楔形诱多**。
{ACTION_RULE_PROMPT}"""

    messages = [
        {"role": "system", "content": "你是一位严谨、高效的A股技术分析专家，擅长融合威科夫操盘法、OBV能量潮、道氏理论与波浪理论验证真假突破，行文干练精准，锚定具体日期与价格。"},
        {"role": "user", "content": init_prompt}
    ]
    result_text = call_zhipu(messages)
    elapsed = round(time.time() - t0, 1)

    return {
        "symbol": data["symbol"],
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
            f"\n\n【系统同步最新15根{fresh_data['freq_label']}与OBV行情 ({fresh_data['symbol']}，最新K线 {lb['trade_date']} 收盘 {lb['close']}，量比 {lb['vol_ratio']}，OBV={lb['obv']}，OBV_MA10={lb['obv_ma10']})】\n"
            f"{fresh_data['ohlcv_csv']}\n"
            f"请结合上述最新K线与OBV数据，从四维视角精炼回答用户追问，并在文末更新【最新K线实战操作建议】。"
        )
    except Exception:
        latest_snippet = "\n\n（注：基于历史上下文中的最新K线与OBV数据进行推演，并在文末给出具体点位操作建议。）"

    patched_messages = [dict(m) for m in req.messages]
    if patched_messages and patched_messages[-1]["role"] == "user":
        patched_messages[-1]["content"] += latest_snippet

    full_messages = [
        {"role": "system", "content": f"你是一位严谨、高效的A股技术分析专家，精通威科夫操盘法、OBV能量潮、道氏理论与波浪理论。行文精炼直接，引用具体时间/日期与价格。{ACTION_RULE_PROMPT}"}
    ] + patched_messages

    reply = call_zhipu(full_messages)
    elapsed = round(time.time() - t0, 1)
    return {"reply": reply, "elapsed_sec": elapsed}

@app.get("/", response_class=HTMLResponse)
def index_page():
    return r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>A股四维量价与真假突破研判终端</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; max-width: 900px; margin: 0 auto; padding: 20px 16px 100px; line-height: 1.68; }
  h1 { color: #38bdf8; font-size: 1.4rem; margin-bottom: 16px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .badge { font-size: 0.78rem; background: #1e3a8a; color: #93c5fd; padding: 3px 10px; border-radius: 999px; font-weight: normal; }
  .card { background: #1e293b; padding: 18px 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); margin-bottom: 18px; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
  input, select, button { padding: 10px 14px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; font-size: 0.95rem; }
  input { flex: 1; min-width: 120px; }
  button { background: #0284c7; border: none; font-weight: bold; cursor: pointer; transition: 0.2s; white-space: nowrap; }
  button:hover { background: #0369a1; }
  button:disabled { background: #475569; cursor: not-allowed; opacity: 0.8; }
  .btn-sec { background: #334155; font-weight: normal; font-size: 0.85rem; padding: 6px 12px; }
  .btn-sec:hover { background: #475569; }
  .btn-danger { background: #7f1d1d; font-weight: normal; font-size: 0.85rem; padding: 6px 12px; }
  .btn-danger:hover { background: #991b1b; }
  .history-bar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; padding-top: 10px; border-top: 1px dashed #334155; margin-top: 12px; }
  .history-bar select { flex: 1; min-width: 220px; font-size: 0.88rem; padding: 7px 10px; background: #0f172a; }
  .meta { font-size: 0.85rem; color: #94a3b8; margin-bottom: 14px; border-bottom: 1px solid #334155; padding-bottom: 8px; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .progress-box { background: #1e293b; border: 1px solid #0284c7; border-radius: 10px; padding: 14px 18px; margin-bottom: 16px; display: none; }
  .progress-head { display: flex; justify-content: space-between; align-items: center; font-size: 0.92rem; color: #38bdf8; margin-bottom: 8px; font-weight: bold; }
  .progress-track { width: 100%; height: 6px; background: #0f172a; border-radius: 999px; overflow: hidden; }
  .progress-fill { height: 100%; width: 5%; background: linear-gradient(90deg, #0284c7, #38bdf8); transition: width 0.4s ease; }
  .progress-sub { font-size: 0.8rem; color: #94a3b8; margin-top: 6px; }
  .msg-box { margin-bottom: 16px; padding: 16px 20px; border-radius: 12px; }
  .msg-ai { background: #1e293b; border-left: 4px solid #38bdf8; }
  .msg-user { background: #172554; border-right: 4px solid #60a5fa; margin-left: 36px; }
  .msg-role { font-size: 0.8rem; color: #94a3b8; margin-bottom: 8px; font-weight: bold; }
  .msg-body h2, .msg-body h3, .msg-body h4 { color: #7dd3fc; margin: 1.1em 0 0.4em; font-size: 1.06rem; }
  .msg-body strong { color: #fbbf44; }
  .msg-body ul { padding-left: 20px; margin: 6px 0; }
  .msg-body li { margin-bottom: 4px; }
  #chat-bar { position: fixed; bottom: 0; left: 0; right: 0; background: #0b1120; border-top: 1px solid #334155; padding: 12px 16px; z-index: 100; box-shadow: 0 -4px 12px rgba(0,0,0,0.4); }
  #chat-inner { max-width: 900px; margin: 0 auto; display: flex; gap: 10px; }
</style>
</head>
<body>
  <h1>
    <span>📈 A股四维量价与真假突破研判终端</span>
    <span class="badge">极速缓存 · 日线/分钟级 · 威科夫 · OBV · 道氏 · 波浪</span>
  </h1>
  <div class="card">
    <div class="row">
      <input id="symbol" type="text" placeholder="股票代码 (如 600519)" value="600519">
      <select id="timeframe">
        <optgroup label="── 短线微观日线 ──">
          <option value="d:3">近 3 交易日 (超短试盘/异动)</option>
          <option value="d:5" selected>近 5 交易日 (周线级微观量价)</option>
          <option value="d:10">近 10 交易日 (双周启动验证)</option>
        </optgroup>
        <optgroup label="── 中大周期日线 ──">
          <option value="d:60">近 60 交易日 (季度波段突破)</option>
          <option value="d:120">近 120 交易日 (半年标准结构)</option>
          <option value="d:250">近 250 交易日 (年线大浪背景)</option>
        </optgroup>
        <optgroup label="── 分钟级分时结构 (Baostock) ──">
          <option value="15:80">15分钟线 · 近80根 (约5日分时)</option>
          <option value="30:80">30分钟线 · 近80根 (约10日分时)</option>
          <option value="60:80">60分钟线 · 近80根 (约20日分时)</option>
        </optgroup>
      </select>
      <input id="code" type="password" placeholder="访问密码 (若未设可留空)">
      <button id="btn" onclick="startAnalysis()">开始四维研判</button>
    </div>
    <input id="question" type="text" style="width: 100%; box-sizing: border-box;" placeholder="可选：补充首轮关注点（如：近5日放量突破，结合OBV和波浪判断是否为真突破？）">
    
    <div class="history-bar">
      <span style="font-size:0.85rem; color:#94a3b8;">📂 本地历史档案：</span>
      <select id="history-select" onchange="loadSelectedHistory()">
        <option value="">-- 暂无保存的研判记录 --</option>
      </select>
      <button class="btn-sec" onclick="exportMarkdown()">导出当前MD</button>
      <button class="btn-danger" onclick="deleteCurrentHistory()">删除此条</button>
    </div>
  </div>

  <!-- 动态倒计时与阶段进度提示卡片 -->
  <div id="progress-box" class="progress-box">
    <div class="progress-head">
      <span id="progress-stage">⏳ 正在连接行情引擎与计算指标...</span>
      <span id="progress-timer">已耗时 0.0s / 预计 ~10s</span>
    </div>
    <div class="progress-track">
      <div id="progress-fill" class="progress-fill"></div>
    </div>
    <div id="progress-sub" class="progress-sub">正在拉取最新K线序列、计算5日量比与OBV能量潮...</div>
  </div>

  <div id="status-bar" class="meta" style="display:none;">
    <span id="meta-text"></span>
    <button class="btn-sec" onclick="clearCurrentView()">清空屏幕</button>
  </div>

  <div id="chat-stream"></div>

  <div id="chat-bar">
    <div id="chat-inner">
      <input id="followup-input" type="text" disabled placeholder="请先点击上方「开始四维研判」或载入历史档案，即可在此多轮同步K线追问..." onkeydown="if(event.key==='Enter') sendFollowup()">
      <button id="send-btn" disabled onclick="sendFollowup()">同步K线并追问</button>
    </div>
  </div>

<script>
const STORAGE_KEY = 'wyckoff_4d_records_v3';
let chatHistory = [];
let currentSymbol = "";
let currentFreq = "d";
let currentRecordId = null;
let timerInterval = null;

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
      sendBtn.innerText = `推演中 (${sec}s)...`;
      return;
    }

    if (numSec <= 3.0) {
      pStage.innerText = '📡 阶段 1/3：拉取A股K线与计算OBV能量潮...';
      pTimer.innerText = `已耗时 ${sec}s / 预计 ~10s`;
      pFill.style.width = Math.min(25, 8 + numSec * 6) + '%';
      pSub.innerText = '正在同步最新开高低收、5日量比、OBV_MA10 与 MA20/MA50 均线...';
    } else if (numSec <= 12.0) {
      pStage.innerText = '🧠 阶段 2/3：四维模型交叉推演中（威科夫+OBV+道氏+波浪）...';
      pTimer.innerText = `已耗时 ${sec}s / 预计 ~12s`;
      pFill.style.width = Math.min(82, 25 + (numSec - 3) * 6) + '%';
      pSub.innerText = '正在比对高低点序列与量价背离，生成最新K线买卖边界建议...';
    } else {
      // 超过 12 秒大概率触发了 Render 免费实例 15 分钟休眠冷启动
      const remain = Math.max(0, (50 - numSec)).toFixed(0);
      pStage.innerText = '⚡ 阶段 3/3：云端实例冷启动唤醒中（15分钟未访问会自动休眠）...';
      pTimer.innerText = `已耗时 ${sec}s ｜ 唤醒倒计时约 ${remain}s`;
      pFill.style.width = Math.min(96, 82 + (numSec - 12) * 0.4) + '%';
      pSub.innerText = '云端容器唤醒后将自动完成计算并输出结果，请勿重复刷新页面...';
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

function renderSimpleMarkdown(md) {
  if (!md) return '';
  let html = md
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  html = html.replace(/^#### (.*$)/gim, '<h4>$1</h4>');
  html = html.replace(/^### (.*$)/gim, '<h3>$1</h3>');
  html = html.replace(/^## (.*$)/gim, '<h2>$1</h2>');
  html = html.replace(/^# (.*$)/gim, '<h2>$1</h2>');
  html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/`([^`]+)`/g, '<code style="background:#0f172a;padding:2px 5px;border-radius:4px;color:#38bdf8;">$1</code>');
  html = html.replace(/^\s*[-*]\s+(.*$)/gim, '<li>$1</li>');
  html = html.replace(/(<li>.*<\/li>\n?)+/g, '<ul>$&</ul>');
  html = html.replace(/\n\n/g, '<br><br>');
  html = html.replace(/\n/g, '<br>');
  return html;
}

function setChatEnabled(enabled) {
  const input = document.getElementById('followup-input');
  const sendBtn = document.getElementById('send-btn');
  input.disabled = !enabled;
  sendBtn.disabled = !enabled;
  input.placeholder = enabled
    ? '已激活多轮模式！输入追问（命中3分钟缓存秒回，如：明日回踩多少可低吸？止损设哪？）...'
    : '请先点击上方「开始四维研判」或载入历史档案，即可在此多轮同步K线追问...';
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
  sel.innerHTML = '<option value="">-- 选择历史研判记录恢复对话 (' + records.length + '条) --</option>' +
    records.map(r => {
      const selected = r.id === currentRecordId ? 'selected' : '';
      const turnCount = Math.floor(r.messages.length / 2);
      const tfTag = r.freq === 'd' ? `${r.days}日线` : `${r.freq}分钟×${r.days}`;
      return `<option value="${r.id}" ${selected}>[${r.updatedAt}] ${r.symbol} (${tfTag} · 收${r.latestClose} · ${turnCount}轮)</option>`;
    }).join('');
}

function upsertCurrentRecord(symbol, freq, days, dataSource, latestDate, latestClose, messages) {
  const records = getRecords();
  const nowStr = new Date().toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
  if (!currentRecordId) {
    currentRecordId = 'rec_' + Date.now();
  }
  const idx = records.findIndex(r => r.id === currentRecordId);
  const recordObj = {
    id: currentRecordId,
    symbol,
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
  currentFreq = rec.freq || 'd';
  chatHistory = rec.messages;

  document.getElementById('symbol').value = rec.symbol.split('.')[0];
  document.getElementById('timeframe').value = `${currentFreq}:${rec.days}`;

  const statusBar = document.getElementById('status-bar');
  const metaText = document.getElementById('meta-text');
  const stream = document.getElementById('chat-stream');

  statusBar.style.display = 'flex';
  metaText.innerText = `已载入历史档案：${rec.symbol} ｜ 基准K线：${rec.latestDate} (收 ${rec.latestClose}) ｜ 下方追问将自动同步最新K线`;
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
  const title = rec ? `${rec.symbol}_四维真假突破复盘_${rec.latestDate.replace(/[: ]/g, '-')}` : `${currentSymbol}_四维复盘`;
  let md = `# ${title}\n\n`;
  for (let i = 1; i < chatHistory.length; i++) {
    const m = chatHistory[i];
    md += m.role === 'user' ? `## 🧑‍💻 追问\n${m.content}\n\n---\n\n` : `## 🤖 研判结论\n${m.content}\n\n---\n\n`;
  }
  const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${title}.md`;
  a.click();
}

function appendMessage(role, markdownText, autoScroll = true) {
  const stream = document.getElementById('chat-stream');
  const div = document.createElement('div');
  div.className = role === 'user' ? 'msg-box msg-user' : 'msg-box msg-ai';
  const roleLabel = role === 'user' ? '🧑‍💻 你的追问' : '🤖 四维操盘官 (威科夫 + OBV + 道氏 + 波浪)';
  div.innerHTML = `<div class="msg-role">${roleLabel}</div><div class="msg-body">${renderSimpleMarkdown(markdownText)}</div>`;
  stream.appendChild(div);
  if (autoScroll) {
    window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
  }
}

function clearCurrentView() {
  stopTimer();
  chatHistory = [];
  currentSymbol = "";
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
  btn.innerText = '研判推演中...';
  stream.innerHTML = '';
  chatHistory = [];
  currentRecordId = null;
  currentSymbol = symbol;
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
    currentFreq = data.freq;
    statusBar.style.display = 'flex';
    metaText.innerText = `标的：${data.symbol} ｜ 级别：${data.freq_label} ｜ 数据源：${data.data_source} ｜ 最新K线：${data.latest_date} (收 ${data.latest_close}) ｜ 耗时 ${data.elapsed_sec}s`;
    chatHistory = [
      { role: 'user', content: data.init_prompt },
      { role: 'assistant', content: data.analysis }
    ];
    upsertCurrentRecord(data.symbol, data.freq, days, data.data_source, data.latest_date, data.latest_close, chatHistory);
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
      upsertCurrentRecord(existing.symbol, existing.freq, existing.days, existing.dataSource, existing.latestDate, existing.latestClose, chatHistory);
    }

    appendMessage('assistant', data.reply + `\n\n*(本轮推演耗时 ${data.elapsed_sec}s)*`);
  } catch (e) {
    stopTimer();
    chatHistory.pop();
    appendMessage('assistant', `<span style="color:#f87171;">追问出错：${e.message}</span>`);
  } finally {
    input.disabled = false;
    sendBtn.disabled = false;
    sendBtn.innerText = '同步K线并追问';
    input.focus();
  }
}
</script>
</body>
</html>"""