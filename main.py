import os
import requests
import pandas as pd
import baostock as bs
from datetime import datetime, timedelta
from typing import List, Dict
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="A股威科夫操盘法云端分析终端 (多轮实时K线版)", version="3.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN", "")
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")
ACCESS_CODE = os.getenv("ACCESS_CODE", "")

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

    df["ma20"] = df["close"].rolling(20).mean().round(2)
    df["ma50"] = df["close"].rolling(50).mean().round(2)
    df["vol_ma5"] = df["vol"].rolling(5).mean()
    df["vol_ratio"] = (df["vol"] / df["vol_ma5"]).round(2)

    df_recent = df.tail(days).copy()
    cols_out = ["trade_date", "open", "high", "low", "close", "pct_chg", "vol", "vol_ratio", "ma20", "ma50"]
    csv_data = df_recent[cols_out].to_csv(index=False)
    latest_bar = df_recent.iloc[-1].to_dict()

    return {
        "symbol": ts_code,
        "data_source": source,
        "bars_count": len(df_recent),
        "latest_bar": latest_bar,
        "ohlcv_csv": csv_data
    }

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
        "temperature": 0.25
    }
    resp = requests.post(zhipu_url, headers=headers, json=payload, timeout=60)
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"智谱 API 调用失败 ({resp.status_code}): {resp.text}")
    resp_json = resp.json()
    try:
        return resp_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise HTTPException(status_code=502, detail=f"智谱返回内容异常: {resp_json}")

ACTION_RULE_PROMPT = """
每次回答的最后，必须单独列出【最新K线实战操作建议】模块，严格锚定最新一根K线（日期、收盘价、量比）给出可执行的交易计划：
- **当前动作定性**：观望 / 试探性低吸 / 突破跟随 / 减仓风控（四选一，简述核心量价依据）
- **入场/加仓触发条件**：明确价格突破位或缩量回踩支撑区间，以及对应的成交量要求
- **硬性止损边界**：跌破哪一具体价格（如 Spring 低点或关键支撑下沿）说明结构破坏必须离场
- **上方阻力与目标位**：给出第一阻力测试位及盈亏比评估"""

class AnalyzeReq(BaseModel):
    symbol: str
    days: int = 120
    question: str = ""
    code: str = ""

@app.post("/api/analyze")
def analyze_stock(req: AnalyzeReq):
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    
    data = get_wyckoff_data(req.symbol, req.days)
    lb = data["latest_bar"]
    init_prompt = f"""你是一位精通威科夫操盘法（Wyckoff Method）的A股量价分析专家。
以下是股票 {data['symbol']} 最近 {data['bars_count']} 个交易日的日线量价数据（CSV格式，含开高低收、涨跌幅pct_chg、成交量vol、5日量比vol_ratio、MA20、MA50）：

{data['ohlcv_csv']}

最新一个交易日（{lb['trade_date']}）快照：开盘 {lb['open']}，最高 {lb['high']}，最低 {lb['low']}，收盘 {lb['close']}，涨跌幅 {lb['pct_chg']}%，量比 {lb['vol_ratio']}，MA20={lb['ma20']}，MA50={lb['ma50']}。
用户补充关注点：{req.question if req.question else '全面拆解当前威科夫阶段与最新K线买卖边界'}

请严格按照威科夫体系输出结构化实战研判：
1. **大周期趋势与阶段定性**：结合 MA20、MA50 的排列与斜率，判断当前处于吸筹（Accumulation）、拉升（Markup）、派发（Distribution）还是下跌（Markdown）阶段。
2. **关键威科夫事件定位（务必标注具体日期与价格）**：识别区间内的恐慌抛售（SC）/抢购高潮（BC）、自动反弹/回落（AR）、二次测试（ST）、终极震仓（Spring）或上冲回落（UT/UTAD）、强势出现（SOS）或弱势出现（SOW）。
3. **努力与结果（最新K线量价拆解）**：重点剖析最近 5 个交易日尤其是最新一日（{lb['trade_date']}）的量比与实体/上下影线形态，判断当前是供应枯竭还是需求衰竭。
{ACTION_RULE_PROMPT}"""

    messages = [
        {"role": "system", "content": "你是一位严谨、实战派的A股威科夫操盘法量价分析专家，擅长结合最新K线形态给出精确的价格与量能边界建议。"},
        {"role": "user", "content": init_prompt}
    ]
    result_text = call_zhipu(messages)

    return {
        "symbol": data["symbol"],
        "data_source": data["data_source"],
        "latest_date": str(lb["trade_date"]),
        "latest_close": lb["close"],
        "init_prompt": init_prompt,
        "analysis": result_text
    }

class ChatReq(BaseModel):
    symbol: str
    code: str = ""
    messages: List[Dict[str, str]]

@app.post("/api/chat")
def chat_followup(req: ChatReq):
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    
    # 每次多轮追问时，自动拉取最近 15 个交易日的最新 K 线切片，确保模型掌握最新行情
    latest_snippet = ""
    try:
        fresh_data = get_wyckoff_data(req.symbol, days=15)
        lb = fresh_data["latest_bar"]
        latest_snippet = (
            f"\n\n【系统实时同步最新15日K线行情 ({fresh_data['symbol']}，最新交易日 {lb['trade_date']} 收盘 {lb['close']}，量比 {lb['vol_ratio']})】\n"
            f"{fresh_data['ohlcv_csv']}\n"
            f"请务必结合上述最新一根K线数据回答用户追问，并在文末更新【最新K线实战操作建议】。"
        )
    except Exception:
        latest_snippet = "\n\n（注：实时行情刷新略过，请基于历史上下文中的最新K线数据进行推演，并在文末给出具体点位操作建议。）"

    patched_messages = [dict(m) for m in req.messages]
    if patched_messages and patched_messages[-1]["role"] == "user":
        patched_messages[-1]["content"] += latest_snippet

    full_messages = [
        {"role": "system", "content": f"你是一位严谨、实战派的A股威科夫操盘法量价分析专家。请严格基于提供的数据回答用户的追问，引用具体日期与价格，不编造数据。{ACTION_RULE_PROMPT}"}
    ] + patched_messages

    reply = call_zhipu(full_messages)
    return {"reply": reply}

@app.get("/", response_class=HTMLResponse)
def index_page():
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>A股威科夫操盘法多轮分析终端</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; max-width: 880px; margin: 0 auto; padding: 24px 16px 90px; line-height: 1.65; }
  h1 { color: #38bdf8; font-size: 1.45rem; margin-bottom: 18px; }
  .card { background: #1e293b; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); margin-bottom: 20px; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
  input, select, button { padding: 10px 14px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; font-size: 0.95rem; }
  input { flex: 1; min-width: 130px; }
  button { background: #0284c7; border: none; font-weight: bold; cursor: pointer; transition: 0.2s; white-space: nowrap; }
  button:hover { background: #0369a1; }
  button:disabled { background: #475569; cursor: not-allowed; }
  .meta { font-size: 0.85rem; color: #94a3b8; margin-bottom: 14px; border-bottom: 1px solid #334155; padding-bottom: 8px; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .msg-box { margin-bottom: 16px; padding: 16px 20px; border-radius: 12px; }
  .msg-ai { background: #1e293b; border-left: 4px solid #38bdf8; }
  .msg-user { background: #172554; border-right: 4px solid #60a5fa; margin-left: 40px; }
  .msg-role { font-size: 0.8rem; color: #94a3b8; margin-bottom: 6px; font-weight: bold; }
  .msg-ai h2, .msg-ai h3 { color: #7dd3fc; margin-top: 1.1em; font-size: 1.1rem; }
  .msg-ai strong { color: #fbbf44; }
  #chat-bar { display: none; position: fixed; bottom: 0; left: 0; right: 0; background: #0f172a; border-top: 1px solid #334155; padding: 12px 16px; z-index: 100; }
  #chat-inner { max-width: 880px; margin: 0 auto; display: flex; gap: 10px; }
</style>
</head>
<body>
  <h1>📈 A股威科夫操盘法云端分析终端 (实时K线+多轮追问)</h1>
  <div class="card">
    <div class="row">
      <input id="symbol" type="text" placeholder="股票代码 (如 600519)" value="600519">
      <select id="days">
        <option value="60">近 60 交易日 (短线波段)</option>
        <option value="120" selected>近 120 交易日 (标准周期)</option>
        <option value="250">近 250 交易日 (大周期背景)</option>
      </select>
      <input id="code" type="password" placeholder="访问密码 (若未设可留空)">
      <button id="btn" onclick="startAnalysis()">开始威科夫研判</button>
    </div>
    <input id="question" type="text" style="width: 100%; box-sizing: border-box;" placeholder="可选：补充首轮关注点或持仓成本（研判完成后底部可继续多轮实时追问）">
  </div>

  <div id="status-bar" class="meta" style="display:none;">
    <span id="meta-text"></span>
    <button onclick="clearChat()" style="background:#334155; padding:4px 10px; font-size:0.8rem;">清空对话</button>
  </div>

  <div id="chat-stream"></div>

  <div id="chat-bar">
    <div id="chat-inner">
      <input id="followup-input" type="text" placeholder="自动同步最新K线追问（如：结合最新一根K线，明日低吸点位与止损设在哪？）..." onkeydown="if(event.key==='Enter') sendFollowup()">
      <button id="send-btn" onclick="sendFollowup()">同步K线并追问</button>
    </div>
  </div>

<script>
let chatHistory = [];
let currentSymbol = "";

window.onload = () => {
  const savedCode = localStorage.getItem('wyckoff_code');
  if (savedCode) document.getElementById('code').value = savedCode;
};

function appendMessage(role, markdownText) {
  const stream = document.getElementById('chat-stream');
  const div = document.createElement('div');
  div.className = role === 'user' ? 'msg-box msg-user' : 'msg-box msg-ai';
  const roleLabel = role === 'user' ? '🧑‍💻 你的追问' : '🤖 威科夫操盘官 (GLM-4-Flash · 已锚定最新K线)';
  div.innerHTML = `<div class="msg-role">${roleLabel}</div><div>${marked.parse(markdownText)}</div>`;
  stream.appendChild(div);
  window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
}

function clearChat() {
  chatHistory = [];
  currentSymbol = "";
  document.getElementById('chat-stream').innerHTML = '';
  document.getElementById('status-bar').style.display = 'none';
  document.getElementById('chat-bar').style.display = 'none';
}

async function startAnalysis() {
  const symbol = document.getElementById('symbol').value.trim();
  const days = parseInt(document.getElementById('days').value);
  const question = document.getElementById('question').value.trim();
  const code = document.getElementById('code').value.trim();
  const btn = document.getElementById('btn');
  const statusBar = document.getElementById('status-bar');
  const metaText = document.getElementById('meta-text');
  const stream = document.getElementById('chat-stream');

  if (!symbol) return alert('请输入股票代码');
  if (code) localStorage.setItem('wyckoff_code', code);

  btn.disabled = true;
  btn.innerText = '拉取最新K线与推演中...';
  stream.innerHTML = '';
  chatHistory = [];
  currentSymbol = symbol;
  statusBar.style.display = 'flex';
  metaText.innerText = '正在连接云端数据源并计算最新量比与均线...';

  try {
    const resp = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol, days, question, code })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || '请求失败');

    metaText.innerText = `标的：${data.symbol} ｜ 数据源：${data.data_source} ｜ 最新K线：${data.latest_date} (收 ${data.latest_close}) ｜ 支持实时多轮追问`;
    chatHistory = [
      { role: 'user', content: data.init_prompt },
      { role: 'assistant', content: data.analysis }
    ];
    appendMessage('assistant', data.analysis);
    document.getElementById('chat-bar').style.display = 'block';
    document.getElementById('followup-input').focus();
  } catch (e) {
    metaText.innerText = '分析出错';
    stream.innerHTML = `<div class="msg-box msg-ai"><p style="color:#f87171;">错误详情：${e.message}</p></div>`;
  } finally {
    btn.disabled = false;
    btn.innerText = '开始威科夫研判';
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
  sendBtn.innerText = '同步K线推演中...';

  appendMessage('user', text);
  chatHistory.push({ role: 'user', content: text });

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol: currentSymbol, code, messages: chatHistory })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || '追问失败');

    chatHistory.push({ role: 'assistant', content: data.reply });
    appendMessage('assistant', data.reply);
  } catch (e) {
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