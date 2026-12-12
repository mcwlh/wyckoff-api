import os
import requests
import pandas as pd
import numpy as np
import baostock as bs
from datetime import datetime, timedelta
from typing import List, Dict
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="A股四维量价结构与真假突破研判终端", version="4.0.0")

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

    # 基础均线与量比
    df["ma20"] = df["close"].rolling(20).mean().round(2)
    df["ma50"] = df["close"].rolling(50).mean().round(2)
    df["vol_ma5"] = df["vol"].rolling(5).mean()
    df["vol_ratio"] = (df["vol"] / df["vol_ma5"]).round(2)

    # 计算 OBV 能量潮（按万手归一化，便于模型精确对比高低点与背离）
    price_diff = df["close"].diff().fillna(0)
    direction = np.where(price_diff > 0, 1, np.where(price_diff < 0, -1, 0))
    df["obv"] = ((direction * df["vol"]).cumsum() / 10000.0).round(2)
    df["obv_ma10"] = df["obv"].rolling(10).mean().round(2)

    df_recent = df.tail(days).copy()
    cols_out = ["trade_date", "open", "high", "low", "close", "pct_chg", "vol", "vol_ratio", "obv", "obv_ma10", "ma20", "ma50"]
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
每次回答的最后，必须单独列出【最新K线实战操作建议】模块，严格锚定最新一根K线（日期、收盘价、量比、OBV状态）给出可执行的交易计划：
- **真假突破最终定性**：真突破确立 / 假突破诱多（UTAD/B浪陷阱） / 突破前夜蓄势 / 破位下跌（四选一，给出核心依据）
- **当前操作指令**：观望 / 突破回踩确认低吸 / 放量突破跟随 / 减仓止损（四选一）
- **关键触发点位**：明确入场/加仓的精确价格阈值及量比（vol_ratio）要求
- **硬性止损边界**：跌破哪一具体价格说明结构彻底破坏必须离场，并给出上方第一目标位"""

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
    init_prompt = f"""你是一位精通**威科夫操盘法、OBV能量潮、道氏理论与艾略特波浪理论**的A股实战派量价结构专家。
以下是股票 {data['symbol']} 最近 {data['bars_count']} 个交易日的日线量价与指标数据（CSV格式，含开高低收、涨跌幅pct_chg、成交量vol、5日量比vol_ratio、累计能量潮obv、OBV10日均线obv_ma10、MA20、MA50）：

{data['ohlcv_csv']}

最新交易日（{lb['trade_date']}）快照：开 {lb['open']}，高 {lb['high']}，低 {lb['low']}，收 {lb['close']}（{lb['pct_chg']}%），量比 {lb['vol_ratio']}，OBV={lb['obv']}（OBV_MA10={lb['obv_ma10']}），MA20={lb['ma20']}，MA50={lb['ma50']}。
用户补充关注点：{req.question if req.question else '全面拆解当前结构，并重点验证近期或当前关键边界的真假突破'}

请严格按照以下**四维共振框架**输出深度实战研判（必须引用数据中的具体日期与价格）：
1. **威科夫量价与事件定位**：判断当前处于吸筹、拉升、派发还是下跌阶段；精准定位 SC/BC、AR、ST、Spring（终极震仓）、UT/UTAD（上冲回落）及 SOS（强势出现）。重点评估突破位是否存在“努力无结果（放量滞涨/长上影）”或“缩量回踩确认（LPS）”。
2. **OBV 能量潮验证（资金真实流向）**：对比股价波段高低点与 `obv` 及 `obv_ma10` 的同步性。若股价突破前高但 OBV 未同步突破前高（顶背离），直接警示假突破；若股价还在区间震荡但 OBV 已提前突破前期高点且站稳 `obv_ma10`，指出主力暗中吸筹迹象。
3. **道氏理论趋势结构（高低点序列）**：梳理近期波段高点（Peak）与波段低点（Trough）的抬高/降低序列，判断主要趋势与次级折返；验证当前突破是否有效站稳前一波段高点（收盘价有效突破且回踩不破），还是仅盘中虚破的次级折返假动作。
4. **波浪理论浪型推演（动力与位置）**：划分当前所处的波浪阶段，重点鉴别当前上涨/突破究竟是**第 3 浪主升推动浪**（伴随连续放量与均线发散的真突破），还是**第 5 浪末期衰竭**、**调整浪中的 B 浪反弹**或**终结倾斜三角形（楔形）假突破**。
{ACTION_RULE_PROMPT}"""

    messages = [
        {"role": "system", "content": "你是一位严谨、实战派的A股技术分析专家，擅长融合威科夫操盘法、OBV能量潮、道氏理论与波浪理论交叉验证真假突破，所有结论必须锚定具体日期与价格。"},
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
    
    latest_snippet = ""
    try:
        fresh_data = get_wyckoff_data(req.symbol, days=15)
        lb = fresh_data["latest_bar"]
        latest_snippet = (
            f"\n\n【系统实时同步最新15日K线与OBV行情 ({fresh_data['symbol']}，最新交易日 {lb['trade_date']} 收盘 {lb['close']}，量比 {lb['vol_ratio']}，OBV={lb['obv']}，OBV_MA10={lb['obv_ma10']})】\n"
            f"{fresh_data['ohlcv_csv']}\n"
            f"请务必结合上述最新一根K线与OBV数据，从威科夫+OBV+道氏+波浪四维视角回答用户追问，并在文末更新【最新K线实战操作建议】。"
        )
    except Exception:
        latest_snippet = "\n\n（注：实时行情刷新略过，请基于历史上下文中的最新K线与OBV数据进行推演，并在文末给出具体点位操作建议。）"

    patched_messages = [dict(m) for m in req.messages]
    if patched_messages and patched_messages[-1]["role"] == "user":
        patched_messages[-1]["content"] += latest_snippet

    full_messages = [
        {"role": "system", "content": f"你是一位严谨、实战派的A股技术分析专家，精通威科夫操盘法、OBV能量潮、道氏理论与波浪理论。请严格基于提供的数据回答用户追问，引用具体日期与价格，不编造数据。{ACTION_RULE_PROMPT}"}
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
<title>A股四维量价与真假突破研判终端</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; max-width: 900px; margin: 0 auto; padding: 20px 16px 96px; line-height: 1.65; }
  h1 { color: #38bdf8; font-size: 1.4rem; margin-bottom: 16px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .badge { font-size: 0.78rem; background: #1e3a8a; color: #93c5fd; padding: 3px 10px; border-radius: 999px; font-weight: normal; }
  .card { background: #1e293b; padding: 18px 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); margin-bottom: 18px; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
  input, select, button { padding: 10px 14px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; font-size: 0.95rem; }
  input { flex: 1; min-width: 120px; }
  button { background: #0284c7; border: none; font-weight: bold; cursor: pointer; transition: 0.2s; white-space: nowrap; }
  button:hover { background: #0369a1; }
  button:disabled { background: #475569; cursor: not-allowed; }
  .btn-sec { background: #334155; font-weight: normal; font-size: 0.85rem; padding: 6px 12px; }
  .btn-sec:hover { background: #475569; }
  .btn-danger { background: #7f1d1d; font-weight: normal; font-size: 0.85rem; padding: 6px 12px; }
  .btn-danger:hover { background: #991b1b; }
  .history-bar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; padding-top: 10px; border-top: 1px dashed #334155; margin-top: 12px; }
  .history-bar select { flex: 1; min-width: 220px; font-size: 0.88rem; padding: 7px 10px; background: #0f172a; }
  .meta { font-size: 0.85rem; color: #94a3b8; margin-bottom: 14px; border-bottom: 1px solid #334155; padding-bottom: 8px; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .msg-box { margin-bottom: 16px; padding: 16px 20px; border-radius: 12px; }
  .msg-ai { background: #1e293b; border-left: 4px solid #38bdf8; }
  .msg-user { background: #172554; border-right: 4px solid #60a5fa; margin-left: 40px; }
  .msg-role { font-size: 0.8rem; color: #94a3b8; margin-bottom: 6px; font-weight: bold; }
  .msg-ai h2, .msg-ai h3 { color: #7dd3fc; margin-top: 1.1em; font-size: 1.08rem; }
  .msg-ai strong { color: #fbbf44; }
  #chat-bar { display: none; position: fixed; bottom: 0; left: 0; right: 0; background: #0f172a; border-top: 1px solid #334155; padding: 12px 16px; z-index: 100; }
  #chat-inner { max-width: 900px; margin: 0 auto; display: flex; gap: 10px; }
</style>
</head>
<body>
  <h1>
    <span>📈 A股四维量价与真假突破研判终端</span>
    <span class="badge">威科夫 · OBV · 道氏 · 波浪</span>
  </h1>
  <div class="card">
    <div class="row">
      <input id="symbol" type="text" placeholder="股票代码 (如 600519)" value="600519">
      <select id="days">
        <option value="60">近 60 交易日 (短线突破)</option>
        <option value="120" selected>近 120 交易日 (标准结构)</option>
        <option value="250">近 250 交易日 (大浪级背景)</option>
      </select>
      <input id="code" type="password" placeholder="访问密码 (若未设可留空)">
      <button id="btn" onclick="startAnalysis()">开始四维研判</button>
    </div>
    <input id="question" type="text" style="width: 100%; box-sizing: border-box;" placeholder="可选：补充关注点（如：昨日放量突破前高，结合OBV和波浪判断是否为真突破？）">
    
    <div class="history-bar">
      <span style="font-size:0.85rem; color:#94a3b8;">📂 本地历史档案：</span>
      <select id="history-select" onchange="loadSelectedHistory()">
        <option value="">-- 暂无保存的研判记录 --</option>
      </select>
      <button class="btn-sec" onclick="exportMarkdown()">导出当前MD</button>
      <button class="btn-danger" onclick="deleteCurrentHistory()">删除此条</button>
    </div>
  </div>

  <div id="status-bar" class="meta" style="display:none;">
    <span id="meta-text"></span>
    <button class="btn-sec" onclick="clearCurrentView()">清空屏幕</button>
  </div>

  <div id="chat-stream"></div>

  <div id="chat-bar">
    <div id="chat-inner">
      <input id="followup-input" type="text" placeholder="自动同步最新K线与OBV追问（如：按3浪主升还是B浪诱多应对？明日止损设哪？）..." onkeydown="if(event.key==='Enter') sendFollowup()">
      <button id="send-btn" onclick="sendFollowup()">同步K线并追问</button>
    </div>
  </div>

<script>
const STORAGE_KEY = 'wyckoff_4d_records_v1';
let chatHistory = [];
let currentSymbol = "";
let currentRecordId = null;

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
  // 最多保留最近 50 条完整多轮记录，防止超出浏览器 localStorage 5MB 上限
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
      return `<option value="${r.id}" ${selected}>[${r.updatedAt}] ${r.symbol} (${r.days}日 · 收${r.latestClose} · ${turnCount}轮对话)</option>`;
    }).join('');
}

function upsertCurrentRecord(symbol, days, dataSource, latestDate, latestClose, messages) {
  const records = getRecords();
  const nowStr = new Date().toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
  if (!currentRecordId) {
    currentRecordId = 'rec_' + Date.now();
  }
  const idx = records.findIndex(r => r.id === currentRecordId);
  const recordObj = {
    id: currentRecordId,
    symbol,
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
  chatHistory = rec.messages;

  document.getElementById('symbol').value = rec.symbol.split('.')[0];
  document.getElementById('days').value = rec.days;

  const statusBar = document.getElementById('status-bar');
  const metaText = document.getElementById('meta-text');
  const stream = document.getElementById('chat-stream');

  statusBar.style.display = 'flex';
  metaText.innerText = `已载入历史档案：${rec.symbol} ｜ 原K线基准：${rec.latestDate} (收 ${rec.latestClose}) ｜ 下方追问将自动同步最新K线`;
  stream.innerHTML = '';

  // 渲染对话流（跳过第0条包含超长CSV的原始系统Prompt，从第1条AI首轮报告开始展示）
  for (let i = 1; i < chatHistory.length; i++) {
    const msg = chatHistory[i];
    appendMessage(msg.role, msg.content, false);
  }
  document.getElementById('chat-bar').style.display = 'block';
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
  const title = rec ? `${rec.symbol}_四维真假突破复盘_${rec.latestDate}` : `${currentSymbol}_四维复盘`;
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
  div.innerHTML = `<div class="msg-role">${roleLabel}</div><div>${marked.parse(markdownText)}</div>`;
  stream.appendChild(div);
  if (autoScroll) {
    window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
  }
}

function clearCurrentView() {
  chatHistory = [];
  currentSymbol = "";
  currentRecordId = null;
  document.getElementById('chat-stream').innerHTML = '';
  document.getElementById('status-bar').style.display = 'none';
  document.getElementById('chat-bar').style.display = 'none';
  document.getElementById('history-select').value = '';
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
  btn.innerText = '计算OBV与四维推演中...';
  stream.innerHTML = '';
  chatHistory = [];
  currentRecordId = null;
  currentSymbol = symbol;
  statusBar.style.display = 'flex';
  metaText.innerText = '正在拉取K线、计算OBV能量潮与均线序列...';

  try {
    const resp = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol, days, question, code })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || '请求失败');

    currentSymbol = data.symbol;
    metaText.innerText = `标的：${data.symbol} ｜ 数据源：${data.data_source} ｜ 最新K线：${data.latest_date} (收 ${data.latest_close}) ｜ 已自动存入本地档案`;
    chatHistory = [
      { role: 'user', content: data.init_prompt },
      { role: 'assistant', content: data.analysis }
    ];
    upsertCurrentRecord(data.symbol, days, data.data_source, data.latest_date, data.latest_close, chatHistory);
    appendMessage('assistant', data.analysis);
    document.getElementById('chat-bar').style.display = 'block';
    document.getElementById('followup-input').focus();
  } catch (e) {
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
  const days = parseInt(document.getElementById('days').value);
  const text = input.value.trim();

  if (!text || chatHistory.length === 0 || !currentSymbol) return;

  input.value = '';
  input.disabled = true;
  sendBtn.disabled = true;
  sendBtn.innerText = '同步最新K线推演中...';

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
    
    // 同步更新本地历史记录中的多轮对话内容
    const records = getRecords();
    const existing = records.find(r => r.id === currentRecordId);
    if (existing) {
      upsertCurrentRecord(existing.symbol, existing.days, existing.dataSource, existing.latestDate, existing.latestClose, chatHistory);
    }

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