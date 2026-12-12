import os
import requests
import pandas as pd
import baostock as bs
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="A股威科夫操盘法云端分析终端", version="2.2.0")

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

    return {
        "symbol": ts_code,
        "data_source": source,
        "bars_count": len(df_recent),
        "ohlcv_csv": csv_data
    }

class AnalyzeReq(BaseModel):
    symbol: str
    days: int = 120
    question: str = ""
    code: str = ""

@app.post("/api/analyze")
def analyze_stock(req: AnalyzeReq):
    if ACCESS_CODE and req.code.strip() != ACCESS_CODE:
        raise HTTPException(status_code=401, detail="访问密码错误或未填写")
    if not ZHIPU_API_KEY:
        raise HTTPException(status_code=500, detail="未在 Render 环境变量中配置 ZHIPU_API_KEY")
    
    data = get_wyckoff_data(req.symbol, req.days)
    prompt = f"""你是一位精通威科夫操盘法（Wyckoff Method）的A股量价分析专家。
以下是股票 {data['symbol']} 最近 {data['bars_count']} 个交易日的日线量价数据（CSV格式，含开高低收、涨跌幅pct_chg、成交量vol、5日量比vol_ratio、MA20、MA50）：

{data['ohlcv_csv']}

用户补充关注点：{req.question if req.question else '全面拆解当前威科夫阶段与买卖边界'}

请严格按照威科夫体系输出结构化实战研判：
1. **大周期趋势与阶段定性**：结合 MA20、MA50 的排列与斜率，判断当前处于吸筹（Accumulation）、拉升（Markup）、派发（Distribution）还是下跌（Markdown）阶段。
2. **关键威科夫事件定位（务必标注具体日期与价格）**：识别区间内的恐慌抛售（SC）/抢购高潮（BC）、自动反弹/回落（AR）、二次测试（ST）、终极震仓（Spring）或上冲回落（UT/UTAD）、强势出现（SOS）或弱势出现（SOW）。
3. **努力与结果（量价背离）验证**：结合 vol_ratio（量比）与当日涨跌幅及上下影线，排查“放量滞涨”或“无量测试”。
4. **关键支撑/阻力边界与操作策略**：给出明确的观察边界（如 Spring 确认后的回踩低点、或区间上沿突破位）及风控止损参考。"""

    zhipu_url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    headers = {
        "Authorization": f"Bearer {ZHIPU_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "glm-4-flash",
        "messages": [
            {"role": "system", "content": "你是一位严谨、实战派的A股威科夫操盘法量价分析专家，擅长通过量价关系与结构边界拆解主力行为。"},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.3
    }
    resp = requests.post(zhipu_url, headers=headers, json=payload, timeout=60)
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"智谱 API 调用失败 ({resp.status_code}): {resp.text}")
    
    resp_json = resp.json()
    try:
        result_text = resp_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise HTTPException(status_code=502, detail=f"智谱返回内容异常: {resp_json}")

    return {
        "symbol": data["symbol"],
        "data_source": data["data_source"],
        "analysis": result_text
    }

@app.get("/", response_class=HTMLResponse)
def index_page():
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>A股威科夫操盘法分析终端</title>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; max-width: 860px; margin: 0 auto; padding: 24px 16px; line-height: 1.6; }
  h1 { color: #38bdf8; font-size: 1.5rem; margin-bottom: 20px; }
  .card { background: #1e293b; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); margin-bottom: 20px; }
  .row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
  input, select, button { padding: 10px 14px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; font-size: 1rem; }
  input { flex: 1; min-width: 130px; }
  button { background: #0284c7; border: none; font-weight: bold; cursor: pointer; transition: 0.2s; }
  button:hover { background: #0369a1; }
  button:disabled { background: #475569; cursor: not-allowed; }
  #result { background: #1e293b; padding: 24px; border-radius: 12px; display: none; }
  #result h2, #result h3 { color: #7dd3fc; margin-top: 1.2em; }
  #result strong { color: #fbbf44; }
  .meta { font-size: 0.85rem; color: #94a3b8; margin-bottom: 16px; border-bottom: 1px solid #334155; padding-bottom: 8px; }
</style>
</head>
<body>
  <h1>📈 A股威科夫操盘法云端分析终端 (GLM-4-Flash)</h1>
  <div class="card">
    <div class="row">
      <input id="symbol" type="text" placeholder="股票代码 (如 600519)" value="600519">
      <select id="days">
        <option value="60">近 60 交易日 (短线波段)</option>
        <option value="120" selected>近 120 交易日 (标准周期)</option>
        <option value="250">近 250 交易日 (大周期背景)</option>
      </select>
      <input id="code" type="password" placeholder="访问密码 (若未设可留空)">
      <button id="btn" onclick="runAnalysis()">开始威科夫研判</button>
    </div>
    <input id="question" type="text" style="width: 100%; box-sizing: border-box;" placeholder="可选：补充特定问题（例如：近期缩量回踩是否为Spring？或当前是否处于派发阶段？）">
  </div>
  <div id="result">
    <div class="meta" id="meta"></div>
    <div id="content"></div>
  </div>
<script>
window.onload = () => {
  const savedCode = localStorage.getItem('wyckoff_code');
  if (savedCode) document.getElementById('code').value = savedCode;
};
async function runAnalysis() {
  const symbol = document.getElementById('symbol').value.trim();
  const days = parseInt(document.getElementById('days').value);
  const question = document.getElementById('question').value.trim();
  const code = document.getElementById('code').value.trim();
  const btn = document.getElementById('btn');
  const resDiv = document.getElementById('result');
  const contentDiv = document.getElementById('content');
  const metaDiv = document.getElementById('meta');

  if (!symbol) return alert('请输入股票代码');
  if (code) localStorage.setItem('wyckoff_code', code);

  btn.disabled = true;
  btn.innerText = '拉取行情与推演中 (约10秒)...';
  resDiv.style.display = 'block';
  metaDiv.innerText = '正在连接云端数据源并计算量比与均线...';
  contentDiv.innerHTML = '';

  try {
    const resp = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol, days, question, code })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || '请求失败');
    metaDiv.innerText = `标的：${data.symbol} ｜ 数据源：${data.data_source} ｜ 模型：GLM-4-Flash ｜ 分析周期：近 ${days} 个交易日`;
    contentDiv.innerHTML = marked.parse(data.analysis);
  } catch (e) {
    metaDiv.innerText = '分析出错';
    contentDiv.innerHTML = `<p style="color:#f87171;">错误详情：${e.message}</p>`;
  } finally {
    btn.disabled = false;
    btn.innerText = '开始威科夫研判';
  }
}
</script>
</body>
</html>"""