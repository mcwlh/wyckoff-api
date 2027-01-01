import os
import json
from typing import List, Dict, Any, Generator
from fastapi import HTTPException

from data_fetcher import HTTP_SESSION

ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "") or ZHIPU_API_KEY
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/chat/completions")
LLM_MODEL = "glm-4-flash-250414"
LLM_FALLBACK_MODEL = "glm-4.5-flash"

CONCISE_SYNTHESIS_PROMPT = """【精炼风控对抗规范（280–400字，严禁编故事/画表格）】
页面下方已由 Python 精确渲染《综合证据强度评分、龙头检验、冲突惩罚、盈亏比、回溯验证、历史胜率、四维模块证据卡与台阶线位》，前端正同步加载东方财富超大单净流入。**绝对不要**画表格，也**不要**逐条复述全部已知数据，只做风控裁决。
【反锚定与反幻觉铁律】：
- 历史记忆仅用于核验上次触发/失效条件是否兑现；一切结论必须以最新 K 线和当前硬数据为准。
- 引用价位、涨跌幅、角度或净分时，必须严格取自输入数据，禁止自行编造或推算未提供的数字；低于现价才是支撑，高于现价才是压力。
- 禁止使用“主力洗盘”“机构吸筹”等缺乏订单流实证的主观叙事词汇。

请严格按以下 3 段式风控卡输出：
1. **📈 多头依据（Bull Case，限2条）**：只保留最硬的正向共振证据（如净分方向、突破/共振位、龙头身份或相对强弱），每条必须绑定输入中的具体数值。
2. **🛑 红蓝军反证（Bear Case / 专门挑刺）**：强制切换空头视角，专门指出当前指标中**互相矛盾、滞后或脆弱的地方**（如冲突扣分项、熔断/身份降级、近2日回溯打脸、盈亏比不足或背离隐患）；若确实无明显冲突，明确写“暂未见显著指标冲突，但需防范追高回撤”。
3. **⚖️ 仓位裁决与唯一证伪点**：给出明确操作档位【空仓等待 / 轻仓试探 / 回踩低吸 / 逢高减仓】，并给出：
   - **唯一证伪价（失效止损）**：1 个具体价格，明确“跌破即宣告当前结构失败，无条件放弃多头假设”；
   - **右侧确认 / 低吸参考**：各 1 个具体价格。"""


def render_modular_evidence_html(wyckoff, dow, wave, obv, syn, pct_info, core_obs, recaps=None, winrate_info=None, rs_info=None, leader=None) -> str:
    leader = leader or {"summary": "未启用", "degraded": False}
    confluence = syn.get("confluence") or {}
    conf_pairs = confluence.get("pairs", [])
    conf_tag = syn.get("confluence_tag", "中性/无事件共振")
    conf_note = syn.get("confluence_note", "")

    # 按台阶标签建立「台阶 → 威科夫事件列表」映射，供下方台阶表格联动显示
    lv_to_events: Dict[str, List[str]] = {}
    for p in conf_pairs:
        lbl = p.get("lv_label", "")
        if not lbl:
            continue
        short_ev = f"<b>{p['date']} {p['type']}</b>({p['ev_price']:.2f}, {p['diff_pct']:+.2f}%·{p['match_tag']})"
        lv_to_events.setdefault(lbl, []).append(short_ev)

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
    ]) if syn["conflicts"] else "<div style='color:#34d399;font-size:0.8rem;'>✅ 当前各维度方向基本一致，未触发显著冲突扣分。</div>"

    recap_rows = ""
    if recaps:
        for r in recaps:
            nc = "#f87171" if r["next_pct"] > 0 else ("#34d399" if r["next_pct"] < 0 else "#cbd5e1")
            cc = "#f87171" if r["cum_pct"] > 0 else ("#34d399" if r["cum_pct"] < 0 else "#cbd5e1")
            recap_rows += (
                f"<tr>"
                f"<td><b>{r['label']}</b><br><span style='color:#94a3b8;font-size:0.74rem;'>{r['date']} · {r['close']:.2f}元</span></td>"
                f"<td><b>{r['net_score']:+d}</b><br><span style='color:#94a3b8;font-size:0.74rem;'>{r['detail']}</span></td>"
                f"<td>{r['bias']}</td>"
                f"<td class='q-num' style='color:{nc};'>{r['next_pct']:+.2f}%</td>"
                f"<td class='q-num' style='color:{cc};'>{r['cum_pct']:+.2f}%</td>"
                f"<td style='font-size:0.78rem;'>{r['hit_next']}</td>"
                f"</tr>"
            )
    recap_html = f"""
    <div class="py-quant-card" style="border-color:#475569;">
      <div class="py-quant-title" style="color:#fbbf24;">⏪ 前2日 / 前1日无未来函数判断回溯与验证</div>
      <table class="q-table">
        <thead><tr><th>时点 / 收盘</th><th>当时净分</th><th>当时倾向</th><th>次日涨跌</th><th>至今累计</th><th>次日验证</th></tr></thead>
        <tbody>{recap_rows}</tbody>
      </table>
    </div>
    """ if recap_rows else ""

    em_ff_placeholder = """
    <div id="em-ff-card" class="py-quant-card" style="border-color:#0ea5e9;">
      <div class="py-quant-title" style="color:#38bdf8;">💰 超大单净流入（浏览器直连东方财富 · 正在获取...）</div>
      <div style="font-size:0.78rem;color:#94a3b8;">正在通过本地网络请求东方财富实时及近 20 日超大单资金流向...</div>
    </div>
    """

    wr_txt = winrate_info["summary"] if winrate_info else "暂缺"
    rs_txt = rs_info["summary"] if rs_info else "暂缺"

    cur_close = core_obs["cur_close"]
    ns, nr = pct_info["nearest_support"], pct_info["nearest_resistance"]

    def _ev_cell(lv_label: str) -> str:
        matched = lv_to_events.get(lv_label, [])
        if matched:
            return f"<span style='color:#fbbf24;font-size:0.78rem;'>{' / '.join(matched)}</span>"
        return "<span style='color:#64748b;font-size:0.76rem;'>—</span>"

    lvl_rows = []
    for lv in reversed(pct_info.get("resistance_nearby", [])):
        lvl_rows.append(
            f"<tr><td><span class='q-badge q-res'>上方压力</span></td>"
            f"<td>{lv['label']}</td>"
            f"<td class='q-num q-red'>{lv['price']:.2f}</td>"
            f"<td>{lv['diff_desc']}</td>"
            f"<td>{_ev_cell(lv['label'])}</td></tr>"
        )
    base_lv_ev = _ev_cell("0%(波谷低价基准)")
    lvl_rows.append(
        f"<tr class='q-cur-row'><td><span class='q-badge q-cur'>现价</span></td>"
        f"<td>波谷低价 {pct_info['base_low']:.2f} ({pct_info['base_date']})</td>"
        f"<td class='q-num'>{cur_close:.2f}</td>"
        f"<td>+{pct_info['cur_gain_pct']}%</td>"
        f"<td>{base_lv_ev}</td></tr>"
    )
    for lv in reversed(pct_info.get("support_nearby", [])):
        lvl_rows.append(
            f"<tr><td><span class='q-badge q-sup'>下方支撑</span></td>"
            f"<td>{lv['label']}</td>"
            f"<td class='q-num q-green'>{lv['price']:.2f}</td>"
            f"<td>{lv['diff_desc']}</td>"
            f"<td>{_ev_cell(lv['label'])}</td></tr>"
        )

    conf_banner = (
        f"<div style='margin:6px 0;padding:6px 10px;border-radius:6px;background:rgba(251,191,36,0.08);border:1px solid rgba(251,191,36,0.28);font-size:0.8rem;'>"
        f"<b>🔗 威科夫×台阶共振：</b><span style='color:#fbbf24;'>{conf_tag}</span>"
        f"<div style='color:#cbd5e1;font-size:0.76rem;margin-top:2px;'>{conf_note}</div></div>"
    ) if conf_note else ""

    return f"""
    <div class="syn-card">
      <div class="syn-head">
        <span>⚖️ 综合证据强度评分 & 冲突惩罚（{syn['mode_label']}）</span>
        <span class="syn-score">净分 <b>{syn['net_score']:+d}</b> / 100（毛分 {syn['gross_score']:+d} · 冲突扣 -{syn['penalty']}）</span>
      </div>
      <div class="syn-bias">{syn['bias_label']}</div>
      <div class="rr-bar">
        <span>👑 <b>龙头：</b>{leader['summary']}</span>
        <span>🎯 <b>盈亏比：</b>{syn['rr_label']}</span>
        <span>📊 <b>胜率：</b>{wr_txt}</span>
        <span>🧭 <b>强弱：</b>{rs_txt}</span>
      </div>
      {conf_banner}
      <div class="syn-conf-box">
        <div style="font-size:0.78rem;color:#fca5a5;font-weight:bold;margin-bottom:2px;">冲突检测与扣分：</div>
        {conflict_html}
      </div>
      <div class="scen-grid">
        <div class="scen-box scen-bull"><b>📈 多头触发：</b>{syn['bull_scenario']}</div>
        <div class="scen-box scen-bear"><b>📉 空头走弱：</b>{syn['bear_scenario']}</div>
      </div>
      <div class="inval-bar">🛑 <b>失效条件：</b>{syn['invalidation']}</div>
    </div>

    {recap_html}
    {em_ff_placeholder}

    <div class="mod-grid">
      <div class="mod-card">
        <div class="mod-title"><span>📦 威科夫区间事件链</span><span class="mod-s">分 {wyckoff['score']:+d}</span></div>
        <div class="mod-sub">TR: <b>{wyckoff['tr_low']:.2f} ~ {wyckoff['tr_high']:.2f}元</b> ｜ {wyckoff['phase']}</div>
        {ev_items}
      </div>
      <div class="mod-card">
        <div class="mod-title"><span>🌊 道氏结构演变与防守</span><span class="mod-s">分 {dow['score']:+d}</span></div>
        <div class="mod-sub"><b>{dow['state']}</b> ｜ {dow['vol_verify']}</div>
        <div class="ev-row"><b>突破：</b>{dow['breakout_status']}</div>
        <div class="ev-row"><b>演变：</b>{dow['evolution']}</div>
        <div class="ev-row"><b>防守：</b>主 <b>{dow['defense_main']:.2f}</b> / 次 {dow['defense_sub']:.2f} / 颈线 {dow['neck_high']:.2f}</div>
      </div>
      <div class="mod-card">
        <div class="mod-title"><span>📐 波浪候选比较与排除</span><span class="mod-s">分 {wave['score']:+d}</span></div>
        <div class="mod-sub">{wave['fib_notes']}</div>
        {cand_items}
      </div>
      <div class="mod-card">
        <div class="mod-title"><span>💡 OBV 摆动级联合验证</span><span class="mod-s">分 {obv['score']:+d}</span></div>
        <div class="mod-sub"><b>{obv['verdict']}</b> ｜ {obv['vol_trend']}</div>
        <div class="ev-row"><b>背离：</b>{obv['swing_div']}</div>
        <div class="ev-row"><b>均线：</b>OBV均线{obv['obv_slope']}（{'站上' if obv['above_obv_ma'] else '跌破'}10日OBV）</div>
      </div>
    </div>

    <div class="py-quant-card">
      <div class="py-quant-title">📍 关键台阶线位 × 威科夫事件共振（{pct_info['anchor_mode']} · 支撑 {ns['price']:.2f} / 压力 {nr['price']:.2f}）</div>
      <table class="q-table">
        <thead><tr><th>方向</th><th>百分比台阶</th><th>前复权价</th><th>与现价差值</th><th>威科夫事件共振</th></tr></thead>
        <tbody>{''.join(lvl_rows)}</tbody>
      </table>
    </div>
    """


def _build_llm_payload(model_name: str, messages: List[Dict[str, str]], max_tokens: int, stream: bool = False) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.05,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if "glm-4.5" in model_name:
        payload["thinking"] = {"type": "disabled"}
    return payload


def _candidate_models() -> List[str]:
    return [LLM_MODEL, LLM_FALLBACK_MODEL]


def _is_overload_error(status_code: int, text: str) -> bool:
    return status_code in (429, 502, 503, 504) or ("1305" in text)


def call_llm(messages: List[Dict[str, str]], max_tokens: int = 700) -> str:
    if not LLM_API_KEY:
        raise HTTPException(status_code=500, detail="未配置 LLM_API_KEY / ZHIPU_API_KEY")
    last_err = ""
    for m_name in _candidate_models():
        payload = _build_llm_payload(m_name, messages, max_tokens, stream=False)
        try:
            resp = HTTP_SESSION.post(
                LLM_BASE_URL,
                headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
                json=payload, timeout=25
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
            last_err = f"[{resp.status_code}] {resp.text[:200]}"
            if _is_overload_error(resp.status_code, resp.text):
                continue
        except Exception as e:
            last_err = str(e)
            continue
    raise HTTPException(status_code=502, detail=f"接口调用失败: {last_err}")


def stream_llm(messages: List[Dict[str, str]], max_tokens: int = 700) -> Generator[Dict[str, Any], None, None]:
    if not LLM_API_KEY:
        raise HTTPException(status_code=500, detail="未配置 LLM_API_KEY / ZHIPU_API_KEY")
    last_err = ""
    for m_name in _candidate_models():
        payload = _build_llm_payload(m_name, messages, max_tokens, stream=True)
        try:
            with HTTP_SESSION.post(
                LLM_BASE_URL,
                headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
                json=payload, timeout=25, stream=True
            ) as resp:
                if resp.status_code != 200:
                    last_err = f"[{resp.status_code}] {resp.text[:200]}"
                    continue
                yielded = False
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.strip().startswith("data:"):
                        continue
                    ds = raw_line.strip()[5:].strip()
                    if ds == "[DONE]":
                        break
                    try:
                        delta = json.loads(ds)["choices"][0].get("delta", {}).get("content", "")
                        if delta:
                            yielded = True
                            yield {"model": m_name, "content": delta}
                    except Exception:
                        continue
                if yielded:
                    return
                last_err = "返回流为空"
        except Exception as e:
            last_err = str(e)
            continue
    raise HTTPException(status_code=502, detail=f"流式调用失败: {last_err}")
