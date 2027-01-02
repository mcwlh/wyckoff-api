import math
import re
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

MODE_LABELS = {"emotion": "强势情绪模式"}

PCT_LEVEL_SPECS = [
    (1.000, "0%(波谷低价基准)"), (1.035, "+3.5%(03％首道突破)"), (1.160, "+16%(16％台阶)"),
    (1.250, "+25%(25％台阶)"), (1.340, "+34%(34％台阶)"), (1.500, "+50%(50％半倍台阶)"),
    (1.670, "+67%(67％台阶)"), (1.870, "+87%(87％台阶)"), (2.116, "+111.6%(公式翻倍线)"),
    (2.280, "+128%(128％台阶)"), (3.280, "+228%(228％台阶)"), (3.470, "+247%(247％台阶)"),
    (4.230, "+323%(323％台阶)"), (5.570, "+457%(457％台阶)"), (6.890, "+589%(589％台阶)"),
    (7.360, "+636%(636％台阶)"), (8.720, "+772%(772％台阶)"), (9.230, "+823%(823％台阶)"),
    (10.350, "+935%(935％台阶)")
]


def _short_pct_label(label: str) -> str:
    """提取简洁台阶标签，例如 '+16%(16％台阶)' -> '+16%'"""
    return label.split("(")[0].strip() if "(" in label else label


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
                trend, pivot_idx, pivot_price = 1, i, h
            elif (highs[0] - l) / highs[0] * 100.0 >= zigzag_pct:
                pivots.append({"type": "H", "idx": 0, "date": dates[0], "price": float(highs[0]), "obv": float(obvs[0])})
                trend, pivot_idx, pivot_price = -1, i, l
        elif trend == 1:
            if h >= pivot_price:
                pivot_idx, pivot_price = i, h
            elif (pivot_price - l) / pivot_price * 100.0 >= zigzag_pct:
                pivots.append({"type": "H", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
                trend, pivot_idx, pivot_price = -1, i, l
        elif trend == -1:
            if l <= pivot_price:
                pivot_idx, pivot_price = i, l
            elif (h - pivot_price) / pivot_price * 100.0 >= zigzag_pct:
                pivots.append({"type": "L", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
                trend, pivot_idx, pivot_price = 1, i, h
    if trend == 1:
        pivots.append({"type": "H_CUR", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
    elif trend == -1:
        pivots.append({"type": "L_CUR", "idx": pivot_idx, "date": dates[pivot_idx], "price": float(pivot_price), "obv": float(obvs[pivot_idx])})
    return pivots


def analyze_wyckoff_chain(df: pd.DataFrame, bars: int = 45) -> Dict[str, Any]:
    sub = df.tail(bars).reset_index(drop=True)
    n = len(sub)
    if n < 15:
        return {
            "score": 0, "phase": "样本不足", "tr_low": 0.0, "tr_high": 0.0, "tr_mid": 0.0,
            "events": [], "latest_status": "K线样本不足，暂无法构建区间事件链",
            "prompt_block": "【威科夫事件链】样本不足"
        }

    base_len = max(12, int(n * 0.65))
    tr_slice = sub.iloc[:base_len]
    tr_high = round(float(tr_slice["high"].quantile(0.95)), 2)
    tr_low = round(float(tr_slice["low"].quantile(0.05)), 2)
    tr_mid = round((tr_high + tr_low) / 2.0, 2)
    cur_close = round(float(sub.iloc[-1]["close"]), 2)

    events: List[Dict[str, Any]] = []
    for i in range(5, n):
        row = sub.iloc[i]
        d = str(row["trade_date"])
        c, o, h, l = float(row["close"]), float(row["open"]), float(row["high"]), float(row["low"])
        vr = float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else 1.0
        up_sh = float(row["upper_shadow"]) if pd.notna(row["upper_shadow"]) else 0.0
        lo_sh = float(row["lower_shadow"]) if pd.notna(row["lower_shadow"]) else 0.0
        pct = float(row["pct_chg"]) if pd.notna(row["pct_chg"]) else 0.0

        after_df = sub.iloc[i + 1: min(n, i + 5)]
        has_follow = len(after_df) >= 2
        after_closes = after_df["close"].values if len(after_df) > 0 else np.array([])

        if l < tr_low * 0.995 and c >= tr_low * 0.998 and (lo_sh >= 1.5 or c > o):
            if has_follow and np.all(after_closes >= tr_low * 0.995):
                conf, ev_score, conf_state = "已确认(后续未破低点)", 18, "confirmed"
            elif has_follow and np.any(after_closes < l):
                conf, ev_score, conf_state = "失效(后续再破震仓低)", -15, "failed"
            else:
                conf, ev_score, conf_state = "待确认(观察后续2日是否守住下沿)", 6, "pending"
            events.append({
                "date": d, "type": "Spring(震仓)", "code": "Spring",
                "trigger_price": round(l, 2), "price_type": "最低价",
                "close_price": round(c, 2), "vol_ratio": round(vr, 2),
                "detail": f"探低{l:.2f}收回{c:.2f}(下影{lo_sh:.1f}%, 量比{vr:.2f})",
                "confirm": conf, "conf_state": conf_state, "score": ev_score, "idx": i
            })

        elif c > tr_high * 1.005 and pct >= 2.0 and vr >= 1.25:
            if cur_close < c * 0.92 and i < n - 3:
                conf, ev_score, conf_state = f"现已跌破(-{(1 - cur_close / c) * 100:.0f}%·变套牢盘)", -12, "failed"
            elif has_follow and np.all(after_closes >= tr_high * 0.99):
                conf, ev_score, conf_state = "已确认(回踩不破上沿)", 22, "confirmed"
            elif has_follow and after_closes[-1] < tr_high * 0.985:
                conf, ev_score, conf_state = "假突破(后续跌回区间内)", -16, "failed"
            else:
                conf, ev_score, conf_state = "待确认(看是否站稳上沿)", 10, "pending"
            events.append({
                "date": d, "type": "SOS(强势突破)", "code": "SOS",
                "trigger_price": round(c, 2), "price_type": "收盘价",
                "close_price": round(c, 2), "vol_ratio": round(vr, 2),
                "detail": f"放量+{pct:.1f}%收{c:.2f}(量比{vr:.2f})",
                "confirm": conf, "conf_state": conf_state, "score": ev_score, "idx": i
            })

        elif h > tr_high * 1.002 and c < tr_high and (up_sh >= 1.8 or c < o) and vr >= 1.1:
            if has_follow and after_closes[-1] < tr_high * 0.97:
                conf, ev_score, conf_state = "已确认(后续连续回落)", -20, "confirmed"
            elif has_follow and after_closes[-1] > h:
                conf, ev_score, conf_state = "失效(被强力反包创新高)", 12, "failed"
            else:
                conf, ev_score, conf_state = "待确认(警惕次日低走)", -10, "pending"
            events.append({
                "date": d, "type": "UT(上冲回落)", "code": "UT",
                "trigger_price": round(h, 2), "price_type": "最高价",
                "close_price": round(c, 2), "vol_ratio": round(vr, 2),
                "detail": f"冲高{h:.2f}回落{c:.2f}(上影{up_sh:.1f}%, 量比{vr:.2f})",
                "confirm": conf, "conf_state": conf_state, "score": ev_score, "idx": i
            })

        elif c < tr_low * 0.99 and pct <= -2.0 and vr >= 1.15:
            if has_follow and np.all(after_closes <= tr_low * 1.005):
                conf, ev_score, conf_state = "已确认(反抽无力)", -22, "confirmed"
            elif has_follow and after_closes[-1] > tr_low * 1.01:
                conf, ev_score, conf_state = "修复(快速拉回区间)", 8, "failed"
            else:
                conf, ev_score, conf_state = "待确认(观察反抽能否收复)", -12, "pending"
            events.append({
                "date": d, "type": "SOW(弱势破位)", "code": "SOW",
                "trigger_price": round(c, 2), "price_type": "收盘价",
                "close_price": round(c, 2), "vol_ratio": round(vr, 2),
                "detail": f"放量{pct:.1f}%收{c:.2f}(量比{vr:.2f})",
                "confirm": conf, "conf_state": conf_state, "score": ev_score, "idx": i
            })

        elif i >= n - 12 and l <= tr_mid and c >= tr_low and vr <= 0.78 and pct > -1.0:
            events.append({
                "date": d, "type": "ST/LPS(缩量测试)", "code": "ST",
                "trigger_price": round(c, 2), "price_type": "收盘价",
                "close_price": round(c, 2), "vol_ratio": round(vr, 2),
                "detail": f"缩量回踩{c:.2f}(量比{vr:.2f})",
                "confirm": "良性洗盘信号" if c >= o else "观察放量阳线",
                "conf_state": "confirmed" if c >= o else "pending",
                "score": 8, "idx": i
            })

    chain = events[-4:]
    raw_score = sum(e["score"] for e in chain)
    if cur_close > tr_high:
        raw_score += 8
        phase = "区间上沿突破/Markup观察"
    elif cur_close < tr_low:
        raw_score -= 10
        phase = "区间下沿破位/Markdown警戒"
    elif cur_close >= tr_mid:
        phase = "交易区间上半部(偏强蓄势/派发博弈)"
    else:
        phase = "交易区间下半部(偏弱测试/吸筹博弈)"

    score = max(-30, min(30, raw_score))
    chain_str = " → ".join([f"{e['date']} {e['type']}[{e['confirm']}]" for e in chain]) if chain else "近45日未触发极端刺穿/突破事件，处于区间内常规换手"
    prompt_block = f"交易区间TR:[{tr_low:.2f} ~ {tr_high:.2f}元](中枢{tr_mid:.2f}元) ｜ 当前相位:{phase} ｜ 事件链:{chain_str} ｜ 威科夫证据分:{score:+d}"

    return {
        "score": score, "phase": phase, "tr_low": tr_low, "tr_high": tr_high,
        "tr_mid": tr_mid, "events": chain, "chain_str": chain_str, "prompt_block": prompt_block
    }


def _extract_event_price(ev: Dict[str, Any], fallback_close: float) -> float:
    """优先读取结构化 trigger_price，兜底才使用正则"""
    if "trigger_price" in ev and ev["trigger_price"]:
        return float(ev["trigger_price"])
    detail = ev.get("detail", "")
    ev_type = ev.get("type", "")
    if "Spring" in ev_type:
        m = re.search(r"探低(\d+\.\d+)", detail)
        if m:
            return float(m.group(1))
    elif "UT" in ev_type:
        m = re.search(r"冲高(\d+\.\d+)", detail)
        if m:
            return float(m.group(1))
    m = re.search(r"收(?:回)?(\d+\.\d+)", detail)
    if m:
        return float(m.group(1))
    return fallback_close


def analyze_wyckoff_pct_confluence(wyckoff: Dict[str, Any], pct_info: Dict[str, Any], cur_close: float) -> Dict[str, Any]:
    """
    升级版：威科夫事件链 × 波谷台阶线 深度共振引擎
    1. TR上下沿与台阶线对齐检测 (tr_alignment)
    2. 逐事件结构化卡位配对 + 时效加权评分（避免单一杂波覆盖关键信号）
    3. 自动构建联合坐标阶梯 (ladder_view)，供前端直接渲染
    """
    events = wyckoff.get("events", [])
    levels = pct_info.get("levels", [])
    ns_p = float(pct_info["nearest_support"]["price"])
    nr_p = float(pct_info["nearest_resistance"]["price"])
    tr_low = float(wyckoff.get("tr_low", 0.0))
    tr_high = float(wyckoff.get("tr_high", 0.0))

    if not levels or cur_close <= 0:
        return {
            "score": 0,
            "tag": "中性/样本不足",
            "pattern": "数据不足",
            "tr_alignment": "暂无TR与台阶对齐数据",
            "anchor_note": f"台阶支撑 {ns_p:.2f} / 压力 {nr_p:.2f}",
            "pairs": [],
            "ladder_view": []
        }

    def _match_lv(price: float) -> Dict[str, Any]:
        lv = min(levels, key=lambda x: abs(price - x["price"]))
        diff_pct = round((price - lv["price"]) / max(0.01, lv["price"]) * 100.0, 2)
        return {"label": _short_pct_label(lv["label"]), "full_label": lv["label"], "price": float(lv["price"]), "diff_pct": diff_pct}

    tr_notes = []
    if tr_low > 0:
        ml = _match_lv(tr_low)
        if abs(ml["diff_pct"]) <= 3.0:
            tr_notes.append(f"TR下沿({tr_low:.2f})贴合 {ml['label']}台阶({ml['price']:.2f}, {ml['diff_pct']:+.2f}%)")
    if tr_high > 0:
        mh = _match_lv(tr_high)
        if abs(mh["diff_pct"]) <= 3.0:
            tr_notes.append(f"TR上沿({tr_high:.2f})贴合 {mh['label']}台阶({mh['price']:.2f}, {mh['diff_pct']:+.2f}%)")
    tr_alignment = " ｜ ".join(tr_notes) if tr_notes else f"TR[{tr_low:.2f}~{tr_high:.2f}]跨台阶运行"

    pairs = []
    weighted_score = 0.0
    total_events = len(events)
    lv_events_map: Dict[float, List[str]] = {}

    for idx, ev in enumerate(events):
        ev_type = ev.get("type", "")
        ev_code = ev.get("code", ev_type.split("(")[0])
        ev_date = ev.get("date", "")
        ev_price = _extract_event_price(ev, cur_close)
        price_type = ev.get("price_type", "收盘价")
        conf_state = ev.get("conf_state", "pending")

        nearest_lv = min(levels, key=lambda lv: abs(ev_price - lv["price"]))
        lv_price = float(nearest_lv["price"])
        lv_label = nearest_lv["label"]
        lv_short = _short_pct_label(lv_label)
        diff_pct = round((ev_price - lv_price) / max(0.01, lv_price) * 100.0, 2)
        abs_diff = abs(diff_pct)

        if abs_diff <= 1.5:
            match_tag, match_level = "精准卡位", "exact"
        elif abs_diff <= 4.5:
            match_tag, match_level = "有效突破/回踩", "valid"
        else:
            match_tag, match_level = "偏离台阶", "far"

        recency_w = 0.5 + 0.5 * ((idx + 1) / max(1, total_events))
        conf_w = 1.0 if conf_state == "confirmed" else (0.55 if conf_state == "pending" else -0.35)

        ev_conf_score = 0.0
        if ("Spring" in ev_type or "ST/LPS" in ev_type) and abs_diff <= 4.5:
            ev_conf_score = (10 if match_level == "exact" else 6) * recency_w * conf_w
        elif "SOS" in ev_type and -1.5 <= diff_pct <= 5.0:
            ev_conf_score = (12 if match_level == "exact" else 8) * recency_w * conf_w
        elif "UT" in ev_type and abs_diff <= 4.5:
            ev_conf_score = (-12 if match_level == "exact" else -8) * recency_w * conf_w
        elif "SOW" in ev_type and diff_pct < 0:
            ev_conf_score = (-12 if abs_diff <= 4.5 else -7) * recency_w * conf_w
        weighted_score += ev_conf_score

        code_cn_map = {
            "Spring": "假跌破探底",
            "SOS": "放量突破",
            "UT": "冲高回落",
            "SOW": "放量破位",
            "ST": "缩量回踩",
            "LPS": "缩量回踩",
        }
        ev_cn = code_cn_map.get(ev_code, ev_code)

        badge = f"卡位 {lv_short} {lv_price:.2f}({diff_pct:+.2f}%·{match_tag})"
        lv_events_map.setdefault(lv_price, []).append(f"{ev_date} {ev_cn}({diff_pct:+.1f}%)")

        pairs.append({
            "date": ev_date, "type": ev_type, "code": ev_code, "code_cn": ev_cn,
            "ev_price": ev_price, "price_type": price_type,
            "lv_label": lv_label, "lv_short": lv_short,
            "lv_price": lv_price, "diff_pct": diff_pct,
            "match_tag": match_tag, "match_level": match_level,
            "conf_state": conf_state, "badge": badge,
            "summary": f"{ev_date} {ev_cn}({price_type} {ev_price:.2f}) ↔ {lv_short}({lv_price:.2f}, {diff_pct:+.2f}%·{match_tag})"
        })

    codes = [p["code"] for p in pairs]
    if "Spring" in codes and "SOS" in codes and codes.index("SOS") > codes.index("Spring"):
        pattern = "洗盘结束→向上突破"
    elif "SOS" in codes and "ST" in codes and codes.index("ST") > codes.index("SOS"):
        pattern = "突破后回踩站稳"
    elif "UT" in codes and "SOW" in codes and codes.index("SOW") > codes.index("UT"):
        pattern = "冲高见顶→破位下跌"
    elif "Spring" in codes and "ST" in codes:
        pattern = "反复探底→底部夯实"
    elif pairs:
        pattern = f"单信号主导({pairs[-1].get('code_cn', pairs[-1]['code'])}·{pairs[-1]['match_tag']})"
    else:
        pattern = "区间内正常波动"

    final_score = int(round(max(-16, min(16, weighted_score))))
    if final_score >= 8:
        tag = f"🔥 多头共振({pattern})"
    elif final_score >= 3:
        tag = f"🟢 偏多卡位({pattern})"
    elif final_score <= -8:
        tag = f"🔴 空头共振({pattern})"
    elif final_score <= -3:
        tag = f"🟠 偏空受压({pattern})"
    else:
        tag = f"⚪ 台阶与事件分离({pattern})"

    below = [lv for lv in levels if lv["price"] <= cur_close][-3:]
    above = [lv for lv in levels if lv["price"] > cur_close][:3]
    selected_lvs = list(reversed(above)) + list(reversed(below))
    ladder_view = []
    for lv in selected_lvs:
        lp = float(lv["price"])
        dist_pct = round((cur_close - lp) / max(0.01, lp) * 100.0, 2)
        tr_tags = []
        if tr_high > 0 and abs(tr_high - lp) / lp <= 0.03:
            tr_tags.append("区间上沿")
        if tr_low > 0 and abs(tr_low - lp) / lp <= 0.03:
            tr_tags.append("区间下沿")
        ladder_view.append({
            "label": _short_pct_label(lv["label"]),
            "full_label": lv["label"],
            "price": lp,
            "role": "压力" if lp > cur_close else "支撑",
            "dist_pct": dist_pct,
            "tr_tags": tr_tags,
            "events": lv_events_map.get(lp, [])
        })

    chain_note = " → ".join([p["summary"] for p in pairs[-4:]]) if pairs else "近期无极端威科夫事件"
    anchor_note = f"{tr_alignment} ｜ 剧本:{pattern} ｜ 卡位链:{chain_note}"
    return {
        "score": final_score,
        "tag": tag,
        "pattern": pattern,
        "tr_alignment": tr_alignment,
        "anchor_note": anchor_note,
        "pairs": pairs,
        "ladder_view": ladder_view
    }


def analyze_dow_structure(df: pd.DataFrame, freq: str = "d") -> Dict[str, Any]:
    zz_pct = 9.0 if freq == "d" else 3.0
    sub = df.tail(360 if freq == "d" else 160).reset_index(drop=True)
    pivots = find_zigzag_pivots(sub, zigzag_pct=zz_pct)
    cur_close = round(float(sub.iloc[-1]["close"]), 2)
    prev_close = round(float(sub.iloc[-2]["close"]), 2) if len(sub) >= 2 else cur_close

    if len(pivots) < 4:
        return {
            "score": 0, "state": "样本较短/趋势酝酿", "evolution": "波段拐点不足",
            "breakout_status": "待观察", "defense_main": cur_close, "defense_sub": cur_close,
            "neck_high": cur_close, "vol_verify": "样本不足",
            "prompt_block": "【道氏结构】波段拐点较少，暂按均线与台阶线主导"
        }

    hs = [p for p in pivots if p["type"].startswith("H")]
    ls = [p for p in pivots if p["type"].startswith("L")]
    conf_hs = [p for p in pivots if p["type"] == "H"]
    conf_ls = [p for p in pivots if p["type"] == "L"]

    h_tags = []
    for i in range(1, min(len(hs), 4)):
        p1, p2 = hs[-len(hs) + i - 1], hs[-len(hs) + i]
        h_tags.append("HH" if p2["price"] > p1["price"] * 1.005 else ("LH" if p2["price"] < p1["price"] * 0.995 else "EH"))
    l_tags = []
    for i in range(1, min(len(ls), 4)):
        p1, p2 = ls[-len(ls) + i - 1], ls[-len(ls) + i]
        l_tags.append("HL" if p2["price"] > p1["price"] * 1.005 else ("LL" if p2["price"] < p1["price"] * 0.995 else "EL"))

    last_h_tag = h_tags[-1] if h_tags else "EH"
    last_l_tag = l_tags[-1] if l_tags else "EL"
    prev_h_tag = h_tags[-2] if len(h_tags) >= 2 else last_h_tag

    defense_main = round(conf_ls[-1]["price"], 2) if conf_ls else round(ls[-1]["price"], 2)
    defense_main_dt = conf_ls[-1]["date"] if conf_ls else ls[-1]["date"]
    defense_sub = round(conf_ls[-2]["price"], 2) if len(conf_ls) >= 2 else defense_main
    neck_high = round(conf_hs[-1]["price"], 2) if conf_hs else round(hs[-1]["price"], 2)
    neck_high_dt = conf_hs[-1]["date"] if conf_hs else hs[-1]["date"]

    if cur_close > neck_high * 1.005:
        if prev_close <= neck_high:
            breakout_status, bo_score = f"⚡刚突破前高颈线({neck_high}元)", 10
        else:
            breakout_status, bo_score = f"✅站稳前高颈线({neck_high}元上方)", 12
    elif cur_close < defense_main * 0.995:
        breakout_status, bo_score = f"❌跌破核心防守低点({defense_main}元)", -18
    else:
        breakout_status, bo_score = f"⏳运行于防守({defense_main}元)~颈线({neck_high}元)箱体内", 0

    if cur_close < defense_main:
        state, evolution, base_score = "多头破位/空头主导", f"序列演变({''.join(h_tags[-2:])}/{''.join(l_tags[-2:])}) → 已击穿最近有效波谷", -12
    elif last_h_tag == "HH" and last_l_tag == "HL":
        if prev_h_tag == "HH":
            state, evolution, base_score = "标准多头延续(HH+HL)", "连续抬高序列 → 多头结构完整", 16
        else:
            state, evolution, base_score = "由震荡/偏空转多确认", f"高点由{prev_h_tag}转HH且低点抬高HL", 12
    elif last_h_tag == "LH" and last_l_tag == "LL":
        state, evolution, base_score = "标准空头延续(LH+LL)", "连续下移序列 → 空头结构压制", -16
    elif last_h_tag == "LH" and last_l_tag == "HL":
        state, evolution, base_score = "收敛蓄势/方向抉择(LH+HL)", "波动率收窄，等待放量突破颈线或跌破下沿", 0
    else:
        state, evolution, base_score = "宽幅震荡过渡", f"峰谷交错({'/'.join(h_tags[-2:])} · {'/'.join(l_tags[-2:])})", 0

    segs = []
    for i in range(len(pivots) - 1):
        ps, pe = pivots[i], pivots[i + 1]
        if pe["price"] > ps["price"]:
            segs.append(float(sub.iloc[ps["idx"]:pe["idx"] + 1]["vol"].mean()))
    if len(segs) >= 2 and segs[-2] > 0:
        v_chg = round((segs[-1] - segs[-2]) / segs[-2] * 100.0, 1)
        if v_chg >= 10:
            vol_verify, v_score = f"✅量随势增({v_chg:+.1f}%)", 6
        elif v_chg <= -15:
            vol_verify, v_score = f"⚠️量能衰减({v_chg:+.1f}%)", -6
        else:
            vol_verify, v_score = f"量能持平({v_chg:+.1f}%)", 0
    else:
        vol_verify, v_score = "上升段量能样本不足", 0

    score = max(-30, min(30, base_score + bo_score + v_score))
    prompt_block = (
        f"结构状态:{state} ｜ 演变:{evolution} ｜ 突破状态:{breakout_status} ｜ "
        f"主防守位:{defense_main}元({defense_main_dt})/次防守位:{defense_sub}元 ｜ 颈线:{neck_high}元({neck_high_dt}) ｜ "
        f"量能验证:{vol_verify} ｜ 道氏证据分:{score:+d}"
    )

    return {
        "score": score, "state": state, "evolution": evolution, "breakout_status": breakout_status,
        "defense_main": defense_main, "defense_main_dt": defense_main_dt, "defense_sub": defense_sub,
        "neck_high": neck_high, "neck_high_dt": neck_high_dt, "vol_verify": vol_verify,
        "pivots": pivots, "prompt_block": prompt_block
    }


def analyze_elliott_candidates(df: pd.DataFrame, freq: str = "d") -> Dict[str, Any]:
    zz_pct = 10.0 if freq == "d" else 3.5
    sub = df.tail(360 if freq == "d" else 160).reset_index(drop=True)
    pivots = find_zigzag_pivots(sub, zigzag_pct=zz_pct)

    if len(pivots) < 5:
        return {
            "score": 0, "best_name": "样本不足/非标准波段", "best_conf": 0,
            "candidates": [], "fib_notes": "样本不足",
            "prompt_block": "【波浪候选】波段样本不足，排除机械数浪"
        }

    segs = []
    for i in range(len(pivots) - 1):
        ps, pe = pivots[i], pivots[i + 1]
        bars = max(1, pe["idx"] - ps["idx"])
        avg_v = round(float(sub.iloc[ps["idx"]:pe["idx"] + 1]["vol"].mean()) / 10000.0, 2)
        chg = round((pe["price"] - ps["price"]) / ps["price"] * 100.0, 2)
        segs.append({
            "dir": "升" if pe["price"] >= ps["price"] else "跌",
            "sp": round(ps["price"], 2), "ep": round(pe["price"], 2),
            "chg": chg, "diff": round(abs(pe["price"] - ps["price"]), 2),
            "bars": bars, "avg_v": avg_v
        })

    recent = segs[-5:]
    candidates = []

    if len(recent) == 5 and recent[0]["dir"] == "升" and recent[2]["dir"] == "升" and recent[4]["dir"] == "升":
        w1, w2, w3, w4, w5 = recent
        fails = []
        r2 = round(w2["diff"] / w1["diff"] * 100, 1) if w1["diff"] > 0 else 999
        if w2["ep"] <= w1["sp"]: fails.append("违反铁律1:浪2跌破浪1起点")
        if w3["diff"] < min(w1["diff"], w5["diff"]): fails.append("违反铁律2:浪3为最短推动浪")
        if w4["ep"] < w1["ep"]: fails.append("违反铁律3:浪4重叠浪1高点(排除标准推动，降级为楔形/震荡)")
        vol_fade = w5["avg_v"] < w3["avg_v"] * 0.85
        conf = max(10, 82 - len(fails) * 28 - (10 if vol_fade else 0))
        note = f"浪2回撤{r2}%；浪3/浪1={round(w3['diff']/max(0.01,w1['diff']),2)}x" + ("；⚠️浪5量能低于浪3" if vol_fade else "")
        candidates.append({
            "name": "候选A: 5浪推动末端" if not fails else "候选A: 非标准5浪(已触排除)",
            "status": "优先参考" if not fails else "降级/排除",
            "conf": conf, "rule_check": note,
            "exclude_reason": "；".join(fails) if fails else "通过三大铁律基础校验",
            "bias_score": 4 if (not fails and not vol_fade) else -6
        })

    if len(recent) >= 4:
        s1, s2, s3, s4 = recent[-4:]
        if s1["dir"] == "升" and s2["dir"] == "跌" and s3["dir"] == "升" and s4["dir"] == "跌":
            fails = []
            r2 = round(s2["diff"] / s1["diff"] * 100, 1) if s1["diff"] > 0 else 999
            r4 = round(s4["diff"] / s3["diff"] * 100, 1) if s3["diff"] > 0 else 999
            if s2["ep"] <= s1["sp"]: fails.append("浪2破浪1起点")
            if s4["ep"] < s1["ep"]: fails.append("浪4破浪1高点(非标准4浪)")
            if r4 > 61.8: fails.append(f"回撤过深({r4}%>61.8%)")
            conf = max(15, 85 - len(fails) * 25)
            candidates.append({
                "name": "候选B: 4浪回调蓄势/切入5浪起点",
                "status": "优先参考" if not fails else "降级/排除",
                "conf": conf, "rule_check": f"浪2回撤{r2}%；当前回撤浪3的{r4}%",
                "exclude_reason": "；".join(fails) if fails else "守住1浪高点与0.618黄金分割",
                "bias_score": 12 if not fails else -4
            })
        elif s2["dir"] == "升" and s3["dir"] == "跌" and s4["dir"] == "升":
            r2 = round(s3["diff"] / s2["diff"] * 100, 1) if s2["diff"] > 0 else 999
            is_bo = s4["ep"] > s2["ep"]
            candidates.append({
                "name": "候选B: 3浪主升推进" if is_bo else "候选B: B浪反抽(未过前高)",
                "status": "优先参考" if is_bo else "次要候选",
                "conf": 80 if is_bo else 55,
                "rule_check": f"前浪回撤{r2}%；{'已突破' if is_bo else '暂未突破'}前高{s2['ep']}元",
                "exclude_reason": "无铁律冲突" if is_bo else "未过前高暂不排除B浪反抽陷阱",
                "bias_score": 18 if is_bo else -2
            })

    last_up = next((s for s in reversed(recent) if s["dir"] == "升"), recent[-1])
    fib_382 = round(last_up["ep"] - last_up["diff"] * 0.382, 2)
    fib_500 = round(last_up["ep"] - last_up["diff"] * 0.500, 2)
    fib_618 = round(last_up["ep"] - last_up["diff"] * 0.618, 2)
    fib_ext = round(last_up["ep"] + last_up["diff"] * 0.382, 2)
    fib_notes = f"0.382={fib_382} / 0.500={fib_500} / 0.618={fib_618} / 扩展={fib_ext}"

    candidates.append({
        "name": "候选C: 复合调整/箱体震荡浪",
        "status": "备选对照", "conf": 50 if len(candidates) == 0 else 45,
        "rule_check": f"以最近升浪({last_up['sp']}→{last_up['ep']})做斐波那契约束",
        "exclude_reason": "仅当放量有效突破前高且量价齐升时排除", "bias_score": 0
    })

    candidates.sort(key=lambda x: x["conf"], reverse=True)
    best = candidates[0]
    score = max(-20, min(20, best["bias_score"]))
    cand_str = " ｜ ".join([f"{c['name']}({c['conf']}%, {c['status']}, 校验:{c['rule_check']}, 排除:{c['exclude_reason']})" for c in candidates[:3]])
    prompt_block = f"首选:{best['name']}({best['conf']}%) ｜ 候选对照:{cand_str} ｜ 斐波那契:{fib_notes} ｜ 波浪证据分:{score:+d}"

    return {
        "score": score, "best_name": best["name"], "best_conf": best["conf"],
        "candidates": candidates[:3], "fib_notes": fib_notes,
        "fib_382": fib_382, "fib_500": fib_500, "fib_618": fib_618, "prompt_block": prompt_block
    }


def analyze_obv_joint(df: pd.DataFrame, dow_pivots: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(df) < 25:
        return {"score": 0, "verdict": "样本不足", "swing_div": "无", "vol_trend": "平", "prompt_block": "【OBV】样本不足"}

    cur_obv = float(df.iloc[-1]["obv"])
    obv_ma10 = float(df.iloc[-1]["obv_ma10"])
    obv_ma10_prev = float(df.iloc[-6]["obv_ma10"]) if pd.notna(df.iloc[-6]["obv_ma10"]) else obv_ma10
    obv_slope = "向上" if obv_ma10 > obv_ma10_prev * 1.002 else ("向下" if obv_ma10 < obv_ma10_prev * 0.998 else "走平")

    hs = [p for p in dow_pivots if p["type"].startswith("H")]
    ls = [p for p in dow_pivots if p["type"].startswith("L")]
    swing_div, div_score = "摆动级未见显著背离", 0

    if len(hs) >= 2:
        h1, h2 = hs[-2], hs[-1]
        if h2["price"] > h1["price"] * 1.01 and h2["obv"] < h1["obv"]:
            swing_div, div_score = f"⚠️摆动级顶背离(高点{h1['price']:.2f}→{h2['price']:.2f}抬高，但OBV由{h1['obv']:.0f}降至{h2['obv']:.0f})", -16
        elif h2["price"] > h1["price"] * 1.01 and h2["obv"] > h1["obv"]:
            swing_div, div_score = "✅摆动级量价同步新高(高点与OBV双升)", 12

    if div_score == 0 and len(ls) >= 2:
        l1, l2 = ls[-2], ls[-1]
        if l2["price"] < l1["price"] * 0.99 and l2["obv"] > l1["obv"]:
            swing_div, div_score = f"🔥摆动级底背离(低点{l1['price']:.2f}→{l2['price']:.2f}下移，但OBV由{l1['obv']:.0f}抬高至{l2['obv']:.0f})", 14
        elif l2["price"] < l1["price"] * 0.99 and l2["obv"] < l1["obv"]:
            swing_div, div_score = "❌摆动级价跌量潮新低(空头资金共振)", -12

    ma5_v = float(df["vol"].tail(5).mean())
    ma20_v = float(df["vol"].tail(20).mean())
    vol_trend = "放量推进" if ma5_v > ma20_v * 1.15 else ("缩量整理" if ma5_v < ma20_v * 0.85 else "量能平稳")
    above_obv_ma = cur_obv >= obv_ma10

    trend_score = (6 if above_obv_ma else -6) + (4 if obv_slope == "向上" else (-4 if obv_slope == "向下" else 0))
    score = max(-25, min(25, div_score + trend_score))
    verdict = "OBV资金共振偏多" if score >= 10 else ("OBV顶背离/资金流出预警" if score <= -10 else "OBV多空拉锯/中性")
    prompt_block = f"联合结论:{verdict} ｜ {swing_div} ｜ OBV均线趋势:{obv_slope}({'站上10日OBV' if above_obv_ma else '跌破10日OBV'}) ｜ 5/20均量结构:{vol_trend} ｜ OBV证据分:{score:+d}"

    return {"score": score, "verdict": verdict, "swing_div": swing_div, "obv_slope": obv_slope, "above_obv_ma": above_obv_ma, "vol_trend": vol_trend, "prompt_block": prompt_block}


def evaluate_leader_profile(df: pd.DataFrame, freq: str, zt_zb_stats: Dict[str, Any], rs_info: Dict[str, Any], idx_bench: Dict[str, Any]) -> Dict[str, Any]:
    if freq != "d" or len(df) < 25:
        return {
            "score": 0, "tier": "非日线/样本不足", "tier_code": "none",
            "degraded": False, "degrade_reasons": [], "rr_relaxed": False,
            "avg_amt_5d_yi": 0.0, "summary": "分钟级或样本不足，不启用龙头基因检验"
        }

    closes = df["close"].values
    amounts = df["amount"].values if "amount" in df.columns else (closes * df["vol"].values)

    zt_c = int(zt_zb_stats.get("zt_count", 0))
    zb_c = int(zt_zb_stats.get("zb_count", 0))
    touch_c = int(zt_zb_stats.get("touch_count", 0))
    act_score = min(35, zt_c * 9 + touch_c * 2)

    rs_5d = float(rs_info.get("rs_5d", 0.0)) if rs_info.get("ok") else 0.0
    rs_20d = float(rs_info.get("rs_20d", 0.0)) if rs_info.get("ok") else 0.0
    rs_score = max(-15, min(25, int(round(rs_5d * 1.5 + rs_20d * 0.5))))

    recent_20_ret = float((closes[-1] / closes[-21] - 1.0) * 100.0) if len(closes) >= 21 else 0.0
    anti_drop = 10 if (float(idx_bench.get("pct_5d", 0.0)) < -1.5 and rs_5d > 2.0) else 0

    avg_amt_5d_yi = float(np.mean(amounts[-5:])) / 1e8 if len(amounts) >= 5 else 0.0
    liq_score = 15 if avg_amt_5d_yi >= 8.0 else (10 if avg_amt_5d_yi >= 3.0 else (4 if avg_amt_5d_yi >= 1.0 else -8))

    last_pct = float(df.iloc[-1]["pct_chg"])
    prev_pct = float(df.iloc[-2]["pct_chg"]) if len(df) >= 2 else 0.0
    prev_high = float(df.iloc[-2]["high"]) if len(df) >= 2 else 0.0
    prev_prev_c = float(df.iloc[-3]["close"]) if len(df) >= 3 else prev_high
    was_zt_yesterday = (prev_prev_c > 0 and (prev_high - prev_prev_c) / prev_prev_c * 100.0 >= 9.85 and prev_pct < 9.85)

    obv_vals = df["obv"].values
    obv_2d_down = (len(obv_vals) >= 3 and obv_vals[-1] < obv_vals[-2] < obv_vals[-3])
    rs_2d_weak = (len(closes) >= 3 and last_pct < float(idx_bench.get("pct_1d", 0.0)) and prev_pct < 0)

    degrade_reasons = []
    if was_zt_yesterday and last_pct < 5.0:
        degrade_reasons.append("断板次日未能强力反包(<5%)")
    if obv_2d_down and rs_2d_weak:
        degrade_reasons.append("连续2日弱于大盘且OBV代理持续流出")

    degraded = len(degrade_reasons) > 0
    raw_leader = act_score + rs_score + anti_drop + liq_score - (25 if degraded else 0)
    score = max(0, min(100, raw_leader))

    if degraded and (zt_c >= 1 or recent_20_ret >= 15.0):
        tier, tier_code = "曾龙头/掉队熔断", "degraded"
    elif score >= 65 and zt_c >= 2 and avg_amt_5d_yi >= 3.0:
        tier, tier_code = "卡位/主升龙头", "leader"
    elif score >= 42 and touch_c >= 1:
        tier, tier_code = "身位/补涨梯队", "follower"
    else:
        tier, tier_code = "常规/非龙头", "normal"

    rr_relaxed = (tier_code in ("leader", "follower")) and (not degraded)
    summary = (
        f"龙头基因{score}分[{tier}] · 近30日封{zt_c}/炸{zb_c} · 5日均额{avg_amt_5d_yi:.1f}亿"
        + (f" · 🛑熔断({'；'.join(degrade_reasons)})" if degraded else "")
    )
    return {
        "score": score, "tier": tier, "tier_code": tier_code,
        "degraded": degraded, "degrade_reasons": degrade_reasons,
        "rr_relaxed": rr_relaxed, "avg_amt_5d_yi": round(avg_amt_5d_yi, 2),
        "summary": summary
    }


def compute_synthesis_engine(wyckoff, dow, wave, obv, core_obs, pct_info, mode: str = "emotion", leader: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    mode = mode if mode in MODE_LABELS else "emotion"
    leader = leader or {"degraded": False, "rr_relaxed": False, "tier": "常规/非龙头", "degrade_reasons": []}
    is_emotion = (mode == "emotion")
    degraded = bool(leader.get("degraded"))
    cur_c = core_obs["cur_close"]

    confluence = analyze_wyckoff_pct_confluence(wyckoff, pct_info, cur_c)

    ev_list = wyckoff.get("events", [])
    pairs = confluence.get("pairs", [])
    if ev_list and len(ev_list) == len(pairs):
        for ev, p in zip(ev_list, pairs):
            ev["pct_label"] = p["lv_short"]
            ev["pct_price"] = p["lv_price"]
            ev["pct_diff"] = p["diff_pct"]
            ev["pct_match"] = p["match_tag"]
            if "卡位 " not in ev.get("confirm", ""):
                ev["confirm"] = f"{ev['confirm']} ｜ {p['badge']}"

    raw_sum = wyckoff["score"] + dow["score"] + wave["score"] + obv["score"] + confluence["score"]
    pos_score = (8 if core_obs["above_niuxiong"] else -8) + (6 if core_obs["juece_info"]["is_above"] else -6)
    gross_score = raw_sum + pos_score

    conflicts, penalty = [], 0
    if dow["score"] >= 8 and obv["score"] <= -10:
        if is_emotion and not degraded:
            conflicts.append({"reason": "情绪模式：道氏多头 vs OBV短期背离（按分歧换手观察，降级扣分）", "penalty": -8}); penalty += 8
        else:
            conflicts.append({"reason": "道氏多头结构 vs OBV摆动顶背离/资金流出（防虚拉诱多）", "penalty": -18}); penalty += 18
    if dow["score"] <= -8 and obv["score"] >= 10:
        conflicts.append({"reason": "道氏偏空破位 vs OBV底背离/资金暗吸（左侧博弈分歧）", "penalty": -12}); penalty += 12
    if wave["score"] >= 8 and wyckoff["score"] <= -10:
        conflicts.append({"reason": "波浪候选偏多 vs 威科夫区间出现UT/SOW确认偏空", "penalty": -15}); penalty += 15
    if core_obs["above_niuxiong"] and not core_obs["juece_info"]["is_above"]:
        pen = -4 if (is_emotion and not degraded) else -8
        conflicts.append({"reason": "站上牛熊线但受制于顶格量决策线下方（套牢盘压制）", "penalty": pen}); penalty += abs(pen)
    if degraded:
        reasons_txt = "；".join(leader.get("degrade_reasons", [])) or "触发掉队条件"
        conflicts.append({"reason": f"🛑 龙头身份降级熔断（{reasons_txt}）", "penalty": -15}); penalty += 15

    net_score = max(-100, gross_score - penalty) if gross_score > 0 else (min(100, gross_score + penalty) if gross_score < 0 else 0)
    if net_score >= 30: bias_label = "🟢 多头共振占优（右侧进攻/逢回踩低吸）"
    elif net_score >= 10: bias_label = "🟡 温和偏多（控仓试错，等放量确认）"
    elif net_score <= -30: bias_label = "🔴 空头压制占优（严控风险/逢反抽减仓）"
    elif net_score <= -10: bias_label = "🟠 偏弱防守（多看少动，等企稳信号）"
    else: bias_label = "⚪ 多空分歧/高冲突（观望为主，等方向突破）"

    ns_p, nr_p, jc_p, def_p = pct_info["nearest_support"]["price"], pct_info["nearest_resistance"]["price"], core_obs["juece_info"]["juece_price"], dow["defense_main"]

    struct_inval = min(def_p, ns_p) if cur_c >= def_p else ns_p
    if is_emotion:
        tight_cap = round(cur_c * 0.95, 2)
        sup_buf = round(ns_p * 0.985, 2) if ns_p < cur_c else tight_cap
        inval_price = round(max(struct_inval, sup_buf, tight_cap), 2)
        if inval_price >= cur_c:
            inval_price = tight_cap
        inval_tag = "情绪模式紧止损(≤5%)"
    else:
        inval_price = round(struct_inval, 2)
        inval_tag = "结构防守止损"

    upside = round(nr_p - cur_c, 2)
    downside = round(cur_c - inval_price, 2)
    if upside > 0 and downside > 0:
        rr_ratio = round(upside / downside, 2)
        if rr_ratio >= 2.0:
            rr_label = f"✅ 优秀 ({rr_ratio:.2f}:1 · 盈{upside:.2f}/亏{downside:.2f})"
        elif rr_ratio >= 1.5:
            rr_label = f"🟡 合理 ({rr_ratio:.2f}:1 · 盈{upside:.2f}/亏{downside:.2f})"
        elif is_emotion and leader.get("rr_relaxed"):
            rr_label = f"🟡 情绪溢价博弈 ({rr_ratio:.2f}:1 · 严盯承接与板底)"
        else:
            rr_label = f"⚠️ 偏低 ({rr_ratio:.2f}:1 · 只宜低吸不追高)"
    elif upside <= 0:
        rr_ratio, rr_label = 0.0, "⚠️ 紧贴/突破前压，重新校准上方目标"
    else:
        rr_ratio, rr_label = 0.0, "⚠️ 已处失效位附近或下方，严控止损"

    bull_scenario = f"放量(≥5均量)收盘站稳 {max(nr_p, jc_p):.2f}元（或突破道氏颈线 {dow['neck_high']:.2f}元），且 OBV 保持 10日均线上方，确认多头主升延续。"
    valid_defenses = [p for p in (def_p, ns_p) if p > inval_price]
    if valid_defenses:
        def_str = " / ".join(f"{p:.2f}元" for p in sorted(set(valid_defenses), reverse=True))
        bear_scenario = f"反弹无量受阻于 {nr_p:.2f}元，或收盘有效跌破 {def_str}，确认多头结构破坏、转入防守。"
    else:
        bear_scenario = f"反弹无量受阻于 {nr_p:.2f}元，或收盘有效跌破唯一止损/防守位 {inval_price:.2f}元，立即转入防守并无条件止损。"
    dip_note = (
        f"注意：下方台阶 {ns_p:.2f}元 ≤ 止损位 {inval_price:.2f}元，当前无安全低吸位，严禁盲目抄底。"
        if ns_p <= inval_price else ""
    )
    invalidation = f"若收盘价有效跌破 {inval_price:.2f}元（{inval_tag}，且次日不能迅速收复），当前偏多假设即告失效，无条件止损。{dip_note}"

    return {
        "mode": mode, "mode_label": MODE_LABELS[mode],
        "gross_score": gross_score, "penalty": penalty, "net_score": net_score,
        "pos_score": pos_score, "bias_label": bias_label, "conflicts": conflicts,
        "confluence": confluence,
        "confluence_tag": confluence["tag"],
        "confluence_note": confluence["anchor_note"],
        "confluence_pattern": confluence["pattern"],
        "tr_alignment": confluence["tr_alignment"],
        "ladder_view": confluence["ladder_view"],
        "bull_scenario": bull_scenario, "bear_scenario": bear_scenario,
        "invalidation": invalidation, "inval_price": inval_price,
        "rr_ratio": rr_ratio, "rr_label": rr_label
    }


def _judge_hit(net_score: int, actual_pct: float) -> str:
    if net_score >= 10:
        return "✅ 命中(偏多走强)" if actual_pct > 0 else ("❌ 偏离(偏多走弱)" if actual_pct < -0.5 else "⚪ 持平震荡")
    elif net_score <= -10:
        return "✅ 命中(偏空走弱)" if actual_pct < 0 else ("❌ 偏离(偏空反弹)" if actual_pct > 0.5 else "⚪ 持平震荡")
    else:
        return "⚪ 观望期(中性分歧)"


def compute_backtest_recap(df: pd.DataFrame, freq: str = "d", anchor_input: str = "", mode: str = "emotion") -> List[Dict[str, Any]]:
    trough_pct = 45.0 if freq == "d" else 12.0
    latest_idx = len(df) - 1
    latest_close = float(df.iloc[latest_idx]["close"])
    recaps = []
    for offset, label in [(2, "前2日 (T-2)"), (1, "前1日 (T-1)")]:
        idx = latest_idx - offset
        next_idx = idx + 1
        if idx < 34 or next_idx > latest_idx:
            continue
        sub_df = df.iloc[:idx + 1].reset_index(drop=True)
        c_then = float(df.iloc[idx]["close"])
        d_then = str(df.iloc[idx]["trade_date"])

        core_s = build_unified_core_observation(sub_df)
        pct_s = compute_pct_levels(sub_df, anchor_input=anchor_input, trough_pct=trough_pct)
        wyk_s = analyze_wyckoff_chain(sub_df, bars=45)
        dow_s = analyze_dow_structure(sub_df, freq=freq)
        wav_s = analyze_elliott_candidates(sub_df, freq=freq)
        obv_s = analyze_obv_joint(sub_df, dow_s.get("pivots", []))
        syn_s = compute_synthesis_engine(wyk_s, dow_s, wav_s, obv_s, core_s, pct_s, mode=mode, leader=None)

        next_c = float(df.iloc[next_idx]["close"])
        next_pct = round((next_c - c_then) / c_then * 100.0, 2) if c_then > 0 else 0.0
        cum_pct = round((latest_close - c_then) / c_then * 100.0, 2) if c_then > 0 else 0.0

        recaps.append({
            "label": label, "date": d_then, "close": round(c_then, 2),
            "net_score": syn_s["net_score"], "bias": syn_s["bias_label"].split("（")[0],
            "next_pct": next_pct, "cum_pct": cum_pct,
            "hit_next": _judge_hit(syn_s["net_score"], next_pct),
            "hit_cum": _judge_hit(syn_s["net_score"], cum_pct),
            "detail": f"威{wyk_s['score']:+d}/道{dow_s['score']:+d}/浪{wav_s['score']:+d}/OBV{obv_s['score']:+d}"
        })
    return recaps


def compute_recent_winrate_fast(df: pd.DataFrame, window: int = 60, horizon: int = 5) -> Dict[str, Any]:
    if len(df) < window + horizon + 5:
        return {"ok": False, "summary": "历史样本不足"}
    sub = df.tail(window + horizon).reset_index(drop=True)
    fwd_ret = (sub["close"].shift(-horizon) / sub["close"] - 1.0) * 100.0
    bull_cond = (sub["close"] >= sub["niuxiong"]) & (sub["obv"] >= sub["obv_ma10"]) & (sub["ma_score"] >= 50)
    valid = bull_cond.iloc[:window] & fwd_ret.iloc[:window].notna()
    hits = fwd_ret.iloc[:window][valid]
    cnt = int(len(hits))
    if cnt == 0:
        return {"ok": True, "count": 0, "win_rate": 0.0, "avg_ret": 0.0, "summary": f"近{window}日无强多头触发样本"}
    win_rate = round(float((hits > 0).mean() * 100.0), 1)
    avg_ret = round(float(hits.mean()), 2)
    tip = "技术规律贴合" if win_rate >= 55 else ("震荡偏妖/谨防假信号" if win_rate < 45 else "胜率中性")
    return {
        "ok": True, "count": cnt, "win_rate": win_rate, "avg_ret": avg_ret,
        "summary": f"近{window}日偏多样本{cnt}次 → 5日胜率{win_rate}% (均收益{avg_ret:+.2f}% · {tip})"
    }


def compute_relative_strength(df: pd.DataFrame, idx_bench: Dict[str, Any]) -> Dict[str, Any]:
    if not idx_bench.get("ok") or len(df) < 21:
        return {"ok": False, "rs_5d": 0.0, "rs_20d": 0.0, "summary": "相对强弱暂缺"}
    closes = df["close"].values
    s_5d = round((closes[-1] - closes[-6]) / closes[-6] * 100.0, 2)
    s_20d = round((closes[-1] - closes[-21]) / closes[-21] * 100.0, 2)
    rs_5d = round(s_5d - float(idx_bench.get("pct_5d", 0.0)), 2)
    rs_20d = round(s_20d - float(idx_bench.get("pct_20d", 0.0)), 2)
    tag = "强于大盘" if rs_5d > 1.0 and rs_20d > 0 else ("弱于大盘" if rs_5d < -1.0 and rs_20d < 0 else "同步大盘")
    return {
        "ok": True, "rs_5d": rs_5d, "rs_20d": rs_20d,
        "summary": f"相对上证5日{rs_5d:+.2f}% / 20日{rs_20d:+.2f}% ({tag})"
    }


def find_tdx_troughbars_low(df: pd.DataFrame, zigzag_pct: float = 45.0) -> Optional[Dict[str, Any]]:
    lows = df["low"].astype(np.float32).values
    dates = df["trade_date"].astype(str).values
    n = len(df)
    if n < 2: return None
    pct_thresh = float(zigzag_pct) - 1e-3
    troughs, state, cand_min_idx, cand_min_val, cand_max_idx, cand_max_val = [], 0, 0, float(lows[0]), 0, float(lows[0])
    ext_idx, ext_val = 0, float(lows[0])
    for i in range(1, n):
        v = float(lows[i])
        if state == 0:
            if v <= cand_min_val: cand_min_val, cand_min_idx = v, i
            if v >= cand_max_val: cand_max_val, cand_max_idx = v, i
            if (v - cand_min_val) / max(1e-6, cand_min_val) * 100.0 >= pct_thresh and cand_min_idx < i:
                troughs.append({"idx": cand_min_idx, "price": round(float(df["low"].iloc[cand_min_idx]), 2), "date": dates[cand_min_idx], "bars_ago": (n - 1) - cand_min_idx, "confirmed": True})
                state, ext_idx, ext_val = 1, i, v
            elif (cand_max_val - v) / max(1e-6, cand_max_val) * 100.0 >= pct_thresh and cand_max_idx < i:
                state, ext_idx, ext_val = -1, i, v
        elif state == 1:
            if v >= ext_val: ext_val, ext_idx = v, i
            elif (ext_val - v) / max(1e-6, ext_val) * 100.0 >= pct_thresh: state, ext_val, ext_idx = -1, v, i
        elif state == -1:
            if v <= ext_val: ext_val, ext_idx = v, i
            elif (v - ext_val) / max(1e-6, ext_val) * 100.0 >= pct_thresh:
                troughs.append({"idx": ext_idx, "price": round(float(df["low"].iloc[ext_idx]), 2), "date": dates[ext_idx], "bars_ago": (n - 1) - ext_idx, "confirmed": True})
                state, ext_val, ext_idx = 1, v, i
    if state == -1: troughs.append({"idx": ext_idx, "price": round(float(df["low"].iloc[ext_idx]), 2), "date": dates[ext_idx], "bars_ago": (n - 1) - ext_idx, "confirmed": False})
    elif state == 0: troughs.append({"idx": cand_min_idx, "price": round(float(df["low"].iloc[cand_min_idx]), 2), "date": dates[cand_min_idx], "bars_ago": (n - 1) - cand_min_idx, "confirmed": False})
    return troughs[-1] if troughs else None


def fmt_diff_pct(latest_close: float, target_price: float) -> str:
    if target_price <= 0: return "0.00%"
    diff = (latest_close - target_price) / target_price * 100.0
    sign = "+" if diff > 0 else ""
    return f"{'高于支撑' if diff >= 0 else '距压力差'}{sign}{diff:.2f}%"


def compute_pct_levels(df: pd.DataFrame, anchor_input: str = "", trough_pct: float = 45.0) -> Dict[str, Any]:
    lows, closes = df["low"].values, df["close"].values
    dates = df["trade_date"].astype(str).values
    n = len(df)
    latest_close = round(float(closes[-1]), 2)

    trough_res = find_tdx_troughbars_low(df, zigzag_pct=trough_pct)
    if trough_res is not None:
        base_low, base_date, bars_ago = trough_res["price"], trough_res["date"], trough_res["bars_ago"]
    else:
        tb_idx = int(np.argmin(lows))
        base_low, base_date, bars_ago = round(float(lows[tb_idx]), 2), dates[tb_idx], (n - 1) - tb_idx
    anchor_mode = "波谷低价"

    clean_anchor = anchor_input.strip().replace("-", "").replace("/", "")
    if clean_anchor:
        if len(clean_anchor) == 8 and clean_anchor.isdigit():
            matched = [i for i, d in enumerate(dates) if d.replace("-", "")[:8] >= clean_anchor]
            if matched:
                idx = matched[0]
                base_low, base_date, bars_ago = round(float(lows[idx]), 2), dates[idx], (n - 1) - idx
                anchor_mode = f"波谷低价(指定{clean_anchor})"
        else:
            try:
                val = float(anchor_input.strip())
                if val > 0:
                    base_low, base_date, bars_ago = round(val, 2), "手动前复权价", -1
                    anchor_mode = f"波谷低价(手动{base_low}元)"
            except ValueError:
                pass

    cur_gain_pct = round((latest_close - base_low) / base_low * 100.0, 2)
    mid_step = round(base_low - (base_low * 0.876), 4)
    double_target = round(base_low + mid_step * 9.0, 2)
    levels = []
    for m, lbl in PCT_LEVEL_SPECS:
        p = double_target if abs(m - 2.116) < 1e-6 else round(base_low * m, 2)
        levels.append({"mult": m, "label": lbl, "price": p, "role": "下方支撑" if p <= latest_close else "上方压力", "diff_desc": fmt_diff_pct(latest_close, p)})
    below = [lv for lv in levels if lv["price"] <= latest_close]
    above = [lv for lv in levels if lv["price"] > latest_close]
    ns = below[-1] if below else levels[0]
    nr = above[0] if above else levels[-1]

    # 计算 3 个状态胶囊：MA5、MA10、MA20角度（站上/达标按红橙渐变高亮，否则暗灰）
    ma5_val = round(float(pd.Series(closes).astype(float).rolling(5, min_periods=1).mean().iloc[-1]), 2)
    ma10_val = round(float(pd.Series(closes).astype(float).rolling(10, min_periods=1).mean().iloc[-1]), 2)
    ma20_ser = pd.Series(closes).astype(float).rolling(20, min_periods=1).mean()
    ma20_now = float(ma20_ser.iloc[-1]) if len(ma20_ser) >= 1 else latest_close
    ma20_prev = float(ma20_ser.iloc[-2]) if len(ma20_ser) >= 2 else ma20_now
    ma20_ang = round(math.atan(((ma20_now / ma20_prev) - 1.0) * 100.0) * 57.3, 1) if ma20_prev > 0 else 0.0

    def _pill(text: str, lit: bool) -> str:
        if lit:
            st = (
                "display:inline-flex;align-items:center;padding:2px 10px;border-radius:999px;"
                "font-size:0.82rem;font-weight:700;color:#ffffff;white-space:nowrap;"
                "background:linear-gradient(90deg,#ef4444 0%,#f97316 55%,#f59e0b 100%);"
                "border:1px solid #fde047;box-shadow:0 0 8px rgba(245,158,11,0.45);"
            )
        else:
            st = (
                "display:inline-flex;align-items:center;padding:2px 10px;border-radius:999px;"
                "font-size:0.82rem;font-weight:600;color:#94a3b8;white-space:nowrap;"
                "background:rgba(30,41,59,0.75);border:1px solid rgba(100,116,139,0.45);"
            )
        return f"<span style='{st}'>{text}</span>"

    p_ma5 = _pill(f"MA5:{ma5_val:.2f}", latest_close >= ma5_val)
    p_ma10 = _pill(f"MA10:{ma10_val:.2f}", latest_close >= ma10_val)
    p_ang = _pill(f"MA20角度:{ma20_ang:+.1f}°", ma20_ang >= 45.0)
    pills_html = f" &nbsp; {p_ma5} {p_ma10} {p_ang}"

    ui_banner = (
        f"📐 [波谷低价·前复权] {base_low}元 ({base_date} · +{cur_gain_pct}%) ｜ "
        f"下方支撑 {ns['price']}元 ｜ 上方压力 {nr['price']}元{pills_html}"
    )
    prompt_block = f"波谷低价基准:{base_low}元({base_date}, +{cur_gain_pct}%) ｜ 紧邻支撑:{ns['price']}元({ns['diff_desc']}) ｜ 紧邻压力:{nr['price']}元({nr['diff_desc']})"
    return {
        "base_low": base_low, "base_date": base_date, "anchor_mode": anchor_mode,
        "cur_gain_pct": cur_gain_pct, "mid_step": mid_step, "double_target": double_target,
        "levels": levels,
        "nearest_support": ns, "nearest_resistance": nr,
        "support_nearby": below[-3:] if below else [], "resistance_nearby": above[:3] if above else [],
        "ui_banner": ui_banner, "prompt_block": prompt_block
    }


def compute_ma_trend_score(df: pd.DataFrame) -> pd.DataFrame:
    total = pd.Series(0, index=df.index, dtype="int64")
    for p, w in [(5, 10), (10, 10), (20, 10), (60, 20), (120, 20), (250, 30)]:
        df[f"ma{p}"] = df["close"].rolling(p).mean().round(2)
        df[f"cc_{p}"] = np.where((df[f"ma{p}"] > df[f"ma{p}"].shift(1)).fillna(False), w, 0)
        total = total + df[f"cc_{p}"]
    df["ma_score"] = total
    return df


def compute_niuxiong_line(df: pd.DataFrame) -> pd.DataFrame:
    ahc1 = df["close"] * df["vol"]
    terms = [(ahc1.ewm(span=p, adjust=False).mean() / df["vol"].ewm(span=p, adjust=False).mean().replace(0, np.nan)) for p in (23, 54, 108, 316)]
    df["niuxiong"] = (1.06 * (sum(terms) / 4.0).ewm(span=34, adjust=False).mean()).round(2)
    return df


def compute_juece_line(df: pd.DataFrame, window: int = 120) -> Dict[str, Any]:
    sub = df.tail(window).reset_index(drop=True)
    max_vol = float(sub["vol"].max())
    matched = sub.index[sub["vol"] == max_vol].tolist()
    peak_pos = matched[-1] if matched else len(sub) - 1
    peak_row = sub.iloc[peak_pos]
    juece_price = round(float(peak_row["close"]), 2)
    cur_close = round(float(df.iloc[-1]["close"]), 2)
    diff_pct = round((cur_close - juece_price) / juece_price * 100.0, 2) if juece_price > 0 else 0.0
    is_above = cur_close >= juece_price
    return {
        "juece_price": juece_price, "peak_date": str(peak_row["trade_date"]),
        "peak_vol_wan": round(max_vol / 10000.0, 2), "is_above": is_above,
        "diff_pct": diff_pct, "diff_str": f"{'+' if diff_pct > 0 else ''}{diff_pct}%",
        "signal_str": f"{'✅站稳线上' if is_above else '❌位于线下'}({'+' if diff_pct > 0 else ''}{diff_pct}%)"
    }


def build_unified_core_observation(df: pd.DataFrame) -> Dict[str, Any]:
    latest = df.iloc[-1]
    cur_close = round(float(latest["close"]), 2)
    cur_vol = float(latest["vol"]) if pd.notna(latest["vol"]) else 0.0
    ma5_vol = float(latest["vol_ma5"]) if pd.notna(latest["vol_ma5"]) else 0.0
    ma89_vol = float(latest["vol_ma89"]) if pd.notna(latest["vol_ma89"]) else 0.0
    ratio_5 = round(cur_vol / ma5_vol, 2) if ma5_vol > 0 else None
    ratio_89 = round(cur_vol / ma89_vol, 2) if ma89_vol > 0 else None
    today_score = int(latest["ma_score"])
    five_days_ago_score = int(df.iloc[-5]["ma_score"]) if len(df) >= 5 else today_score
    nx_price = float(latest["niuxiong"]) if pd.notna(latest["niuxiong"]) else 0.0
    nx_diff_pct = round((cur_close - nx_price) / nx_price * 100.0, 2) if nx_price > 0 else 0.0
    above_nx = cur_close >= nx_price
    nx_pos_label = f"{'线上走牛' if above_nx else '线下偏熊'}({'+' if nx_diff_pct > 0 else ''}{nx_diff_pct}%)"
    jc_info = compute_juece_line(df, 120)

    # MA20角度:=ATAN((MA20/REF(MA20,1)-1)*100)*57.3; DRAWICON(MA20角度>=45,MA20,26)
    ma20_series = df["close"].astype(float).rolling(20, min_periods=1).mean()
    ma20_now = float(ma20_series.iloc[-1]) if len(ma20_series) >= 1 else cur_close
    ma20_prev = float(ma20_series.iloc[-2]) if len(ma20_series) >= 2 else ma20_now
    ma20_angle = round(math.atan(((ma20_now / ma20_prev) - 1.0) * 100.0) * 57.3, 1) if ma20_prev > 0 else 0.0
    ma20_hot = ma20_angle >= 45.0
    ma20_tag = f"📐 MA20角度:{ma20_angle:+.1f}°{'(🚀≥45°)' if ma20_hot else ''}"

    ui_core_banner = (
        f"🐂🐻 牛熊线:{nx_price}元({nx_pos_label}) ｜ "
        f"🧭 决策线:{jc_info['juece_price']}元({'站上' if jc_info['is_above'] else '线下'}) ｜ "
        f"🎯 评分:{today_score}分(5日前{five_days_ago_score}) ｜ "
        f"📊 5量比:{ratio_5}x · 89量比:{ratio_89}x ｜ "
        f"{ma20_tag}"
    )
    prompt_text = f"牛熊线:{nx_price}元({nx_pos_label}) ｜ 决策线:{jc_info['juece_price']}元({jc_info['signal_str']}) ｜ 均线评分:{today_score}/{five_days_ago_score} ｜ 5均量比:{ratio_5}x, 89均量比:{ratio_89}x ｜ {ma20_tag}"
    return {
        "cur_close": cur_close, "ratio_5": ratio_5, "ratio_89": ratio_89,
        "today_score": today_score, "five_days_ago_score": five_days_ago_score,
        "niuxiong_price": nx_price, "above_niuxiong": above_nx, "niuxiong_pos_label": nx_pos_label,
        "juece_info": jc_info, "ma20_angle": ma20_angle, "ma20_hot": ma20_hot,
        "ui_core_banner": ui_core_banner, "prompt_text": prompt_text
    }


def compute_zt_zb_stats(df: pd.DataFrame, freq: str = "d", window: int = 30) -> Dict[str, Any]:
    if freq != "d" or len(df) < 2:
        return {"zt_count": 0, "zb_count": 0, "touch_count": 0, "summary": "分钟级不统计涨跌停"}
    tmp = df.copy()
    tmp["prev_close"] = tmp["close"].shift(1)
    tmp = tmp.dropna(subset=["prev_close"])

    def _calc(win: int):
        sub = tmp.tail(win)
        zt, zb = 0, 0
        for _, row in sub.iterrows():
            prev_c, high_p, close_p = float(row["prev_close"]), float(row["high"]), float(row["close"])
            if prev_c <= 0:
                continue
            if (high_p - prev_c) / prev_c * 100.0 >= 9.85:
                if (close_p - prev_c) / prev_c * 100.0 >= 9.85:
                    zt += 1
                else:
                    zb += 1
        return zt, zb, zt + zb

    zt_30, zb_30, tc_30 = _calc(window)
    zt_120, zb_120, tc_120 = _calc(120)
    zt_250, zb_250, tc_250 = _calc(250)
    summary = (
        f"{window}日涨停{tc_30}次(封{zt_30}/炸{zb_30}) · "
        f"120日涨停{tc_120}次(封{zt_120}/炸{zb_120}) · "
        f"250日涨停{tc_250}次(封{zt_250}/炸{zb_250})"
    )
    return {
        "zt_count": zt_30, "zb_count": zb_30, "touch_count": tc_30,
        "zt_120": zt_120, "zb_120": zb_120, "touch_120": tc_120,
        "zt_250": zt_250, "zb_250": zb_250, "touch_250": tc_250,
        "summary": summary
    }


def build_confluence_payload(
    wyckoff: Dict[str, Any],
    pct_info: Dict[str, Any],
    synthesis: Dict[str, Any]
) -> Dict[str, Any]:
    conf = synthesis.get("confluence", {})
    pairs = conf.get("pairs", [])
    ladder_view = conf.get("ladder_view", [])

    events_ui = []
    lv_times_map: Dict[float, List[str]] = {}
    for p in pairs:
        m_lvl = p.get("match_level", "far")
        align = "STRONG_MATCH" if m_lvl == "exact" else ("MATCH" if m_lvl == "valid" else "NORMAL")
        pt = p.get("price_type", "收盘价")
        it = p.get("intraday_time", "")
        time_tag = f" {it}" if it else ""
        ev_cn = p.get("code_cn", p.get("code", ""))
        events_ui.append({
            "event": f"{p.get('date', '')}{time_tag} {ev_cn} ({pt} {p.get('ev_price', 0):.2f}元)",
            "associated_zone": f"{p.get('lv_short', '')} {p.get('lv_price', 0):.2f}元 ({p.get('diff_pct', 0):+.2f}%·{p.get('match_tag', '')})",
            "alignment": align
        })
        lv_p = float(p.get("lv_price", 0.0))
        d_str = p.get("date", "")
        if d_str:
            lv_times_map.setdefault(lv_p, []).append(f"{d_str}{time_tag}")

    levels_ui = []
    for lv in ladder_view:
        evs = lv.get("events", [])
        tr_tags = lv.get("tr_tags", [])
        role_icon = "🔴" if lv.get("role") == "压力" else "🟢"
        tag_str = f" [{'/'.join(tr_tags)}]" if tr_tags else ""
        lp = float(lv.get("price", 0.0))
        t_list = lv_times_map.get(lp, [])
        t_suffix = f" · {'/'.join(t_list)}" if t_list else ""
        levels_ui.append({
            "name": f"{role_icon} {lv.get('label', '')}{tag_str}{t_suffix}",
            "price": lp,
            "hit_count": len(evs)
        })

    return {
        "score": f"{conf.get('score', 0):+d}",
        "summary_tag": conf.get("tag", "中性"),
        "range_hint": f"震荡区间[{wyckoff.get('tr_low', 0):.2f}~{wyckoff.get('tr_high', 0):.2f}] · {conf.get('pattern', '')}",
        "events": events_ui,
        "levels": levels_ui
    }


def compute_multi_horizon_hitrate(
    df: pd.DataFrame,
    horizons: Optional[List[int]] = None,
    lookback: int = 120
) -> Dict[str, Any]:
    """
    独立模块：检测近 lookback 个交易日内，威科夫信号在多个窗口（5/10/20/30/60日）的历史命中率。
    口径（大白话）：
      - 看多信号（假跌破探底 / 放量突破 / 缩量回踩）：N日内收盘价高于触发日收盘价，或期间最高涨幅 >= +3%
      - 看空信号（冲高回落 / 放量破位）：N日内收盘价低于触发日收盘价，或期间最大跌幅 <= -3%
    """
    if horizons is None:
        horizons = [5, 10, 20, 30, 60]
    if df is None or len(df) < 50:
        return {"ok": False, "horizons": horizons, "rows": [], "summary": "K线样本不足，暂无法统计多周期命中率"}

    work = df.tail(max(lookback + 65, 180)).reset_index(drop=True)
    n = len(work)
    closes = work["close"].astype(float).values
    highs = work["high"].astype(float).values
    lows = work["low"].astype(float).values
    opens = work["open"].astype(float).values
    vols = work["vol"].astype(float).values
    pcts = work["pct_chg"].astype(float).values if "pct_chg" in work.columns else np.zeros(n)

    # 预计算 20 日均量与过去 45 日滚动区间
    vol_ma20 = pd.Series(vols).rolling(20, min_periods=5).mean().values
    signals = []
    start_idx = max(45, n - lookback)

    for i in range(start_idx, n):
        tr_low = float(np.min(lows[i - 45:i]))
        tr_high = float(np.max(highs[i - 45:i]))
        tr_mid = (tr_low + tr_high) / 2.0
        o, h, l, c, v, pct = opens[i], highs[i], lows[i], closes[i], vols[i], pcts[i]
        vr = v / max(1.0, float(vol_ma20[i])) if not np.isnan(vol_ma20[i]) else 1.0
        up_sh = (h - max(o, c)) / max(0.01, c) * 100.0
        lo_sh = (min(o, c) - l) / max(0.01, c) * 100.0

        sig = None
        if l < tr_low * 0.998 and c >= tr_low and lo_sh >= 1.2:
            sig = ("假跌破探底", "bull")
        elif c > tr_high * 1.005 and pct >= 2.0 and vr >= 1.25:
            sig = ("放量突破", "bull")
        elif h > tr_high * 1.002 and c < tr_high and (up_sh >= 1.8 or c < o) and vr >= 1.1:
            sig = ("冲高回落", "bear")
        elif c < tr_low * 0.99 and pct <= -2.0 and vr >= 1.15:
            sig = ("放量破位", "bear")
        elif l <= tr_mid and c >= tr_low and vr <= 0.78 and pct > -1.0:
            sig = ("缩量回踩", "bull")

        if sig is not None:
            signals.append((i, sig[0], sig[1], c))

    signal_types = ["假跌破探底", "放量突破", "冲高回落", "放量破位", "缩量回踩"]
    rows = []
    for hz in horizons:
        total = 0
        hits = 0
        by_type: Dict[str, List[int]] = {st: [0, 0] for st in signal_types}
        for idx, name_cn, direction, entry_c in signals:
            if idx + hz >= n or entry_c <= 0:
                continue
            fut_c = closes[idx + 1: idx + hz + 1]
            fut_h = highs[idx + 1: idx + hz + 1]
            fut_l = lows[idx + 1: idx + hz + 1]
            if len(fut_c) == 0:
                continue
            end_ret = (fut_c[-1] - entry_c) / entry_c * 100.0
            max_up = (np.max(fut_h) - entry_c) / entry_c * 100.0
            max_dn = (np.min(fut_l) - entry_c) / entry_c * 100.0

            is_hit = (end_ret > 0 or max_up >= 3.0) if direction == "bull" else (end_ret < 0 or max_dn <= -3.0)
            total += 1
            if is_hit:
                hits += 1
            slot = by_type.setdefault(name_cn, [0, 0])
            slot[1] += 1
            if is_hit:
                slot[0] += 1

        rate = round(hits / total * 100.0, 1) if total > 0 else 0.0
        detail_parts = [f"{k} {v[0]}/{v[1]}({round(v[0]/v[1]*100)}%)" for k, v in by_type.items() if v[1] > 0]
        by_type_dict = {}
        for st in signal_types:
            h_cnt, t_cnt = by_type[st]
            by_type_dict[st] = {
                "hits": h_cnt,
                "total": t_cnt,
                "rate": round(h_cnt / t_cnt * 100.0, 1) if t_cnt > 0 else None
            }
        rows.append({
            "horizon": hz,
            "label": f"{hz}日",
            "hits": hits,
            "total": total,
            "rate": rate,
            "by_type": by_type_dict,
            "detail": " · ".join(detail_parts) if detail_parts else "无完整样本"
        })

    # 独立统计：冲高卖出成功率 & 回踩低吸成功率（多周期 5/10/20/30/60日）
    ma5 = pd.Series(closes).rolling(5, min_periods=3).mean().values
    ma10 = pd.Series(closes).rolling(10, min_periods=5).mean().values
    ma20 = pd.Series(closes).rolling(20, min_periods=10).mean().values

    surge_sell_sigs = []   # (idx, entry_high, entry_close)
    pullback_buy_sigs = [] # (idx, entry_low, entry_close)

    for i in range(max(20, start_idx), n):
        prev_c = closes[i - 1]
        if prev_c <= 0:
            continue
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        max_pct = (h - prev_c) / prev_c * 100.0
        up_sh = (h - max(o, c)) / max(0.01, c) * 100.0
        lo_sh = (min(o, c) - l) / max(0.01, c) * 100.0

        # 冲高卖出样本：盘中最高涨幅 >= 3% 且留上影线(>=1.5%) 或 冲高回落收阴
        if max_pct >= 3.0 and (up_sh >= 1.5 or c < o):
            surge_sell_sigs.append((i, h, c))

        # 回踩低吸样本：盘中回踩触及 MA5/MA10/MA20 附近(±1.5%)且企稳(收阳或下影线>=1.2%)
        near_ma = False
        for ma_val in (ma5[i], ma10[i], ma20[i]):
            if not np.isnan(ma_val) and ma_val > 0 and abs(l - ma_val) / ma_val <= 0.015:
                near_ma = True
                break
        if near_ma and (c >= o or lo_sh >= 1.2):
            pullback_buy_sigs.append((i, l, c))

    strategy_rows = []
    for hz in horizons:
        # 冲高卖出：后续 N 日内收盘较冲高日收盘下跌 >= 1%，或期间最低价较冲高日最高价回撤 >= 5%
        s_hits, s_tot = 0, 0
        for idx, eh, ec in surge_sell_sigs:
            if idx + hz >= n or eh <= 0 or ec <= 0:
                continue
            fut_c = closes[idx + 1: idx + hz + 1]
            fut_l = lows[idx + 1: idx + hz + 1]
            if len(fut_c) == 0:
                continue
            s_tot += 1
            if (fut_c[-1] - ec) / ec * 100.0 <= -1.0 or (np.min(fut_l) - eh) / eh * 100.0 <= -5.0:
                s_hits += 1

        # 回踩低吸：后续 N 日内收盘较回踩日收盘上涨 >= 1%，或期间最高价较回踩日收盘上涨 >= 5%
        b_hits, b_tot = 0, 0
        for idx, el, ec in pullback_buy_sigs:
            if idx + hz >= n or ec <= 0:
                continue
            fut_c = closes[idx + 1: idx + hz + 1]
            fut_h = highs[idx + 1: idx + hz + 1]
            if len(fut_c) == 0:
                continue
            b_tot += 1
            if (fut_c[-1] - ec) / ec * 100.0 >= 1.0 or (np.max(fut_h) - ec) / ec * 100.0 >= 5.0:
                b_hits += 1

        strategy_rows.append({
            "horizon": hz,
            "label": f"{hz}日",
            "sell_hits": s_hits,
            "sell_total": s_tot,
            "sell_rate": round(s_hits / s_tot * 100.0, 1) if s_tot > 0 else None,
            "buy_hits": b_hits,
            "buy_total": b_tot,
            "buy_rate": round(b_hits / b_tot * 100.0, 1) if b_tot > 0 else None,
        })

    # 基于 5日/10日 胜率（兼顾绝对胜率高低）生成实战建议
    short_rows = [sr for sr in strategy_rows if sr["horizon"] in (5, 10)]
    valid_sell = [sr["sell_rate"] for sr in short_rows if sr["sell_rate"] is not None]
    valid_buy = [sr["buy_rate"] for sr in short_rows if sr["buy_rate"] is not None]
    avg_sell = sum(valid_sell) / len(valid_sell) if valid_sell else None
    avg_buy = sum(valid_buy) / len(valid_buy) if valid_buy else None

    if avg_sell is None and avg_buy is None:
        strategy_advice = "近期冲高与回踩样本不足，暂以区间观察为主。"
    elif avg_buy is not None and avg_sell is not None:
        diff = avg_buy - avg_sell
        if avg_buy >= 65 and avg_sell >= 65:
            strategy_advice = f"高弹性波段特征：冲高卖出({avg_sell:.1f}%)与回踩低吸({avg_buy:.1f}%)胜率均较高，适合依托均线做 T（急拉兑现、回踩接回）。"
        elif avg_buy < 45 and avg_sell < 45:
            strategy_advice = f"趋势偏弱/钝化：冲高卖出({avg_sell:.1f}%)与回踩低吸({avg_buy:.1f}%)成功率均偏低，建议多看少动、等待放量变盘。"
        elif diff >= 12 and avg_buy >= 55:
            strategy_advice = f"偏适合【回踩低吸】（{avg_buy:.1f}% vs 冲高卖出 {avg_sell:.1f}%），急拉可适当格局，回踩均线分批低吸更有优势。"
        elif diff <= -12 and avg_sell >= 55:
            tail = "回踩胜率偏低，谨慎接飞刀。" if avg_buy < 50 else "回踩仍有一定承接，可轻仓高抛低吸。"
            strategy_advice = f"偏适合【冲高卖出】（{avg_sell:.1f}% vs 回踩低吸 {avg_buy:.1f}%），盘中急拉注意兑现；{tail}"
        else:
            strategy_advice = f"【冲高卖出】({avg_sell:.1f}%) 与【回踩低吸】({avg_buy:.1f}%) 胜率接近，按震荡区间节奏应对即可。"
    elif avg_buy is not None:
        strategy_advice = f"近期以【回踩低吸】样本为主，短期平均成功率 {avg_buy:.1f}%。"
    else:
        strategy_advice = f"近期以【冲高卖出】样本为主，短期平均成功率 {avg_sell:.1f}%。"

    return {
        "ok": True,
        "lookback": lookback,
        "horizons": horizons,
        "signal_types": signal_types,
        "signal_count": len(signals),
        "rows": rows,
        "strategy_rows": strategy_rows,
        "strategy_advice": strategy_advice,
        "summary": " ｜ ".join([f"{r['label']}:{r['rate']:.1f}%({r['hits']}/{r['total']})" for r in rows if r["total"] > 0]) or "样本不足"
    }


def analyze_multi_box_breakout(df: pd.DataFrame, pct_info: Dict[str, Any], freq: str = "d") -> Dict[str, Any]:
    """
    短 / 中 / 长 / 超长 四周期箱体突破 × 量价齐升 × 百分比价格线（纯统计与展示，不参与原有评分）
    """
    n = len(df)
    if n < 20:
        return {
            "ok": False,
            "tag": "⏳ 样本不足",
            "vol_price_ok": False,
            "pct_chg": 0.0,
            "vol_ratio": 0.0,
            "above_obv_ma": False,
            "boxes": [],
            "next_pct_res": None,
            "summary": "K线样本不足，暂无法计算多周期箱体"
        }

    if freq == "d":
        specs = [("短箱体", 45, 8), ("中箱体", 120, 15), ("长箱体", 250, 20), ("超长箱体", 500, 30)]
    else:
        specs = [("短箱体", 45, 6), ("中箱体", 90, 12), ("长箱体", 180, 18), ("超长箱体", 360, 25)]

    latest = df.iloc[-1]
    cur_close = round(float(latest["close"]), 2)
    cur_vol = float(latest["vol"]) if pd.notna(latest["vol"]) else 0.0
    pct_chg = round(float(latest["pct_chg"]), 2) if pd.notna(latest["pct_chg"]) else 0.0
    vol_ratio = round(float(latest["vol_ratio"]), 2) if ("vol_ratio" in df.columns and pd.notna(latest["vol_ratio"])) else 1.0
    obv_val = float(latest["obv"]) if ("obv" in df.columns and pd.notna(latest["obv"])) else 0.0
    obv_ma10 = float(latest["obv_ma10"]) if ("obv_ma10" in df.columns and pd.notna(latest["obv_ma10"])) else obv_val
    above_obv_ma = obv_val >= obv_ma10

    levels = pct_info.get("levels", [])

    def _match_pct(price: float) -> Dict[str, Any]:
        if not levels or price <= 0:
            return {"label": "-", "price": 0.0, "diff_pct": 0.0, "match_tag": "无基准"}
        lv = min(levels, key=lambda x: abs(price - float(x["price"])))
        lp = float(lv["price"])
        diff_pct = round((price - lp) / max(0.01, lp) * 100.0, 2)
        ad = abs(diff_pct)
        if ad <= 2.0:
            m_tag = "🎯强共振"
        elif ad <= 4.5:
            m_tag = "贴合"
        else:
            m_tag = "未贴合"
        return {
            "label": _short_pct_label(lv["label"]),
            "price": lp,
            "diff_pct": diff_pct,
            "match_tag": m_tag
        }

    boxes = []
    broken_list = []
    for name, win, tail_skip in specs:
        if n < win:
            boxes.append({
                "name": name, "window": win, "ok": False,
                "status": "样本不足", "broken": False, "box_high": 0.0, "box_low": 0.0,
                "amp_pct": 0.0, "dist_high_pct": 0.0,
                "high_pct_match": None, "low_pct_match": None
            })
            continue
        sub = df.tail(win)
        base_len = max(10, win - tail_skip)
        base = sub.iloc[:base_len]
        box_high = round(float(base["high"].quantile(0.95)), 2)
        box_low = round(float(base["low"].quantile(0.05)), 2)
        amp_pct = round((box_high - box_low) / max(0.01, box_low) * 100.0, 1)
        dist_high_pct = round((cur_close - box_high) / max(0.01, box_high) * 100.0, 2)
        broken = cur_close > box_high * 1.005
        # 计算箱体上沿代表日期、高点日成交量，以及突破日成交量对比
        base_highs = base["high"].astype(float).values
        base_vols = base["vol"].astype(float).values
        base_dates = base["trade_date"].astype(str).values
        high_pos = int(np.argmin(np.abs(base_highs - box_high)))
        box_high_date = str(base_dates[high_pos]).replace("-", "")[:8]
        box_high_vol = float(base_vols[high_pos]) if len(base_vols) > high_pos else 0.0

        break_date = ""
        break_vol = 0.0
        vol_vs_box = 0.0
        vol_beat_box = False
        if broken:
            tail_df = sub.iloc[base_len:]
            bo_rows = tail_df[tail_df["close"].astype(float) > box_high * 1.005]
            if not bo_rows.empty:
                break_date = str(bo_rows.iloc[0]["trade_date"]).replace("-", "")[:8]
                break_vol = float(bo_rows.iloc[0]["vol"]) if pd.notna(bo_rows.iloc[0]["vol"]) else cur_vol
            else:
                break_vol = cur_vol
            if box_high_vol > 0:
                vol_vs_box = round(break_vol / box_high_vol, 2)
                vol_beat_box = vol_vs_box >= 1.0

        if broken:
            broken_list.append(name)
            status = "量价突破" if (vol_beat_box and above_obv_ma) else "缩量突破"
        elif dist_high_pct >= -3.0:
            status = "临近上沿"
        elif cur_close < box_low * 0.995:
            status = "跌破下沿"
        else:
            status = "箱体蓄势"

        boxes.append({
            "name": name, "window": win, "ok": True,
            "status": status, "broken": broken,
            "box_high": box_high, "box_low": box_low,
            "box_high_date": box_high_date,
            "break_date": break_date,
            "vol_vs_box": vol_vs_box,
            "vol_beat_box": vol_beat_box,
            "amp_pct": amp_pct, "dist_high_pct": dist_high_pct,
            "high_pct_match": _match_pct(box_high),
            "low_pct_match": _match_pct(box_low)
        })

    # 基于“突破当时成交量 vs 箱体高点成交量”统一判定量价齐升
    broken_boxes = [b for b in boxes if b.get("ok") and b.get("broken")]
    if broken_boxes:
        vol_beat_any = any(b.get("vol_beat_box") for b in broken_boxes)
        max_vol_vs_box = max(float(b.get("vol_vs_box") or 0.0) for b in broken_boxes)
        vol_price_ok = vol_beat_any and above_obv_ma
    else:
        max_vol_vs_box = 0.0
        vol_price_ok = (pct_chg >= 2.0) and (vol_ratio >= 1.5) and above_obv_ma

    b_set = set(broken_list)
    if {"短箱体", "中箱体", "长箱体", "超长箱体"}.issubset(b_set):
        tag = "👑 四期全破·量价齐升" if vol_price_ok else "⚠️ 四期全破(量能待确认)"
    elif {"短箱体", "中箱体", "长箱体"}.issubset(b_set):
        tag = "🔥 三期共振突破·量价齐升" if vol_price_ok else "⚠️ 三期突破(量能待确认)"
    elif {"短箱体", "中箱体"}.issubset(b_set):
        tag = "🚀 中短共振突破·量价齐升" if vol_price_ok else "⚠️ 中短突破(量能待确认)"
    elif "短箱体" in b_set:
        tag = "⚡ 短线突破·量价齐升" if vol_price_ok else "⚠️ 短线突破(防诱多)"
    elif any(b.get("ok") and b.get("dist_high_pct", -99) >= -3.0 for b in boxes):
        tag = "👀 临近箱体上沿"
    else:
        tag = "⏳ 箱体内蓄势"

    next_res = pct_info.get("nearest_resistance")
    summary_parts = [tag]
    if next_res:
        summary_parts.append(f"下一台阶 {next_res['price']:.2f}元({_short_pct_label(next_res['label'])})")
    return {
        "ok": True,
        "tag": tag,
        "vol_price_ok": vol_price_ok,
        "pct_chg": pct_chg,
        "vol_ratio": vol_ratio,
        "max_vol_vs_box": max_vol_vs_box,
        "above_obv_ma": above_obv_ma,
        "boxes": boxes,
        "next_pct_res": next_res,
        "summary": " ｜ ".join(summary_parts)
    }

