let chatHistory = [], currentSymbol = "", currentFreq = "d", currentMode = "emotion", currentDays = 120, currentAnchor = "", currentAsofDate = "", currentEmFFSummary = "";
let progTimer = null, progStart = 0;

const RANK_PAGE_SIZE = 20;
const RANK_CACHE_KEY = 'wyckoff_zt_rank_cache_v3';
let currentRankDays = 1, currentRankPage = 1, currentRankItems = [];

let rankAutoEnabled = true;
let rankCountdownSec = 600;
let rankCountdownTimer = null;
let rankIsLoading = false;

function formatMMSS(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = String(Math.floor(s / 60)).padStart(2, '0');
  const r = String(s % 60).padStart(2, '0');
  return `${m}:${r}`;
}

function getRankAutoIntervalSec() {
  const el = document.getElementById('rank-auto-interval');
  return el ? Number(el.value || 0) : 600;
}

function updateRankCountdownUI() {
  const txtEl = document.getElementById('rank-countdown-txt');
  const btnEl = document.getElementById('rank-auto-btn');
  if (!txtEl || !btnEl) return;

  const interval = getRankAutoIntervalSec();
  if (interval === 0) {
    txtEl.innerText = '自动刷新: 已关闭';
    txtEl.style.color = '#94a3b8';
    btnEl.innerText = '开启';
    return;
  }
  if (!isTradingNowBj()) {
    txtEl.innerText = '休市锁定 (不自动刷)';
    txtEl.style.color = '#34d399';
    btnEl.innerText = rankAutoEnabled ? '暂停' : '开启';
    return;
  }
  if (!rankAutoEnabled) {
    txtEl.innerText = `已暂停 (${formatMMSS(rankCountdownSec)})`;
    txtEl.style.color = '#fbbf24';
    btnEl.innerText = '开启';
    return;
  }
  if (rankIsLoading) {
    txtEl.innerText = '刷新中...';
    txtEl.style.color = '#38bdf8';
    btnEl.innerText = '暂停';
    return;
  }
  txtEl.innerText = `下次刷新: ${formatMMSS(rankCountdownSec)}`;
  txtEl.style.color = '#38bdf8';
  btnEl.innerText = '暂停';
}

function resetRankCountdown() {
  const interval = getRankAutoIntervalSec();
  rankCountdownSec = interval > 0 ? interval : 0;
  updateRankCountdownUI();
}

function startRankCountdownTicker() {
  if (rankCountdownTimer) clearInterval(rankCountdownTimer);
  resetRankCountdown();
  rankCountdownTimer = setInterval(() => {
    const interval = getRankAutoIntervalSec();
    if (!rankAutoEnabled || interval === 0 || !isTradingNowBj() || rankIsLoading) {
      updateRankCountdownUI();
      return;
    }
    rankCountdownSec -= 1;
    if (rankCountdownSec <= 0) {
      rankCountdownSec = interval;
      loadZTRank(currentRankDays, true);
    }
    updateRankCountdownUI();
  }, 1000);
}

function toggleRankAuto() {
  const sel = document.getElementById('rank-auto-interval');
  if (Number(sel.value) === 0) {
    sel.value = '600';
    rankAutoEnabled = true;
    resetRankCountdown();
    return;
  }
  rankAutoEnabled = !rankAutoEnabled;
  updateRankCountdownUI();
}

function changeRankAutoInterval() {
  const interval = getRankAutoIntervalSec();
  rankAutoEnabled = interval > 0;
  resetRankCountdown();
}

function getBjTime() {
  const now = new Date();
  const utc = now.getTime() + now.getTimezoneOffset() * 60000;
  return new Date(utc + 8 * 3600000);
}

function isTradingNowBj() {
  const bj = getBjTime();
  const day = bj.getDay();
  if (day === 0 || day === 6) return false;
  const hm = bj.getHours() * 100 + bj.getMinutes();
  return hm >= 915 && hm <= 1510;
}

function isRankCacheValid(entry) {
  if (!entry || !entry.items || !entry.items.length || !entry.ts) return false;
  if (isTradingNowBj()) {
    return (Date.now() - entry.ts) < 10 * 60 * 1000;
  }
  const bjNow = getBjTime();
  const day = bjNow.getDay();
  const hm = bjNow.getHours() * 100 + bjNow.getMinutes();
  const cacheBj = new Date(entry.ts + (bjNow.getTimezoneOffset() * 60000) + 8 * 3600000);

  if (day === 0 || day === 6) {
    const friday = new Date(bjNow);
    friday.setDate(bjNow.getDate() - (day === 6 ? 1 : 2));
    friday.setHours(15, 10, 0, 0);
    return cacheBj.getTime() >= friday.getTime();
  }
  if (hm > 1510) {
    const todayClose = new Date(bjNow);
    todayClose.setHours(15, 10, 0, 0);
    return cacheBj.getTime() >= todayClose.getTime();
  }
  const prevClose = new Date(bjNow);
  prevClose.setDate(bjNow.getDate() - (day === 1 ? 3 : 1));
  prevClose.setHours(15, 10, 0, 0);
  return cacheBj.getTime() >= prevClose.getTime();
}

function readRankCache(days) {
  try {
    const all = JSON.parse(localStorage.getItem(RANK_CACHE_KEY) || '{}');
    return all[days] || null;
  } catch (e) {
    return null;
  }
}

function writeRankCache(days, payload) {
  try {
    const all = JSON.parse(localStorage.getItem(RANK_CACHE_KEY) || '{}');
    all[days] = payload;
    localStorage.setItem(RANK_CACHE_KEY, JSON.stringify(all));
  } catch (e) {}
}

function jsonpRequest(url, cbParam = 'cb', timeoutMs = 6000) {
  return new Promise((resolve) => {
    const cbName = 'em_jp_' + Date.now() + '_' + Math.floor(Math.random() * 100000);
    const script = document.createElement('script');
    const sep = url.includes('?') ? '&' : '?';
    const timer = setTimeout(() => { cleanup(); resolve(null); }, timeoutMs);
    function cleanup() {
      clearTimeout(timer);
      try { delete window[cbName]; } catch (e) { window[cbName] = undefined; }
      if (script.parentNode) script.parentNode.removeChild(script);
    }
    window[cbName] = function (res) { cleanup(); resolve(res); };
    script.src = `${url}${sep}${cbParam}=${cbName}`;
    script.onerror = () => { cleanup(); resolve(null); };
    document.body.appendChild(script);
  });
}

function getRecentWeekdays(count = 16) {
  const dates = [];
  const d = new Date();
  while (dates.length < count) {
    const day = d.getDay();
    if (day !== 0 && day !== 6) {
      const y = d.getFullYear();
      const m = String(d.getMonth() + 1).padStart(2, '0');
      const dd = String(d.getDate()).padStart(2, '0');
      dates.push(`${y}${m}${dd}`);
    }
    d.setDate(d.getDate() - 1);
  }
  return dates;
}

async function fetchEastmoneyRankMap(nDays) {
  const fidMap = { 1: 'f66', 3: 'f267', 5: 'f164', 10: 'f174' };
  const fid = fidMap[nDays] || 'f267';
  const resultMap = new Map();
  for (let pn = 1; pn <= 2; pn++) {
    const url = `https://push2.eastmoney.com/api/qt/clist/get?fid=${fid}&po=1&pz=100&pn=${pn}&np=1&fltt=2&invt=2&fs=m:0+t:6+f:!2,m:0+t:13+f:!2,m:0+t:80+f:!2,m:1+t:2+f:!2,m:1+t:23+f:!2,m:0+t:7+f:!2,m:1+t:3+f:!2&fields=f12,f14,${fid}`;
    const res = await jsonpRequest(url, 'cb', 6000);
    const diff = res && res.data && res.data.diff;
    if (!diff || !diff.length) break;
    for (const row of diff) {
      const code = String(row.f12 || '');
      const val = row[fid];
      if (code && val !== undefined && val !== '-') {
        resultMap.set(code, (parseFloat(val) || 0) / 1e8);
      }
    }
  }
  return resultMap;
}

async function fetchStockTodaySuperFlow(code, market) {
  const secid = (market === 1 || String(code).startsWith('6') ? '1.' : '0.') + code;
  const url = `https://push2.eastmoney.com/api/qt/stock/get?fltt=2&invt=2&fields=f48,f124,f137,f140,f143&secid=${secid}`;
  for (let attempt = 0; attempt < 1; attempt++) {
    const res = await jsonpRequest(url, 'cb', 5000);
    const d = res && res.data;
    if (d && d.f140 !== undefined && d.f140 !== '-') {
      const superYuan = parseFloat(d.f140) || 0;
      const turnoverYuan = parseFloat(d.f48) || 0;
      const superPct = turnoverYuan > 0 ? (superYuan / turnoverYuan) * 100 : 0;
      let tradeDate = '';
      if (d.f124) {
        const dt = new Date(Number(d.f124) * 1000);
        const parts = new Intl.DateTimeFormat('zh-CN', {
          timeZone: 'Asia/Shanghai',
          year: 'numeric',
          month: '2-digit',
          day: '2-digit'
        }).formatToParts(dt);
        const y = parts.find(p => p.type === 'year')?.value;
        const m = parts.find(p => p.type === 'month')?.value;
        const day = parts.find(p => p.type === 'day')?.value;
        if (y && m && day) tradeDate = `${y}-${m}-${day}`;
      }
      return {
        tradeDate,
        superYi: superYuan / 1e8,
        superPct,
        mainYi: (parseFloat(d.f137) || 0) / 1e8,
        bigYi: (parseFloat(d.f143) || 0) / 1e8
      };
    }
    if (attempt === 0) await new Promise(r => setTimeout(r, 300));
  }
  return null;
}

async function fetchStockSuperFlowSum(code, market, nDays) {
  if (nDays === 1) {
    const rt = await fetchStockTodaySuperFlow(code, market);
    if (rt) return rt.superYi;
  }
  const secid = (market === 1 || String(code).startsWith('6') ? '1.' : '0.') + code;
  const url = `https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get?lmt=${Math.max(12, nDays + 2)}&klt=101&fields1=f1,f2,f3,f7&fields2=f51,f56,f61&secid=${secid}`;
  for (let attempt = 0; attempt < 2; attempt++) {
    const res = await jsonpRequest(url, 'cb', 6000);
    const klines = res && res.data && res.data.klines;
    if (klines && klines.length) {
      return klines.slice(-nDays).reduce((acc, line) => {
        const parts = line.split(',');
        return acc + (parseFloat(parts[1]) || 0) / 1e8;
      }, 0);
    }
    if (attempt === 0) await new Promise(r => setTimeout(r, 350));
  }
  return null;
}

async function loadZTRank(days, forceRefresh = false) {
  currentRankDays = days;
  currentRankPage = 1;
  document.querySelectorAll('.side-tab').forEach(el => {
    el.classList.toggle('active', Number(el.dataset.days) === days);
  });

  const cached = readRankCache(days);
  if (!forceRefresh && isRankCacheValid(cached)) {
    currentRankItems = cached.items;
    const tag = isTradingNowBj() ? '盘中缓存' : '休市缓存';
    document.getElementById('rank-status').innerText = `共${currentRankItems.length}只 (${tag})`;
    renderRankPage();
    resetRankCountdown();
    return;
  }

  rankIsLoading = true;
  updateRankCountdownUI();

  const listEl = document.getElementById('rank-list');
  const statusEl = document.getElementById('rank-status');
  const labelDays = days === 1 ? '当日' : `近${days}日`;
  statusEl.innerText = `拉取${labelDays}涨停池与东财榜...`;
  listEl.innerHTML = `<div style="font-size:0.74rem;color:#94a3b8;text-align:center;padding:18px 0;">正在通过本地网络聚合数据...</div>`;

  try {
    const emRankPromise = fetchEastmoneyRankMap(days);

    const candidates = getRecentWeekdays(days + 8);
    const stockMap = new Map();
    let daysLoaded = 0;

    for (const dt of candidates) {
      if (daysLoaded >= days) break;
      const url = `https://push2ex.eastmoney.com/getTopicZTPool?ut=7eea3edcaed734bea9cbfc24409ed989&dpt=wz.ztzt&Pageindex=0&pagesize=200&sort=fbt%3Aasc&date=${dt}`;
      const res = await jsonpRequest(url, 'cb', 5000);
      const pool = res && res.data && res.data.pool;
      if (!pool || !pool.length) continue;
      daysLoaded++;
      for (const item of pool) {
        const code = String(item.c || '');
        if (!code || code.startsWith('8') || code.startsWith('4') || code.startsWith('9')) continue;
        const lbc = Number(item.lbc || 1);
        if (!stockMap.has(code)) {
          stockMap.set(code, {
            code,
            name: item.n || code,
            market: Number(item.m || 0),
            maxLbc: lbc,
            ztCount: 1,
            lastDate: dt,
            superYi: null
          });
        } else {
          const cur = stockMap.get(code);
          cur.maxLbc = Math.max(cur.maxLbc, lbc);
          cur.ztCount += 1;
        }
      }
    }

    const emRankMap = await emRankPromise;
    const allStocks = Array.from(stockMap.values());
    if (!allStocks.length) {
      statusEl.innerText = '未获取到涨停数据';
      listEl.innerHTML = `<div style="font-size:0.74rem;color:#fca5a5;text-align:center;padding:16px 0;">暂未获取到东财涨停池（可点右上角刷新重试）</div>`;
      currentRankItems = [];
      renderRankPage();
      return;
    }

    allStocks.sort((a, b) => (b.maxLbc - a.maxLbc) || (b.ztCount - a.ztCount));
    const targetStocks = allStocks.slice(0, 40);

    let okCount = 0;
    const needFallback = [];
    for (const st of targetStocks) {
      if (emRankMap.has(st.code)) {
        st.superYi = emRankMap.get(st.code);
        okCount++;
      } else {
        needFallback.push(st);
      }
    }

    const batchSize = 3;
    for (let i = 0; i < needFallback.length; i += batchSize) {
      const batch = needFallback.slice(i, i + batchSize);
      statusEl.innerText = `补全资金 ${Math.min(i + batchSize, needFallback.length)}/${needFallback.length}...`;
      await Promise.all(batch.map(async (st) => {
        st.superYi = await fetchStockSuperFlowSum(st.code, st.market, days);
        if (st.superYi !== null) okCount++;
      }));
      if (i + batchSize < needFallback.length) {
        await new Promise(r => setTimeout(r, 250));
      }
    }

    targetStocks.sort((a, b) => {
      const av = a.superYi === null ? -1e9 : a.superYi;
      const bv = b.superYi === null ? -1e9 : b.superYi;
      return bv - av;
    });

    currentRankItems = targetStocks;
    if (okCount > 0) {
      writeRankCache(days, { ts: Date.now(), items: targetStocks, daysLoaded, okCount });
    }
    statusEl.innerText = `共${targetStocks.length}只 · 成功${okCount}`;
    renderRankPage();
  } finally {
    rankIsLoading = false;
    resetRankCountdown();
  }
}

function renderRankPage() {
  const listEl = document.getElementById('rank-list');
  const total = currentRankItems.length;
  const totalPages = Math.max(1, Math.ceil(total / RANK_PAGE_SIZE));
  if (currentRankPage > totalPages) currentRankPage = totalPages;
  if (currentRankPage < 1) currentRankPage = 1;

  const start = (currentRankPage - 1) * RANK_PAGE_SIZE;
  const slice = currentRankItems.slice(start, start + RANK_PAGE_SIZE);

  if (!slice.length) {
    listEl.innerHTML = `<div style="font-size:0.74rem;color:#94a3b8;text-align:center;padding:16px 0;">暂无数据</div>`;
  } else {
    listEl.innerHTML = slice.map((item, idx) => {
      const rankNum = start + idx + 1;
      const badge = item.maxLbc >= 2
        ? `<span class="lb-badge">${item.maxLbc}连板</span>`
        : `<span class="sb-badge">首板</span>`;
      const isOk = item.superYi !== null && item.superYi !== undefined;
      const valStr = isOk ? ((item.superYi >= 0 ? '+' : '') + item.superYi.toFixed(2) + '亿') : '暂无';
      const valCol = !isOk ? '#64748b' : (item.superYi > 0 ? '#f87171' : (item.superYi < 0 ? '#34d399' : '#cbd5e1'));
      return `
        <div class="rank-item" onclick="quickRun('${item.code}', document.getElementById('timeframe').value, '', document.getElementById('mode').value)">
          <div class="rank-left">
            <div class="rank-name">${rankNum}. ${item.name} <span style="font-size:0.66rem;color:#64748b;font-weight:normal;">${item.code}</span></div>
            <div class="rank-sub">${badge} <span>${item.ztCount}次涨停</span></div>
          </div>
          <div class="rank-right">
            <div class="rank-val" style="color:${valCol};">${valStr}</div>
          </div>
        </div>
      `;
    }).join('');
  }

  document.getElementById('rank-page-info').innerText = total ? `${currentRankPage} / ${totalPages}` : '0 / 0';
  document.getElementById('rank-prev').disabled = (currentRankPage <= 1 || !total);
  document.getElementById('rank-next').disabled = (currentRankPage >= totalPages || !total);
}

function changeRankPage(delta) {
  currentRankPage += delta;
  renderRankPage();
}

window.addEventListener('scroll', () => {
  const bt = document.getElementById('back-top-btn');
  if (bt) bt.classList.toggle('show', window.scrollY > 200);
}, {passive: true});

function startProgress(label, initPct = 15) {
  stopProgress();
  progStart = performance.now();
  const wrap = document.getElementById('progress-wrap');
  const fill = document.getElementById('progress-fill');
  const lbl = document.getElementById('progress-label');
  const tmr = document.getElementById('progress-timer');
  wrap.style.display = 'block';
  fill.style.width = initPct + '%';
  lbl.innerText = label;
  tmr.innerText = '0.0s';
  progTimer = setInterval(() => {
    tmr.innerText = ((performance.now() - progStart) / 1000).toFixed(1) + 's';
  }, 100);
}

function updateProgress(pct, label) {
  document.getElementById('progress-fill').style.width = pct + '%';
  if (label) document.getElementById('progress-label').innerText = label;
}

function stopProgress(hide = true) {
  if (progTimer) { clearInterval(progTimer); progTimer = null; }
  if (hide) document.getElementById('progress-wrap').style.display = 'none';
}

const HIST_KEY = 'wyckoff_hist_v1';
function loadHist() {
  try { return JSON.parse(localStorage.getItem(HIST_KEY) || '[]'); } catch { return []; }
}
function saveHist(symbol, displayTitle, timeframe, anchor, mode) {
  let list = loadHist().filter(x => !(x.symbol === symbol && x.timeframe === timeframe));
  list.unshift({ symbol, title: displayTitle || symbol, timeframe, anchor: anchor || '', mode: mode || 'emotion' });
  if (list.length > 50) list = list.slice(0, 50);
  localStorage.setItem(HIST_KEY, JSON.stringify(list));
  renderHist();
}
function clearHist() {
  localStorage.removeItem(HIST_KEY);
  renderHist();
}
function renderHist() {
  const bar = document.getElementById('hist-bar');
  const box = document.getElementById('hist-list');
  const list = loadHist();
  if (!list.length) { bar.style.display = 'none'; return; }
  bar.style.display = 'flex';
  box.innerHTML = list.map(item =>
    `<button class="btn-sec" style="min-height:24px;padding:1px 7px;font-size:0.72rem;" onclick="quickRun('${item.symbol}','${item.timeframe}','${item.anchor}','${item.mode || 'emotion'}')">${item.title}</button>`
  ).join('');
}
function quickRun(sym, tf, anc, mode) {
  document.getElementById('symbol').value = sym;
  document.getElementById('timeframe').value = tf;
  const anchorEl = document.getElementById('anchor');
  if (anchorEl) anchorEl.value = anc || '';
  document.getElementById('mode').value = mode || 'emotion';
  startAnalysis();
}

const MEM_KEY = 'wyckoff_mem_v1';
function loadAllMem() {
  try { return JSON.parse(localStorage.getItem(MEM_KEY) || '{}'); } catch { return {}; }
}
function getStockMemorySummary(sym) {
  const all = loadAllMem();
  const list = (all[sym] || []).filter(x => Date.now() - (x.ts || 0) < 14 * 86400 * 1000);
  if (!list.length) return '';
  return list.map(x => `[${x.date} 收${x.close}元, 净分${x.net_score >= 0 ? '+' : ''}${x.net_score}, ${x.tier || ''}${x.degraded ? '(曾熔断)' : ''}, ${x.bias}, 失效位${x.inval}元]`).join(' → ');
}
function saveStockMemory(sym, date, close, netScore, bias, inval, tier, degraded) {
  const all = loadAllMem();
  let list = (all[sym] || []).filter(x => x.date !== date && (Date.now() - (x.ts || 0) < 14 * 86400 * 1000));
  list.push({ ts: Date.now(), date, close: Number(close).toFixed(2), net_score: netScore, bias, inval: Number(inval).toFixed(2), tier: tier || '', degraded: Boolean(degraded) });
  if (list.length > 3) list = list.slice(-3);
  all[sym] = list;
  localStorage.setItem(MEM_KEY, JSON.stringify(all));
  renderMemoryBar(sym);
}
function clearStockMemory(sym) {
  if (!sym) return;
  const all = loadAllMem();
  delete all[sym];
  localStorage.setItem(MEM_KEY, JSON.stringify(all));
  document.getElementById('mem-bar').style.display = 'none';
}
function renderMemoryBar(sym) {
  const sum = getStockMemorySummary(sym);
  const bar = document.getElementById('mem-bar');
  const txt = document.getElementById('mem-text');
  if (!sum) { bar.style.display = 'none'; return; }
  bar.style.display = 'flex';
  txt.innerHTML = `🧠 <b>已载入该股本地记忆：</b>${sum}`;
}

// ★ 新增：威科夫 × 百分比结构线 核心共振主舞台渲染
function renderCoreRuler(text) {
  const el = document.getElementById('core-ruler');
  if (!el) return;
  const esc = (s) => String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const parts = String(text || '').split(/\s*｜\s*/).filter(Boolean);

  const goldStyle = 'display:inline-block;margin:2px 4px 2px 0;padding:1px 8px;border-radius:6px;background:linear-gradient(90deg,#ef4444,#f59e0b);color:#ffffff;font-weight:800;box-shadow:0 0 8px rgba(239,68,68,0.65);border:1px solid #fde047;white-space:nowrap;';
  const blueStyle = 'display:inline-block;margin:2px 4px 2px 0;padding:1px 7px;border-radius:6px;background:rgba(56,189,248,0.16);color:#7dd3fc;font-weight:700;border:1px solid rgba(56,189,248,0.45);white-space:nowrap;';

  const isHotItem = (seg) => {
    if (seg.includes('牛熊线')) return seg.includes('线上走牛');
    if (seg.includes('决策线')) return seg.includes('站上');
    if (seg.includes('评分:')) {
      const m = seg.match(/评分:(-?\d+)/);
      return m ? parseInt(m[1], 10) >= 60 : false;
    }
    if (seg.includes('量比')) {
      const m5 = seg.match(/5量比:([\d.]+)/);
      const m89 = seg.match(/89量比:([\d.]+)/);
      return (m5 && parseFloat(m5[1]) >= 1.5) || (m89 && parseFloat(m89[1]) >= 1.5);
    }
    if (seg.includes('MA20角度')) return seg.includes('≥45°');
    if (seg.includes('净证据分')) {
      const m = seg.match(/净证据分:([+-]?\d+)/);
      return m ? parseInt(m[1], 10) > 0 : false;
    }
    if (seg.includes('👑') || seg.includes('龙头') || seg.includes('梯队') || seg.includes('身位')) {
      return /(主升龙头|核心|领涨|总龙|强龙)/.test(seg);
    }
    return false;
  };

  el.innerHTML = parts.map(seg => {
    const st = isHotItem(seg) ? goldStyle : blueStyle;
    return `<span style="${st}">${esc(seg)}</span>`;
  }).join('');
}

function cleanAndFlattenLayout() {
  // 1. 所有量化证据折叠块改为默认展开，去掉下拉感
  document.querySelectorAll('details').forEach(d => {
    const sumText = (d.querySelector('summary')?.textContent || '');
    if (sumText.includes('其余量化证据卡') || sumText.includes('量化证据')) {
      d.setAttribute('open', 'open');
      d.classList.add('quant-fold');
    }
  });
  // 2. 隐藏与顶部重叠的旧子卡，保留下方更好用的「关键台阶线位 × 威科夫事件共振」
  const dupTitles = ['威科夫×台阶共振', '威科夫区间事件链'];
  // 2.5 让顶部「牛熊线 / 决策线 / 评分 / 量比 / MA20 / 净证据分 / 龙头」胶囊行统一为小字体紧凑风格，并去掉名前图标
  document.querySelectorAll('div, section').forEach(el => {
    if (el.id === 'box-badge-row' || el.id === 'confluence-stage') return;
    if (el.children.length >= 4 && el.children.length <= 12) {
      const txt = el.textContent || '';
      if (txt.includes('牛熊线') && txt.includes('决策线') && txt.includes('净证据分')) {
        el.classList.add('compact-pill-row');
        Array.from(el.children).forEach(child => {
          child.innerHTML = child.innerHTML.replace(/^[\s\uFE0F\u200D\u25A0-\u27BF\u2B00-\u2BFF\u{1F000}-\u{1FAFF}]+/u, '');
        });
      }
    }
  });
  // 2.8 全局删除页面上所有「强势情绪模式」字样，并将个股标题栏字体略微调大
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, null, false);
  let node;
  while ((node = walker.nextNode())) {
    if (node.nodeValue && node.nodeValue.includes('强势情绪模式')) {
      node.nodeValue = node.nodeValue
        .replace(/强势情绪模式\s*[·|•]?\s*/g, '')
        .replace(/[·|•]\s*强势情绪模式/g, '');
    }
  }
  // 直接定位包含「30日涨停」的最内层标签，兼顾 PC 与手机版做紧凑自适应
  const isMobile = window.innerWidth <= 640;
  document.querySelectorAll('*').forEach(el => {
    if (el.children.length === 0 && (el.textContent || '').includes('30日涨停')) {
      const row = el.parentElement;
      if (row) {
        row.style.setProperty('display', 'flex', 'important');
        row.style.setProperty('flex-wrap', 'wrap', 'important');
        row.style.setProperty('align-items', 'center', 'important');
        row.style.setProperty('gap', isMobile ? '4px 5px' : '5px 8px', 'important');
        Array.from(row.children).forEach((item, idx) => {
          const t = (item.textContent || '').trim();
          if (t.includes('前端东财') || t.includes('清空') || /^\d{8}/.test(t) || item.classList.contains('m-dim')) return;
          if (idx === 0) {
            item.style.setProperty('font-size', isMobile ? '0.98rem' : '1.05rem', 'important');
          } else {
            item.style.setProperty('font-size', isMobile ? '0.76rem' : '0.82rem', 'important');
            item.style.setProperty('padding', isMobile ? '1px 6px' : '2px 8px', 'important');
          }
        });
      }
    }
  });
  // 3. 隐藏顶部 #confluence-stage 里重复的「百分比能级标尺」整列
  const pctBody = document.getElementById('conf-pct-body');
  if (pctBody && pctBody.parentElement) {
    pctBody.parentElement.classList.add('conf-pct-col');
  }
  document.querySelectorAll('.quant-card, .evidence-card, .card, table, section, div').forEach(el => {
    if (el.id === 'confluence-stage' || el.closest('#confluence-stage')) return;
    if (el.children.length > 0 && el.children.length <= 4) {
      const head = (el.firstElementChild?.textContent || '').trim();
      if (dupTitles.some(t => head.includes(t) && head.length < 30)) {
        el.classList.add('dup-wyckoff-hidden');
      }
    }
  });
}

function unlockRunButtonFallback() {
  const btns = Array.from(document.querySelectorAll('button'));
  btns.forEach(b => {
    if ((b.textContent || '').includes('计算中')) {
      b.disabled = false;
      b.textContent = '开始研判';
    }
  });
}

function renderConfluenceStage(p) {
  try { renderBoxBreakoutPills(p && p.box_breakout); } catch (e) { console.error(e); }
  try { setTimeout(cleanAndFlattenLayout, 50); } catch (e) { console.error(e); }
  try { setTimeout(unlockRunButtonFallback, 800); } catch (e) { console.error(e); }
  const stage = document.getElementById('confluence-stage');
  const badge = document.getElementById('conf-score-badge');
  const hint = document.getElementById('conf-range-hint');
  const wyckoffBody = document.getElementById('conf-wyckoff-body');
  const pctBody = document.getElementById('conf-pct-body');
  if (!stage || !wyckoffBody || !pctBody) return;

  if (!p || (!p.confluence_data && !p.pct_banner && !p.core_banner)) {
    stage.style.display = 'none';
    return;
  }
  stage.style.display = 'block';

  // 隐藏顶部「威科夫 × 百分比结构线 · 核心共振映射」+「共振分」整行，内容改挂到下方台阶共振表标题后
  if (badge && badge.parentElement) {
    badge.parentElement.style.display = 'none';
  }
  if (hint) {
    hint.style.display = 'none';
  }

  // 把独立渲染的「关键台阶线位 × 威科夫事件共振」表格直接搬进 #confluence-stage 卡片内部合并展示
  setTimeout(() => {
    const oldMerged = stage.querySelector('.merged-pct-table-wrap');
    if (oldMerged) oldMerged.remove();
    const candidates = Array.from(document.querySelectorAll('#evidence-area div, #evidence-area section, #evidence-area table'));
    const targetCard = candidates.find(el => {
      if (stage.contains(el)) return false;
      const t = (el.textContent || '');
      return t.includes('关键台阶线位 × 威科夫事件共振') && el.querySelector('table');
    });
    if (targetCard) {
      targetCard.classList.add('merged-pct-table-wrap');
      targetCard.style.marginTop = '8px';
      targetCard.style.border = 'none';
      targetCard.style.background = 'transparent';
      targetCard.style.boxShadow = 'none';
      targetCard.style.padding = '0';
      stage.appendChild(targetCard);

      // 把「震荡区间[...] · ...」直接拼到「关键台阶线位 × 威科夫事件共振 (...)」标题后面
      const hintTxt = (hint && hint.textContent) ? hint.textContent.trim() : '';
      if (hintTxt) {
        const titleEl = Array.from(targetCard.querySelectorAll('div, span, h3, h4')).find(el =>
          el.children.length === 0 && (el.textContent || '').includes('关键台阶线位 × 威科夫事件共振')
        );
        if (titleEl && !titleEl.querySelector('.conf-hint-inline')) {
          const span = document.createElement('span');
          span.className = 'conf-hint-inline';
          span.style.cssText = 'margin-left:6px;font-size:inherit;color:inherit;font-weight:inherit;white-space:nowrap;';
          span.textContent = `· ${hintTxt}`;
          titleEl.appendChild(span);
        }
      }
    }
  }, 60);

  // 1. 优先使用后端结构化 confluence_data（后续升级 indicators.py 后自动启用）
  if (p.confluence_data && typeof p.confluence_data === 'object') {
    const cd = p.confluence_data;
    if (badge) {
      const score = cd.score != null ? `共振分 ${cd.score}` : (cd.summary_tag || '已映射');
      badge.innerText = score;
    }
    if (hint) hint.innerText = cd.range_hint || `${p.latest_date || ''} · 现价 ${Number(p.latest_close || 0).toFixed(2)}元`;

    wyckoffBody.innerHTML = '';
    if (wyckoffBody.parentElement) wyckoffBody.parentElement.style.display = 'none';

    if (Array.isArray(cd.levels) && cd.levels.length) {
      pctBody.innerHTML = cd.levels.map(lv => {
        const hitCls = lv.hit_count > 0 ? 'color:#fbbf24;font-weight:700;' : 'color:#cbd5e1;';
        return `<div style="margin-bottom:4px;${hitCls}">${lv.name}: ${Number(lv.price).toFixed(2)}元 ${lv.hit_count > 0 ? `(命中${lv.hit_count}次)` : ''}</div>`;
      }).join('');
    } else {
      pctBody.innerHTML = `<div style="color:#94a3b8;">${p.pct_banner || '暂无百分比结构线数据'}</div>`;
    }

    // 多周期信号命中率独立栏（5/10/20/30/60日）
    let hrBox = document.getElementById('hitrate-multi-box');
    if (cd.hitrate && cd.hitrate.ok && Array.isArray(cd.hitrate.rows)) {
      if (!hrBox) {
        hrBox = document.createElement('div');
        hrBox.id = 'hitrate-multi-box';
        hrBox.style.cssText = 'margin-top:10px;padding:8px 10px;border-radius:8px;background:rgba(15,23,42,0.55);border:1px solid rgba(56,189,248,0.22);font-size:12px;line-height:1.6;';
        stage.appendChild(hrBox);
      }
      const sigTypes = Array.isArray(cd.hitrate.signal_types)
        ? cd.hitrate.signal_types
        : ['假跌破探底', '放量突破', '冲高回落', '放量破位', '缩量回踩'];
      const colorFor = (rate, total) => {
        if (!total) return '#64748b';
        return rate >= 60 ? '#34d399' : (rate >= 45 ? '#fbbf24' : '#f87171');
      };
      const thStyle = 'padding:4px 6px;border-bottom:1px solid rgba(148,163,184,0.2);color:#94a3b8;font-weight:600;text-align:center;white-space:nowrap;';
      const tdStyle = 'padding:4px 6px;border-bottom:1px solid rgba(148,163,184,0.1);text-align:center;white-space:nowrap;';
      const stratRows = Array.isArray(cd.hitrate.strategy_rows) ? cd.hitrate.strategy_rows : [];
      const stratMap = {};
      stratRows.forEach(sr => { stratMap[sr.label] = sr; });
      const hasStrat = stratRows.length > 0;
      const adviceTxt = cd.hitrate.strategy_advice || '';
      const stratTh = hasStrat
        ? `<th style="${thStyle}border-left:1px dashed rgba(251,191,36,0.4);padding-left:10px;color:#fbbf24;background:rgba(251,191,36,0.06);">冲高卖出</th><th style="${thStyle}color:#fbbf24;background:rgba(251,191,36,0.06);">回踩低吸</th>`
        : '';
      const thead = `<tr><th style="${thStyle}text-align:left;">周期</th><th style="${thStyle}">总计</th>${sigTypes.map(t => `<th style="${thStyle}">${t}</th>`).join('')}${stratTh}</tr>`;
      const tbody = cd.hitrate.rows.map(r => {
        const totClr = colorFor(r.rate, r.total);
        const totTxt = r.total > 0 ? `<b style="color:${totClr};">${r.rate.toFixed(1)}%</b> <span style="color:#64748b;">(${r.hits}/${r.total})</span>` : '<span style="color:#64748b;">--</span>';
        const cells = sigTypes.map(st => {
          const item = (r.by_type && r.by_type[st]) ? r.by_type[st] : { hits: 0, total: 0, rate: null };
          if (!item.total) return `<td style="${tdStyle}color:#475569;">--</td>`;
          const c = colorFor(item.rate, item.total);
          return `<td style="${tdStyle}"><span style="color:${c};font-weight:600;">${item.rate.toFixed(0)}%</span> <span style="color:#64748b;">(${item.hits}/${item.total})</span></td>`;
        }).join('');
        let stratCells = '';
        if (hasStrat) {
          const sr = stratMap[r.label];
          if (sr) {
            const sellClr = colorFor(sr.sell_rate || 0, sr.sell_total);
            const buyClr = colorFor(sr.buy_rate || 0, sr.buy_total);
            const sellTxt = sr.sell_total > 0 ? `<b style="color:${sellClr};">${sr.sell_rate.toFixed(1)}%</b> <span style="color:#64748b;">(${sr.sell_hits}/${sr.sell_total})</span>` : '<span style="color:#475569;">--</span>';
            const buyTxt = sr.buy_total > 0 ? `<b style="color:${buyClr};">${sr.buy_rate.toFixed(1)}%</b> <span style="color:#64748b;">(${sr.buy_hits}/${sr.buy_total})</span>` : '<span style="color:#475569;">--</span>';
            stratCells = `<td style="${tdStyle}border-left:1px dashed rgba(251,191,36,0.4);padding-left:10px;background:rgba(251,191,36,0.04);">${sellTxt}</td><td style="${tdStyle}background:rgba(251,191,36,0.04);">${buyTxt}</td>`;
          } else {
            stratCells = `<td style="${tdStyle}border-left:1px dashed rgba(251,191,36,0.4);padding-left:10px;color:#475569;background:rgba(251,191,36,0.04);">--</td><td style="${tdStyle}color:#475569;background:rgba(251,191,36,0.04);">--</td>`;
          }
        }
        return `<tr><td style="${tdStyle}text-align:left;color:#e2e8f0;font-weight:600;">${r.label}</td><td style="${tdStyle}">${totTxt}</td>${cells}${stratCells}</tr>`;
      }).join('');
      const adviceBadge = adviceTxt
        ? `<span style="font-size:11.5px;color:#fbbf24;background:rgba(251,191,36,0.12);border:1px solid rgba(251,191,36,0.35);padding:1px 8px;border-radius:6px;font-weight:600;">💡 ${adviceTxt}</span>`
        : '';
      hrBox.innerHTML = `<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;margin-bottom:6px;"><span style="color:#93c5fd;font-weight:700;">📊 近${cd.hitrate.lookback}日信号分类命中率 × 策略胜率</span>${adviceBadge}</div><div style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;font-size:12px;"><thead>${thead}</thead><tbody>${tbody}</tbody></table></div>`;
    } else if (hrBox) {
      hrBox.remove();
    }
    return;
  }

  // 2. 向后兼容模式：自动从现有 pct_banner / core_banner 抽取核心信息置顶突出
  if (badge) {
    const scoreStr = p.net_score !== undefined ? `综合净分 ${p.net_score >= 0 ? '+' : ''}${p.net_score}` : '已对齐';
    badge.innerText = scoreStr;
  }
  if (hint) {
    hint.innerText = `${p.latest_date || ''} · 现价 ${Number(p.latest_close || 0).toFixed(2)}元`;
  }
  wyckoffBody.innerHTML = `<div style="color:#e2e8f0;white-space:pre-line;">${(p.core_banner || '暂无核心结构摘要').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}</div>`;
  pctBody.innerHTML = `<div style="color:#38bdf8;white-space:pre-line;">${(p.pct_banner || '暂无百分比标尺数据').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}</div>`;
}

const SNAP_KEY = 'wyckoff_snap_v1';
const SNAP_MAX = 20;

function loadSnapshots() {
  try { return JSON.parse(localStorage.getItem(SNAP_KEY) || '[]'); } catch { return []; }
}

function saveSnapshot(meta, analysisText) {
  if (!meta || !meta.symbol) return;
  const id = `${meta.symbol}_${meta.freq}_${meta.mode}_${meta.latest_date}`;
  let list = loadSnapshots().filter(x => x.id !== id);
  const pctNum = (meta.latest_pct !== null && meta.latest_pct !== undefined && !Number.isNaN(Number(meta.latest_pct)))
    ? Number(meta.latest_pct) : null;
  list.unshift({
    id,
    saved_at: new Date().toLocaleTimeString('zh-CN', { hour12: false }),
    meta: {
      symbol: meta.symbol,
      display_title: meta.display_title,
      freq: meta.freq,
      mode: meta.mode,
      mode_label: meta.mode_label,
      tier: meta.tier,
      degraded: meta.degraded,
      degraded_banner: meta.degraded_banner,
      data_source: meta.data_source,
      latest_date: meta.latest_date,
      latest_close: meta.latest_close,
      latest_pct: pctNum,
      net_score: meta.net_score,
      inval_price: meta.inval_price,
      bias_short: meta.bias_short,
      zt_zb_summary: meta.zt_zb_summary,
      pct_banner: meta.pct_banner,
      core_banner: meta.core_banner,
      ma5: meta.ma5 != null ? meta.ma5 : null,
      ma10: meta.ma10 != null ? meta.ma10 : null,
      ma20: meta.ma20 != null ? meta.ma20 : null,
      confluence_data: meta.confluence_data || null,
      quant_tables_html: meta.quant_tables_html,
      init_prompt: meta.init_prompt,
      data_elapsed_sec: meta.data_elapsed_sec
    },
    analysis: analysisText || ''
  });
  if (list.length > SNAP_MAX) list = list.slice(0, SNAP_MAX);
  try {
    localStorage.setItem(SNAP_KEY, JSON.stringify(list));
  } catch (e) {
    while (list.length > 3) {
      list.pop();
      try { localStorage.setItem(SNAP_KEY, JSON.stringify(list)); break; } catch (_) {}
    }
  }
  renderSnapshotSelect();
}

function renderSnapshotSelect() {
  const bar = document.getElementById('snap-bar');
  const sel = document.getElementById('snap-select');
  if (!bar || !sel) return;
  const list = loadSnapshots();
  if (!list.length) {
    bar.style.display = 'none';
    return;
  }
  bar.style.display = 'flex';
  const curVal = sel.value;
  sel.innerHTML = `<option value="">-- 选择直接回看（共 ${list.length} 条，不重新请求后端） --</option>` +
    list.map((item, idx) => {
      const m = item.meta;
      const pctStr = m.latest_pct !== null && m.latest_pct !== undefined
        ? ` ${(m.latest_pct > 0 ? '+' : '')}${Number(m.latest_pct).toFixed(2)}%` : '';
      const scoreStr = m.net_score !== undefined ? ` 净分${m.net_score >= 0 ? '+' : ''}${m.net_score}` : '';
      return `<option value="${idx}">${m.display_title} | ${m.latest_date} | ${Number(m.latest_close).toFixed(2)}元${pctStr}${scoreStr} (${item.saved_at})</option>`;
    }).join('');
  if (curVal && Number(curVal) < list.length) sel.value = curVal;
}

function clearSnapshots() {
  localStorage.removeItem(SNAP_KEY);
  renderSnapshotSelect();
}

function renderPctRulerStyled(text, p) {
  const el = document.getElementById('pct-ruler');
  if (!el) return;
  const raw = String(text || '').trim();
  if (!raw) { el.innerHTML = ''; return; }
  el.style.cssText = 'font-size:0.92rem;line-height:1.5;padding:4px 10px;border-radius:6px;background:rgba(15,23,42,0.55);border-left:3px solid #38bdf8;display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;';
  const parts = raw.split(/\s*｜\s*/).filter(Boolean);
  let html = parts.map(seg => {
    const safe = seg.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    if (safe.includes('下方支撑')) {
      return `<span style="color:#34d399;font-weight:700;background:rgba(16,185,129,0.14);border:1px solid rgba(52,211,153,0.4);padding:1px 8px;border-radius:5px;">${safe}</span>`;
    }
    if (safe.includes('上方压力')) {
      return `<span style="color:#fb7185;font-weight:700;background:rgba(244,63,94,0.14);border:1px solid rgba(251,113,133,0.4);padding:1px 8px;border-radius:5px;">${safe}</span>`;
    }
    return `<span style="color:#7dd3fc;font-weight:700;">${safe}</span>`;
  }).join('');

  // 追加 3 个均线状态胶囊：MA5、MA10、MA20（现价站上均线亮起红橙渐变，否则暗灰）
  const pillHtml = (label, lit) => {
    const st = lit
      ? 'display:inline-flex;align-items:center;padding:2px 10px;border-radius:999px;font-size:0.82rem;font-weight:700;color:#ffffff;white-space:nowrap;background:linear-gradient(90deg,#ef4444 0%,#f97316 55%,#f59e0b 100%);border:1px solid #fde047;box-shadow:0 0 8px rgba(245,158,11,0.45);'
      : 'display:inline-flex;align-items:center;padding:2px 10px;border-radius:999px;font-size:0.82rem;font-weight:600;color:#94a3b8;white-space:nowrap;background:rgba(30,41,59,0.75);border:1px solid rgba(100,116,139,0.45);';
    return `<span style="${st}">${label}</span>`;
  };
  const close = Number(p && p.latest_close || 0);
  const ma5 = p && p.ma5 != null ? Number(p.ma5) : null;
  const ma10 = p && p.ma10 != null ? Number(p.ma10) : null;
  const ma20 = p && p.ma20 != null ? Number(p.ma20) : null;
  const pills = [];
  pills.push(pillHtml(ma5 !== null ? `MA5:${ma5.toFixed(2)}` : 'MA5', ma5 !== null && close >= ma5));
  pills.push(pillHtml(ma10 !== null ? `MA10:${ma10.toFixed(2)}` : 'MA10', ma10 !== null && close >= ma10));
  pills.push(pillHtml(ma20 !== null ? `MA20:${ma20.toFixed(2)}` : 'MA20', ma20 !== null && close >= ma20));
  html += `<span style="display:inline-flex;align-items:center;gap:6px;margin-left:2px;">${pills.join('')}</span>`;

  el.innerHTML = html;
}

function renderZtZbPills(summary) {
  if (!summary) return '';
  const parts = String(summary).split(/\s*·\s*/).filter(Boolean);
  const styles = [
    'color:#d8b4fe;background:linear-gradient(135deg,rgba(139,92,246,0.22),rgba(109,40,217,0.14));border:1px solid rgba(167,139,250,0.48);',
    'color:#7dd3fc;background:linear-gradient(135deg,rgba(14,165,233,0.20),rgba(2,132,199,0.12));border:1px solid rgba(56,189,248,0.45);',
    'color:#fcd34d;background:linear-gradient(135deg,rgba(245,158,11,0.20),rgba(217,119,6,0.12));border:1px solid rgba(251,191,36,0.45);'
  ];
  return parts.map((txt, idx) => {
    const st = styles[idx] || styles[0];
    const safe = txt.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    return `<span style="display:inline-flex;align-items:center;font-size:0.95rem;font-weight:700;padding:4px 12px;border-radius:999px;white-space:nowrap;letter-spacing:0.3px;box-shadow:0 1px 4px rgba(0,0,0,0.22);${st}">${safe}</span>`;
  }).join('');
}

function renderMetaHeader(p, isSnapshot = false, savedAt = '') {
  document.getElementById('status-wrap').style.display = 'block';
  const pctVal = (p.latest_pct !== null && p.latest_pct !== undefined && !Number.isNaN(Number(p.latest_pct)))
    ? Number(p.latest_pct) : null;
  const pctColor = pctVal > 0 ? '#f87171' : (pctVal < 0 ? '#34d399' : '#cbd5e1');
  const pctBg = pctVal > 0 ? 'rgba(239,68,68,0.18)' : (pctVal < 0 ? 'rgba(16,185,129,0.18)' : 'rgba(148,163,184,0.14)');
  const pctBorder = pctVal > 0 ? 'rgba(248,113,113,0.5)' : (pctVal < 0 ? 'rgba(52,211,153,0.5)' : 'rgba(148,163,184,0.35)');
  const pctHtml = pctVal !== null
    ? `<span style="font-size:1.18rem;font-weight:800;color:${pctColor};background:${pctBg};border:1px solid ${pctBorder};padding:2px 12px;border-radius:6px;">${pctVal > 0 ? '+' : ''}${pctVal.toFixed(2)}%</span>`
    : '';
  const snapBadge = isSnapshot ? `<span style="background:rgba(56,189,248,0.18);border:1px solid #38bdf8;color:#7dd3fc;padding:0 6px;border-radius:4px;font-size:0.74rem;font-weight:700;">快照 ${savedAt}</span>` : '';

  document.getElementById('meta-text').innerHTML =
    `<span style="font-size:1.75rem;line-height:1.15;font-weight:800;color:#f8fafc;letter-spacing:0.6px;margin-right:4px;">${p.display_title}</span>` +
    `<span style="font-size:1.28rem;font-weight:800;color:#fde047;background:rgba(234,179,8,0.12);border:1px solid rgba(250,204,21,0.4);padding:2px 12px;border-radius:6px;">${Number(p.latest_close).toFixed(2)}元</span>` +
    pctHtml +
    renderZtZbPills(p.zt_zb_summary) +
    snapBadge +
    `<div class="m-dim" style="width:100%;flex-basis:100%;margin-top:4px;font-size:0.78rem;color:#94a3b8;letter-spacing:0.2px;">${p.mode_label} · ${p.latest_date} · ${p.data_source}${p.data_elapsed_sec != null ? ' · ' + p.data_elapsed_sec + 's' : ''}</div>`;

  const degEl = document.getElementById('deg-banner');
  if (p.degraded_banner) { degEl.innerText = p.degraded_banner; degEl.style.display = 'block'; }
  else { degEl.style.display = 'none'; }
  renderPctRulerStyled(p.pct_banner || '', p);
  renderCoreRuler(p.core_banner || '');
  document.getElementById('evidence-area').innerHTML = p.quant_tables_html || '';
  const ef = document.getElementById('ev-fold'); if (ef) ef.style.display = p.quant_tables_html ? 'block' : 'none';
  renderConfluenceStage(p);
  renderBoxBreakoutPills(p.box_breakout);
  renderMemoryBar(p.symbol);
}



function renderBoxBreakoutPills(bb) {
  const row = document.getElementById('box-badge-row');
  if (row) row.style.display = 'none';

  const topRow = document.getElementById('core-ruler') || document.querySelector('.compact-pill-row');
  if (topRow) {
    topRow.querySelectorAll('.box-pill-merged').forEach(n => n.remove());
  }
  if (!bb || !bb.ok) {
    if (topRow) {
      const span = document.createElement('span');
      span.className = 'box-pill cool box-pill-merged';
      span.textContent = '四期箱体:暂无';
      topRow.appendChild(span);
    }
    return;
  }

  const goldStyle = 'display:inline-block;margin:2px 4px 2px 0;padding:1px 8px;border-radius:6px;background:linear-gradient(90deg,#ef4444,#f59e0b);color:#ffffff;font-weight:800;box-shadow:0 0 8px rgba(239,68,68,0.65);border:1px solid #fde047;white-space:nowrap;font-size:inherit;line-height:inherit;';
  const blueStyle = 'display:inline-block;margin:2px 4px 2px 0;padding:1px 7px;border-radius:6px;background:rgba(56,189,248,0.16);color:#7dd3fc;font-weight:700;border:1px solid rgba(56,189,248,0.45);white-space:nowrap;font-size:inherit;line-height:inherit;';

  const pills = [];
  const mainHot = Boolean((bb.tag || '').includes('破'));
  const cleanTag = (bb.tag || '-').replace(/^[\s\uFE0F\u200D\u25A0-\u27BF\u2B00-\u2BFF\u{1F000}-\u{1FAFF}]+/u, '')
    .replace('突破·量价齐升', '').replace('·量价齐升', '');
  pills.push(`<span class="box-pill-merged" style="${mainHot ? goldStyle : blueStyle}">${cleanTag}</span>`);

  (bb.boxes || []).forEach(b => {
    const shortName = (b.name || '').replace('箱体', '');
    if (!b.ok) {
      pills.push(`<span class="box-pill-merged" style="${blueStyle}">${shortName}(${b.window}):不足</span>`);
      return;
    }
    const isHot = Boolean(b.broken);
    const dist = `${b.dist_high_pct >= 0 ? '+' : ''}${b.dist_high_pct}%`;
    const hm = b.high_pct_match;
    const shortMatch = (hm && hm.price > 0 && hm.match_tag !== '未贴合')
      ? `·${(hm.match_tag || '').includes('强共振') ? '强' : '贴'}${hm.price.toFixed(2)}` : '';
    const volTag = (b.broken && b.vol_vs_box > 0)
      ? `·${b.vol_beat_box ? '放量' : '缩量'}${b.vol_vs_box}x`
      : '';
    const dateLine = b.break_date
      ? `突破:${b.break_date}${volTag}`
      : (b.box_high_date ? `上沿:${b.box_high_date}` : '');
    const boxStyle = (isHot ? goldStyle : blueStyle) + 'display:inline-flex;flex-direction:column;align-items:center;justify-content:center;vertical-align:middle;line-height:1.22;padding:2px 8px;';
    const subDateHtml = dateLine
      ? `<span style="font-size:0.68rem;font-weight:600;opacity:0.9;margin-top:1px;">${dateLine}</span>`
      : '';
    pills.push(`<span class="box-pill-merged" style="${boxStyle}"><span>${shortName}(${b.window}):${b.box_high.toFixed(2)}(${dist}${shortMatch})</span>${subDateHtml}</span>`);
  });

  const vpHot = Boolean(bb.vol_price_ok);
  const volMetricTxt = (bb.max_vol_vs_box && bb.max_vol_vs_box > 0)
    ? `过前高${bb.max_vol_vs_box}x`
    : `5均量${bb.vol_ratio}x`;
  pills.push(`<span class="box-pill-merged" style="${vpHot ? goldStyle : blueStyle}">量价:${bb.pct_chg >= 0 ? '+' : ''}${bb.pct_chg}%·${volMetricTxt}·OBV${bb.above_obv_ma ? '↑' : '↓'}</span>`);

  if (topRow) {
    const temp = document.createElement('div');
    temp.innerHTML = pills.join('');
    Array.from(temp.children).forEach(el => topRow.appendChild(el));
    if (row) {
      row.innerHTML = '';
      row.style.display = 'none';
    }
  } else if (row) {
    row.innerHTML = pills.join('');
    row.style.display = 'flex';
  }
}

function loadSnapshotFromSelect() {
  const sel = document.getElementById('snap-select');
  const idx = sel.value;
  if (idx === '') return;
  const list = loadSnapshots();
  const snap = list[Number(idx)];
  if (!snap) return;
  stopProgress(true);
  const p = snap.meta;
  currentSymbol = p.symbol;
  currentFreq = p.freq || 'd';
  currentMode = p.mode || 'emotion';
  currentEmFFSummary = '';
  renderMetaHeader(p, true, snap.saved_at);
  document.getElementById('symbol').value = p.symbol.split('.')[0];
  if (p.mode) document.getElementById('mode').value = p.mode;
  const chatEl = document.getElementById('chat-stream');
  chatEl.innerHTML = '';
  chatHistory = [{role:'user', content: p.init_prompt || ''}, {role:'assistant', content: snap.analysis || ''}];
  setChat(true);
  window.scrollTo({top: 0, behavior: 'smooth'});
}

function md2html(md) {
  if (!md) return '';
  return md.trim()
    .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/^\s*[-*]\s+(.*)$/gm, '• $1')
    .replace(/\n/g, '<br>');
}

function setChat(on) {
  document.getElementById('followup-input').disabled = !on;
  document.getElementById('send-btn').disabled = !on;
}

function clearView() {
  chatHistory = []; currentSymbol = ""; currentEmFFSummary = "";
  document.getElementById('evidence-area').innerHTML = ''; const ef = document.getElementById('ev-fold'); if (ef) { ef.style.display = 'none'; ef.open = false; }
  const cs = document.getElementById('confluence-stage'); if (cs) cs.style.display = 'none';
  document.getElementById('chat-stream').innerHTML = '';
  document.getElementById('status-wrap').style.display = 'none';
  document.getElementById('deg-banner').style.display = 'none';
  document.getElementById('mem-bar').style.display = 'none';
  setChat(false);
  stopProgress(true);
}

function getEffectiveCode() {
  const el = document.getElementById('code');
  const v = el ? el.value.trim() : '';
  if (v) {
    localStorage.setItem('wyckoff_code', v);
    if (el) {
      el.type = 'password';
      el.placeholder = '已记住密码';
    }
    return v;
  }
  const saved = (localStorage.getItem('wyckoff_code') || '').trim();
  if (saved && el) {
    el.type = 'password';
    el.value = saved;
    el.placeholder = '已记住密码';
  }
  return saved;
}

function ensureAsofInput() {
  const tf = document.getElementById('timeframe');
  if (tf) tf.style.display = 'none';
  if (document.getElementById('asof-date')) return document.getElementById('asof-date');
  if (!tf || !tf.parentElement) return null;
  const wrap = document.createElement('span');
  wrap.id = 'asof-wrap';
  wrap.style.cssText = 'display:inline-flex;align-items:center;gap:6px;flex:0 0 auto;width:auto;white-space:nowrap;';
  wrap.innerHTML =
    `<input id="asof-date" type="date" title="指定历史日期（留空为最新）" style="background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:5px 8px;font-size:0.86rem;color-scheme:dark;width:146px;flex:0 0 146px;">` +
    `<button type="button" onclick="const d=document.getElementById('asof-date');if(d)d.value='';" title="恢复最新日期" style="background:#1e293b;color:#cbd5e1;border:1px solid #475569;border-radius:6px;padding:5px 12px;font-size:0.82rem;cursor:pointer;white-space:nowrap;width:auto;min-width:52px;flex:0 0 auto;">最新</button>`;
  tf.parentElement.insertBefore(wrap, tf.nextSibling);

  // 调整顶部按钮顺序并强制单行紧凑并排：代码 -> 日期+最新 -> 密码 -> 开始研判 -> [◀前1日 / 后1日▶ / 📋复制战报]
  const parent = tf.parentElement;
  if (parent) {
    parent.style.cssText += ';display:flex!important;flex-wrap:wrap!important;align-items:center!important;gap:6px!important;';
    const symEl = document.getElementById('symbol');
    const codeEl = document.getElementById('code');
    const btnEl = document.getElementById('btn');
    if (symEl) {
      symEl.style.cssText += ';order:1!important;flex:0 0 92px!important;width:92px!important;min-width:92px!important;padding:5px 8px!important;font-size:0.86rem!important;';
    }
    wrap.style.cssText += ';order:2!important;flex:0 0 auto!important;width:auto!important;';
    const asofInp = wrap.querySelector('#asof-date');
    if (asofInp) asofInp.style.cssText += ';width:136px!important;flex:0 0 136px!important;';
    if (codeEl) {
      codeEl.style.cssText += ';order:3!important;flex:0 0 96px!important;width:96px!important;min-width:96px!important;padding:5px 8px!important;font-size:0.84rem!important;';
    }
    if (btnEl) {
      btnEl.style.cssText += ';order:4!important;flex:0 0 auto!important;width:auto!important;min-width:86px!important;padding:5px 14px!important;font-size:0.84rem!important;white-space:nowrap!important;';
    }
    if (!document.getElementById('extra-tools-wrap')) {
      const tools = document.createElement('span');
      tools.id = 'extra-tools-wrap';
      tools.style.cssText = 'display:inline-flex;align-items:center;gap:6px;order:5;flex:0 0 auto;white-space:nowrap;';
      tools.innerHTML =
        `<button type="button" onclick="shiftAsofDate(-1)" title="上一个交易日并研判" style="background:#0f172a;color:#7dd3fc;border:1px solid rgba(56,189,248,0.4);border-radius:6px;padding:5px 10px;font-size:0.8rem;cursor:pointer;white-space:nowrap;">◀ 前1日</button>` +
        `<button type="button" onclick="shiftAsofDate(1)" title="下一个交易日并研判" style="background:#0f172a;color:#7dd3fc;border:1px solid rgba(56,189,248,0.4);border-radius:6px;padding:5px 10px;font-size:0.8rem;cursor:pointer;white-space:nowrap;">后1日 ▶</button>` +
        `<button type="button" id="copy-report-btn" onclick="copyBattleReport()" title="一键复制当前战报到剪贴板" style="background:#1e293b;color:#fde047;border:1px solid rgba(250,204,21,0.45);border-radius:6px;padding:5px 10px;font-size:0.8rem;cursor:pointer;white-space:nowrap;">📋 复制战报</button>`;
      parent.appendChild(tools);
    }
  }
  return document.getElementById('asof-date');
}

function shiftAsofDate(deltaDays) {
  const el = document.getElementById('asof-date');
  if (!el) return;
  let base = el.value ? new Date(el.value + 'T00:00:00') : new Date();
  const step = deltaDays >= 0 ? 1 : -1;
  base.setDate(base.getDate() + step);
  while (base.getDay() === 0 || base.getDay() === 6) {
    base.setDate(base.getDate() + step);
  }
  const y = base.getFullYear();
  const m = String(base.getMonth() + 1).padStart(2, '0');
  const d = String(base.getDate()).padStart(2, '0');
  el.value = `${y}-${m}-${d}`;
  startAnalysis();
}

function copyBattleReport() {
  const btn = document.getElementById('copy-report-btn');
  const metaEl = document.getElementById('meta-text');
  if (!metaEl || !metaEl.innerText.trim()) {
    alert('请先研判一只股票后再复制战报');
    return;
  }
  // 第1行：股票名 + 现价 + 涨幅
  const metaSpans = Array.from(metaEl.querySelectorAll('span')).map(s => s.innerText.trim()).filter(Boolean);
  const line1 = metaSpans.slice(0, 3).join('  ');

  // 第2行：支撑 / 压力 + MA5 / MA10 / MA20
  const pctRaw = (document.getElementById('pct-ruler')?.innerText || '').replace(/\n+/g, ' ');
  const supM = pctRaw.match(/下方支撑\s*[\d.]+元/);
  const resM = pctRaw.match(/上方压力\s*[\d.]+元/);
  const ma5M = pctRaw.match(/MA5(?::[\d.]+)?/);
  const ma10M = pctRaw.match(/MA10(?::[\d.]+)?/);
  const ma20M = pctRaw.match(/MA20(?::[\d.]+)?/);
  const srPart = [supM ? supM[0].replace('下方支撑', '支撑') : '', resM ? resM[0].replace('上方压力', '压力') : ''].filter(Boolean).join(' / ');
  const maPart = [ma5M ? ma5M[0] : '', ma10M ? ma10M[0] : '', ma20M ? ma20M[0] : ''].filter(Boolean).join(' / ');
  const line2 = [srPart, maPart].filter(Boolean).join(' ｜ ');

  // 第3行：一句话箱体/状态
  const coreEl = document.getElementById('core-ruler');
  const coreItems = coreEl ? Array.from(coreEl.children).map(el => el.innerText.replace(/\n+/g, ' ').trim()).filter(Boolean) : [];
  const boxTag = coreItems.find(t => /(箱体|破|上沿|蓄势)/.test(t) && !/^(短|中|长|超长)\(/.test(t)) || '';
  const vpTag = coreItems.find(t => t.startsWith('量价:')) || '';
  const nxTag = coreItems.find(t => t.includes('牛熊线')) || '';
  const scoreTag = coreItems.find(t => t.includes('净证据分')) || '';
  const line3Parts = [boxTag, nxTag, scoreTag, vpTag].filter(Boolean);
  const line3 = line3Parts.length ? `状态：${line3Parts.join(' ｜ ')}` : '';

  const report = [line1, line2, line3].filter(Boolean).join('\n');
  const done = () => {
    if (btn) {
      const old = btn.innerText;
      btn.innerText = '✅ 已复制';
      setTimeout(() => { btn.innerText = old; }, 1500);
    }
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(report).then(done).catch(() => {
      const ta = document.createElement('textarea');
      ta.value = report;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      done();
    });
  } else {
    const ta = document.createElement('textarea');
    ta.value = report;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
    done();
  }
}

document.addEventListener('DOMContentLoaded', () => {
  ensureAsofInput();
  const el = document.getElementById('code');
  if (el) {
    el.setAttribute('autocomplete', 'off');
    const saved = (localStorage.getItem('wyckoff_code') || '').trim();
    if (saved) el.value = saved;
    el.addEventListener('input', () => {
      const v = el.value.trim();
      if (v) localStorage.setItem('wyckoff_code', v);
    });
  }
});

window.onload = () => {
  getEffectiveCode();
  setTimeout(getEffectiveCode, 300);
  const lastSym = localStorage.getItem('wyckoff_last_symbol');
  const symEl = document.getElementById('symbol');
  if (lastSym && symEl) symEl.value = lastSym;
  renderHist();
  renderSnapshotSelect();
  loadZTRank(1);
  startRankCountdownTicker();
};

function fetchEastmoneyFundFlowJSONP(tsCode) {
  return new Promise(async (resolve) => {
    const parts = tsCode.split('.');
    if (parts.length !== 2) return resolve({ ok: false, error: '代码格式异常' });
    const [code, suffix] = parts;
    const market = suffix === 'SH' ? 1 : 0;
    const secid = (market === 1 ? '1.' : '0.') + code;

    const rtPromise = fetchStockTodaySuperFlow(code, market);
    const histUrl = `https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get?lmt=25&klt=101&fields1=f1,f2,f3,f7&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61&secid=${secid}`;
    const histPromise = (async () => {
      for (let attempt = 0; attempt < 2; attempt++) {
        const r = await jsonpRequest(histUrl, 'cb', 7000);
        if (r && r.data && r.data.klines && r.data.klines.length) return r;
        if (attempt === 0) await new Promise(ok => setTimeout(ok, 400));
      }
      return null;
    })();

    const [rt, res] = await Promise.all([rtPromise, histPromise]);
    const klines = res && res.data && res.data.klines;

    if (!rt && (!klines || !klines.length)) {
      return resolve({ ok: false, error: '东方财富返回空数据' });
    }

    let date = new Date().toISOString().slice(0, 10);
    let d1 = 0, d5 = 0, d10 = 0, d20 = 0, mainD1 = 0, bigD1 = 0, pct = 0;

    if (klines && klines.length) {
      const rows = klines.slice(-20).map(line => {
        const p = line.split(',');
        return {
          date: p[0],
          mainYi: (parseFloat(p[1]) || 0) / 1e8,
          bigYi: (parseFloat(p[4]) || 0) / 1e8,
          superYi: (parseFloat(p[5]) || 0) / 1e8,
          superPct: parseFloat(p[10]) || 0
        };
      });
      const latest = rows[rows.length - 1];
      date = latest.date;
      d1 = latest.superYi;
      mainD1 = latest.mainYi;
      bigD1 = latest.bigYi;
      pct = latest.superPct;
      const sumSuper = (n) => rows.slice(-n).reduce((a, b) => a + b.superYi, 0);
      d5 = sumSuper(5);
      d10 = sumSuper(10);
      d20 = sumSuper(20);
    }

    if (rt) {
      if (rt.tradeDate) date = rt.tradeDate;
      d1 = rt.superYi;
      pct = rt.superPct;
      mainD1 = rt.mainYi;
      bigD1 = rt.bigYi;
    }

    resolve({ ok: true, date, d1, d5, d10, d20, mainD1, bigD1, pct });
  });
}

async function loadEastmoneyFFCard(tsCode, freq) {
  const card = document.getElementById('em-ff-card');
  if (!card) return;
  if (freq !== 'd') {
    currentEmFFSummary = '';
    card.innerHTML = `<div class="py-quant-title" style="color:#94a3b8;">💰 超大单资金流向（仅日线支持）</div><div style="font-size:0.78rem;color:#94a3b8;">当前为分钟周期，请切换日线查看超大单净流入。</div>`;
    return;
  }
  const ff = await fetchEastmoneyFundFlowJSONP(tsCode);
  if (currentSymbol !== tsCode) return;
  if (!ff.ok) {
    currentEmFFSummary = '';
    card.style.borderColor = '#64748b';
    card.innerHTML = `<div class="py-quant-title" style="color:#94a3b8;">💰 超大单资金流向（前端直连未获取到）</div><div style="font-size:0.78rem;color:#fca5a5;">原因：${ff.error}（可刷新或检查当前网络）</div>`;
    return;
  }
  const fmt = (v) => {
    const sign = v > 0 ? '+' : (v < 0 ? '-' : '');
    const absYi = Math.abs(v);
    if (absYi >= 1) return `${sign}${absYi.toFixed(2)}亿`;
    return `${sign}${(absYi * 1e4).toFixed(2)}万`;
  };
  const col = (v) => v > 0 ? '#f87171' : (v < 0 ? '#34d399' : '#cbd5e1');
  currentEmFFSummary = `超大单当日${fmt(ff.d1)}(占比${ff.pct.toFixed(2)}%), 5日${fmt(ff.d5)}, 10日${fmt(ff.d10)}, 20日${fmt(ff.d20)}`;
  card.style.borderColor = '#0ea5e9';
  card.innerHTML = `
    <div class="py-quant-title" style="color:#38bdf8;">💰 超大单净流入（浏览器直连东方财富 · 截止 ${ff.date} · 主力 ${fmt(ff.mainD1)} / 大单 ${fmt(ff.bigD1)}）</div>
    <div class="ff-grid">
      <div class="ff-box"><div class="ff-lbl">当日超大单 (${ff.pct >= 0 ? '+' : ''}${ff.pct.toFixed(2)}%)</div><b style="color:${col(ff.d1)};">${fmt(ff.d1)}</b></div>
      <div class="ff-box"><div class="ff-lbl">近 5 日累计</div><b style="color:${col(ff.d5)};">${fmt(ff.d5)}</b></div>
      <div class="ff-box"><div class="ff-lbl">近 10 日累计</div><b style="color:${col(ff.d10)};">${fmt(ff.d10)}</b></div>
      <div class="ff-box"><div class="ff-lbl">近 20 日累计</div><b style="color:${col(ff.d20)};">${fmt(ff.d20)}</b></div>
    </div>
  `;
}

function normKeyLocal(sym) {
  const code = sym.trim().toUpperCase().split('.')[0];
  if (code.startsWith('60') || code.startsWith('68')) return code + '.SH';
  if (code.startsWith('00') || code.startsWith('30')) return code + '.SZ';
  if (code.startsWith('8') || code.startsWith('4') || code.startsWith('92')) return code + '.BJ';
  return code;
}

async function fetchEastmoneyKlinesJSONP(tsCode, lmt = 800) {
  const parts = tsCode.split('.');
  if (parts.length !== 2) return null;
  const [code, suffix] = parts;
  const secid = (suffix === 'SH' ? '1.' : '0.') + code;
  const url = `https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=${secid}&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61&klt=101&fqt=1&end=20500101&lmt=${lmt}`;
  const res = await jsonpRequest(url, 'cb', 4500);
  const data = res && res.data;
  const klines = data && data.klines;
  if (!klines || !klines.length) return null;
  const rows = [];
  for (const line of klines) {
    const p = line.split(',');
    if (p.length < 9) continue;
    const vol = (parseFloat(p[5]) || 0) * 100.0;
    if (vol <= 0) continue;
    rows.push({
      trade_date: p[0].replace(/-/g, ''),
      open: parseFloat(p[1]) || 0,
      close: parseFloat(p[2]) || 0,
      high: parseFloat(p[3]) || 0,
      low: parseFloat(p[4]) || 0,
      vol,
      amount: parseFloat(p[6]) || 0,
      pct_chg: parseFloat(p[8]) || 0
    });
  }
  return rows.length >= 30 ? { name: data.name || '', klines: rows } : null;
}

async function startAnalysis() {
  const symbol = document.getElementById('symbol').value.trim();
  const [freq, daysStr] = document.getElementById('timeframe').value.split(':');
  const days = parseInt(daysStr);
  const mode = document.getElementById('mode').value;
  const anchorEl = document.getElementById('anchor');
  const questionEl = document.getElementById('question');
  const asofEl = ensureAsofInput();
  const anchor = anchorEl ? anchorEl.value.trim() : '';
  const question = questionEl ? questionEl.value.trim() : '';
  const asof_date = asofEl ? asofEl.value.trim() : '';
  currentAsofDate = asof_date;
  const code = getEffectiveCode();
  if (!symbol) return alert('请输入股票代码');

  const memory_summary = getStockMemorySummary(normKeyLocal(symbol));
  const btn = document.getElementById('btn');
  btn.disabled = true; btn.innerText = '计算中...';
  setChat(false);
  currentEmFFSummary = '';
  document.getElementById('deg-banner').style.display = 'none';
  document.getElementById('evidence-area').innerHTML = ''; const ef = document.getElementById('ev-fold'); if (ef) { ef.style.display = 'none'; ef.open = false; }
  const cs = document.getElementById('confluence-stage'); if (cs) cs.style.display = 'none';
  document.getElementById('chat-stream').innerHTML = '';
  startProgress('1/3 正在拉取前复权行情、检验龙头基因与回溯...', 15);

  try {
    let client_klines = null, client_name = '', client_source = '';
    if (freq === 'd') {
      updateProgress(15, '1/3 正在本地直连东方财富拉取前复权K线...');
      const emK = await fetchEastmoneyKlinesJSONP(normKeyLocal(symbol), 800);
      if (emK) {
        client_klines = emK.klines;
        client_name = emK.name;
        client_source = '前端东财直连';
      }
    }

    updateProgress(35, '1/3 正在计算指标、检验龙头基因与回溯...');
    const resp = await fetch('/api/analyze_stream', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        symbol, days, freq, mode, anchor, asof_date, question, code, memory_summary,
        client_klines, client_name, client_source
      })
    });
    if (!resp.ok) throw new Error((await resp.json()).detail || '请求失败');

    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buf = '', meta = null, txt = '', llmEl = null;

    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      const parts = buf.split('\n\n');
      buf = parts.pop() || '';
      for (const blk of parts) {
        if (!blk.trim().startsWith('data:')) continue;
        const p = JSON.parse(blk.trim().slice(5));
        if (p.type === 'meta') {
          // 直接用前端已拉取的 client_klines 按 latest_date 精确计算 MA5/MA10/MA20，供顶部胶囊亮灯使用
          if (client_klines && client_klines.length) {
            const targetDt = String(p.latest_date || '').replace(/-/g, '').slice(0, 8);
            const sliced = targetDt ? client_klines.filter(k => String(k.trade_date || '').replace(/-/g, '').slice(0, 8) <= targetDt) : client_klines;
            const calcMA = (arr, n) => {
              if (!arr || arr.length < n) return null;
              const seg = arr.slice(-n);
              return seg.reduce((s, x) => s + (Number(x.close) || 0), 0) / n;
            };
            p.ma5 = calcMA(sliced, 5);
            p.ma10 = calcMA(sliced, 10);
            p.ma20 = calcMA(sliced, 20);
          }
          meta = p; currentSymbol = p.symbol; currentFreq = p.freq; currentMode = p.mode; currentDays = days; currentAnchor = anchor;
          const pureCode = String(p.symbol || '').split('.')[0];
          if (pureCode) {
            localStorage.setItem('wyckoff_last_symbol', pureCode);
            const symEl = document.getElementById('symbol');
            if (symEl) symEl.value = pureCode;
          }
          document.getElementById('status-wrap').style.display = 'block';
          const pctVal = (p.latest_pct !== null && p.latest_pct !== undefined && !Number.isNaN(Number(p.latest_pct)))
            ? Number(p.latest_pct) : null;
          const pctCls = pctVal > 0 ? 'm-pct-up' : (pctVal < 0 ? 'm-pct-down' : 'm-pct-flat');
          const pctHtml = pctVal !== null
            ? `<span class="${pctCls}">${pctVal > 0 ? '+' : ''}${pctVal.toFixed(2)}%</span>`
            : '';

          const pctColor = pctVal > 0 ? '#f87171' : (pctVal < 0 ? '#34d399' : '#cbd5e1');
          const pctBg = pctVal > 0 ? 'rgba(239,68,68,0.18)' : (pctVal < 0 ? 'rgba(16,185,129,0.18)' : 'rgba(148,163,184,0.14)');
          const pctBorder = pctVal > 0 ? 'rgba(248,113,113,0.5)' : (pctVal < 0 ? 'rgba(52,211,153,0.5)' : 'rgba(148,163,184,0.35)');
          const pctStyled = pctVal !== null
            ? `<span style="font-size:1.18rem;font-weight:800;color:${pctColor};background:${pctBg};border:1px solid ${pctBorder};padding:2px 12px;border-radius:6px;">${pctVal > 0 ? '+' : ''}${pctVal.toFixed(2)}%</span>`
            : '';
          document.getElementById('meta-text').innerHTML =
            `<span style="font-size:1.75rem;line-height:1.15;font-weight:800;color:#f8fafc;letter-spacing:0.6px;margin-right:4px;">${p.display_title}</span>` +
            `<span style="font-size:1.28rem;font-weight:800;color:#fde047;background:rgba(234,179,8,0.12);border:1px solid rgba(250,204,21,0.4);padding:2px 12px;border-radius:6px;">${Number(p.latest_close).toFixed(2)}元</span>` +
            pctStyled +
            renderZtZbPills(p.zt_zb_summary) +
            `<div class="m-dim" style="width:100%;flex-basis:100%;margin-top:4px;font-size:0.78rem;color:#94a3b8;letter-spacing:0.2px;">${p.mode_label} · ${p.latest_date} · ${p.data_source} · ${p.data_elapsed_sec}s</div>`;
          const degEl = document.getElementById('deg-banner');
          if (p.degraded_banner) { degEl.innerText = p.degraded_banner; degEl.style.display = 'block'; }
          else { degEl.style.display = 'none'; }
          renderPctRulerStyled(p.pct_banner, p);
          renderCoreRuler(p.core_banner || '');
          document.getElementById('evidence-area').innerHTML = p.quant_tables_html || '';
          const ef = document.getElementById('ev-fold'); if (ef) ef.style.display = p.quant_tables_html ? 'block' : 'none';
          renderConfluenceStage(p);
          saveHist(p.symbol, p.display_title, freq + ':' + days, anchor, mode);
          renderMemoryBar(p.symbol);
          updateProgress(60, '2/3 指标与回溯已就绪，正在流式推演 & 直连东财资金...');
          loadEastmoneyFFCard(p.symbol, p.freq);
          llmEl = null;
        } else if (p.type === 'delta') {
          txt += p.content || '';
        } else if (p.type === 'done') {
          if (meta) saveStockMemory(meta.symbol, meta.latest_date, meta.latest_close, meta.net_score, meta.bias_short, meta.inval_price, meta.tier, meta.degraded);
          if (meta) saveSnapshot(meta, p.analysis || txt);
          updateProgress(100, `✅ 完成，总耗时 ${p.elapsed_sec}s`);
          setTimeout(() => stopProgress(true), 800);
          chatHistory = [{role:'user', content:meta.init_prompt}, {role:'assistant', content:p.analysis || txt}];
          setChat(true);
        } else if (p.type === 'error') {
          throw new Error(p.detail);
        }
      }
    }
  } catch (e) {
    stopProgress(true);
    document.getElementById('chat-stream').innerHTML = `<div class="llm-panel" style="border-color:#ef4444;color:#fca5a5;">出错：${e.message}</div>`;
  } finally {
    btn.disabled = false; btn.innerText = '开始研判';
  }
}

async function sendFollowup() {
  const inp = document.getElementById('followup-input');
  const text = inp.value.trim();
  if (!text || !currentSymbol) return;
  inp.value = ''; setChat(false);
  const s = document.getElementById('chat-stream');
  s.innerHTML += `<div class="msg-user">🧑‍💻 ${md2html(text)}</div>`;
  chatHistory.push({role:'user', content:text});
  try {
    const resp = await fetch('/api/chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({
        symbol: currentSymbol, days: currentDays, freq: currentFreq, mode: currentMode,
        anchor: currentAnchor, asof_date: currentAsofDate, code: getEffectiveCode(),
        em_ff_summary: currentEmFFSummary,
        messages: chatHistory
      })
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.detail || '追问失败');
    chatHistory.push({role:'assistant', content:d.reply});
    s.innerHTML += `<div class="llm-panel"><div class="llm-title"><span>🤖 追问回复 (${d.elapsed_sec}s)</span></div><div class="msg-body">${md2html(d.reply)}</div></div>`;
    window.scrollTo({top: document.body.scrollHeight, behavior: 'smooth'});
  } catch (e) {
    chatHistory.pop();
    s.innerHTML += `<div class="llm-panel" style="color:#fca5a5;">追问失败：${e.message}</div>`;
  } finally {
    setChat(true);
  }
}

let currentAppView = 'single';

function switchAppView(view) {
  currentAppView = view === 'compare' ? 'compare' : 'single';
  const isCmp = currentAppView === 'compare';
  document.getElementById('tab-single').classList.toggle('active', !isCmp);
  document.getElementById('tab-compare').classList.toggle('active', isCmp);
  document.getElementById('single-controls').style.display = isCmp ? 'none' : '';
  document.getElementById('compare-controls').style.display = isCmp ? '' : 'none';
  document.getElementById('status-wrap').style.display = isCmp ? 'none' : '';
  document.getElementById('confluence-stage').style.display = isCmp ? 'none' : (document.getElementById('conf-wyckoff-body').dataset.hasData ? 'block' : 'none');
  document.getElementById('chat-stream').style.display = isCmp ? 'none' : '';
  document.getElementById('ev-fold').style.display = isCmp ? 'none' : (document.getElementById('evidence-area').innerHTML ? 'block' : 'none');
  document.getElementById('chat-bar').style.display = isCmp ? 'none' : '';
  document.getElementById('compare-stage').style.display = isCmp ? 'flex' : 'none';
}

function jumpToDeepAnalyze(sym) {
  document.getElementById('symbol').value = sym;
  switchAppView('single');
  startAnalysis();
}

async function startCompare() {
  const syms = [
    document.getElementById('cmp-sym-1').value.trim(),
    document.getElementById('cmp-sym-2').value.trim(),
    document.getElementById('cmp-sym-3').value.trim(),
  ].filter(Boolean);
  if (syms.length < 2) {
    alert('请至少填写 2 只股票代码进行对比');
    return;
  }
  const tf = (document.getElementById('timeframe').value || 'd:120').split(':');
  const freq = tf[0] || 'd';
  const days = Number(tf[1] || 120);
  const mode = (document.getElementById('mode') && document.getElementById('mode').value) || 'emotion';
  const code = getEffectiveCode();

  const btn = document.getElementById('cmp-btn');
  const banner = document.getElementById('cmp-winner-banner');
  const grid = document.getElementById('cmp-cards-grid');
  const tbl = document.getElementById('cmp-table-wrap');
  btn.disabled = true;
  btn.innerText = '对比计算中...';
  banner.innerHTML = `<div class="cmp-winner-title">⏳ 正在并发拉取 ${syms.join(' / ')} 行情与量化结构...</div>`;
  grid.innerHTML = '';
  tbl.innerHTML = '';
  document.getElementById('compare-stage').style.display = 'flex';

  try {
    const resp = await fetch('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbols: syms, days, freq, mode, code })
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.detail || '对比失败');
    renderCompareResult(d);
  } catch (e) {
    banner.innerHTML = `<div class="cmp-winner-title" style="color:#fca5a5;">❌ 对比失败：${e.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.innerText = '开始3只对比';
  }
}

function renderCompareResult(d) {
  const w = d.winner;
  const items = d.items || [];
  document.getElementById('cmp-winner-banner').innerHTML = `
    <div class="cmp-winner-title">
      <span>🏆 综合最优：${w.display_title}</span>
      <span class="cmp-winner-badge">对比总分 ${w.compare_score} · 领先第2名 +${w.diff_from_second} · ${d.elapsed_sec}s</span>
    </div>
    <div class="cmp-winner-reason">优选依据：${w.reason}</div>
  `;

  document.getElementById('cmp-cards-grid').innerHTML = items.map(it => {
    const pctNum = Number(it.latest_pct || 0);
    const pctColor = pctNum > 0 ? '#f87171' : (pctNum < 0 ? '#34d399' : '#94a3b8');
    return `
      <div class="cmp-card ${it.is_winner ? 'winner' : ''}">
        <div class="cmp-card-head">
          <div>
            <div style="font-size:0.86rem;font-weight:700;color:#f8fafc;">${it.display_title}</div>
            <div class="cmp-price">${it.latest_close ?? '-'} <span style="font-size:0.74rem;color:${pctColor};">${pctNum >= 0 ? '+' : ''}${it.latest_pct ?? 0}%</span></div>
          </div>
          <span class="cmp-rank ${it.is_winner ? 'top' : ''}">${it.is_winner ? '🥇 #1 最优' : '#' + it.rank}</span>
        </div>
        <div class="cmp-kv"><span>对比总分</span><span style="font-weight:700;color:${it.is_winner ? '#34d399' : '#e2e8f0'};">${it.compare_score}</span></div>
        <div class="cmp-kv"><span>净证据分</span><span>${it.net_score >= 0 ? '+' : ''}${it.net_score} (惩罚-${it.penalty})</span></div>
        <div class="cmp-kv"><span>龙头层级</span><span>${it.tier || '-'}${it.degraded ? ' 🛑降级' : ''}</span></div>
        <div class="cmp-kv"><span>倾向/盈亏</span><span>${it.bias_short || '-'}</span></div>
        <div class="cmp-kv"><span>四期箱体</span><span>${it.box_tag || '-'}</span></div>
        <div class="cmp-kv"><span>威科夫共振</span><span>${it.confluence_tag || '-'}</span></div>
        <div class="cmp-kv"><span>失效止损</span><span>${it.invalidation || '-'}</span></div>
        <button class="cmp-deep-btn" onclick="jumpToDeepAnalyze('${it.symbol}')">🔍 深度研判此股</button>
      </div>
    `;
  }).join('');

  const heads = items.map(it => `<th>${it.is_winner ? '🏆 ' : ''}${it.symbol}</th>`).join('');
  const row = (label, fn) => `<tr><td style="color:#94a3b8;">${label}</td>${items.map(it => `<td class="${it.is_winner ? 'best' : ''}">${fn(it)}</td>`).join('')}</tr>`;
  document.getElementById('cmp-table-wrap').innerHTML = `
    <table class="cmp-table">
      <thead><tr><th>对比维度</th>${heads}</tr></thead>
      <tbody>
        ${row('对比总分', it => it.compare_score)}
        ${row('净证据分', it => (it.net_score >= 0 ? '+' : '') + it.net_score)}
        ${row('龙头身份', it => it.tier || '-')}
        ${row('盈亏比', it => it.rr_label || '-')}
        ${row('60日胜率', it => it.winrate_summary || '-')}
        ${row('相对强度', it => it.rs_summary || '-')}
        ${row('四期箱体', it => it.box_tag || '-')}
        ${row('冲突项数', it => it.conflicts_count)}
      </tbody>
    </table>
  `;
}
