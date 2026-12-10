const $ = (id) => document.getElementById(id);

const els = {
  recordPage: $('recordPage'),
  analyzingPage: $('analyzingPage'),
  resultPage: $('resultPage'),
  historyPage: $('historyPage'),
  calibrationPage: $('calibrationPage'),
  cameraStream: $('cameraStream'),
  cameraOverlay: $('cameraOverlay'),
  cameraStatus: $('cameraStatus'),
  serviceStatus: $('serviceStatus'),
  analysisStatus: $('analysisStatus'),
  recordHint: $('recordHint'),
  recordTimer: $('recordTimer'),
  recordBadge: $('recordBadge'),
  countdownOverlay: $('countdownOverlay'),
  countdownNumber: $('countdownNumber'),
  countdownTip: $('countdownTip'),
  startBtn: $('startBtn'),
  stopBtn: $('stopBtn'),
  systemMessage: $('systemMessage'),
  restartServiceBtn: $('restartServiceBtn'),
  refreshBtn: $('refreshBtn'),
  shutdownSystemBtn: $('shutdownSystemBtn'),
  viewLatestBtn: $('viewLatestBtn'),
  clearHistoryHomeBtn: $('clearHistoryHomeBtn'),
  openHistoryBtn: $('openHistoryBtn'),
  openCalibrationBtn: $('openCalibrationBtn'),
  openHistoryFromResultBtn: $('openHistoryFromResultBtn'),
  historyBackBtn: $('historyBackBtn'),
  historyRefreshBtn: $('historyRefreshBtn'),
  historyClearBtn: $('historyClearBtn'),
  fullHistorySummary: $('fullHistorySummary'),
  fullHistoryList: $('fullHistoryList'),
  backDuringAnalyzeBtn: $('backDuringAnalyzeBtn'),
  newTestBtn: $('newTestBtn'),
  backHomeBtn: $('backHomeBtn'),
  deleteCurrentBtn: $('deleteCurrentBtn'),
  clearHistoryBtn: $('clearHistoryBtn'),
  resultName: $('resultName'),
  scoreText: $('scoreText'),
  resultWarning: $('resultWarning'),
  reportText: $('reportText'),
  keyframesGrid: $('keyframesGrid'),
  videoCard: $('videoCard'),
  resultVideo: $('resultVideo'),
  historySummary: $('historySummary'),
  historyList: $('historyList'),
  stepReady: $('stepReady'),
  stepRecord: $('stepRecord'),
  stepAnalyze: $('stepAnalyze'),
  stepResult: $('stepResult'),
  analyzingText: $('analyzingText'),
  calibrationBackBtn: $('calibrationBackBtn'),
  captureCalibrationBtn: $('captureCalibrationBtn'),
  loadCalibrationBtn: $('loadCalibrationBtn'),
  returnCalibrationLiveBtn: $('returnCalibrationLiveBtn'),
  undoCalibrationPointBtn: $('undoCalibrationPointBtn'),
  clearCalibrationPointsBtn: $('clearCalibrationPointsBtn'),
  saveCalibrationBtn: $('saveCalibrationBtn'),
  confirmModal: $('confirmModal'),
  confirmTitle: $('confirmTitle'),
  confirmMessage: $('confirmMessage'),
  confirmCancelBtn: $('confirmCancelBtn'),
  confirmOkBtn: $('confirmOkBtn'),
  knownDistanceInput: $('knownDistanceInput'),
  calibrationImageBox: $('calibrationImageBox'),
  calibrationLiveStream: $('calibrationLiveStream'),
  calibrationLiveBadge: $('calibrationLiveBadge'),
  calibrationImage: $('calibrationImage'),
  calibrationCanvas: $('calibrationCanvas'),
  calibrationPlaceholder: $('calibrationPlaceholder'),
  calibrationMessage: $('calibrationMessage'),
  calibrationPointsList: $('calibrationPointsList'),
  calibrationCheckCard: $('calibrationCheckCard'),
  calibrationSelfCheckStatus: $('calibrationSelfCheckStatus'),
  calibrationSelfCheckIssues: $('calibrationSelfCheckIssues'),
  calibrationCheckImage: $('calibrationCheckImage'),
  apriltagDetectBtn: $('apriltagDetectBtn'),
  apriltagSaveBtn: $('apriltagSaveBtn'),
  apriltagStatus: $('apriltagStatus'),
  calibrationPreviewModal: $('calibrationPreviewModal'),
  calibrationPreviewImage: $('calibrationPreviewImage'),
  calibrationPreviewCloseBtn: $('calibrationPreviewCloseBtn')
};

let phase = 'ready';
let recordStartedAt = 0;
let pollTimer = null;
let timerTick = null;
let recordAutoStopping = false;
let lastResultSignature = '';
let analysisStartedAtClient = 0;
let resultSignatureBeforeAnalyze = '';
let analyzingPollCount = 0;
let activeAnalysisVideoName = '';

// v21：已取消录制前倒计时，点击后立即开始录制。
let countdownTimer = null;
let countdownRemaining = 0;
let countdownRunning = false;

// v13：只在“本轮停止录制后”才允许自动从分析页跳到结果页。
// 否则点“下一次测试”回到摄像头页后，旧的 latest_result.json 会被误认为新结果，导致马上跳回旧报告。
let activeAnalysisSession = false;

// v19：结果管理。记录当前页面展示的结果；录制页可直接打开完整历史记录。
let currentResultName = '';
let currentResultPath = '';

// v15：摄像头流保护。
// MJPEG 是长连接，浏览器偶尔触发 error 不一定代表摄像头坏了。
// v14 自动重连过于激进，会反复刷新画面；v15 改为：默认保持同一条流，只在用户点击遮罩或 src 为空时重连。
let cameraReconnectCount = 0;
let cameraLastStartMs = 0;
let cameraStreamStarted = false;
let cameraErrorCount = 0;

// v23：Web 手动标定状态。
const CALIB_POINT_LABELS = [
  '垫子有效区域左上角',
  '垫子有效区域右上角',
  '垫子有效区域右下角',
  '垫子有效区域左下角',
  '0cm 起跳线一端',
  '0cm 起跳线另一端',
  '270cm 终点线一端',
  '270cm 终点线另一端'
];
let calibrationPoints = [];
let calibrationFrameLoaded = false;
let calibrationLiveStarted = false;
let calibrationLiveReconnectCount = 0;
let calibrationViewMode = 'live';
let calibrationBusy = false;

function setPill(el, text, type = 'muted') {
  el.textContent = text;
  el.className = `pill pill-${type}`;
}

async function requestJson(url, options = {}) {
  const res = await fetch(url, {
    cache: 'no-store',
    ...options,
    headers: {
      'Accept': 'application/json',
      ...(options.headers || {})
    }
  });
  const text = await res.text();
  let data = {};
  try { data = text ? JSON.parse(text) : {}; } catch (_) { data = { ok: false, message: text }; }
  if (!res.ok) throw new Error(data.detail || data.message || `请求失败：${res.status}`);
  return data;
}

function showPage(name) {
  [els.recordPage, els.analyzingPage, els.resultPage, els.historyPage, els.calibrationPage].forEach(el => {
    if (el) el.classList.remove('page-active');
  });
  if (name === 'record' && els.recordPage) els.recordPage.classList.add('page-active');
  if (name === 'analyzing' && els.analyzingPage) els.analyzingPage.classList.add('page-active');
  if (name === 'result' && els.resultPage) els.resultPage.classList.add('page-active');
  if (name === 'history' && els.historyPage) els.historyPage.classList.add('page-active');
  if (name === 'calibration' && els.calibrationPage) els.calibrationPage.classList.add('page-active');
}

function setPhase(next) {
  phase = next;
  [els.stepReady, els.stepRecord, els.stepAnalyze, els.stepResult].forEach(el => el.classList.remove('step-active'));

  if (next === 'ready') {
    showPage('record');
    els.stepReady.classList.add('step-active');
    els.recordHint.textContent = '站到起跳线附近，准备好后点击“开始录制”。';
    els.startBtn.disabled = false;
    els.startBtn.textContent = '开始录制';
    els.stopBtn.disabled = true;
    els.stopBtn.textContent = '停止并分析';
    els.recordBadge.classList.add('hidden');
    hideCountdown();
    ensureCameraStream();
  }

  if (next === 'countdown') {
    showPage('record');
    els.stepRecord.classList.add('step-active');
    els.recordHint.textContent = '倒计时结束后会自动开始录制，请保持准备姿势。';
    els.startBtn.disabled = true;
    els.startBtn.textContent = '准备中';
    els.stopBtn.disabled = false;
    els.stopBtn.textContent = '取消倒计时';
    els.recordBadge.classList.add('hidden');
    ensureCameraStream();
  }

  if (next === 'recording') {
    showPage('record');
    els.stepRecord.classList.add('step-active');
    els.recordHint.textContent = '正在录制，请完成一次完整立定跳远动作。动作结束后点击“停止并分析”。';
    els.startBtn.disabled = true;
    els.startBtn.textContent = '录制中';
    els.stopBtn.disabled = false;
    els.stopBtn.textContent = '停止并分析';
    els.recordBadge.classList.remove('hidden');
    hideCountdown();
  }

  if (next === 'analyzing') {
    showPage('analyzing');
    els.stepAnalyze.classList.add('step-active');
    els.startBtn.disabled = true;
    els.stopBtn.disabled = true;
    els.stopBtn.textContent = '停止并分析';
    els.recordBadge.classList.add('hidden');
    hideCountdown();
  }

  if (next === 'result') {
    showPage('result');
    els.stepResult.classList.add('step-active');
    els.startBtn.disabled = false;
    els.stopBtn.disabled = true;
    els.stopBtn.textContent = '停止并分析';
    els.recordBadge.classList.add('hidden');
    hideCountdown();
  }
}

function formatSeconds(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const m = String(Math.floor(sec / 60)).padStart(2, '0');
  const s = String(sec % 60).padStart(2, '0');
  return `${m}:${s}`;
}

function startTimer() {
  recordStartedAt = Date.now();
  recordAutoStopping = false;
  clearInterval(timerTick);
  timerTick = setInterval(() => {
    if (phase === 'recording') {
      const elapsed = (Date.now() - recordStartedAt) / 1000;
      els.recordTimer.textContent = formatSeconds(elapsed);
      if (elapsed >= 20 && !recordAutoStopping) {
        recordAutoStopping = true;
        els.recordHint.textContent = '录制已达到 20 秒上限，正在自动停止。';
        stopRecord();
        return;
      }
      if (elapsed >= 18 && !recordAutoStopping) {
        els.recordHint.textContent = '录制即将达到 20 秒上限，请尽快停止。';
        return;
      }
      if (elapsed >= 12) {
        els.recordHint.textContent = '录制时间已经较长。动作完成后请点击“停止并分析”，避免录入离场动作。';
      } else if (elapsed >= 4) {
        els.recordHint.textContent = '动作完成后点击“停止并分析”。尽量录到完整落地后再停止。';
      }
    }
  }, 250);
}

function resetTimer() {
  clearInterval(timerTick);
  recordAutoStopping = false;
  els.recordTimer.textContent = '00:00';
}

function resultSignature(result) {
  if (!result) return '';
  return `${result.updated_at_epoch || ''}|${result.path || ''}|${result.name || ''}|${result.report_path || ''}`;
}

function basenameFromPath(value) {
  return String(value || '').split(/[\\/]/).pop();
}

function resultMatchesActiveVideo(result) {
  if (!activeAnalysisVideoName) return true;
  const resultVideo = basenameFromPath(result && (result.recording_video_name || result.video_name || result.video_path));
  if (!resultVideo) return false;
  return resultVideo === activeAnalysisVideoName || resultVideo.endsWith(`_${activeAnalysisVideoName}`);
}

function isNewAnalysisResult(result) {
  if (!result) return false;
  if (!resultMatchesActiveVideo(result)) return false;
  const sig = resultSignature(result);
  if (!sig) return false;

  // 只要和点击“停止并分析”前的结果不同，就认为是本次新结果。
  if (resultSignatureBeforeAnalyze && sig !== resultSignatureBeforeAnalyze) return true;

  // 有些后端时间记录会略早/略晚，这里给 60 秒容差，避免永远卡在分析页。
  const updated = Number(result.updated_at_epoch || 0);
  if (analysisStartedAtClient && updated && updated >= analysisStartedAtClient - 60) return true;

  // 如果没有旧结果签名，也允许展示最近结果。
  if (!resultSignatureBeforeAnalyze && sig) return true;

  return false;
}

function isFinalResultReady(result) {
  if (!result) return false;
  const state = String(result.state || '').toLowerCase();
  const score = String(result.score || result.score_text || '').trim();
  const report = String(result.report_text || result.report || result.analysis_report || '').trim();
  const message = String(result.message || '').trim();

  const hasScore = !!score && score !== '--' && !/暂未|未测量|暂无/.test(score);
  const hasReport = !!report;

  // 关键修复：不要只因为视频已经能回放，就提前跳到结果页。
  // 必须至少等到成绩或报告文字生成，否则会出现“视频出来了，成绩要刷新才有”。
  if (hasScore || hasReport) return true;

  // 失败/无效也要有说明文字才展示。
  if ((state === 'failed' || state === 'invalid') && message) return true;

  return false;
}


function normalizeScore(score) {
  if (!score) return '--';
  return String(score).replace(/约\s*/, '约 ');
}

function renderReport(text) {
  const safe = (text || '').replace(/\\n/g, '\n').trim();
  els.reportText.innerHTML = '';
  if (!safe) {
    els.reportText.textContent = '暂无报告。如果刚分析完成，请点击“查看最近一次结果”或刷新历史记录；v26 会自动从结果目录兜底读取报告文件。';
    return;
  }
  const parts = safe.split(/\n{2,}|\r?\n/).map(s => s.trim()).filter(Boolean);
  for (const part of parts) {
    const p = document.createElement('p');
    p.textContent = part;
    els.reportText.appendChild(p);
  }
}

function renderImages(images) {
  els.keyframesGrid.innerHTML = '';
  const arr = Array.isArray(images) ? images : [];
  if (!arr.length) {
    els.keyframesGrid.innerHTML = '<p>暂无关键帧图片。</p>';
    return;
  }
  arr.slice(0, 5).forEach((img) => {
    const item = document.createElement('div');
    item.className = 'keyframe-item';
    const image = document.createElement('img');
    image.src = img.url || '';
    image.alt = img.name || '关键帧';
    const title = document.createElement('div');
    title.textContent = (img.name || '').replace(/\.jpg$|\.png$/i, '');
    item.appendChild(image);
    item.appendChild(title);
    els.keyframesGrid.appendChild(item);
  });
}

function renderVideo(result) {
  if (!els.videoCard || !els.resultVideo) return;
  const url = result.video_url || result.videoUrl || '';
  const name = result.video_name || result.videoName || '';
  if (!url) {
    try { els.resultVideo.pause(); } catch (_) {}
    els.resultVideo.removeAttribute('src');
    els.resultVideo.load();
    els.videoCard.classList.add('hidden');
    return;
  }
  els.videoCard.classList.remove('hidden');
  if (els.resultVideo.getAttribute('src') !== url) {
    els.resultVideo.src = url;
    els.resultVideo.title = name || '本次录制视频';
  }
}

function renderResult(result) {
  if (!result) return;
  if (!isFinalResultReady(result)) {
    if (phase === 'analyzing') {
      els.analyzingText.textContent = '视频已保存，正在等待成绩和动作分析报告生成，请稍候。';
    }
    return;
  }
  const state = String(result.state || '').toLowerCase();
  const score = result.score || result.score_text || '';

  currentResultName = result.name || '';
  currentResultPath = result.path || '';

  els.resultName.textContent = result.name || result.video_name || result.path || '最近一次测试';
  els.scoreText.textContent = normalizeScore(score);

  const invalidLike = state === 'invalid' || !score || /未得到|暂未|无效|无法/.test(String(score));
  if (invalidLike) {
    els.resultWarning.classList.remove('hidden');
    els.resultWarning.textContent = '本次测试没有得到有效成绩，但报告和结果目录已保留。建议检查机位、起跳线、垫子标定和录制是否包含完整落地过程，然后重新测试。';
  } else {
    els.resultWarning.classList.add('hidden');
    els.resultWarning.textContent = '';
  }

  renderVideo(result);
  renderReport(result.report_text || result.report || result.analysis_report || result.message || '');
  renderImages(result.images || []);
  lastResultSignature = resultSignature(result);
  activeAnalysisSession = false;
  activeAnalysisVideoName = '';
  setPhase('result');
  loadHistory();
}


function hideCountdown() {
  countdownRunning = false;
  clearInterval(countdownTimer);
  if (els.countdownOverlay) els.countdownOverlay.classList.add('hidden');
}

function updateCountdownUI() {
  if (!els.countdownOverlay) return;
  els.countdownOverlay.classList.remove('hidden');
  if (els.countdownNumber) els.countdownNumber.textContent = countdownRemaining > 0 ? String(countdownRemaining) : '开始';
  if (els.countdownTip) {
    els.countdownTip.textContent = countdownRemaining > 0
      ? '请站稳，倒计时结束后自动开始录制'
      : '开始录制，请完成一次完整动作';
  }
}

function cancelCountdown() {
  hideCountdown();
  els.systemMessage.textContent = '已取消倒计时，可以重新开始测试。';
  setPhase('ready');
}

function startRecordWithCountdown() {
  // v21：保留这个函数名仅为了兼容旧缓存；现在不再倒计时，直接开始录制。
  startRecord();
}

async function startRecord() {
  try {
    els.systemMessage.textContent = '正在开始录制...';
    const data = await requestJson('/api/record/start', { method: 'POST' });
    if (!data.ok) throw new Error(data.message || '开始录制失败');
    resetTimer();
    startTimer();
    setPhase('recording');
    els.systemMessage.textContent = data.message || '已开始录制。';
  } catch (err) {
    hideCountdown();
    els.systemMessage.textContent = err.message || String(err);
    setPhase('ready');
  }
}

async function stopRecord() {
  try {
    els.systemMessage.textContent = '正在停止录制并保存视频...';
    els.stopBtn.disabled = true;

    // v12：记录停止前的最近结果签名。后面即使 /api/analysis/status 仍显示 waiting，
    // 只要 latest_result.json 已更新，也能自动跳到结果页。
    try {
      const before = await loadLatestResult(false);
      resultSignatureBeforeAnalyze = resultSignature(before);
    } catch (_) {
      resultSignatureBeforeAnalyze = lastResultSignature || '';
    }

    const data = await requestJson('/api/record/stop', { method: 'POST' });
    if (!data.ok) throw new Error(data.message || '停止录制失败');
    resetTimer();
    analysisStartedAtClient = Date.now() / 1000;
    analyzingPollCount = 0;
    activeAnalysisSession = true;
    activeAnalysisVideoName = basenameFromPath(data.file || '');
    setPhase('analyzing');
    els.analyzingText.textContent = '视频已保存并进入后台分析队列。可以点击下方按钮继续录制；留在本页时，当前视频完成后会自动显示结果。';
    els.systemMessage.textContent = data.message || '正在自动分析。';
  } catch (err) {
    els.systemMessage.textContent = err.message || String(err);
    setPhase('ready');
  }
}

async function loadLatestResult(showWhenLoaded = true) {
  try {
    const data = await requestJson('/api/result/latest');
    if (data.ok && data.result) {
      if (showWhenLoaded) renderResult(data.result);
      return data.result;
    }
  } catch (err) {
    if (showWhenLoaded) els.systemMessage.textContent = err.message || String(err);
  }
  return null;
}

async function loadResultByName(name) {
  if (!name) return;
  try {
    const data = await requestJson(`/api/result/by-name?name=${encodeURIComponent(name)}`);
    if (data.ok && data.result) renderResult(data.result);
  } catch (err) {
    els.systemMessage.textContent = err.message || String(err);
  }
}

async function openHistoryPage() {
  activeAnalysisSession = false;
  phase = 'history';
  showPage('history');
  await loadHistory();
}

function showConfirmDialog(options = {}) {
  return new Promise((resolve) => {
    if (!els.confirmModal) {
      resolve(false);
      return;
    }

    const title = options.title || '确认操作';
    const message = options.message || '确定继续吗？';
    const okText = options.okText || '确认';
    const cancelText = options.cancelText || '取消';

    els.confirmTitle.textContent = title;
    els.confirmMessage.textContent = message;
    els.confirmOkBtn.textContent = okText;
    els.confirmCancelBtn.textContent = cancelText;
    els.confirmOkBtn.classList.toggle('danger-confirm-btn', !!options.danger);
    els.confirmModal.classList.remove('hidden');

    const close = (value) => {
      els.confirmModal.classList.add('hidden');
      els.confirmOkBtn.onclick = null;
      els.confirmCancelBtn.onclick = null;
      resolve(value);
    };

    els.confirmCancelBtn.onclick = () => close(false);
    els.confirmOkBtn.onclick = () => close(true);
    els.confirmModal.onclick = (e) => {
      if (e.target === els.confirmModal) close(false);
    };
  });
}

function clearCurrentResultView(message = '当前结果已删除。') {
  currentResultName = '';
  currentResultPath = '';
  resultSignatureBeforeAnalyze = '';
  lastResultSignature = '';
  activeAnalysisSession = false;

  if (els.resultName) els.resultName.textContent = message;
  if (els.scoreText) els.scoreText.textContent = '--';
  if (els.resultWarning) {
    els.resultWarning.classList.remove('hidden');
    els.resultWarning.textContent = message + ' 可以打开历史记录查看其它结果，或开始下一次测试。';
  }
  if (els.reportText) {
    els.reportText.innerHTML = '';
    const p = document.createElement('p');
    p.textContent = message;
    els.reportText.appendChild(p);
  }
  if (els.keyframesGrid) els.keyframesGrid.innerHTML = '<p>当前结果已删除。</p>';
  if (els.resultVideo) {
    try { els.resultVideo.pause(); } catch (_) {}
    els.resultVideo.removeAttribute('src');
    try { els.resultVideo.load(); } catch (_) {}
  }
  if (els.videoCard) els.videoCard.classList.add('hidden');
}

async function deleteResultByName(name, label = '') {
  if (!name) {
    els.systemMessage.textContent = '没有找到要删除的结果。';
    return;
  }

  const pageBeforeDelete = phase;
  const title = label || name;
  const ok = await showConfirmDialog({
    title: '删除测试结果',
    message: `确定删除“${title}”吗？删除后会移除该次测试的报告、关键帧、原始视频和 CSV。`,
    okText: '删除',
    cancelText: '取消',
    danger: true,
  });
  if (!ok) return;

  try {
    const data = await requestJson('/api/result/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name })
    });
    if (!data.ok) throw new Error(data.message || '删除失败');

    const msg = data.message || '结果已删除。';
    els.systemMessage.textContent = msg;

    if (name === currentResultName) {
      clearCurrentResultView('当前显示的测试结果已删除。');
    }

    await loadHistory();

    // v35：删除后保持用户所在页面，不再自动跳回摄像头录制页。
    if (pageBeforeDelete === 'history') {
      phase = 'history';
      showPage('history');
      if (els.fullHistorySummary) els.fullHistorySummary.textContent = msg;
    } else if (pageBeforeDelete === 'result') {
      phase = 'result';
      showPage('result');
    }
  } catch (err) {
    els.systemMessage.textContent = err.message || String(err);
  }
}

async function deleteCurrentResult() {
  const name = currentResultName || '';
  await deleteResultByName(name, '本次测试结果');
}

async function clearHistoryResults() {
  const pageBeforeClear = phase;
  const ok = await showConfirmDialog({
    title: '清空历史结果',
    message: '确定清空所有历史测试结果吗？只会删除 output 目录下识别为立定跳远结果的文件夹，不会删除代码、配置、模型或摄像头测试目录。',
    okText: '清空',
    cancelText: '取消',
    danger: true,
  });
  if (!ok) return;

  try {
    const data = await requestJson('/api/results/clear', { method: 'POST' });
    if (!data.ok) throw new Error(data.message || '清空失败');
    const msg = data.message || `已清空 ${data.deleted_count || 0} 条历史结果。`;
    els.systemMessage.textContent = msg;
    clearCurrentResultView('历史测试结果已清空。');
    await loadHistory();

    // v35：清空后也保持当前页面，不再强制回到摄像头页。
    if (pageBeforeClear === 'history') {
      phase = 'history';
      showPage('history');
      if (els.fullHistorySummary) els.fullHistorySummary.textContent = msg;
    } else if (pageBeforeClear === 'result') {
      phase = 'result';
      showPage('result');
    } else if (pageBeforeClear === 'ready') {
      setPhase('ready');
    }
  } catch (err) {
    els.systemMessage.textContent = err.message || String(err);
  }
}

function createHistoryItem(item, compact = false) {
  const div = document.createElement('div');
  div.className = item.name === currentResultName ? 'history-item history-item-current' : 'history-item';

  const head = document.createElement('div');
  head.className = 'history-item-head';

  const textBox = document.createElement('div');
  const b = document.createElement('b');
  b.textContent = item.name || '未命名结果';
  const span = document.createElement('span');
  const videoPart = item.has_video ? `｜有视频：${item.video_name || '原始视频'}` : '｜无视频';
  span.textContent = `${item.modified_time || ''} ${item.has_report ? '｜有报告' : '｜无报告'} ${compact ? '' : videoPart}`;
  textBox.appendChild(b);
  textBox.appendChild(span);
  head.appendChild(textBox);
  div.appendChild(head);

  const actions = document.createElement('div');
  actions.className = 'history-item-actions';

  const viewBtn = document.createElement('button');
  viewBtn.className = 'mini-btn';
  viewBtn.textContent = compact ? '查看' : '查看这次结果';
  viewBtn.addEventListener('click', () => loadResultByName(item.name));

  const delBtn = document.createElement('button');
  delBtn.className = 'mini-btn mini-btn-danger';
  delBtn.textContent = compact ? '删除' : '直接删除此记录';
  delBtn.addEventListener('click', () => deleteResultByName(item.name, item.name));

  actions.appendChild(viewBtn);
  actions.appendChild(delBtn);
  div.appendChild(actions);
  return div;
}

function renderHistoryInto(container, list, compact = false) {
  if (!container) return;
  if (!list.length) {
    container.innerHTML = '<div class="history-empty">暂无历史结果。</div>';
    return;
  }
  container.innerHTML = '';
  list.forEach(item => container.appendChild(createHistoryItem(item, compact)));
}

async function loadHistory() {
  try {
    const data = await requestJson('/api/results');
    const list = data.results || [];
    const summaryText = list.length ? `共 ${list.length} 条历史测试记录，可直接查看或删除。` : '暂无历史结果。';
    if (els.historySummary) els.historySummary.textContent = summaryText;
    if (els.fullHistorySummary) els.fullHistorySummary.textContent = summaryText;

    renderHistoryInto(els.historyList, list, true);
    renderHistoryInto(els.fullHistoryList, list, false);
  } catch (err) {
    if (els.historyList) els.historyList.textContent = '读取历史结果失败。';
    if (els.fullHistoryList) els.fullHistoryList.textContent = '读取历史结果失败。';
  }
}


async function refreshStatus() {
  try {
    const data = await requestJson('/api/status');
    setPill(els.cameraStatus, data.camera_name ? `摄像头：${data.camera_name}` : '摄像头未知', data.camera_name ? 'good' : 'warn');

    const service = data.analyzer_service || {};
    const serviceRunning = !!service.running;
    setPill(els.serviceStatus, serviceRunning ? '分析服务运行中' : '分析服务未运行', serviceRunning ? 'good' : 'bad');

    if (data.shutdown_flag_exists) {
      setPill(els.serviceStatus, '存在 shutdown.flag', 'bad');
    }

    const rec = data.recording || {};
    if (rec.is_recording && phase !== 'recording') {
      setPhase('recording');
      startTimer();
    }

    if (phase === 'ready') {
      els.systemMessage.textContent = data.message || '系统运行正常。';
    }
  } catch (err) {
    setPill(els.cameraStatus, '状态读取失败', 'bad');
    els.systemMessage.textContent = err.message || String(err);
  }
}

async function refreshAnalysisStatus() {
  try {
    const data = await requestJson('/api/analysis/status');
    const analysis = data.analysis || {};
    let result = analysis.latest_result || null;

    if (phase === 'analyzing') analyzingPollCount += 1;

    // 只有“本轮停止录制后产生的新结果”并且已经有成绩/报告时，才进入结果页。
    if (phase === 'analyzing' && activeAnalysisSession && result && isNewAnalysisResult(result) && isFinalResultReady(result)) {
      const state = String(result.state || '').toLowerCase();
      setPill(els.analysisStatus, state === 'invalid' ? '分析完成：需重测' : '分析完成', state === 'invalid' ? 'warn' : 'good');
      renderResult(result);
      return;
    }

    // 如果 /api/analysis/status 没带出完整结果，再单独读 /api/result/latest 兜底。
    if (phase === 'analyzing' && activeAnalysisSession) {
      try {
        const latest = await loadLatestResult(false);
        if (latest && isNewAnalysisResult(latest) && isFinalResultReady(latest)) {
          const state = String(latest.state || '').toLowerCase();
          setPill(els.analysisStatus, state === 'invalid' ? '分析完成：需重测' : '分析完成', state === 'invalid' ? 'warn' : 'good');
          renderResult(latest);
          return;
        }
      } catch (_) {}
    }

    if (analysis.waiting || (phase === 'analyzing' && activeAnalysisSession)) {
      const pendingCount = Number(analysis.pending_count || 0);
      const queueText = pendingCount > 1 ? `分析/排队 ${pendingCount} 段` : '正在分析';
      setPill(els.analysisStatus, queueText, 'warn');

      if (activeAnalysisSession && phase !== 'analyzing' && phase !== 'result') {
        setPhase('analyzing');
      }

      if (phase === 'analyzing') {
        if (result && !isFinalResultReady(result)) {
          els.analyzingText.textContent = '视频已保存，正在等待成绩和动作分析报告生成，请稍候。';
        }
        if (analyzingPollCount > 18) {
          els.analyzingText.textContent = '分析仍在进行。系统会继续等待成绩和报告，完成后会自动进入结果页。';
        }
      }
      return;
    }

    if (result && isFinalResultReady(result)) {
      const state = String(result.state || '').toLowerCase();
      setPill(els.analysisStatus, state === 'invalid' ? '分析完成：需重测' : '分析完成', state === 'invalid' ? 'warn' : 'good');
      if (phase === 'analyzing' && activeAnalysisSession && resultSignature(result) !== lastResultSignature) {
        renderResult(result);
      }
      return;
    }

    setPill(els.analysisStatus, '空闲', 'muted');
  } catch (_) {
    setPill(els.analysisStatus, '分析状态异常', 'bad');
  }
}

async function resetForNewTest() {
  hideCountdown();
  resetTimer();
  stopCalibrationLivePreview();
  cameraStreamStarted = false;
  // v13：把当前最新结果记为“旧结果”，并关闭自动跳转锁。
  // 只有再次点击“停止并分析”后，才允许自动进入分析页/结果页。
  resultSignatureBeforeAnalyze = lastResultSignature || resultSignatureBeforeAnalyze || '';
  analysisStartedAtClient = 0;
  analyzingPollCount = 0;
  activeAnalysisSession = false;
  activeAnalysisVideoName = '';
  els.analyzingText.textContent = '视频已保存，系统正在提取动作阶段、测量成绩并生成报告。';
  els.systemMessage.textContent = '已回到录制页，可以开始下一次测试；前面的视频会继续在后台排队分析。';
  setPhase('ready');
}

async function restartService() {
  try {
    els.systemMessage.textContent = '正在重启分析服务...';
    const data = await requestJson('/api/analyzer/restart', { method: 'POST' });
    els.systemMessage.textContent = data.message || '已发送重启指令。';
    setTimeout(refreshStatus, 1200);
  } catch (err) {
    els.systemMessage.textContent = err.message || String(err);
  }
}


async function shutdownSystem() {
  const ok = await showConfirmDialog({
    title: '关闭系统',
    message: '确定关闭 Web 后端、分析服务和摄像头进程吗？关闭后网页会断开，需要重新双击 bat 才能启动。',
    okText: '关闭系统',
    cancelText: '取消',
    danger: true,
  });
  if (!ok) return;

  try {
    els.systemMessage.textContent = '正在关闭系统...';
    if (els.shutdownSystemBtn) els.shutdownSystemBtn.disabled = true;
    await requestJson('/api/system/shutdown', { method: 'POST' });
    els.systemMessage.textContent = '关闭指令已发送。请等待 2 秒，确认任务管理器里没有残留 python.exe。';
    showCameraOverlay('系统正在关闭', '如果页面断开，这是正常现象。重新使用时双击启动 bat。');
  } catch (err) {
    // 后端可能已经退出导致 fetch 报错，这种情况也算正常。
    els.systemMessage.textContent = '关闭指令已发送，后端连接已断开。';
    showCameraOverlay('系统已关闭或正在关闭', '重新使用时双击启动 bat。');
  }
}



function showCalibrationLivePreview(message = '') {
  if (!els.calibrationLiveStream) return;

  calibrationFrameLoaded = false;
  calibrationViewMode = 'live';
  if (els.calibrationImage) {
    els.calibrationImage.classList.add('hidden');
    try { els.calibrationImage.removeAttribute('src'); } catch (_) {}
  }
  if (els.calibrationCanvas) {
    const ctx = els.calibrationCanvas.getContext('2d');
    ctx.clearRect(0, 0, els.calibrationCanvas.width, els.calibrationCanvas.height);
    els.calibrationCanvas.style.pointerEvents = 'none';
  }
  if (els.returnCalibrationLiveBtn) els.returnCalibrationLiveBtn.classList.add('hidden');
  if (els.calibrationLiveBadge) {
    els.calibrationLiveBadge.classList.remove('hidden');
    els.calibrationLiveBadge.textContent = '实时画面：可加载已有标定对齐垫子，也可拍摄当前画面重新标定';
  }
  if (els.calibrationPlaceholder) {
    els.calibrationPlaceholder.classList.remove('hidden');
    els.calibrationPlaceholder.innerHTML = '<div class="loader"></div><div>正在加载实时摄像头画面</div>';
  }

  // 标定页使用单独的实时预览。先清掉录制页旧流，避免 C922 被两个 img 同时拉流。
  try {
    if (els.cameraStream) els.cameraStream.src = '';
    cameraStreamStarted = false;
  } catch (_) {}

  calibrationLiveReconnectCount += 1;
  calibrationLiveStarted = true;
  els.calibrationLiveStream.classList.remove('hidden');

  els.calibrationLiveStream.onload = () => {
    if (els.calibrationPlaceholder) els.calibrationPlaceholder.classList.add('hidden');
    resizeCalibrationCanvas();
    drawCalibrationOverlay();
  };
  els.calibrationLiveStream.onerror = () => {
    if (els.calibrationPlaceholder) {
      els.calibrationPlaceholder.classList.remove('hidden');
      els.calibrationPlaceholder.innerHTML = '<div>实时画面连接中。如果长时间黑屏，请返回录制页再进入标定。</div>';
    }
  };

  els.calibrationLiveStream.src = `/camera/stream?client=calibration&v=25&r=${calibrationLiveReconnectCount}`;

  // MJPEG 不一定触发 onload，给一个兜底隐藏遮罩并绘制已有点位。
  setTimeout(() => {
    if (phase === 'calibration' && calibrationLiveStarted && calibrationViewMode === 'live' && els.calibrationPlaceholder) {
      els.calibrationPlaceholder.classList.add('hidden');
      resizeCalibrationCanvas();
      drawCalibrationOverlay();
      if (message) setCalibrationMessage(message);
    }
  }, 1800);
}

function stopCalibrationLivePreview() {
  calibrationLiveStarted = false;
  if (els.calibrationLiveStream) {
    try { els.calibrationLiveStream.src = ''; } catch (_) {}
    els.calibrationLiveStream.classList.add('hidden');
  }
  if (els.calibrationLiveBadge) els.calibrationLiveBadge.classList.add('hidden');
}

function showCapturedCalibrationFrame() {
  calibrationViewMode = 'captured';
  stopCalibrationLivePreview();
  if (els.calibrationImage) els.calibrationImage.classList.remove('hidden');
  if (els.calibrationCanvas) els.calibrationCanvas.style.pointerEvents = 'auto';
  if (els.returnCalibrationLiveBtn) els.returnCalibrationLiveBtn.classList.remove('hidden');
}

function returnToCalibrationLive() {
  showCalibrationLivePreview('已返回实时画面。已有标定点会叠加显示，可以移动垫子对齐；需要重新点选时再拍摄当前画面。');
  setTimeout(() => {
    resizeCalibrationCanvas();
    drawCalibrationOverlay();
  }, 500);
}

function setCalibrationMessage(text) {
  if (els.calibrationMessage) els.calibrationMessage.textContent = text || '';
}

function renderCalibrationPoints() {
  if (!els.calibrationPointsList) return;
  els.calibrationPointsList.innerHTML = '';
  CALIB_POINT_LABELS.forEach((label, idx) => {
    const row = document.createElement('div');
    row.className = 'calibration-point-row';
    const done = calibrationPoints[idx];
    row.innerHTML = `<b>${idx + 1}</b><span>${label}</span><em>${done ? `${Math.round(done.x)}, ${Math.round(done.y)}` : '未点选'}</em>`;
    if (done) row.classList.add('point-done');
    els.calibrationPointsList.appendChild(row);
  });
}

function getCalibrationBaseElement() {
  if (calibrationViewMode === 'captured' && els.calibrationImage && !els.calibrationImage.classList.contains('hidden')) {
    return els.calibrationImage;
  }
  if (els.calibrationLiveStream && !els.calibrationLiveStream.classList.contains('hidden')) {
    return els.calibrationLiveStream;
  }
  return els.calibrationImage || els.calibrationLiveStream;
}

function getCalibrationNaturalSize(base) {
  const nw = Number(base && base.naturalWidth) || 1280;
  const nh = Number(base && base.naturalHeight) || 720;
  return { nw, nh };
}

function resizeCalibrationCanvas() {
  if (!els.calibrationCanvas) return;
  const base = getCalibrationBaseElement();
  if (!base) return;
  const rect = base.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  els.calibrationCanvas.width = Math.round(rect.width);
  els.calibrationCanvas.height = Math.round(rect.height);
  drawCalibrationOverlay();
}

function drawCalibrationOverlay() {
  const canvas = els.calibrationCanvas;
  const base = getCalibrationBaseElement();
  if (!canvas || !base) return;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const drawable = (calibrationViewMode === 'captured' && calibrationFrameLoaded) || (calibrationViewMode === 'live' && calibrationLiveStarted);
  if (!drawable) return;
  const { nw, nh } = getCalibrationNaturalSize(base);
  if (!nw || !nh) return;
  const sx = canvas.width / nw;
  const sy = canvas.height / nh;
  const map = (p) => ({ x: p.x * sx, y: p.y * sy });

  ctx.lineWidth = 2;
  ctx.font = 'bold 14px Microsoft YaHei, Arial';
  ctx.textBaseline = 'middle';

  // v25：不再把 1-8 点按顺序连成一条折线。
  // 旧版会出现 4→5、6→7 的白色虚线/斜线，看起来像错误标定线。
  // 现在只画三类真实线：垫子四边、0cm 起跳线、270cm 终点线。

  if (calibrationPoints.length >= 4) {
    // 垫子区域改为高亮青色，比原来的黄色更醒目。
    ctx.strokeStyle = 'rgba(0, 230, 255, 1)';
    ctx.fillStyle = 'rgba(0, 230, 255, 0.08)';
    ctx.beginPath();
    calibrationPoints.slice(0, 4).forEach((p, idx) => {
      const q = map(p);
      if (idx === 0) ctx.moveTo(q.x, q.y);
      else ctx.lineTo(q.x, q.y);
    });
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  if (calibrationPoints.length >= 6) {
    const a = map(calibrationPoints[4]);
    const b = map(calibrationPoints[5]);
    ctx.strokeStyle = 'rgba(255, 23, 68, 1)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  if (calibrationPoints.length >= 8) {
    const a = map(calibrationPoints[6]);
    const b = map(calibrationPoints[7]);
    ctx.strokeStyle = 'rgba(0, 255, 106, 1)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  calibrationPoints.forEach((p, idx) => {
    const q = map(p);
    const fill = idx < 4 ? 'rgba(0, 230, 255, 1)' : (idx < 6 ? 'rgba(255, 23, 68, 1)' : 'rgba(0, 255, 106, 1)');

    // v25：点位继续缩小，避免挡住刻度；颜色使用高饱和描边，复杂背景上更容易看清。
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.95)';
    ctx.fillStyle = fill;
    ctx.beginPath();
    ctx.arc(q.x, q.y, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.lineWidth = 1.2;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
    ctx.beginPath();
    ctx.arc(q.x, q.y, 5.5, 0, Math.PI * 2);
    ctx.stroke();

    const label = String(idx + 1);
    const tx = q.x + 7;
    const ty = q.y - 7;
    ctx.font = 'bold 11px Microsoft YaHei, Arial';
    const w = ctx.measureText(label).width + 8;
    ctx.fillStyle = 'rgba(0, 0, 0, 0.72)';
    ctx.fillRect(tx - 3, ty - 10, w, 16);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(label, tx + 1, ty - 1);
  });
}

function setCalibrationImage(url) {
  if (!els.calibrationImage) return;
  showCapturedCalibrationFrame();
  calibrationFrameLoaded = false;
  if (els.calibrationPlaceholder) {
    els.calibrationPlaceholder.classList.remove('hidden');
    els.calibrationPlaceholder.innerHTML = '<div class="loader"></div><div>正在加载定格标定图</div>';
  }
  els.calibrationImage.onload = () => {
    calibrationFrameLoaded = true;
    if (els.calibrationPlaceholder) els.calibrationPlaceholder.classList.add('hidden');
    resizeCalibrationCanvas();
  };
  els.calibrationImage.onerror = () => {
    calibrationFrameLoaded = false;
    if (els.calibrationPlaceholder) {
      els.calibrationPlaceholder.classList.remove('hidden');
      els.calibrationPlaceholder.innerHTML = '<div>标定图加载失败，请重新拍摄。</div>';
    }
  };
  els.calibrationImage.src = url;
}

function pointsFromConfig(data) {
  const arr = Array.isArray(data && data.points) ? data.points : [];
  return arr.slice(0, 8).map(p => ({ x: Number(p.x), y: Number(p.y) })).filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));
}

function selfCheckSummaryText(check) {
  if (!check) return '';
  const status = String(check.status || 'warn').toLowerCase();
  const metrics = check.metrics || {};
  const bits = [`Mat self-check: ${status.toUpperCase()}`];
  if (Number.isFinite(Number(metrics.cm_per_axis_px))) {
    bits.push(`cm/px ${Number(metrics.cm_per_axis_px).toFixed(4)}`);
  }
  if (Number.isFinite(Number(metrics.bbox_height_px))) {
    bits.push(`h ${Number(metrics.bbox_height_px).toFixed(0)}px`);
  }
  return bits.join(' | ');
}

function renderCalibrationSelfCheck(check, imageUrl = '') {
  if (!els.calibrationCheckCard) return;
  const hasCheck = check && typeof check === 'object';
  const status = String((check && check.status) || 'warn').toLowerCase();

  if (hasCheck && els.calibrationSelfCheckStatus) {
    els.calibrationSelfCheckStatus.classList.remove('hidden', 'pass', 'warn', 'fail');
    els.calibrationSelfCheckStatus.classList.add(['pass', 'warn', 'fail'].includes(status) ? status : 'warn');
    els.calibrationSelfCheckStatus.textContent = selfCheckSummaryText(check);
  } else if (els.calibrationSelfCheckStatus) {
    els.calibrationSelfCheckStatus.classList.add('hidden');
  }

  if (els.calibrationSelfCheckIssues) {
    const issues = Array.isArray(check && check.issues) ? check.issues.slice(0, 5) : [];
    els.calibrationSelfCheckIssues.innerHTML = '';
    if (issues.length) {
      issues.forEach((issue) => {
        const li = document.createElement('li');
        li.textContent = issue.message || issue.code || String(issue);
        els.calibrationSelfCheckIssues.appendChild(li);
      });
      els.calibrationSelfCheckIssues.classList.remove('hidden');
    } else {
      els.calibrationSelfCheckIssues.classList.add('hidden');
    }
  }

  const finalImageUrl = imageUrl || (check && check.image_url) || '';
  if (finalImageUrl && els.calibrationCheckImage) {
    els.calibrationCheckCard.classList.remove('hidden');
    els.calibrationCheckImage.src = finalImageUrl;
  } else if (hasCheck) {
    els.calibrationCheckCard.classList.remove('hidden');
  }
}

function selfCheckMessageSuffix(check) {
  if (!check || !check.status) return '';
  const status = String(check.status).toLowerCase();
  if (status === 'pass') return ' | self-check PASS';
  if (status === 'fail') return ' | self-check FAIL';
  return ' | self-check WARN';
}

function openCalibrationPreviewModal(imageUrl) {
  if (!els.calibrationPreviewModal || !els.calibrationPreviewImage || !imageUrl) return;
  els.calibrationPreviewImage.src = imageUrl;
  els.calibrationPreviewModal.classList.remove('hidden');
}

function closeCalibrationPreviewModal() {
  if (!els.calibrationPreviewModal) return;
  els.calibrationPreviewModal.classList.add('hidden');
}

async function loadCalibrationConfig(autoOpenFrame = false) {
  if (calibrationBusy) return;
  calibrationBusy = true;
  if (els.loadCalibrationBtn) els.loadCalibrationBtn.disabled = true;
  try {
    setCalibrationMessage('正在加载已有标定...');
    const data = await requestJson('/api/calibration/config');
    if (els.knownDistanceInput) els.knownDistanceInput.value = data.known_distance_cm || 270;

    // v25：加载已有标定时不再切到旧截图，继续显示实时画面。
    // 这样可以直接移动垫子，让实时画面中的垫子对齐已有标定线。
    if (phase === 'calibration' && (!calibrationLiveStarted || calibrationViewMode !== 'live')) {
      showCalibrationLivePreview();
    }

    if (data.check_exists && els.calibrationCheckImage && els.calibrationCheckCard) {
      els.calibrationCheckCard.classList.remove('hidden');
      els.calibrationCheckImage.src = data.check_url;
    }
    if (data.self_check) {
      renderCalibrationSelfCheck(data.self_check, data.self_check_image_url || data.check_url);
    }
    if (data.config_exists) {
      const pts = pointsFromConfig(data);
      if (pts.length === 8) {
        calibrationPoints = pts;
        renderCalibrationPoints();
        setTimeout(() => {
          resizeCalibrationCanvas();
          drawCalibrationOverlay();
        }, 120);
        setCalibrationMessage('已把已有标定叠加到实时画面上。现在可以移动垫子或调整机位，让垫子边缘与标定线对齐。');
      } else {
        setCalibrationMessage('当前已有标定文件，但点位不完整。建议重新拍摄并点选。');
      }
    } else {
      setCalibrationMessage('当前还没有标定文件，请拍摄空垫子画面并点选 8 个点。');
    }
  } catch (err) {
    setCalibrationMessage(err.message || String(err));
  } finally {
    calibrationBusy = false;
    if (els.loadCalibrationBtn) els.loadCalibrationBtn.disabled = false;
  }
}

async function captureCalibrationFrame() {
  if (calibrationBusy) return;
  calibrationBusy = true;
  if (els.captureCalibrationBtn) els.captureCalibrationBtn.disabled = true;
  try {
    setCalibrationMessage('正在拍摄当前摄像头画面...');
    const data = await requestJson('/api/calibration/capture', { method: 'POST' });
    if (!data.ok) throw new Error(data.message || '拍摄失败');
    calibrationPoints = [];
    renderCalibrationPoints();
    setCalibrationImage(data.frame_url);
    setCalibrationMessage(data.message || '已拍摄标定图，请开始点选。需要重新看实时画面时，点击“返回实时画面”。');
  } catch (err) {
    setCalibrationMessage(err.message || String(err));
  } finally {
    calibrationBusy = false;
    if (els.captureCalibrationBtn) els.captureCalibrationBtn.disabled = false;
  }
}

async function saveCalibration() {
  try {
    if (calibrationPoints.length !== 8) {
      setCalibrationMessage(`还需要点选 ${8 - calibrationPoints.length} 个点。`);
      return;
    }
    const known = Number(els.knownDistanceInput ? els.knownDistanceInput.value : 270) || 270;
    const data = await requestJson('/api/calibration/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ points: calibrationPoints, known_distance_cm: known })
    });
    setCalibrationMessage((data.message || '标定已保存。') + selfCheckMessageSuffix(data.self_check));
    if (data.check_url && els.calibrationCheckImage && els.calibrationCheckCard) {
      els.calibrationCheckCard.classList.remove('hidden');
      els.calibrationCheckImage.src = data.check_url;
    }
    renderCalibrationSelfCheck(data.self_check, data.self_check_image_url || data.check_url);
    await refreshStatus();
  } catch (err) {
    setCalibrationMessage(err.message || String(err));
  }
}

function openCalibrationPage() {
  phase = 'calibration';
  activeAnalysisSession = false;
  showPage('calibration');
  renderCalibrationPoints();
  setCalibrationMessage('请先按右侧示意摆好 ID0-ID3。确认 4 个 AprilTag 都在实时画面内后，先点“检测 AprilTag”，再点“识别并保存标定”。手动点选只作为备用。');
  showCalibrationLivePreview();
  // v24：进入标定页默认看实时画面，不自动打开旧标定图，避免不知道“拍摄当前画面”会拍到什么。
  loadCalibrationConfig(false);
  setTimeout(resizeCalibrationCanvas, 300);
}

function handleCalibrationCanvasClick(e) {
  if (calibrationViewMode !== 'captured' || !calibrationFrameLoaded || !els.calibrationImage || !els.calibrationCanvas) {
    setCalibrationMessage('请先点击“拍摄当前画面”，定格后再点选 8 个标定点。加载已有标定时只用于实时对齐，不用于重新点选。');
    return;
  }
  if (calibrationPoints.length >= 8) {
    setCalibrationMessage('8 个点已经点完。如需修改，请撤销或清空后重选。');
    return;
  }
  const rect = els.calibrationCanvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) * els.calibrationImage.naturalWidth / rect.width;
  const y = (e.clientY - rect.top) * els.calibrationImage.naturalHeight / rect.height;
  calibrationPoints.push({ x, y });
  renderCalibrationPoints();
  drawCalibrationOverlay();
  const next = calibrationPoints.length < 8 ? `下一点：${CALIB_POINT_LABELS[calibrationPoints.length]}` : '8 个点已完成，可以保存标定。';
  setCalibrationMessage(next);
}

function undoCalibrationPoint() {
  calibrationPoints.pop();
  renderCalibrationPoints();
  drawCalibrationOverlay();
  setCalibrationMessage(calibrationPoints.length ? `已撤销。下一点：${CALIB_POINT_LABELS[calibrationPoints.length]}` : '已清空到第 1 点。');
}

function clearCalibrationPoints() {
  calibrationPoints = [];
  renderCalibrationPoints();
  drawCalibrationOverlay();
  setCalibrationMessage('已清空标定点，请从第 1 点重新点选。');
}

function showCameraOverlay(message, sub = '') {
  if (!els.cameraOverlay) return;
  els.cameraOverlay.classList.remove('hidden');
  els.cameraOverlay.innerHTML = sub
    ? `<div>${message}</div><div class="small-note">${sub}</div>`
    : `<div class="loader"></div><div>${message}</div>`;
}

function hideCameraOverlayLater(delay = 1600) {
  setTimeout(() => {
    if (phase === 'ready' || phase === 'recording' || phase === 'calibration') {
      els.cameraOverlay.classList.add('hidden');
    }
  }, delay);
}

function restartCameraStream(force = true) {
  if (!els.cameraStream) return;

  const now = Date.now();

  // v15：不再频繁断开再连接。只要已经有 src，并且不是手动强制，就保持原连接。
  if (!force && cameraStreamStarted && els.cameraStream.src) {
    hideCameraOverlayLater(800);
    return;
  }

  // 手动/必要重连也做节流，避免连续点击或浏览器 error 造成循环开关摄像头。
  if (force && now - cameraLastStartMs < 3500) {
    hideCameraOverlayLater(1200);
    return;
  }

  cameraLastStartMs = now;
  cameraReconnectCount += 1;
  cameraStreamStarted = true;
  cameraErrorCount = 0;

  showCameraOverlay('正在连接摄像头画面');

  // 只在真正强制重连时短暂清空 src；普通回到录制页不清空，避免 C922/FFmpeg 被反复打开。
  if (force) {
    try { els.cameraStream.src = ''; } catch (_) {}
  }

  setTimeout(() => {
    els.cameraStream.src = `/camera/stream?client=main&v=20&r=${cameraReconnectCount}`;
    // MJPEG 流常常不会稳定触发 onload，所以用定时隐藏遮罩，不把 onload 当作唯一成功条件。
    hideCameraOverlayLater(1800);
  }, force ? 300 : 0);
}

function ensureCameraStream() {
  if (!els.cameraStream) return;
  if (!cameraStreamStarted || !els.cameraStream.src) {
    restartCameraStream(true);
  } else {
    hideCameraOverlayLater(600);
  }
}

function initCamera() {
  if (!els.cameraStream) return;

  els.cameraStream.onload = () => {
    els.cameraOverlay.classList.add('hidden');
  };

  els.cameraStream.onerror = () => {
    cameraErrorCount += 1;

    // v15：刚开始连接的几秒内，浏览器可能对 MJPEG 触发一次 error，直接忽略，避免刷新循环。
    if (Date.now() - cameraLastStartMs < 6000 && cameraErrorCount <= 2) {
      hideCameraOverlayLater(1500);
      return;
    }

    showCameraOverlay(
      '摄像头连接暂时中断',
      '不会再自动反复刷新。点这里手动重连；如果仍失败，请关闭其它占用 C922 的软件后重启 Web。'
    );
  };

  // 遮罩本身作为“手动重连”按钮。
  els.cameraOverlay.addEventListener('click', () => restartCameraStream(true));

  restartCameraStream(true);
}


// 正式产品流程只使用 AprilTag 自动标定。
async function runAprilTagCalibration(save = false) {
  const btn = save ? els.apriltagSaveBtn : els.apriltagDetectBtn;
  if (!btn) return;
  const oldText = btn.textContent;
  try {
    btn.disabled = true;
    btn.textContent = save ? '正在保存...' : '正在检测...';
    const beginMsg = save
      ? '正在重新识别 AprilTag；必要时使用高清抓帧，并将角点校准到正式录像画面后保存。'
      : '正在检测 AprilTag；必要时会临时切换高清抓帧。本次不会覆盖已有标定。';
    if (els.apriltagStatus) els.apriltagStatus.textContent = beginMsg;
    if (els.systemMessage) els.systemMessage.textContent = beginMsg;

    const url = save ? '/api/calibration/apriltag-auto-save' : '/api/calibration/apriltag-detect';
    const data = await requestJson(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        known_distance_cm: 270.0,
        layout: 'line_side_bounds_v1',
        force_recheck: save,
        force_hq: false,
        allow_hq: true,
        frame_count: 6
      })
    });

    const ids = Array.isArray(data.detected_ids) ? data.detected_ids.join(',') : '';
    const missing = Array.isArray(data.missing_ids) ? data.missing_ids.join(',') : '';
    let msg = `${data.ok ? '✅' : '⚠️'} ${data.message || ''}`;
    if (ids) msg += `；已识别ID：${ids}`;
    if (missing) msg += `；缺少ID：${missing}`;
    if (data.ok && save) msg += '；已生成检查图，请将每 30cm 的彩色透视刻度线与垫子现有刻度对照，并确认红色 0cm 线、绿色 270cm 线位置正确。';
    if (data.ok && !save) msg += '；检测成功后，请继续点击“识别并保存标定”。';
    if (data.ok && save) {
      msg += selfCheckMessageSuffix(data.self_check);
      renderCalibrationSelfCheck(data.self_check, data.self_check_image_url || data.check_url || data.apriltag_check_url);
      openCalibrationPreviewModal(data.check_url || data.apriltag_check_url || data.self_check_image_url);
    }

    if (els.apriltagStatus) els.apriltagStatus.textContent = msg;
    if (els.systemMessage) els.systemMessage.textContent = msg;
  } catch (err) {
    const msg = `AprilTag 操作失败：${err.message || err}`;
    if (els.apriltagStatus) els.apriltagStatus.textContent = msg;
    if (els.systemMessage) els.systemMessage.textContent = msg;
  } finally {
    btn.disabled = false;
    btn.textContent = oldText;
  }
}


function bindEvents() {
  els.startBtn.addEventListener('click', startRecord);
  els.stopBtn.addEventListener('click', () => {
    if (phase === 'recording') stopRecord();
  });
  els.restartServiceBtn.addEventListener('click', restartService);
  els.refreshBtn.addEventListener('click', () => { refreshStatus(); refreshAnalysisStatus(); loadHistory(); });
  if (els.shutdownSystemBtn) els.shutdownSystemBtn.addEventListener('click', shutdownSystem);
  if (els.apriltagDetectBtn) els.apriltagDetectBtn.addEventListener('click', () => runAprilTagCalibration(false));
  if (els.apriltagSaveBtn) els.apriltagSaveBtn.addEventListener('click', () => runAprilTagCalibration(true));
  if (els.calibrationPreviewCloseBtn) els.calibrationPreviewCloseBtn.addEventListener('click', closeCalibrationPreviewModal);
  if (els.calibrationPreviewModal) {
    els.calibrationPreviewModal.addEventListener('click', (e) => {
      if (e.target === els.calibrationPreviewModal) closeCalibrationPreviewModal();
    });
  }
  els.viewLatestBtn.addEventListener('click', () => loadLatestResult(true));
  if (els.clearHistoryHomeBtn) els.clearHistoryHomeBtn.addEventListener('click', clearHistoryResults);
  if (els.openHistoryBtn) els.openHistoryBtn.addEventListener('click', openHistoryPage);
  if (els.openCalibrationBtn) els.openCalibrationBtn.addEventListener('click', openCalibrationPage);
  if (els.openHistoryFromResultBtn) els.openHistoryFromResultBtn.addEventListener('click', openHistoryPage);
  if (els.historyBackBtn) els.historyBackBtn.addEventListener('click', resetForNewTest);
  if (els.historyRefreshBtn) els.historyRefreshBtn.addEventListener('click', loadHistory);
  if (els.historyClearBtn) els.historyClearBtn.addEventListener('click', clearHistoryResults);
  els.backDuringAnalyzeBtn.addEventListener('click', resetForNewTest);
  els.backHomeBtn.addEventListener('click', resetForNewTest);
  els.newTestBtn.addEventListener('click', resetForNewTest);
  if (els.deleteCurrentBtn) els.deleteCurrentBtn.addEventListener('click', deleteCurrentResult);
  if (els.clearHistoryBtn) els.clearHistoryBtn.addEventListener('click', clearHistoryResults);
  if (els.calibrationBackBtn) els.calibrationBackBtn.addEventListener('click', resetForNewTest);
  if (els.captureCalibrationBtn) els.captureCalibrationBtn.addEventListener('click', captureCalibrationFrame);
  if (els.loadCalibrationBtn) els.loadCalibrationBtn.addEventListener('click', () => loadCalibrationConfig(false));
  if (els.returnCalibrationLiveBtn) els.returnCalibrationLiveBtn.addEventListener('click', returnToCalibrationLive);
  if (els.undoCalibrationPointBtn) els.undoCalibrationPointBtn.addEventListener('click', undoCalibrationPoint);
  if (els.clearCalibrationPointsBtn) els.clearCalibrationPointsBtn.addEventListener('click', clearCalibrationPoints);
  if (els.saveCalibrationBtn) els.saveCalibrationBtn.addEventListener('click', saveCalibration);
  if (els.calibrationCanvas) els.calibrationCanvas.addEventListener('click', handleCalibrationCanvasClick);
  window.addEventListener('resize', resizeCalibrationCanvas);

  window.addEventListener('keydown', (e) => {
    const key = e.key.toLowerCase();
    if (key === 'escape' && els.calibrationPreviewModal && !els.calibrationPreviewModal.classList.contains('hidden')) {
      closeCalibrationPreviewModal();
      return;
    }
    if (key === 'escape' && els.confirmModal && !els.confirmModal.classList.contains('hidden')) {
      els.confirmModal.classList.add('hidden');
      return;
    }
    if (key === 's' && phase === 'ready') startRecord();
    if ((key === 'e' || key === ' ') && phase === 'recording') stopRecord();
    if (key === 'r') loadLatestResult(true);
    if (key === 'h') openHistoryPage();
    if (key === 'c' && phase !== 'recording' && phase !== 'analyzing') openCalibrationPage();
  });
}

function startPolling() {
  clearInterval(pollTimer);
  pollTimer = setInterval(() => {
    refreshStatus();
    refreshAnalysisStatus();
  }, 1200);
}

async function boot() {
  bindEvents();
  initCamera();
  setPhase('ready');
  await refreshStatus();
  await refreshAnalysisStatus();
  await loadHistory();
  startPolling();
}

boot();
