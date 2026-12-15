(() => {
  "use strict";

  // ---------------------------------------------------------------------
  // Elements
  // ---------------------------------------------------------------------
  const articleInput   = document.getElementById("articleInput");
  const liveWordCount  = document.getElementById("liveWordCount");
  const scanBtn        = document.getElementById("scanBtn");
  const clearBtn       = document.getElementById("clearBtn");
  const inputError     = document.getElementById("inputError");

  const scanSweep      = document.getElementById("scanSweep");
  const stamp          = document.getElementById("stamp");
  const stampText      = document.getElementById("stampText");
  const scannerStatus  = document.getElementById("scannerStatus");
  const scannerHint    = document.getElementById("scannerHint");

  const reportSection  = document.getElementById("reportSection");
  const reportTimestamp = document.getElementById("reportTimestamp");
  const statWords      = document.getElementById("statWords");
  const statSentences  = document.getElementById("statSentences");
  const statReadTime   = document.getElementById("statReadTime");
  const statExclaim    = document.getElementById("statExclaim");
  const statCaps       = document.getElementById("statCaps");
  const statLength     = document.getElementById("statLength");
  const fakeSignalWords = document.getElementById("fakeSignalWords");
  const realSignalWords = document.getElementById("realSignalWords");
  const excerptText    = document.getElementById("excerptText");
  const insightsContent = document.getElementById("insightsContent");
  const copyReportBtn  = document.getElementById("copyReportBtn");
  const downloadReportBtn = document.getElementById("downloadReportBtn");
  const printReportBtn = document.getElementById("printReportBtn");

  const caseNumber     = document.getElementById("caseNumber");
  const caseLogList    = document.getElementById("caseLogList");
  const clearLogBtn    = document.getElementById("clearLogBtn");
  const liveClock      = document.getElementById("liveClock");
  const themeSwitcher  = document.getElementById("themeSwitcher");
  const toast          = document.getElementById("toast");

  const SAMPLES = {
    real: `Reuters — The central bank held its benchmark interest rate steady on Wednesday, citing easing inflation and a resilient labor market. In a statement, the committee said it would continue to monitor incoming economic data before deciding on further policy moves. Officials noted that consumer spending remained stable through the quarter, while manufacturing output showed modest gains.`,
    fake: `SHARE BEFORE THEY DELETE THIS!!! Scientists CONFIRM that everyday tap water in your area is HIDING a secret chemical the government REFUSES to talk about. A close friend of a friend who works at a lab said they were told to stay quiet. Forward this to everyone you know before it's TOO LATE to protect your family!!!`
  };

  // localStorage can throw (private browsing, blocked cookies, quota). Never let
  // that break the whole page.
  const safeStorage = {
    get(key) {
      try { return localStorage.getItem(key); } catch { return null; }
    },
    set(key, value) {
      try { localStorage.setItem(key, value); } catch { /* ignore */ }
    },
  };

  let lastReport = null;
  let modelInfo = null;
  let modelInfoLoaded = false;

  // ---------------------------------------------------------------------
  // Model insights (confusion matrix + model comparison) — fetched once,
  // independent of any single article, since it describes the model's
  // performance on its own held-out test set.
  // ---------------------------------------------------------------------
  async function loadModelInfo() {
    if (modelInfoLoaded) return modelInfo;
    modelInfoLoaded = true;
    try {
      const res = await fetch("/api/model-info");
      modelInfo = await res.json();
    } catch {
      modelInfo = { available: false, message: "Could not reach the scanning service." };
    }
    return modelInfo;
  }

  function renderModelInfo(info) {
    if (!info || !info.available) {
      insightsContent.innerHTML = `<p class="insights-empty">${
        escapeHtml((info && info.message) || "Model performance data isn't available yet.")
      }</p>`;
      return;
    }

    const [tn, fp] = info.confusionMatrix.matrix[0];
    const [fn, tp] = info.confusionMatrix.matrix[1];
    const [fakeLabel, realLabel] = info.confusionMatrix.labels;

    const cmHtml = `
      <table class="cm-table">
        <thead>
          <tr><th></th><th>Predicted ${escapeHtml(fakeLabel)}</th><th>Predicted ${escapeHtml(realLabel)}</th></tr>
        </thead>
        <tbody>
          <tr><th scope="row">Actual ${escapeHtml(fakeLabel)}</th><td class="cm-correct">${tn}</td><td class="cm-wrong">${fp}</td></tr>
          <tr><th scope="row">Actual ${escapeHtml(realLabel)}</th><td class="cm-wrong">${fn}</td><td class="cm-correct">${tp}</td></tr>
        </tbody>
      </table>
      <p class="cm-caption">On a held-out test set of ${info.testSetSize} articles.</p>
    `;

    const cmpRows = info.comparison.map((m) => `
      <tr class="${m.name === info.primaryModel ? "cmp-primary" : ""}">
        <td>${escapeHtml(m.name)}</td>
        <td class="cmp-num">${(m.accuracy * 100).toFixed(1)}%</td>
        <td class="cmp-num">${(m.precision * 100).toFixed(1)}%</td>
        <td class="cmp-num">${(m.recall * 100).toFixed(1)}%</td>
        <td class="cmp-num">${(m.f1 * 100).toFixed(1)}%</td>
      </tr>
    `).join("");

    const cmpHtml = `
      <table class="cmp-table">
        <thead>
          <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
        </thead>
        <tbody>${cmpRows}</tbody>
      </table>
    `;

    insightsContent.innerHTML = `
      <div class="insights-grid">
        <div>
          <h4>Confusion matrix — ${escapeHtml(info.primaryModel)}</h4>
          ${cmHtml}
        </div>
        <div>
          <h4>Model comparison</h4>
          ${cmpHtml}
        </div>
      </div>
    `;
  }

  loadModelInfo().then(renderModelInfo);

  // ---------------------------------------------------------------------
  // Clock
  // ---------------------------------------------------------------------
  function tickClock() {
    const now = new Date();
    liveClock.textContent = now.toLocaleTimeString([], { hour12: false });
  }
  tickClock();
  setInterval(tickClock, 1000);

  // ---------------------------------------------------------------------
  // Case number
  // ---------------------------------------------------------------------
  function newCaseNumber() {
    const n = Math.floor(100000 + Math.random() * 899999);
    caseNumber.textContent = `CASE #${n}`;
  }
  newCaseNumber();

  // ---------------------------------------------------------------------
  // Theme handling
  // ---------------------------------------------------------------------
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    safeStorage.set("fnd-theme", theme);
    [...themeSwitcher.children].forEach((dot) => {
      dot.classList.toggle("is-active", dot.dataset.theme === theme);
    });
  }

  themeSwitcher.addEventListener("click", (e) => {
    const dot = e.target.closest(".theme-dot");
    if (!dot) return;
    applyTheme(dot.dataset.theme);
  });

  applyTheme(safeStorage.get("fnd-theme") || "night-desk");

  // ---------------------------------------------------------------------
  // Live word count
  // ---------------------------------------------------------------------
  function updateWordCount() {
    const words = articleInput.value.trim().split(/\s+/).filter(Boolean);
    liveWordCount.textContent = `${words.length} word${words.length === 1 ? "" : "s"}`;
  }
  articleInput.addEventListener("input", updateWordCount);
  updateWordCount();

  // ---------------------------------------------------------------------
  // Sample chips
  // ---------------------------------------------------------------------
  document.querySelectorAll(".chip[data-sample]").forEach((chip) => {
    chip.addEventListener("click", () => {
      articleInput.value = SAMPLES[chip.dataset.sample];
      updateWordCount();
      articleInput.focus();
    });
  });

  // ---------------------------------------------------------------------
  // Clear
  // ---------------------------------------------------------------------
  clearBtn.addEventListener("click", () => {
    articleInput.value = "";
    updateWordCount();
    inputError.textContent = "";
    resetScanner();
    reportSection.hidden = true;
  });

  // ---------------------------------------------------------------------
  // Scanner visuals
  // ---------------------------------------------------------------------
  function startSweep() {
    stamp.hidden = true;
    stamp.classList.remove("is-real", "is-fake");
    scanSweep.hidden = false;
    scannerStatus.textContent = "Scanning…";
    scannerHint.textContent = "Cross-referencing wording, structure and tone…";
  }

  function stopSweep() {
    scanSweep.hidden = true;
  }

  function resetScanner() {
    stopSweep();
    stamp.hidden = true;
    stamp.classList.remove("is-real", "is-fake");
    scannerStatus.textContent = "Idle";
    scannerHint.textContent = "Paste an article and press Scan Article to begin.";
  }

  function showStamp(verdict) {
    stopSweep();
    stampText.textContent = verdict;
    stamp.classList.add(verdict === "REAL" ? "is-real" : "is-fake");
    stamp.hidden = false;
    scannerStatus.textContent = "Complete";
    scannerHint.textContent = verdict === "REAL"
      ? "No strong fabrication signals detected."
      : "Fabrication signals detected in this passage.";
  }

  // ---------------------------------------------------------------------
  // Scan
  // ---------------------------------------------------------------------
  scanBtn.addEventListener("click", async () => {
    const text = articleInput.value.trim();
    inputError.textContent = "";

    if (text.length < 40) {
      inputError.textContent = "Please paste a longer passage (at least 40 characters).";
      return;
    }

    scanBtn.disabled = true;
    reportSection.hidden = true;
    startSweep();

    // Keep the sweep visible for a minimum beat so it reads as an
    // analysis pass rather than an instant flicker, even on a fast reply.
    const minSweepTime = new Promise((res) => setTimeout(res, 1100));

    try {
      const [response] = await Promise.all([
        fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
        }),
        minSweepTime,
      ]);

      const data = await response.json();

      if (!response.ok) {
        stopSweep();
        scannerStatus.textContent = "Error";
        scannerHint.textContent = data.error || "Something went wrong. Please try again.";
        inputError.textContent = data.error || "Something went wrong.";
        return;
      }

      showStamp(data.verdict);
      renderReport(text, data);
      addToCaseLog(text, data.verdict);
      newCaseNumber();
    } catch (err) {
      stopSweep();
      scannerStatus.textContent = "Error";
      scannerHint.textContent = "Could not reach the scanning service. Is the server running?";
    } finally {
      scanBtn.disabled = false;
    }
  });

  // ---------------------------------------------------------------------
  // Report rendering
  // ---------------------------------------------------------------------
  function renderTagRow(container, words) {
    container.innerHTML = "";
    if (!words || words.length === 0) {
      const empty = document.createElement("span");
      empty.className = "tag-row__empty";
      empty.textContent = "No strong signal words found.";
      container.appendChild(empty);
      return;
    }
    words.forEach((w) => {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = w;
      container.appendChild(tag);
    });
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  function renderExcerpt(rawText, signalWords) {
    const fakeSet = new Set((signalWords.fake || []).map((w) => w.toLowerCase()));
    const realSet = new Set((signalWords.real || []).map((w) => w.toLowerCase()));

    const truncated = rawText.length > 900 ? rawText.slice(0, 900) + "…" : rawText;
    const tokens = truncated.split(/(\s+)/);

    const html = tokens.map((token) => {
      if (/^\s+$/.test(token)) return token;
      const stripped = token.toLowerCase().replace(/[^a-z]/g, "");
      const safe = escapeHtml(token);
      if (fakeSet.has(stripped)) return `<mark class="mark-fake">${safe}</mark>`;
      if (realSet.has(stripped)) return `<mark class="mark-real">${safe}</mark>`;
      return safe;
    }).join("");

    excerptText.innerHTML = html;
  }

  function renderReport(rawText, data) {
    reportSection.hidden = false;
    reportTimestamp.textContent = data.scannedAt || "";

    statWords.textContent = data.stats.wordCount;
    statSentences.textContent = data.stats.sentenceCount;
    statReadTime.textContent = `${data.stats.readingTimeSeconds}s`;
    statExclaim.textContent = data.stats.exclamationCount;
    statCaps.textContent = data.stats.capsWordCount;
    statLength.textContent = data.stats.lengthCategory || "—";

    renderTagRow(fakeSignalWords, data.signalWords.fake);
    renderTagRow(realSignalWords, data.signalWords.real);
    renderExcerpt(rawText, data.signalWords);

    lastReport = { rawText, data };
    reportSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // ---------------------------------------------------------------------
  // Copy / download report
  // ---------------------------------------------------------------------
  function buildReportText() {
    if (!lastReport) return "";
    const { rawText, data } = lastReport;
    const lines = [
      "FAKE NEWS DETECTOR — ANALYSIS REPORT",
      `Scanned: ${data.scannedAt}`,
      `Verdict: ${data.verdict}`,
      "",
      `Words: ${data.stats.wordCount} | Sentences: ${data.stats.sentenceCount} | Read time: ${data.stats.readingTimeSeconds}s`,
      `Exclamation marks: ${data.stats.exclamationCount} | ALL-CAPS words: ${data.stats.capsWordCount} | Length: ${data.stats.lengthCategory || "—"}`,
      "",
      `Language leaning fabricated: ${(data.signalWords.fake || []).join(", ") || "none"}`,
      `Language leaning factual: ${(data.signalWords.real || []).join(", ") || "none"}`,
    ];

    if (modelInfo && modelInfo.available) {
      const [tn, fp] = modelInfo.confusionMatrix.matrix[0];
      const [fn, tp] = modelInfo.confusionMatrix.matrix[1];
      lines.push(
        "",
        `Model (${modelInfo.primaryModel}) confusion matrix — TN:${tn} FP:${fp} FN:${fn} TP:${tp} (test set n=${modelInfo.testSetSize})`,
        `Model comparison: ${modelInfo.comparison.map((m) => `${m.name} ${(m.accuracy * 100).toFixed(1)}%`).join(", ")}`
      );
    }

    lines.push("", "Submitted text:", rawText);
    return lines.join("\n");
  }

  function showToast(msg) {
    toast.textContent = msg;
    toast.hidden = false;
    requestAnimationFrame(() => toast.classList.add("is-visible"));
    setTimeout(() => {
      toast.classList.remove("is-visible");
      setTimeout(() => { toast.hidden = true; }, 250);
    }, 1800);
  }

  copyReportBtn.addEventListener("click", async () => {
    const text = buildReportText();
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      showToast("Report copied to clipboard");
    } catch {
      showToast("Could not copy — select and copy manually");
    }
  });

  printReportBtn.addEventListener("click", () => {
    if (!lastReport) return;
    window.print();
  });

  downloadReportBtn.addEventListener("click", () => {
    const text = buildReportText();
    if (!text) return;
    const blob = new Blob([text], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `fake-news-report-${Date.now()}.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  // ---------------------------------------------------------------------
  // Case log (session history, localStorage)
  // ---------------------------------------------------------------------
  const LOG_KEY = "fnd-case-log";

  function loadLog() {
    try {
      const parsed = JSON.parse(safeStorage.get(LOG_KEY));
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveLog(log) {
    safeStorage.set(LOG_KEY, JSON.stringify(log.slice(0, 12)));
  }

  function renderLog() {
    const log = loadLog();
    caseLogList.innerHTML = "";
    if (log.length === 0) {
      const li = document.createElement("li");
      li.className = "caselog__empty";
      li.textContent = "No cases scanned yet.";
      caseLogList.appendChild(li);
      return;
    }
    log.forEach((entry) => {
      const li = document.createElement("li");
      li.className = "caselog__item";

      const snippet = document.createElement("span");
      snippet.className = "caselog__snippet";
      snippet.textContent = entry.snippet || "";

      const verdict = document.createElement("span");
      verdict.className = `caselog__verdict caselog__verdict--${String(entry.verdict || "").toLowerCase()}`;
      verdict.textContent = entry.verdict || "";

      li.appendChild(snippet);
      li.appendChild(verdict);
      caseLogList.appendChild(li);
    });
  }

  function addToCaseLog(rawText, verdict) {
    const log = loadLog();
    log.unshift({
      snippet: rawText.slice(0, 90).replace(/\s+/g, " ") + (rawText.length > 90 ? "…" : ""),
      verdict,
      at: Date.now(),
    });
    saveLog(log);
    renderLog();
  }

  clearLogBtn.addEventListener("click", () => {
    saveLog([]);
    renderLog();
  });

  renderLog();
})();
