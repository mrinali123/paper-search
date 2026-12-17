/* Paper search: what the page does.

   How it is built, and why:
   * One file, no framework, no libraries. It talks to the server's own API with fetch() and nothing else.
   * Text from the server (an answer, a title, a file name) is ONLY ever put on the page as plain text
     (textContent / createTextNode). There is no innerHTML anywhere, so text that looks like HTML or a script is
     just shown as text and can never run. The tests check that those words never appear in this file.
   * A visitor's session token lives in one JavaScript variable and nowhere else: not in the address, not in
     localStorage, not in a cookie. Closing or reloading the page loses it, and the page then asks the server to
     delete the session (pagehide), so files do not wait around for the timeout.
   * "Only find papers" never calls Gemini. If the browser cannot tell which button was pressed, the page assumes
     the one that sends nothing away.
   * The server stays the real judge of every limit (file types, sizes, counts). The checks here only save the
     visitor a round trip.
   Sections: helpers, talking to the server, showing results, the SciFact tab, the tabs, the files tab, start-up. */
"use strict";

(function () {
  const $ = (id) => document.getElementById(id);

  const QUICK_MS = 30000;
  const ASK_MS = 90000;
  const UPLOAD_MS = 60000;
  const INDEX_MS = 180000;
  const CLOCK_MS = 15000;
  const RESULTS_SHOWN = 8;
  const EXTENSIONS = [".txt", ".md", ".pdf"];
  const MB = 1024 * 1024;

  const NETWORK_TEXT = "Can't reach the server. Check your connection and try again.";
  const TIMEOUT_TEXT = "That took too long. Try again in a moment.";
  const ENDED_TEXT = "This session has ended: it was idle too long, or it was already deleted. Add your files again to start a new one.";

  /* ---------- helpers ---------- */

  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function empty(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function clean(text) {
    return String(text).split(/\s+/).filter(Boolean).join(" ");
  }

  function shortName(name) {
    const text = String(name);
    return text.length > 60 ? text.slice(0, 57) + "..." : text;
  }

  function formatSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < MB) return Math.round(bytes / 1024) + " KB";
    return (bytes / MB).toFixed(1) + " MB";
  }

  function calmMotion() {
    return !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  function list(value) {
    return Array.isArray(value) ? value : [];
  }

  /* ---------- talking to the server ---------- */

  async function call(method, path, options) {
    const opts = options || {};
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), opts.timeout || QUICK_MS);
    const headers = {};
    let body;
    if (opts.token) headers["Authorization"] = "Bearer " + opts.token;
    if (opts.json !== undefined) {
      headers["Content-Type"] = "application/json";
      body = JSON.stringify(opts.json);
    } else if (opts.file) {
      headers["Content-Type"] = "application/octet-stream";
      body = opts.file;
    }
    try {
      const response = await fetch(path, {
        method: method, headers: headers, body: body, signal: controller.signal,
        cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer",
      });
      let data = null;
      if (response.status !== 204) {
        try { data = await response.json(); } catch (e) { data = null; }
      }
      return { status: response.status, ok: response.ok, data: data, aborted: false };
    } catch (e) {
      return { status: 0, ok: false, data: null, aborted: !!(e && e.name === "AbortError") };
    } finally {
      clearTimeout(timer);
    }
  }

  // The words to show when a call did not work. Server messages are fixed sentences, safe to show as they are.
  function describe(result) {
    if (result.status === 0) return result.aborted ? TIMEOUT_TEXT : NETWORK_TEXT;
    const data = result.data;
    if (data && Array.isArray(data.details) && data.details.length) {
      const reasons = data.details.map((d) => (d && typeof d.message === "string" ? d.message : "")).filter(Boolean);
      if (reasons.length) return "Check your input: " + reasons.join("; ") + ".";
    }
    if (data && typeof data.error === "string" && data.error) return data.error;
    if (result.status === 413) return "That is too large.";
    if (result.status === 429) return "Too many requests. Wait a minute and try again.";
    if (result.status >= 500) return "The server had a problem. Try again later.";
    return "Something went wrong (code " + result.status + ").";
  }

  /* ---------- showing results ---------- */

  function showWorking(container, text) {
    empty(container);
    container.appendChild(make("p", "status working", text));
  }

  function showProblem(container, text) {
    empty(container);
    container.appendChild(make("p", "problem", text));
  }

  const timers = new WeakMap();

  // Light up one source slip for a moment, so the reader sees which source a stamp points to.
  function flash(slip) {
    list(Array.from(slip.parentNode.querySelectorAll(".hit"))).forEach((other) => {
      other.classList.remove("hit");
      clearTimeout(timers.get(other));
    });
    slip.classList.add("hit");
    slip.scrollIntoView({ block: "nearest", behavior: calmMotion() ? "auto" : "smooth" });
    timers.set(slip, setTimeout(() => slip.classList.remove("hit"), 2200));
  }

  function stamp(number, slip, position) {
    const button = make("button", "stamp r" + (position % 3), number);
    button.type = "button";
    button.setAttribute("aria-label", "Show source " + number);
    button.addEventListener("click", () => flash(slip));
    return button;
  }

  // Put the answer in the paragraph: ordinary text stays text, and each [n] that names a real source becomes a stamp.
  function fillAnswer(target, answer, slips) {
    const citation = /\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]/g;
    let last = 0;
    let used = 0;
    let match;
    while ((match = citation.exec(answer)) !== null) {
      target.appendChild(document.createTextNode(answer.slice(last, match.index)));
      match[1].split(",").forEach((raw) => {
        const key = String(parseInt(raw.trim(), 10));
        if (Object.prototype.hasOwnProperty.call(slips, key)) {
          target.appendChild(stamp(key, slips[key], used));
          used += 1;
        } else {
          target.appendChild(document.createTextNode("[" + raw.trim() + "]"));
        }
      });
      last = match.index + match[0].length;
    }
    target.appendChild(document.createTextNode(answer.slice(last)));
  }

  const PROBLEM_WORDS = {
    uncited: "cites no source",
    invalid_citation: "cites a source number that does not exist",
    weak_support: "uses words its cited source does not contain",
  };

  function checkView(check) {
    const box = make("div");
    if (!check.checked) {
      const none = make("p", "verdict");
      none.appendChild(make("strong", "", "Word check: not run."));
      none.appendChild(document.createTextNode(" There was no answer to check."));
      box.appendChild(none);
    } else if (check.ok) {
      const passed = make("p", "verdict ok");
      passed.appendChild(make("strong", "", "Word check passed."));
      passed.appendChild(document.createTextNode(
        " Each sentence cites a real source and shares most of its words with it. " +
        "This compares words, not meaning, so it cannot prove a claim is true."));
      box.appendChild(passed);
    } else {
      const share = typeof check.threshold === "number" ? Math.round(check.threshold * 100) : 80;
      const failed = make("p", "verdict warn");
      failed.appendChild(make("strong", "", "Word check found problems."));
      failed.appendChild(document.createTextNode(
        " Read these sentences with care. A sentence passes when it cites a real source that contains at least " +
        share + "% of its words."));
      box.appendChild(failed);
      // The server lists one entry per problem, so a sentence with two problems comes twice: show it once.
      const grouped = [];
      const known = {};
      list(check.problems).forEach((problem) => {
        const sentence = String((problem && problem.sentence) || "");
        const reason = PROBLEM_WORDS[problem && problem.code] || "could not be checked";
        if (!Object.prototype.hasOwnProperty.call(known, sentence)) {
          known[sentence] = { sentence: sentence, reasons: [] };
          grouped.push(known[sentence]);
        }
        if (known[sentence].reasons.indexOf(reason) === -1) known[sentence].reasons.push(reason);
      });
      const flags = make("ul", "flags");
      grouped.forEach((entry) => {
        flags.appendChild(make("li", "", "\u201c" + entry.sentence + "\u201d: " + entry.reasons.join("; ") + "."));
      });
      box.appendChild(flags);
    }
    return box;
  }

  // The answer, its check, and the sources it cites. idWord labels where a source came from.
  function answerView(data, idWord) {
    const wrap = make("div");
    const typed = make("article", "typed");
    typed.appendChild(make("p", "out-title", "Answer"));

    const sources = list(data.sources);
    const sourceList = make("ol", "slips sources");
    const slips = {};
    sources.forEach((source) => {
      const number = String(source.number);
      const slip = make("li", "slip");
      slip.appendChild(make("span", "slip-no", number));
      slip.appendChild(make("h4", "slip-title", source.title ? String(source.title) : "Untitled"));
      slip.appendChild(make("p", "slip-id", idWord + " " + String(source.doc_id)));
      sourceList.appendChild(slip);
      slips[number] = slip;
    });

    const text = make("p", "answer-text");
    fillAnswer(text, String(data.answer || ""), slips);
    typed.appendChild(text);

    if (data.truncated) {
      typed.appendChild(make("p", "verdict", "The answer was cut off because it reached the length limit."));
    }
    typed.appendChild(make("p", "verdict", data.sent_to
      ? "Written by " + data.sent_to + " from the sources below."
      : "Nothing was sent to Google: no matching passages were found."));
    typed.appendChild(checkView(data.citation_check || {}));
    wrap.appendChild(typed);

    if (sources.length) {
      const block = make("div", "sources-wrap");
      block.appendChild(make("h3", "out-title", "Sources"));
      block.appendChild(sourceList);
      wrap.appendChild(block);
    }
    return wrap;
  }

  function resultsView(data) {
    const wrap = make("div");
    const found = list(data.results);
    if (!found.length) {
      wrap.appendChild(make("p", "empty", "No papers matched that."));
      return wrap;
    }
    wrap.appendChild(make("h3", "out-title", "Papers found"));
    const ordered = make("ol", "slips results");
    found.forEach((paper) => {
      const slip = make("li", "slip");
      slip.appendChild(make("span", "slip-no", String(paper.rank)));
      slip.appendChild(make("h4", "slip-title", paper.title ? String(paper.title) : "Untitled"));
      if (paper.snippet) slip.appendChild(make("p", "slip-text", String(paper.snippet)));
      slip.appendChild(make("p", "slip-id", "SciFact paper " + String(paper.doc_id)));
      ordered.appendChild(slip);
    });
    wrap.appendChild(ordered);
    return wrap;
  }

  /* ---------- the SciFact tab ---------- */

  const papersForm = $("papers-form");
  let papersBusy = false;

  function setPapersBusy(busy) {
    papersBusy = busy;
    Array.from(papersForm.querySelectorAll("button[type=submit]")).forEach((button) => { button.disabled = busy; });
  }

  papersForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (papersBusy) return;
    const out = $("papers-out");
    const question = clean($("papers-q").value);
    if (!question) {
      showProblem(out, "Type a question first.");
      return;
    }
    const asking = !!(event.submitter && event.submitter.value === "ask");
    setPapersBusy(true);
    showWorking(out, asking ? "Finding sources and writing an answer." : "Searching.");
    const result = asking
      ? await call("POST", "/ask", { json: { question: question }, timeout: ASK_MS })
      : await call("POST", "/search", { json: { query: question, top_k: RESULTS_SHOWN } });
    setPapersBusy(false);
    if (!result.ok || !result.data) {
      showProblem(out, describe(result));
      return;
    }
    empty(out);
    out.appendChild(asking ? answerView(result.data, "SciFact paper") : resultsView(result.data));
  });

  $("examples").addEventListener("click", (event) => {
    const button = event.target.closest ? event.target.closest(".example") : null;
    if (!button) return;
    const field = $("papers-q");
    field.value = button.textContent;
    field.focus();
  });

  /* ---------- the tabs ---------- */

  const tabPapers = $("tab-papers");
  const tabFiles = $("tab-files");

  function selectTab(chosen) {
    [tabPapers, tabFiles].forEach((tab) => {
      const on = tab === chosen;
      tab.setAttribute("aria-selected", on ? "true" : "false");
      tab.tabIndex = on ? 0 : -1;
      $(tab.getAttribute("aria-controls")).hidden = !on;
    });
  }

  [tabPapers, tabFiles].forEach((tab) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (event) => {
      const visible = [tabPapers, tabFiles].filter((t) => !t.hidden);
      const at = visible.indexOf(tab);
      let next = null;
      if (event.key === "ArrowRight") next = visible[(at + 1) % visible.length];
      else if (event.key === "ArrowLeft") next = visible[(at - 1 + visible.length) % visible.length];
      else if (event.key === "Home") next = visible[0];
      else if (event.key === "End") next = visible[visible.length - 1];
      if (next) {
        event.preventDefault();
        selectTab(next);
        next.focus();
      }
    });
  });

  /* ---------- the files tab ---------- */

  class Failure extends Error {}

  const limits = { maxFiles: 5, maxFile: 2 * MB, maxTotal: 5 * MB };
  let chosen = [];
  let session = null;                 // { token, created, lastUsed, idle, maxAge } while a session is open
  let filesBusy = false;
  let asking = false;
  let clock = null;

  const consent = $("consent");
  const fileInput = $("file-input");
  const uploadButton = $("upload-btn");
  const statusLine = $("files-status");

  function setStatus(text, kind) {
    statusLine.className = "status" + (kind ? " " + kind : "");
    statusLine.textContent = text || "";
  }

  function refreshControls() {
    consent.disabled = filesBusy;
    fileInput.disabled = filesBusy;
    uploadButton.disabled = filesBusy || !chosen.length || !consent.checked;
    Array.from($("file-list").querySelectorAll("button")).forEach((button) => { button.disabled = filesBusy; });
  }

  function renderChosen() {
    const target = $("file-list");
    empty(target);
    chosen.forEach((file, index) => {
      const row = make("li");
      row.appendChild(make("span", "name", shortName(file.name)));
      const side = make("span");
      side.appendChild(make("span", "size", formatSize(file.size)));
      const remove = make("button", "", "remove");
      remove.type = "button";
      remove.setAttribute("aria-label", "Remove " + shortName(file.name));
      remove.dataset.index = String(index);
      side.appendChild(remove);
      row.appendChild(side);
      target.appendChild(row);
    });
    refreshControls();
  }

  function addFiles(picked) {
    const problems = [];
    Array.from(picked).forEach((file) => {
      const lower = file.name.toLowerCase();
      const label = "\u201c" + shortName(file.name) + "\u201d";
      if (!EXTENSIONS.some((extension) => lower.endsWith(extension))) {
        problems.push(label + " is not a .txt, .md or .pdf file.");
      } else if (file.size === 0) {
        problems.push(label + " is empty.");
      } else if (file.size > limits.maxFile) {
        problems.push(label + " is larger than " + limits.maxFile / MB + " MB.");
      } else if (chosen.some((have) => have.name === file.name && have.size === file.size)) {
        return;
      } else if (chosen.length >= limits.maxFiles) {
        problems.push("You can add at most " + limits.maxFiles + " files.");
      } else if (chosen.reduce((sum, have) => sum + have.size, 0) + file.size > limits.maxTotal) {
        problems.push(label + " would take the files over " + limits.maxTotal / MB + " MB in all.");
      } else {
        chosen.push(file);
      }
    });
    setStatus(Array.from(new Set(problems)).join(" "), problems.length ? "problem" : "");
    renderChosen();
  }

  fileInput.addEventListener("change", () => {
    addFiles(fileInput.files);
    fileInput.value = "";
  });

  $("file-list").addEventListener("click", (event) => {
    const button = event.target.closest ? event.target.closest("button") : null;
    if (!button || filesBusy) return;
    chosen.splice(Number(button.dataset.index), 1);
    setStatus("");
    renderChosen();
  });

  consent.addEventListener("change", refreshControls);

  function now() {
    return performance.now();
  }

  function stopClock() {
    if (clock !== null) clearInterval(clock);
    clock = null;
  }

  function touch() {
    if (session) session.lastUsed = now();
  }

  // Put the files tab back to the start. The message says why.
  function resetFiles(message, kind) {
    session = null;
    stopClock();
    chosen = [];
    consent.checked = false;
    $("files-q").value = "";
    empty($("files-out"));
    $("files-ready").hidden = true;
    $("files-setup").hidden = false;
    setStatus(message, kind);
    renderChosen();
  }

  function remainingMinutes() {
    const left = Math.min(session.lastUsed + session.idle, session.created + session.maxAge) - now();
    return left <= 0 ? 0 : Math.ceil(left / 60000);
  }

  function tick() {
    if (!session) return;
    const minutes = remainingMinutes();
    if (minutes === 0) {
      call("DELETE", "/session", { token: session.token });
      resetFiles("Your session timed out and your files were deleted from the server.", "");
      return;
    }
    $("session-clock").textContent = "If you do nothing, this session and your files are deleted in about " +
      minutes + (minutes === 1 ? " minute." : " minutes.");
  }

  function beginSession(token, started, indexed) {
    const idle = Number(started.idle_seconds) * 1000;
    const maxAge = Number(started.max_age_seconds) * 1000;
    session = { token: token, created: now(), lastUsed: now(), idle: idle > 0 ? idle : 900000, maxAge: maxAge > 0 ? maxAge : 3600000 };
    const names = list(indexed.names).map((name) => shortName(name)).join(", ");
    const duplicates = Number(indexed.duplicates) || 0;
    $("ready-line").textContent = "Asking about: " + names + ". " + indexed.passages + " passages" +
      (duplicates ? ", " + duplicates + " repeated " + (duplicates === 1 ? "passage" : "passages") + " left out" : "") + ".";
    empty($("files-out"));
    $("files-setup").hidden = true;
    $("files-ready").hidden = false;
    setStatus("");
    stopClock();
    clock = setInterval(tick, CLOCK_MS);
    tick();
    $("files-q").focus();
  }

  async function upload() {
    if (filesBusy || !chosen.length || !consent.checked) return;
    filesBusy = true;
    refreshControls();
    let token = null;
    try {
      setStatus("Starting a private session.", "working");
      const started = await call("POST", "/session");
      if (!started.ok || !started.data || !started.data.token) throw new Failure(describe(started));
      token = started.data.token;
      for (let i = 0; i < chosen.length; i += 1) {
        const file = chosen[i];
        setStatus("Uploading " + shortName(file.name) + " (" + (i + 1) + " of " + chosen.length + ").", "working");
        const sent = await call("PUT", "/session/files?name=" + encodeURIComponent(file.name),
          { token: token, file: file, timeout: UPLOAD_MS });
        if (!sent.ok) throw new Failure("\u201c" + shortName(file.name) + "\u201d: " + describe(sent));
      }
      setStatus("Reading and indexing your files. This can take up to a minute.", "working");
      const indexed = await call("POST", "/session/index", { token: token, timeout: INDEX_MS });
      if (!indexed.ok || !indexed.data) throw new Failure(describe(indexed));
      beginSession(token, started.data, indexed.data);
    } catch (error) {
      if (token) await call("DELETE", "/session", { token: token });
      setStatus(error instanceof Failure ? error.message : "Something went wrong. Try again.", "problem");
    } finally {
      filesBusy = false;
      refreshControls();
    }
  }

  uploadButton.addEventListener("click", upload);

  $("files-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (asking || !session) return;
    const out = $("files-out");
    const question = clean($("files-q").value);
    if (!question) {
      showProblem(out, "Type a question first.");
      return;
    }
    asking = true;
    Array.from($("files-form").querySelectorAll("button[type=submit]")).forEach((button) => { button.disabled = true; });
    showWorking(out, "Finding passages and writing an answer.");
    const result = await call("POST", "/session/ask", { token: session.token, json: { question: question }, timeout: ASK_MS });
    asking = false;
    Array.from($("files-form").querySelectorAll("button[type=submit]")).forEach((button) => { button.disabled = false; });
    if (result.status === 401) {
      resetFiles(ENDED_TEXT, "problem");
      return;
    }
    if (result.status !== 0) touch();
    if (!result.ok || !result.data) {
      showProblem(out, describe(result));
      return;
    }
    empty(out);
    out.appendChild(answerView(result.data, "passage"));
  });

  $("end-btn").addEventListener("click", async () => {
    if (!session) return;
    const button = $("end-btn");
    button.disabled = true;
    const result = await call("DELETE", "/session", { token: session.token });
    button.disabled = false;
    if (result.ok || result.status === 401) {
      resetFiles("Your session was ended and your files were deleted from the server.", "");
    } else {
      resetFiles("The server could not be reached to delete your files. It will delete them itself after " +
        "15 minutes without use.", "problem");
    }
  });

  // Leaving the page: ask the server to delete the session now rather than wait for the timeout.
  window.addEventListener("pagehide", () => {
    if (!session) return;
    try {
      fetch("/session", { method: "DELETE", headers: { "Authorization": "Bearer " + session.token },
        keepalive: true, credentials: "omit", referrerPolicy: "no-referrer" });
    } catch (e) { /* nothing more can be done while the page is closing */ }
  });

  /* ---------- start-up ---------- */

  async function start() {
    const health = await call("GET", "/health");
    if (!health.ok || !health.data) return;
    const documents = Number(health.data.documents);
    let line = "Ask a question about " + (documents > 0 ? documents.toLocaleString("en-US") + " " : "") +
      "scientific abstracts and get an answer with its sources.";
    if (health.data.uploads === true) {
      line += " You can also add your own files.";
      tabFiles.hidden = false;
    }
    $("lede").textContent = line;
  }

  renderChosen();
  start();
})();