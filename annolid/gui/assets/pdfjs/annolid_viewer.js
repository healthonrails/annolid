// Annolid PDF.js viewer runtime
// This file is generated from the embedded viewer and can be edited directly.

(() => {
  const assetBaseUrl = String(window.__annolidAssetBaseUrl || "").replace(/\/+$/, "");
  const pdfUrl = String(window.__annolidPdfUrl || "");
  const pdfBase64 = String(window.__annolidPdfBase64 || "");
  const pdfTitle = String(window.__annolidPdfTitle || "");

  document.addEventListener("DOMContentLoaded", async () => {
    try {
      if (typeof pdfjsLib === "undefined" || !pdfjsLib) {
        document.body.setAttribute("data-pdfjs-error", "pdfjsLib not loaded");
        return;
      }
      try {
        const workerUrl = assetBaseUrl
          ? `${assetBaseUrl}/pdfjs/annolid.worker.js`
          : ((typeof URL !== "undefined" && document.baseURI)
              ? (new URL("/pdfjs/annolid.worker.js", document.baseURI)).toString()
              : "/pdfjs/annolid.worker.js");
        if (pdfjsLib.GlobalWorkerOptions) {
          pdfjsLib.GlobalWorkerOptions.workerSrc = workerUrl;
        }
      } catch (e) { }
      window.__annolidPdfjsReady = true;

      const _speech = window.AnnolidPdfSpeech || {};

      window.__annolidSpans = [];
      window.__annolidSpanCounter = 0;
      window.__annolidSelectionSpans = [];
      window.__annolidSpanMeta = {};
      window.__annolidPages = {};
      window.__annolidTts = {
        sentenceIndices: [],
        sentenceSlices: null,
        sentenceRects: null,
        wordIndex: null,
        wordRects: null,
        keywordRects: null,
        activeIsKeyword: false,
        lastPages: [],
        activeMeta: null,
        rafId: 0,
        sessionId: 0,
      };
      window.__annolidKeywordConfig = {
        keywords: [],
        enabled: true,
        autoKeywords: false,
      };
      window.__annolidMarks = { tool: "select", color: "#ffb300", size: 10, undo: [], drawing: null };
      window.__annolidReaderEnabled = window.__annolidReaderEnabled || false;
      window.__annolidReaderState = "idle";
      window.__annolidSkipFillers = window.__annolidSkipFillers !== false;
      window.__annolidOcrAssistEnabled = window.__annolidOcrAssistEnabled !== false;
      window.__annolidBgOcrInFlight = false;
      window.__annolidBgOcrTimer = null;
      window.__annolidPageTextQuality = {};
      window.__annolidFindState = {
        open: false,
        query: "",
        matches: [],
        activeIndex: -1,
        searchGen: 0,
      };
      window.__annolidOcrPages = (window.__annolidOcrPages && typeof window.__annolidOcrPages === "object")
        ? window.__annolidOcrPages
        : {};
      window.__annolidOcrRequestedPages = {};
      window.__annolidPendingOcrRead = null;
      window.__annolidPageKeywordRectsCache = {};
      window.__annolidParagraphsByPage = {};
      window.__annolidParagraphs = [];
      window.__annolidParagraphOffsets = {};
      window.__annolidParagraphTotal = 0;

      function _annolidOrderSpanIndicesForReading(indices) {
        if (typeof _speech.orderSpanIndicesForReading === "function") {
          return _speech.orderSpanIndicesForReading(indices, _annolidGetSpanMeta);
        }
        return Array.isArray(indices) ? Array.from(new Set(indices)) : [];
      }

      window.__annolidSplitTextIntoSentenceRanges = function (text) {
        if (typeof _speech.splitTextIntoSentenceRanges === "function") {
          return _speech.splitTextIntoSentenceRanges(text);
        }
        const s = String(text || "").trim();
        return s ? [[0, s.length]] : [];
      };

      window.__annolidSplitParagraphIntoSentences = function (para) {
        try {
          const spansRaw = (para && Array.isArray(para.spans))
            ? para.spans.filter((n) => Number.isInteger(n))
            : [];
          if (!spansRaw.length) return [];
          const spans = _annolidOrderSpanIndicesForReading(spansRaw);
          const nodes = window.__annolidSpans || [];
          const resolvedPageNum = (parseInt(para.pageNum || para.page || 0, 10) || 0);
          const entries = [];
          for (let i = 0; i < spans.length; i++) {
            const idx = spans[i];
            const node = nodes[idx];
            if (!node) continue;
            entries.push({ idx, rawText: String(node.textContent || "") });
          }
          if (!entries.length) return [];
          const stripFillers = window.__annolidSkipFillers !== false;
          if (typeof _speech.splitParagraphEntriesIntoSentences === "function") {
            return _speech.splitParagraphEntriesIntoSentences(entries, resolvedPageNum, stripFillers);
          }
          const fallbackText = (typeof _speech.cleanTextForSpeech === "function")
            ? _speech.cleanTextForSpeech(entries.map((e) => e.rawText).join(" "), stripFillers)
            : _annolidNormalizeText(entries.map((e) => e.rawText).join(" "));
          const speakable = (typeof _speech.isSpeakableText === "function")
            ? _speech.isSpeakableText(fallbackText)
            : !!fallbackText;
          return (fallbackText && speakable)
            ? [{ text: fallbackText, spans: spans.slice(), pageNum: resolvedPageNum }]
            : [];
        } catch (e) {
          return [];
        }
      };
      window.__annolidBridge = null;
      const annolidPdfKey = String(window.__annolidPdfKey || "");
      const annolidStorageKey = annolidPdfKey ? ("annolidPdfState:" + annolidPdfKey) : "";
      const annolidNowMs = () => (Date.now ? Date.now() : (new Date()).getTime());
      const annolidSafeJsonParse = (raw) => {
        try {
          const obj = JSON.parse(raw || "");
          return (obj && typeof obj === "object") ? obj : null;
        } catch (e) {
          return null;
        }
      };
      function _annolidGetStoredUserState() {
        if (!annolidStorageKey) return null;
        try {
          return annolidSafeJsonParse(localStorage.getItem(annolidStorageKey));
        } catch (e) {
          return null;
        }
      }
      function _annolidSetStoredUserState(state) {
        if (!annolidStorageKey) return;
        try {
          localStorage.setItem(annolidStorageKey, JSON.stringify(state || {}));
        } catch (e) { }
      }
      function _annolidPickNewestState(a, b) {
        const aa = (a && typeof a.updatedAt === "number") ? a.updatedAt : 0;
        const bb = (b && typeof b.updatedAt === "number") ? b.updatedAt : 0;
        return (bb >= aa) ? b : a;
      }
      function _annolidNormalizeUserState(state) {
        const out = (state && typeof state === "object") ? state : {};
        if (!out.version) out.version = 1;
        if (!out.updatedAt) out.updatedAt = annolidNowMs() / 1000.0;
        if (!out.reading) out.reading = {};
        if (!Array.isArray(out.bookmarks)) out.bookmarks = [];
        if (!Array.isArray(out.notes)) out.notes = [];
        if (!out.marks) out.marks = {};
        if (!out.tool) out.tool = {};
        return out;
      }
      function _annolidMergeUserState(base, incoming) {
        const out = Object.assign({}, base || {});
        if (incoming && typeof incoming === "object") {
          for (const k of Object.keys(incoming)) out[k] = incoming[k];
        }
        return out;
      }
      window.__annolidRenderedPages = 0;
      window.__annolidPdfLoaded = false;
      window.__annolidLinkTargets = {};
      window.__annolidLinkTargetCounter = 0;

      if (window.qt && window.qt.webChannelTransport && typeof QWebChannel !== "undefined") {
        try {
          new QWebChannel(window.qt.webChannelTransport, function (channel) {
            window.__annolidBridge = channel.objects.annolidBridge || null;
            try {
              const bridge = window.__annolidBridge;
              if (bridge && typeof bridge.onPageChanged === "function" && window.__annolidTotalPages) {
                const cur = (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1;
                bridge.onPageChanged(parseInt(cur, 10) || 1, parseInt(window.__annolidTotalPages, 10) || 1);
              }
            } catch (e) { }
          });
        } catch (e) {
          window.__annolidBridge = null;
        }
      }
      function _annolidWaitForBridge(timeoutMs) {
        const limit = Math.max(50, parseInt(timeoutMs || 0, 10) || 900);
        const start = annolidNowMs();
        return new Promise((resolve) => {
          function tick() {
            const bridge = window.__annolidBridge;
            if (bridge && typeof bridge === "object") {
              resolve(bridge);
              return;
            }
            if (annolidNowMs() - start > limit) {
              resolve(null);
              return;
            }
            setTimeout(tick, 50);
          }
          tick();
        });
      }
      function _annolidFetchBridgeUserState() {
        if (!annolidPdfKey) return Promise.resolve(null);
        return _annolidWaitForBridge(1200).then((bridge) => {
          if (!bridge || typeof bridge.getUserState !== "function") return null;
          return new Promise((resolve) => {
            try {
              bridge.getUserState(annolidPdfKey, function (result) {
                resolve((result && typeof result === "object") ? result : null);
              });
            } catch (e) {
              resolve(null);
            }
          });
        });
      }
      function _annolidSendBridgeUserState(state) {
        if (!annolidPdfKey) return;
        const bridge = window.__annolidBridge;
        if (!bridge || typeof bridge.saveUserState !== "function") return;
        try {
          bridge.saveUserState({ pdfKey: annolidPdfKey, state: state || {} });
        } catch (e) { }
      }
      function _annolidClearBridgeUserState() {
        if (!annolidPdfKey) return;
        const bridge = window.__annolidBridge;
        if (!bridge || typeof bridge.clearUserState !== "function") return;
        try {
          bridge.clearUserState(annolidPdfKey);
        } catch (e) { }
      }

      function _annolidHexToRgba(hex, alpha) {
        const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex || "");
        if (!m) return `rgba(255, 179, 0, ${alpha})`;
        const r = parseInt(m[1], 16);
        const g = parseInt(m[2], 16);
        const b = parseInt(m[3], 16);
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
      }

      function _annolidSetupHiDpiCanvas(canvas, cssWidth, cssHeight) {
        const dpr = (window.devicePixelRatio || 1);
        const w = Math.max(1, Math.round(cssWidth * dpr));
        const h = Math.max(1, Math.round(cssHeight * dpr));
        canvas.width = w;
        canvas.height = h;
        canvas.style.width = cssWidth + "px";
        canvas.style.height = cssHeight + "px";
        const ctx = canvas.getContext("2d");
        if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        return { ctx, dpr };
      }

      function _annolidClearCanvas(canvas, ctx, dpr) {
        if (!canvas || !ctx) return;
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      function _annolidGetPageState(pageNum) {
        const key = String(pageNum);
        let state = window.__annolidPages[key];
        if (!state) {
          state = {
            pageNum,
            pageDiv: null,
            width: 0,
            height: 0,
            dpr: 1,
            ttsCanvas: null,
            ttsCtx: null,
            markCanvas: null,
            markCtx: null,
            marks: { highlights: [], strokes: [] },
          };
          window.__annolidPages[key] = state;
        }
        if (!state.marks) state.marks = { highlights: [], strokes: [] };
        if (!state.marks.highlights) state.marks.highlights = [];
        if (!state.marks.strokes) state.marks.strokes = [];
        return state;
      }

      function _annolidPointFromEvent(ev, canvas) {
        const rect = canvas.getBoundingClientRect();
        const x = (ev.clientX - rect.left) * (canvas.width / rect.width) / (window.devicePixelRatio || 1);
        const y = (ev.clientY - rect.top) * (canvas.height / rect.height) / (window.devicePixelRatio || 1);
        return { x, y };
      }

      function _annolidStrokeAlpha(tool) {
        if (tool === "highlighter") return 0.28;
        return 0.92;
      }

      function _annolidDrawStrokeSegment(ctx, from, to, tool, color, size) {
        if (!ctx || !from || !to) return;
        ctx.save();
        ctx.globalAlpha = _annolidStrokeAlpha(tool);
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(1, size);
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        if (tool === "highlighter") {
          try { ctx.globalCompositeOperation = "multiply"; } catch (e) { }
        }
        ctx.beginPath();
        ctx.moveTo(from.x, from.y);
        ctx.lineTo(to.x, to.y);
        ctx.stroke();
        ctx.restore();
      }

      function _annolidRenderMarks(pageNum) {
        const state = _annolidGetPageState(pageNum);
        if (!state || !state.markCanvas || !state.markCtx) return;
        _annolidClearCanvas(state.markCanvas, state.markCtx, state.dpr || 1);
        for (const hl of (state.marks.highlights || [])) {
          const fill = _annolidHexToRgba(hl.color || "#ffb300", hl.alpha || 0.28);
          const rects = hl.rects || [];
          state.markCtx.save();
          state.markCtx.fillStyle = fill;
          for (const r of rects) {
            const pad = 1.5;
            state.markCtx.fillRect(
              Math.max(0, r.x - pad),
              Math.max(0, r.y - pad),
              Math.max(0, r.w + pad * 2),
              Math.max(0, r.h + pad * 2),
            );
          }
          state.markCtx.restore();
        }
        for (const stroke of (state.marks.strokes || [])) {
          const points = stroke.points || [];
          for (let i = 1; i < points.length; i++) {
            _annolidDrawStrokeSegment(
              state.markCtx,
              points[i - 1],
              points[i],
              stroke.tool,
              stroke.color,
              stroke.size,
            );
          }
        }
      }

      function _annolidGetSpanMeta(idx) {
        if (window.__annolidSpanMeta && window.__annolidSpanMeta[idx]) {
          const cached = window.__annolidSpanMeta[idx];
          if (cached && isFinite(cached.x) && isFinite(cached.y) && isFinite(cached.w) && isFinite(cached.h) && cached.w > 0 && cached.h > 0) {
            return cached;
          }
        }
        const spans = window.__annolidSpans || [];
        const span = spans[idx];
        if (!span) return null;
        const pageDiv = span.closest ? span.closest(".page") : null;
        if (!pageDiv) return null;
        const pageNumRaw = pageDiv.getAttribute("data-page-number") || "0";
        const pageNum = parseInt(pageNumRaw, 10) || 0;
        const pageRect = pageDiv.getBoundingClientRect();
        let spanRect = null;
        try { spanRect = span.getBoundingClientRect(); } catch (e) { spanRect = null; }
        if (!spanRect || !isFinite(spanRect.width) || !isFinite(spanRect.height) || spanRect.width <= 0 || spanRect.height <= 0) {
          try {
            const rects = span.getClientRects ? span.getClientRects() : [];
            for (let i = 0; i < rects.length; i++) {
              const r = rects[i];
              if (r && isFinite(r.width) && isFinite(r.height) && r.width > 0 && r.height > 0) {
                spanRect = r;
                break;
              }
            }
          } catch (e) {
            spanRect = null;
          }
        }
        if (!spanRect || !isFinite(spanRect.width) || !isFinite(spanRect.height) || spanRect.width <= 0 || spanRect.height <= 0) return null;
        const meta = {
          pageNum,
          x: spanRect.left - pageRect.left,
          y: spanRect.top - pageRect.top,
          w: spanRect.width,
          h: spanRect.height,
        };
        if (window.__annolidSpanMeta && isFinite(meta.w) && isFinite(meta.h) && meta.w > 0 && meta.h > 0) {
          window.__annolidSpanMeta[idx] = meta;
        }
        return meta;
      }

      function _annolidEnsureTtsState() {
        if (!window.__annolidTts || typeof window.__annolidTts !== "object") {
          window.__annolidTts = {
            sentenceIndices: [],
            sentenceSlices: null,
            wordIndex: null,
            wordRects: null,
            keywordRects: null,
            activeIsKeyword: false,
            lastPages: [],
            activeMeta: null,
            rafId: 0,
            timerId: null,
            sessionId: 0,
          };
        }
        return window.__annolidTts;
      }

      function _annolidCancelSpeechAnimation() {
        const tts = _annolidEnsureTtsState();
        if (tts.rafId) {
          try { cancelAnimationFrame(tts.rafId); } catch (e) { }
          tts.rafId = 0;
        }
        if (tts.timerId) {
          try { clearTimeout(tts.timerId); } catch (e) { }
          tts.timerId = null;
        }
      }

      function _annolidFillRoundedRect(ctx, x, y, w, h, radius) {
        if (!ctx || w <= 0 || h <= 0) return;
        const r = Math.max(0, Math.min(radius || 0, w * 0.5, h * 0.5));
        ctx.beginPath();
        ctx.moveTo(x + r, y);
        ctx.lineTo(x + w - r, y);
        ctx.quadraticCurveTo(x + w, y, x + w, y + r);
        ctx.lineTo(x + w, y + h - r);
        ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
        ctx.lineTo(x + r, y + h);
        ctx.quadraticCurveTo(x, y + h, x, y + h - r);
        ctx.lineTo(x, y + r);
        ctx.quadraticCurveTo(x, y, x + r, y);
        ctx.closePath();
        ctx.fill();
      }

      function _annolidStrokeRoundedRect(ctx, x, y, w, h, radius) {
        if (!ctx || w <= 0 || h <= 0) return;
        const r = Math.max(0, Math.min(radius || 0, w * 0.5, h * 0.5));
        ctx.beginPath();
        ctx.moveTo(x + r, y);
        ctx.lineTo(x + w - r, y);
        ctx.quadraticCurveTo(x + w, y, x + w, y + r);
        ctx.lineTo(x + w, y + h - r);
        ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
        ctx.lineTo(x + r, y + h);
        ctx.quadraticCurveTo(x, y + h, x, y + h - r);
        ctx.lineTo(x, y + r);
        ctx.quadraticCurveTo(x, y, x + r, y);
        ctx.closePath();
        ctx.stroke();
      }

      function _annolidGetSpanSubRangeRects(spanIdx, charStart, charEnd) {
        const spans = window.__annolidSpans || [];
        const span = spans[spanIdx];
        if (!span) return [];
        const pageDiv = span.closest ? span.closest(".page") : null;
        if (!pageDiv) return [];
        const pageNum = parseInt(pageDiv.getAttribute("data-page-number") || "0", 10) || 0;
        if (!pageNum) return [];
        const text = String(span.textContent || "");
        const len = text.length;
        const s0 = Math.max(0, Math.min(len, parseInt(charStart || 0, 10) || 0));
        const e0 = (charEnd == null) ? len : Math.max(s0, Math.min(len, parseInt(charEnd, 10) || 0));
        if (e0 <= s0) return [];

        const pageRect = pageDiv.getBoundingClientRect();
        // Fast path for exact full-span highlight (or full OCR word ignoring trailing copy-space)
        const cachedMeta = _annolidGetSpanMeta(spanIdx);
        if (s0 === 0 && e0 >= len) {
          return cachedMeta ? [cachedMeta] : [];
        }
        if (cachedMeta && cachedMeta.isOcrBox) {
          const trimmedFull = text.trim();
          const trimmedSlice = text.slice(s0, e0).trim();
          if (trimmedFull && trimmedSlice === trimmedFull) {
            return [cachedMeta];
          }
        }

        // Exact DOM Range measurement across text nodes inside the span.
        try {
          const walker = document.createTreeWalker(span, NodeFilter.SHOW_TEXT, null);
          let curNode = null;
          let pos = 0;
          let startNode = null, startOff = 0;
          let endNode = null, endOff = 0;
          while ((curNode = walker.nextNode())) {
            const val = curNode.nodeValue || "";
            const nextPos = pos + val.length;
            if (!startNode && s0 >= pos && s0 <= nextPos) {
              startNode = curNode;
              startOff = s0 - pos;
            }
            if (e0 >= pos && e0 <= nextPos) {
              endNode = curNode;
              endOff = e0 - pos;
              break;
            }
            pos = nextPos;
          }
          if (startNode && endNode) {
            const range = document.createRange();
            range.setStart(startNode, startOff);
            range.setEnd(endNode, endOff);
            const rawRects = range.getClientRects ? range.getClientRects() : [];
            const out = [];
            for (let i = 0; i < rawRects.length; i++) {
              const r = rawRects[i];
              if (!r || !isFinite(r.width) || !isFinite(r.height) || r.width <= 0.5 || r.height <= 0.5) continue;
              out.push({
                pageNum,
                x: r.left - pageRect.left,
                y: r.top - pageRect.top,
                w: r.width,
                h: r.height,
              });
            }
            if (out.length) return out;
          }
        } catch (e) { }

        // Proportional fallback if Range.getClientRects is unavailable or empty.
        const meta = _annolidGetSpanMeta(spanIdx);
        if (!meta || len <= 0) return [];
        const xStart = meta.x + (meta.w * (s0 / len));
        const width = Math.max(2, meta.w * ((e0 - s0) / len));
        return [{
          pageNum: meta.pageNum,
          x: xStart,
          y: meta.y,
          w: width,
          h: meta.h,
        }];
      }

      function _annolidInvalidatePageKeywordCache(pageNum) {
        if (!window.__annolidPageKeywordRectsCache) {
          window.__annolidPageKeywordRectsCache = {};
          return;
        }
        if (pageNum == null) {
          window.__annolidPageKeywordRectsCache = {};
        } else {
          delete window.__annolidPageKeywordRectsCache[String(pageNum)];
        }
      }

      function _annolidCollectPageKeywordRects(pageNum, keywords) {
        if (!keywords || !keywords.length || typeof _speech.findKeywordRanges !== "function") return [];
        const cacheKey = keywords.map((k) => String(k || "").toLowerCase()).join("\u0001");
        const cacheMap = window.__annolidPageKeywordRectsCache || (window.__annolidPageKeywordRectsCache = {});
        const cached = cacheMap[String(pageNum)];
        if (cached && cached.key === cacheKey) {
          return cached.rects;
        }
        const state = window.__annolidPages && window.__annolidPages[String(pageNum)];
        if (!state || !state.pageDiv) return [];
        const spanEls = state.pageDiv.querySelectorAll(".textLayer span");
        if (!spanEls || !spanEls.length) return [];
        const rects = [];
        for (let i = 0; i < spanEls.length; i++) {
          const el = spanEls[i];
          const text = String(el.textContent || "");
          if (!text.trim()) continue;
          const idx = parseInt(el.dataset && el.dataset.annolidIndex ? el.dataset.annolidIndex : "-1", 10);
          if (idx < 0) continue;
          const matches = _speech.findKeywordRanges(text, keywords);
          for (let m = 0; m < matches.length; m++) {
            const subRects = _annolidGetSpanSubRangeRects(idx, matches[m].start, matches[m].end);
            for (let r = 0; r < subRects.length; r++) rects.push(subRects[r]);
          }
        }
        cacheMap[String(pageNum)] = { key: cacheKey, rects };
        return rects;
      }

      function _annolidBuildSentenceWordModel(spanSlices, sentenceText, keywords, autoKeywords) {
        const nodes = window.__annolidSpans || [];
        const slices = Array.isArray(spanSlices) ? spanSlices : [];
        const sliceInputs = [];
        for (let i = 0; i < slices.length; i++) {
          const sl = slices[i];
          if (!sl || !Number.isInteger(sl.idx)) continue;
          const node = nodes[sl.idx];
          if (!node) continue;
          sliceInputs.push({
            idx: sl.idx,
            rawText: String(node.textContent || ""),
            startOffset: sl.startOffset,
            endOffset: sl.endOffset,
          });
        }

        const joined = (typeof _speech.buildJoinedSpanModel === "function")
          ? _speech.buildJoinedSpanModel(sliceInputs)
          : null;
        const combined = joined ? joined.combined : "";

        const effectiveKeywords = (typeof _speech.parseKeywords === "function")
          ? _speech.parseKeywords(keywords || [])
          : [];
        if (autoKeywords && typeof _speech.extractAutoKeywords === "function") {
          const autoTerms = _speech.extractAutoKeywords(combined || sentenceText || "", 4);
          for (let i = 0; i < autoTerms.length; i++) {
            const term = autoTerms[i];
            if (!effectiveKeywords.some((k) => k.toLowerCase() === term.toLowerCase())) {
              effectiveKeywords.push(term);
            }
          }
        }

        function mapCombinedRangeToRects(rangeStart, rangeEnd) {
          if (!joined) return [];
          const mappedSlices = joined.mapRangeToSpanSlices(rangeStart, rangeEnd);
          const rects = [];
          for (let i = 0; i < mappedSlices.length; i++) {
            const ms = mappedSlices[i];
            const subRects = _annolidGetSpanSubRangeRects(ms.idx, ms.startOffset, ms.endOffset);
            for (let r = 0; r < subRects.length; r++) rects.push(subRects[r]);
          }
          return rects;
        }

        const sentenceRects = [];
        for (let i = 0; i < slices.length; i++) {
          const sl = slices[i];
          if (!sl || !Number.isInteger(sl.idx)) continue;
          const rects = _annolidGetSpanSubRangeRects(sl.idx, sl.startOffset, sl.endOffset);
          for (let r = 0; r < rects.length; r++) sentenceRects.push(rects[r]);
        }

        const kwRanges = (effectiveKeywords.length && typeof _speech.findKeywordRanges === "function")
          ? _speech.findKeywordRanges(combined, effectiveKeywords)
          : [];
        const keywordRects = [];
        for (let i = 0; i < kwRanges.length; i++) {
          const rList = mapCombinedRangeToRects(kwRanges[i].start, kwRanges[i].end);
          for (let r = 0; r < rList.length; r++) keywordRects.push(rList[r]);
        }

        const rawTokens = (typeof _speech.tokenizeWords === "function")
          ? _speech.tokenizeWords(combined, effectiveKeywords)
          : [];
        const wordTokens = [];
        for (let i = 0; i < rawTokens.length; i++) {
          const tok = rawTokens[i];
          const rects = mapCombinedRangeToRects(tok.start, tok.end);
          if (!rects.length) continue;
          wordTokens.push({
            text: tok.text,
            weight: tok.weight,
            baseWeight: tok.baseWeight != null ? tok.baseWeight : tok.weight,
            isKeyword: !!tok.isKeyword,
            pauseStrength: Number(tok.pauseStrength) || 0,
            rects,
          });
        }
        return { sentenceRects, keywordRects, wordTokens, effectiveKeywords };
      }

      function _annolidRenderTts() {
        const tts = _annolidEnsureTtsState();
        const sentence = tts.sentenceIndices || [];
        const sentenceSlices = Array.isArray(tts.sentenceSlices) ? tts.sentenceSlices : null;
        const cachedSentenceRects = Array.isArray(tts.sentenceRects) ? tts.sentenceRects : null;
        const wordIndex = (tts.wordIndex === 0 || tts.wordIndex) ? tts.wordIndex : null;
        const wordRects = Array.isArray(tts.wordRects) ? tts.wordRects : null;
        const keywordRects = Array.isArray(tts.keywordRects) ? tts.keywordRects : null;
        const activeIsKeyword = !!tts.activeIsKeyword;
        const kwCfg = window.__annolidKeywordConfig || { keywords: [], enabled: true, autoKeywords: false };
        const persistentKeywords = (kwCfg.enabled && Array.isArray(kwCfg.keywords) && kwCfg.keywords.length)
          ? kwCfg.keywords
          : [];

        const pagesToDraw = {};
        function ensurePageEntry(pageNum) {
          const key = String(pageNum);
          if (!pagesToDraw[key]) {
            pagesToDraw[key] = { pageKeywords: [], findMatches: [], sentence: [], keywords: [], word: [] };
          }
          return pagesToDraw[key];
        }

        // In-document Find highlights (only drawn while the find bar has an active query)
        const findState = window.__annolidFindState;
        if (findState && findState.query && Array.isArray(findState.matches) && findState.matches.length) {
          const activeMatch = (findState.activeIndex >= 0 && findState.activeIndex < findState.matches.length)
            ? findState.matches[findState.activeIndex]
            : null;
          const allPages = window.__annolidPages || {};
          const renderedKeys = Object.keys(allPages);
          const qLower = findState.query.toLowerCase();
          for (let i = 0; i < renderedKeys.length; i++) {
            const pNum = parseInt(renderedKeys[i], 10) || 0;
            if (!pNum) continue;
            const st = allPages[renderedKeys[i]];
            if (!st || !st.ttsCanvas || !st.pageDiv) continue;
            const hasPageMatch = findState.matches.some((m) => m.pageNum === pNum);
            if (!hasPageMatch) continue;
            const spanEls = st.pageDiv.querySelectorAll(".textLayer span");
            let occurrenceOnPage = 0;
            const activeOccOnPage = (activeMatch && activeMatch.pageNum === pNum)
              ? activeMatch.occurrenceOnPage
              : -1;
            for (let s = 0; s < spanEls.length; s++) {
              const el = spanEls[s];
              const rawText = String(el.textContent || "");
              if (!rawText) continue;
              const lowerText = rawText.toLowerCase();
              const idx = parseInt(el.dataset && el.dataset.annolidIndex ? el.dataset.annolidIndex : "-1", 10);
              if (idx < 0) continue;
              let pos = 0;
              while (true) {
                const hit = lowerText.indexOf(qLower, pos);
                if (hit < 0) break;
                const isActive = (occurrenceOnPage === activeOccOnPage);
                const subRects = _annolidGetSpanSubRangeRects(idx, hit, hit + qLower.length);
                if (subRects.length) {
                  const entry = ensurePageEntry(pNum);
                  for (let r = 0; r < subRects.length; r++) {
                    entry.findMatches.push({
                      x: subRects[r].x,
                      y: subRects[r].y,
                      w: subRects[r].w,
                      h: subRects[r].h,
                      active: isActive,
                    });
                  }
                }
                occurrenceOnPage += 1;
                pos = hit + Math.max(1, qLower.length);
              }
            }
          }
        }

        // Persistent user keyword highlights across rendered pages (cached per page)
        if (persistentKeywords.length) {
          const allPages = window.__annolidPages || {};
          const renderedKeys = Object.keys(allPages);
          for (let i = 0; i < renderedKeys.length; i++) {
            const pNum = parseInt(renderedKeys[i], 10) || 0;
            if (!pNum) continue;
            const st = allPages[renderedKeys[i]];
            if (!st || !st.ttsCanvas || !st.pageDiv) continue;
            const pRects = _annolidCollectPageKeywordRects(pNum, persistentKeywords);
            if (pRects.length) {
              const entry = ensurePageEntry(pNum);
              for (let r = 0; r < pRects.length; r++) entry.pageKeywords.push(pRects[r]);
            }
          }
        }

        // Sentence highlight rects (prefer precomputed rects to avoid per-tick layout thrash)
        if (cachedSentenceRects && cachedSentenceRects.length) {
          for (let i = 0; i < cachedSentenceRects.length; i++) {
            const r = cachedSentenceRects[i];
            if (r && r.pageNum) ensurePageEntry(r.pageNum).sentence.push(r);
          }
        } else if (sentenceSlices && sentenceSlices.length) {
          for (let i = 0; i < sentenceSlices.length; i++) {
            const sl = sentenceSlices[i];
            const rects = _annolidGetSpanSubRangeRects(sl.idx, sl.startOffset, sl.endOffset);
            for (let r = 0; r < rects.length; r++) {
              ensurePageEntry(rects[r].pageNum).sentence.push(rects[r]);
            }
          }
        } else {
          for (let i = 0; i < sentence.length; i++) {
            const meta = _annolidGetSpanMeta(sentence[i]);
            if (meta) ensurePageEntry(meta.pageNum).sentence.push(meta);
          }
        }

        // Sentence-level keyword highlights (user keywords + optional auto key terms)
        if (keywordRects && keywordRects.length) {
          for (let i = 0; i < keywordRects.length; i++) {
            const r = keywordRects[i];
            if (r && r.pageNum) ensurePageEntry(r.pageNum).keywords.push(r);
          }
        }

        // Active spoken word rects (exact sub-span rects preferred; legacy span index fallback)
        if (wordRects && wordRects.length) {
          for (let i = 0; i < wordRects.length; i++) {
            const r = wordRects[i];
            if (r && r.pageNum) ensurePageEntry(r.pageNum).word.push(r);
          }
        } else if (wordIndex !== null) {
          const meta = _annolidGetSpanMeta(wordIndex);
          if (meta) ensurePageEntry(meta.pageNum).word.push(meta);
        }

        const pageKeys = new Set([...(tts.lastPages || []), ...Object.keys(pagesToDraw)]);
        for (const key of pageKeys) {
          const state = window.__annolidPages[key];
          if (!state || !state.ttsCanvas || !state.ttsCtx) continue;
          _annolidClearCanvas(state.ttsCanvas, state.ttsCtx, state.dpr || 1);
        }

        for (const key of Object.keys(pagesToDraw)) {
          const state = window.__annolidPages[key];
          if (!state || !state.ttsCanvas || !state.ttsCtx) continue;
          const ctx = state.ttsCtx;
          const entry = pagesToDraw[key];

          // 0) Page-wide user keyword pins (subtle teal wash + underline)
          if (entry.pageKeywords.length) {
            ctx.save();
            ctx.fillStyle = "rgba(0, 188, 212, 0.18)";
            ctx.strokeStyle = "rgba(0, 151, 167, 0.70)";
            ctx.lineWidth = 1.5;
            for (let i = 0; i < entry.pageKeywords.length; i++) {
              const r = entry.pageKeywords[i];
              const pad = 1.0;
              _annolidFillRoundedRect(ctx, Math.max(0, r.x - pad), Math.max(0, r.y - pad), r.w + pad * 2, r.h + pad * 2, 3);
              ctx.beginPath();
              ctx.moveTo(Math.max(0, r.x), r.y + r.h + 0.5);
              ctx.lineTo(r.x + r.w, r.y + r.h + 0.5);
              ctx.stroke();
            }
            ctx.restore();
          }

          // 0.5) In-document Find matches (emerald wash; active match bordered)
          if (entry.findMatches && entry.findMatches.length) {
            ctx.save();
            for (let i = 0; i < entry.findMatches.length; i++) {
              const r = entry.findMatches[i];
              const pad = r.active ? 1.8 : 1.0;
              ctx.fillStyle = r.active ? "rgba(76, 175, 80, 0.42)" : "rgba(129, 199, 132, 0.24)";
              _annolidFillRoundedRect(ctx, Math.max(0, r.x - pad), Math.max(0, r.y - pad), r.w + pad * 2, r.h + pad * 2, 3);
              if (r.active) {
                ctx.strokeStyle = "rgba(46, 125, 50, 0.92)";
                ctx.lineWidth = 1.6;
                _annolidStrokeRoundedRect(ctx, Math.max(0, r.x - pad), Math.max(0, r.y - pad), r.w + pad * 2, r.h + pad * 2, 3);
              }
            }
            ctx.restore();
          }

          // 1) Active spoken sentence (soft warm yellow)
          if (entry.sentence.length) {
            ctx.save();
            ctx.globalCompositeOperation = "multiply";
            ctx.fillStyle = "rgba(255, 214, 79, 0.24)";
            for (let i = 0; i < entry.sentence.length; i++) {
              const r = entry.sentence[i];
              const pad = 1.2;
              _annolidFillRoundedRect(
                ctx,
                Math.max(0, r.x - pad),
                Math.max(0, r.y - pad),
                Math.max(0, r.w + pad * 2),
                Math.max(0, r.h + pad * 2),
                3,
              );
            }
            ctx.restore();
          }

          // 2) Matched keywords in active sentence (crisp cyan/teal highlight + underline)
          if (entry.keywords.length) {
            ctx.save();
            ctx.globalCompositeOperation = "multiply";
            ctx.fillStyle = "rgba(38, 198, 218, 0.34)";
            ctx.strokeStyle = "rgba(0, 131, 143, 0.88)";
            ctx.lineWidth = 1.8;
            for (let i = 0; i < entry.keywords.length; i++) {
              const r = entry.keywords[i];
              const pad = 1.4;
              _annolidFillRoundedRect(
                ctx,
                Math.max(0, r.x - pad),
                Math.max(0, r.y - pad),
                Math.max(0, r.w + pad * 2),
                Math.max(0, r.h + pad * 2),
                3,
              );
              ctx.beginPath();
              ctx.moveTo(Math.max(0, r.x - 0.5), r.y + r.h + 1.0);
              ctx.lineTo(r.x + r.w + 0.5, r.y + r.h + 1.0);
              ctx.stroke();
            }
            ctx.restore();
          }

          // 3) Currently spoken word (vivid amber, or high-contrast spotlight if it is a keyword!)
          if (entry.word.length) {
            ctx.save();
            ctx.globalCompositeOperation = "multiply";
            ctx.fillStyle = activeIsKeyword ? "rgba(255, 87, 34, 0.56)" : "rgba(255, 145, 0, 0.50)";
            ctx.strokeStyle = activeIsKeyword ? "rgba(230, 57, 0, 0.95)" : "rgba(230, 110, 0, 0.72)";
            ctx.lineWidth = activeIsKeyword ? 2.0 : 1.2;
            const pad = activeIsKeyword ? 2.2 : 1.6;
            for (let i = 0; i < entry.word.length; i++) {
              const r = entry.word[i];
              const x = Math.max(0, r.x - pad);
              const y = Math.max(0, r.y - pad);
              const w = Math.max(0, r.w + pad * 2);
              const h = Math.max(0, r.h + pad * 2);
              _annolidFillRoundedRect(ctx, x, y, w, h, 4);
              _annolidStrokeRoundedRect(ctx, x, y, w, h, 4);
            }
            ctx.restore();
          }
        }
        tts.lastPages = Object.keys(pagesToDraw);
        window.__annolidTts = tts;
      }

      function _annolidRunWordScheduleAnimation(schedule, sessionId, initialElapsedMs) {
        _annolidCancelSpeechAnimation();
        const tts = _annolidEnsureTtsState();
        if (!Array.isArray(schedule) || !schedule.length) {
          tts.wordRects = null;
          tts.activeIsKeyword = false;
          _annolidRenderTts();
          return;
        }
        const now0 = (typeof performance !== "undefined" && performance.now) ? performance.now() : Date.now();
        const offsetMs = Math.max(0, Number(initialElapsedMs) || 0);
        const startedAt = now0 - offsetMs;
        let lastIndex = -1;

        function applyStep(idx) {
          const item = schedule[idx];
          if (!item || !item.token) return;
          tts.wordIndex = null;
          tts.wordRects = item.token.rects || null;
          tts.activeIsKeyword = !!item.isKeyword;
          _annolidRenderTts();
        }

        function resolveIndex(elapsed) {
          const firstStart = Number(schedule[0].startMs) || 0;
          if (firstStart > 40 && elapsed < firstStart) {
            return -2; // waiting in leading audio silence
          }
          const totalEnd = Number(schedule[schedule.length - 1].endMs) || 0;
          if (elapsed >= totalEnd) {
            return -1; // completed
          }
          // Hold cleanly on the previous word during internal silence pauses
          // instead of jumping ahead into the next clause before voice resumes.
          let activeIdx = 0;
          for (let i = 0; i < schedule.length; i++) {
            const s = Number(schedule[i].startMs) || 0;
            const e = Number(schedule[i].endMs) || 0;
            if (elapsed < s) {
              break;
            }
            activeIdx = i;
            if (elapsed < e) {
              break;
            }
          }
          return activeIdx;
        }

        function tick() {
          if (tts.sessionId !== sessionId) return;
          const now = (typeof performance !== "undefined" && performance.now) ? performance.now() : Date.now();
          const elapsed = now - startedAt;
          const activeIdx = resolveIndex(elapsed);
          if (activeIdx === -1) {
            tts.rafId = 0;
            return;
          }
          if (activeIdx >= 0 && activeIdx !== lastIndex) {
            lastIndex = activeIdx;
            applyStep(activeIdx);
          }
          tts.rafId = requestAnimationFrame(tick);
        }

        const initialIdx = resolveIndex(offsetMs);
        if (initialIdx === -1) {
          tts.wordRects = null;
          tts.activeIsKeyword = false;
          _annolidRenderTts();
          return;
        }
        if (initialIdx >= 0) {
          applyStep(initialIdx);
          lastIndex = initialIdx;
        }
        if (schedule.length > 1 || initialIdx === -2) {
          tts.rafId = requestAnimationFrame(tick);
        }
      }

      function _annolidApplySpeechHighlightWithSlices(slices, sentenceText, durationMs, opts) {
        const tts = _annolidEnsureTtsState();
        const cfg = window.__annolidKeywordConfig || { keywords: [], enabled: true, autoKeywords: false };
        const options = opts || {};
        const kwEnabled = (options.highlightKeywords != null) ? !!options.highlightKeywords : !!cfg.enabled;
        const autoKw = kwEnabled && ((options.autoKeywords != null) ? !!options.autoKeywords : !!cfg.autoKeywords);
        const keywords = kwEnabled
          ? (Array.isArray(options.keywords) ? options.keywords : (cfg.keywords || []))
          : [];
        const sessionId = (options.sessionId != null) ? Number(options.sessionId) : ((tts.sessionId || 0) + 1);
        tts.sessionId = sessionId;
        tts.sentenceSlices = slices;
        tts.sentenceIndices = slices.map((s) => s.idx);
        tts.wordIndex = null;
        tts.wordRects = null;
        tts.activeIsKeyword = false;

        const model = _annolidBuildSentenceWordModel(slices, sentenceText, keywords, autoKw);
        tts.sentenceRects = model.sentenceRects || null;
        tts.keywordRects = kwEnabled ? model.keywordRects : null;
        _annolidRenderTts();

        const dur = Math.round(Number(durationMs) || 0);
        const speechSegments = Array.isArray(options.speechSegments) ? options.speechSegments : null;
        const initialElapsedMs = Math.max(0, Number(options.initialElapsedMs) || 0);
        if (dur > 0 && model.wordTokens.length && typeof _speech.buildWordTimingSchedule === "function") {
          const schedule = _speech.buildWordTimingSchedule(model.wordTokens, dur, 45, speechSegments);
          _annolidRunWordScheduleAnimation(schedule, sessionId, initialElapsedMs);
        }
      }

      window.__annolidRenderTts = _annolidRenderTts;
      window.__annolidSetKeywordHighlightConfig = function (config) {
        const cfg = (config && typeof config === "object") ? config : {};
        const parsed = (typeof _speech.parseKeywords === "function")
          ? _speech.parseKeywords(cfg.keywords || [])
          : (Array.isArray(cfg.keywords) ? cfg.keywords : []);
        window.__annolidKeywordConfig = {
          keywords: parsed,
          enabled: cfg.enabled !== false,
          autoKeywords: !!cfg.autoKeywords,
        };
        _annolidInvalidatePageKeywordCache(null);
        const tts = _annolidEnsureTtsState();
        if (tts.sentenceSlices && tts.sentenceSlices.length) {
          const meta = tts.activeMeta || {};
          const model = _annolidBuildSentenceWordModel(
            tts.sentenceSlices,
            meta.sentenceText || "",
            window.__annolidKeywordConfig.enabled ? window.__annolidKeywordConfig.keywords : [],
            window.__annolidKeywordConfig.enabled && window.__annolidKeywordConfig.autoKeywords,
          );
          tts.sentenceRects = model.sentenceRects || null;
          tts.keywordRects = window.__annolidKeywordConfig.enabled ? model.keywordRects : null;
        }
        _annolidRenderTts();
      };

      window.__annolidStartSpeechHighlight = async function (payload) {
        try {
          const data = (payload && typeof payload === "object") ? payload : {};
          const tts = _annolidEnsureTtsState();
          const sessionId = (data.sessionId != null) ? Number(data.sessionId) : ((tts.sessionId || 0) + 1);
          tts.sessionId = sessionId;
          _annolidCancelSpeechAnimation();

          const pageNum = parseInt(data.pageNum || 0, 10) || 0;
          const sentenceText = String(data.sentenceText || "");
          const durationMs = Math.round(Number(data.durationMs) || 0);
          const speechSegments = Array.isArray(data.speechSegments) ? data.speechSegments : null;
          const rawSlices = Array.isArray(data.spanSlices) ? data.spanSlices : null;
          const rawIndices = Array.isArray(data.spanIndices) ? data.spanIndices : [];
          const startedAt = (typeof performance !== "undefined" && performance.now) ? performance.now() : Date.now();

          tts.activeMeta = {
            pageNum,
            sentenceText,
            durationMs,
            speechSegments,
            startedAt,
            keywords: Array.isArray(data.keywords) ? data.keywords : null,
            highlightKeywords: data.highlightKeywords,
            autoKeywords: data.autoKeywords,
          };

          // Validate that supplied span indices still exist in DOM and match target page.
          const nodes = window.__annolidSpans || [];
          let validSlices = null;
          if (rawSlices && rawSlices.length) {
            const ok = rawSlices.filter((sl) => {
              if (!sl || !Number.isInteger(sl.idx) || !nodes[sl.idx]) return false;
              const m = _annolidGetSpanMeta(sl.idx);
              return !!(m && (!pageNum || m.pageNum === pageNum));
            });
            if (ok.length) validSlices = ok;
          } else if (rawIndices.length) {
            const ok = rawIndices.filter((idx) => {
              if (!Number.isInteger(idx) || !nodes[idx]) return false;
              const m = _annolidGetSpanMeta(idx);
              return !!(m && (!pageNum || m.pageNum === pageNum));
            });
            if (ok.length) {
              validSlices = ok.map((idx) => ({
                idx,
                startOffset: 0,
                endOffset: String((nodes[idx] && nodes[idx].textContent) || "").length,
              }));
            }
          }

          if (validSlices && validSlices.length) {
            _annolidApplySpeechHighlightWithSlices(validSlices, sentenceText, durationMs, {
              keywords: data.keywords,
              highlightKeywords: data.highlightKeywords,
              autoKeywords: data.autoKeywords,
              speechSegments,
              sessionId,
            });
            if (window.__annolidScrollToSentence) {
              window.__annolidScrollToSentence(validSlices.map((s) => s.idx), pageNum);
            }
            return true;
          }

          // Fallback for unrendered future pages or after zoom/rotation invalidation.
          if (pageNum > 0 && typeof window.__annolidHighlightSentenceByText === "function") {
            await window.__annolidHighlightSentenceByText(pageNum, sentenceText, {
              durationMs,
              speechSegments,
              keywords: data.keywords,
              highlightKeywords: data.highlightKeywords,
              autoKeywords: data.autoKeywords,
              sessionId,
            });
            return true;
          }
          return false;
        } catch (e) {
          return false;
        }
      };

      window.__annolidClearSentenceHighlight = function () {
        _annolidCancelSpeechAnimation();
        const tts = _annolidEnsureTtsState();
        tts.sentenceIndices = [];
        tts.sentenceSlices = null;
        tts.sentenceRects = null;
        tts.keywordRects = null;
        tts.activeMeta = null;
        _annolidRenderTts();
      };
      window.__annolidClearWordHighlight = function () {
        _annolidCancelSpeechAnimation();
        const tts = _annolidEnsureTtsState();
        tts.wordIndex = null;
        tts.wordRects = null;
        tts.activeIsKeyword = false;
        _annolidRenderTts();
      };
      window.__annolidClearHighlight = function () {
        _annolidCancelSpeechAnimation();
        const tts = _annolidEnsureTtsState();
        tts.sentenceIndices = [];
        tts.sentenceSlices = null;
        tts.sentenceRects = null;
        tts.wordIndex = null;
        tts.wordRects = null;
        tts.keywordRects = null;
        tts.activeIsKeyword = false;
        tts.activeMeta = null;
        _annolidRenderTts();
      };
      window.__annolidHighlightSentenceIndices = function (indices) {
        _annolidCancelSpeechAnimation();
        const tts = _annolidEnsureTtsState();
        tts.sentenceIndices = (indices && indices.length) ? indices : [];
        tts.sentenceSlices = null;
        tts.sentenceRects = null;
        tts.wordIndex = null;
        tts.wordRects = null;
        tts.keywordRects = null;
        tts.activeIsKeyword = false;
        _annolidRenderTts();
      };
      window.__annolidHighlightWordIndex = function (idx) {
        const tts = _annolidEnsureTtsState();
        tts.wordIndex = idx;
        tts.wordRects = null;
        tts.activeIsKeyword = false;
        _annolidRenderTts();
      };
      window.__annolidHighlightSelection = function () {
        const indices = window.__annolidSelectionSpans || [];
        window.__annolidHighlightSentenceIndices(indices);
      };
      window.__annolidHighlightParagraphIndices = function (indices) {
        window.__annolidHighlightSentenceIndices(indices);
      };
      window.__annolidSetReaderEnabled = function (enabled) {
        window.__annolidReaderEnabled = !!enabled;
        try {
          document.body.classList.toggle("annolid-reader-enabled", window.__annolidReaderEnabled);
        } catch (e) { }
      };
      window.__annolidSetSkipFillers = function (enabled) {
        window.__annolidSkipFillers = !!enabled;
      };
      window.__annolidScrollToPage = function (pageNum) {
        try {
          const n = parseInt(pageNum, 10) || 1;
          if (typeof _annolidGoToPage === "function") {
            _annolidGoToPage(n);
            return;
          }
        } catch (e) { }
        const container = document.getElementById("viewerContainer");
        if (!container) return;
        const target = document.querySelector(`.page[data-page-number='${pageNum}']`);
        if (!target) return;
        const offset = Math.max(0, target.offsetTop - 60);
        try {
          container.scrollTo({ top: offset, behavior: "smooth" });
        } catch (e) {
          container.scrollTop = offset;
        }
      };
      window.__annolidScrollToSentence = function (indices, pageNum) {
        try {
          const spans = Array.isArray(indices) ? indices : [];
          if (!spans.length) return;
          const container = document.getElementById("viewerContainer");
          if (!container) return;
          const requestedPage = (parseInt(pageNum || 0, 10) || 0);

          const now = Date.now();
          const key = String(requestedPage) + ":" + spans.slice(0, 10).join(",");
          const last = window.__annolidLastSentenceScroll || null;
          if (last && last.key === key && (now - (last.t || 0)) < 120) {
            return;
          }
          window.__annolidLastSentenceScroll = { key, t: now };

          const scrollBehavior = "smooth";
          const minMovePx = 18;
          const safeHeight = Math.max(1, container.clientHeight || 1);
          const comfortMargin = Math.min(220, Math.max(80, safeHeight * 0.25));

          const clampScroll = (value) => {
            const maxScroll = Math.max(0, (container.scrollHeight || 0) - safeHeight);
            return Math.max(0, Math.min(maxScroll, value));
          };

          const scrollToTop = (target) => {
            const clamped = clampScroll(target);
            if (Math.abs((container.scrollTop || 0) - clamped) < minMovePx) return;
            try {
              container.scrollTo({ top: clamped, behavior: scrollBehavior });
            } catch (e) {
              container.scrollTop = clamped;
            }
          };

          const scrollToPageCenter = (pageNumToUse) => {
            const page = document.querySelector(`.page[data-page-number='${pageNumToUse}']`);
            if (!page) return;
            const center = (page.offsetTop || 0) + (page.clientHeight || 0) / 2;
            scrollToTop(center - safeHeight / 2);
          };

          const groupMetasByPage = (metas) => {
            const groups = {};
            metas.forEach((m) => {
              const p = m && (m.pageNum || 0);
              if (!p) return;
              const k = String(p);
              if (!groups[k]) groups[k] = [];
              groups[k].push(m);
            });
            return groups;
          };

          const pickPageGroup = (groups) => {
            const keys = Object.keys(groups || {});
            if (!keys.length) return { pageNum: 0, metas: [] };
            if (requestedPage > 0 && groups[String(requestedPage)] && groups[String(requestedPage)].length) {
              return { pageNum: requestedPage, metas: groups[String(requestedPage)] };
            }
            let bestKey = keys[0];
            let bestCount = (groups[bestKey] || []).length;
            keys.forEach((k) => {
              const c = (groups[k] || []).length;
              if (c > bestCount) {
                bestCount = c;
                bestKey = k;
              }
            });
            return { pageNum: (parseInt(bestKey, 10) || 0), metas: groups[bestKey] || [] };
          };

          const computeSentenceBox = (metas, pageEl) => {
            if (!metas || !metas.length || !pageEl) return null;
            let minY = Infinity;
            let maxY = -Infinity;
            metas.forEach((m) => {
              const y0 = (m.y || 0);
              const y1 = (m.y || 0) + (m.h || 0);
              if (isFinite(y0)) minY = Math.min(minY, y0);
              if (isFinite(y1)) maxY = Math.max(maxY, y1);
            });
            if (!isFinite(minY) || !isFinite(maxY)) return null;
            const absTop = (pageEl.offsetTop || 0) + minY;
            const absBottom = (pageEl.offsetTop || 0) + maxY;
            const absCenter = (absTop + absBottom) / 2;
            return { absTop, absBottom, absCenter };
          };

          const isComfortablyVisible = (box) => {
            if (!box) return false;
            const topBound = (container.scrollTop || 0) + comfortMargin;
            const bottomBound = (container.scrollTop || 0) + safeHeight - comfortMargin;
            return box.absCenter >= topBound && box.absCenter <= bottomBound;
          };

          const ensureRenderedThroughIfNeeded = (pageNumToUse) => {
            if (pageNumToUse > 0 && typeof _annolidEnsureRenderedThrough === "function") {
              const lastEnsure = window.__annolidLastEnsurePage || 0;
              if (pageNumToUse > lastEnsure) {
                window.__annolidLastEnsurePage = pageNumToUse;
                return _annolidEnsureRenderedThrough(pageNumToUse);
              }
            }
            return Promise.resolve();
          };

          const runScrollAttempt = (attempt) => {
            const metas = spans
              .map((idx) => _annolidGetSpanMeta(idx))
              .filter((m) => m && Number.isFinite(m.y) && Number.isFinite(m.h) && (m.pageNum || 0) > 0);

            if (!metas.length) {
              if (requestedPage > 0) scrollToPageCenter(requestedPage);
              if (attempt < 8) requestAnimationFrame(() => runScrollAttempt(attempt + 1));
              return;
            }

            const groups = groupMetasByPage(metas);
            const picked = pickPageGroup(groups);
            const pageNumToUse = picked.pageNum || requestedPage || 0;
            const pageEl = pageNumToUse
              ? document.querySelector(`.page[data-page-number='${pageNumToUse}']`)
              : null;

            if (!pageEl) {
              if (pageNumToUse > 0 && typeof _annolidGoToPage === "function") {
                _annolidGoToPage(pageNumToUse);
              }
              if (attempt < 8) requestAnimationFrame(() => runScrollAttempt(attempt + 1));
              return;
            }

            const box = computeSentenceBox(picked.metas, pageEl);
            if (!box) {
              if (pageNumToUse > 0) scrollToPageCenter(pageNumToUse);
              return;
            }
            if (isComfortablyVisible(box)) return;
            scrollToTop(box.absCenter - safeHeight / 2);
          };

          const initialPage = requestedPage || 0;
          Promise.resolve(ensureRenderedThroughIfNeeded(initialPage))
            .then(() => requestAnimationFrame(() => runScrollAttempt(0)))
            .catch(() => requestAnimationFrame(() => runScrollAttempt(0)));
        } catch (e) { }
      };

      function _annolidSetTool(tool) {
        window.__annolidMarks.tool = tool;
        const drawing = tool !== "select";
        document.body.classList.toggle("annolid-drawing", drawing);
        if (drawing) {
          _annolidHideCitationPopover();
        }
        const btns = [
          ["select", document.getElementById("annolidToolSelect")],
          ["pen", document.getElementById("annolidToolPen")],
          ["highlighter", document.getElementById("annolidToolHighlighter")],
        ];
        btns.forEach(([name, el]) => {
          if (!el) return;
          if (name === tool) el.classList.add("annolid-active");
          else el.classList.remove("annolid-active");
        });
        const pages = window.__annolidPages || {};
        Object.keys(pages).forEach((key) => {
          const state = pages[key];
          if (!state || !state.markCanvas) return;
          state.markCanvas.style.pointerEvents = drawing ? "auto" : "none";
          state.markCanvas.style.cursor = drawing ? "crosshair" : "default";
        });
      }

      function _annolidBindMarkCanvas(state) {
        const canvas = state && state.markCanvas;
        if (!canvas || canvas.__annolidBound) return;
        canvas.__annolidBound = true;

        canvas.addEventListener("pointerdown", (ev) => {
          if ((window.__annolidMarks.tool || "select") === "select") return;
          if (ev.button !== 0) return;
          const pt = _annolidPointFromEvent(ev, canvas);
          const tool = window.__annolidMarks.tool;
          const stroke = {
            tool,
            color: window.__annolidMarks.color || "#ffb300",
            size: window.__annolidMarks.size || 10,
            points: [pt],
          };
          window.__annolidMarks.drawing = { pageNum: state.pageNum, stroke, pointerId: ev.pointerId };
          try { canvas.setPointerCapture(ev.pointerId); } catch (e) { }
          ev.preventDefault();
        });

        canvas.addEventListener("pointermove", (ev) => {
          const drawing = window.__annolidMarks.drawing;
          if (!drawing || drawing.pageNum !== state.pageNum) return;
          if (!state.markCtx) return;
          const stroke = drawing.stroke;
          const pts = stroke.points || [];
          const pt = _annolidPointFromEvent(ev, canvas);
          if (pts.length) {
            _annolidDrawStrokeSegment(state.markCtx, pts[pts.length - 1], pt, stroke.tool, stroke.color, stroke.size);
          }
          pts.push(pt);
          stroke.points = pts;
          drawing.stroke = stroke;
          window.__annolidMarks.drawing = drawing;
          ev.preventDefault();
        });

        function finishStroke(ev) {
          const drawing = window.__annolidMarks.drawing;
          if (!drawing || drawing.pageNum !== state.pageNum) return;
          const stroke = drawing.stroke;
          window.__annolidMarks.drawing = null;
          if (stroke && stroke.points && stroke.points.length > 1) {
            state.marks.strokes.push(stroke);
            window.__annolidMarks.undo.push({ type: "stroke", pageNum: state.pageNum });
            _annolidRenderMarks(state.pageNum);
            if (window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(600);
            try {
              const anchor = (typeof _annolidGetScrollAnchor === "function") ? _annolidGetScrollAnchor() : { pageNum: state.pageNum, offsetFrac: 0 };
              const bridge = window.__annolidBridge;
              if (bridge && typeof bridge.logEvent === "function") {
                bridge.logEvent({
                  type: "mark_stroke",
                  label: "Mark (stroke)",
                  pageNum: anchor.pageNum || state.pageNum,
                  offsetFrac: (typeof anchor.offsetFrac === "number" && isFinite(anchor.offsetFrac)) ? anchor.offsetFrac : 0,
                });
              }
            } catch (e) { }
          }
          try { canvas.releasePointerCapture(ev.pointerId); } catch (e) { }
          ev.preventDefault();
        }

        canvas.addEventListener("pointerup", finishStroke);
        canvas.addEventListener("pointercancel", finishStroke);
      }

      function _annolidManualHighlightSelection() {
        const indices = window.__annolidSelectionSpans || [];
        if (!indices.length) return;
        const grouped = {};
        for (const idx of indices) {
          const meta = _annolidGetSpanMeta(idx);
          if (!meta) continue;
          const key = String(meta.pageNum);
          if (!grouped[key]) grouped[key] = [];
          grouped[key].push({ x: meta.x, y: meta.y, w: meta.w, h: meta.h });
        }
        const color = window.__annolidMarks.color || "#ffb300";
        for (const key of Object.keys(grouped)) {
          const pageNum = parseInt(key, 10) || 0;
          const state = _annolidGetPageState(pageNum);
          state.marks.highlights.push({
            rects: grouped[key],
            color,
            alpha: 0.28,
          });
          window.__annolidMarks.undo.push({ type: "highlight", pageNum });
          _annolidRenderMarks(pageNum);
        }
        if (window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(650);
        try {
          const anchor = (typeof _annolidGetScrollAnchor === "function") ? _annolidGetScrollAnchor() : null;
          const bridge = window.__annolidBridge;
          if (bridge && typeof bridge.logEvent === "function") {
            bridge.logEvent({
              type: "mark_highlight",
              label: "Mark (highlight)",
              pageNum: anchor ? (anchor.pageNum || 1) : 1,
              offsetFrac: anchor ? (anchor.offsetFrac || 0) : 0,
            });
          }
        } catch (e) { }
      }

      function _annolidUndo() {
        const op = (window.__annolidMarks.undo || []).pop();
        if (!op) return;
        const state = _annolidGetPageState(op.pageNum);
        if (op.type === "stroke") state.marks.strokes.pop();
        if (op.type === "highlight") state.marks.highlights.pop();
        _annolidRenderMarks(op.pageNum);
        if (window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(650);
      }

      function _annolidClearMarks() {
        window.__annolidMarks.undo = [];
        const pages = window.__annolidPages || {};
        Object.keys(pages).forEach((key) => {
          const state = pages[key];
          if (!state || !state.marks) return;
          state.marks.strokes = [];
          state.marks.highlights = [];
          _annolidRenderMarks(state.pageNum);
        });
        if (window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(650);
      }

      // Toolbar bindings.
      const selectBtn = document.getElementById("annolidToolSelect");
      const penBtn = document.getElementById("annolidToolPen");
      const hiBtn = document.getElementById("annolidToolHighlighter");
      const highlightBtn = document.getElementById("annolidHighlightSelection");
      const undoBtn = document.getElementById("annolidUndo");
      const clearBtn = document.getElementById("annolidClear");
      const bookmarkBtn = document.getElementById("annolidBookmarkBtn");
      const notesBtn = document.getElementById("annolidNotesBtn");
      const notesModal = document.getElementById("annolidNotesModal");
      const notesSearch = document.getElementById("annolidNotesSearch");
      const bookmarksList = document.getElementById("annolidBookmarksList");
      const notesList = document.getElementById("annolidNotesList");
      const noteMeta = document.getElementById("annolidNoteMeta");
      const noteEditor = document.getElementById("annolidNoteEditor");
      const noteAddBtn = document.getElementById("annolidNoteAdd");
      const noteDeleteBtn = document.getElementById("annolidNoteDelete");
      const noteSaveBtn = document.getElementById("annolidNoteSave");
      const noteCloseBtn = document.getElementById("annolidNoteClose");
      const colorInput = document.getElementById("annolidColor");
      const sizeInput = document.getElementById("annolidSize");
      const colorInline = document.getElementById("annolidColorInline");
      const sizeInline = document.getElementById("annolidSizeInline");

      if (selectBtn) selectBtn.addEventListener("click", () => _annolidSetTool("select"));
      if (penBtn) penBtn.addEventListener("click", () => _annolidSetTool("pen"));
      if (hiBtn) hiBtn.addEventListener("click", () => _annolidSetTool("highlighter"));
      if (highlightBtn) highlightBtn.addEventListener("click", _annolidManualHighlightSelection);
      if (undoBtn) undoBtn.addEventListener("click", _annolidUndo);
      if (clearBtn) clearBtn.addEventListener("click", _annolidClearMarks);

      function _annolidSetStrokeColor(value) {
        const color = value || "#ffb300";
        const prev = window.__annolidMarks.color;
        window.__annolidMarks.color = color;
        if (colorInput && colorInput.value !== color) colorInput.value = color;
        if (colorInline && colorInline.value !== color) colorInline.value = color;
        if (prev !== color && window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(700);
      }

      function _annolidSetStrokeSize(value) {
        const v = parseFloat(value);
        const clamped = isFinite(v) ? Math.max(2, Math.min(24, v)) : 10;
        const prev = window.__annolidMarks.size;
        window.__annolidMarks.size = clamped;
        const str = String(clamped);
        if (sizeInput && sizeInput.value !== str) sizeInput.value = str;
        if (sizeInline && sizeInline.value !== str) sizeInline.value = str;
        if (prev !== clamped && window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(700);
      }

      if (colorInput) {
        colorInput.addEventListener("input", (ev) => {
          _annolidSetStrokeColor(ev.target.value);
        });
      }
      if (colorInline) {
        colorInline.addEventListener("input", (ev) => {
          _annolidSetStrokeColor(ev.target.value);
        });
      }
      if (sizeInput) {
        sizeInput.addEventListener("input", (ev) => {
          _annolidSetStrokeSize(ev.target.value);
        });
      }
      if (sizeInline) {
        sizeInline.addEventListener("input", (ev) => {
          _annolidSetStrokeSize(ev.target.value);
        });
      }

      _annolidSetStrokeColor(window.__annolidMarks.color || "#ffb300");
      _annolidSetStrokeSize(window.__annolidMarks.size || 10);

      _annolidSetTool("select");
      window.__annolidSetReaderEnabled(window.__annolidReaderEnabled);

      // ---- Bookmarks & notes ----------------------------------------------
      let _annolidActiveNoteId = null;

      function _annolidEnsureUserState() {
        if (!window.__annolidUserState || typeof window.__annolidUserState !== "object") {
          window.__annolidUserState = _annolidNormalizeUserState({});
        }
        if (!Array.isArray(window.__annolidUserState.bookmarks)) window.__annolidUserState.bookmarks = [];
        if (!Array.isArray(window.__annolidUserState.notes)) window.__annolidUserState.notes = [];
        return window.__annolidUserState;
      }

      function _annolidNowSec() {
        return annolidNowMs() / 1000.0;
      }

      function _annolidRandomId(prefix) {
        try {
          if (window.crypto && typeof window.crypto.randomUUID === "function") {
            return String(prefix || "id") + ":" + window.crypto.randomUUID();
          }
        } catch (e) { }
        return String(prefix || "id") + ":" + Math.random().toString(16).slice(2) + ":" + String(annolidNowMs());
      }

      function _annolidIsBookmarked(pageNum) {
        const state = _annolidEnsureUserState();
        const p = parseInt(pageNum, 10) || 1;
        return (state.bookmarks || []).some((b) => (parseInt(b.pageNum, 10) || 0) === p);
      }

      function _annolidUpdateBookmarkButton() {
        if (!bookmarkBtn) return;
        const current = (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1;
        const active = _annolidIsBookmarked(current);
        bookmarkBtn.textContent = active ? "★" : "☆";
        bookmarkBtn.classList.toggle("annolid-active", active);
      }

      function _annolidToggleBookmark() {
        const state = _annolidEnsureUserState();
        const current = (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1;
        const p = parseInt(current, 10) || 1;
        const existingIdx = (state.bookmarks || []).findIndex((b) => (parseInt(b.pageNum, 10) || 0) === p);
        if (existingIdx >= 0) {
          state.bookmarks.splice(existingIdx, 1);
        } else {
          state.bookmarks.push({
            pageNum: p,
            page: Math.max(0, p - 1),
            title: `Page ${p}`,
            createdAt: _annolidNowSec(),
          });
          state.bookmarks.sort((a, b) => (parseInt(a.pageNum, 10) || 0) - (parseInt(b.pageNum, 10) || 0));
        }
        window.__annolidUserState = state;
        _annolidUpdateBookmarkButton();
        _annolidUpdatePersistenceButtons();
        try {
          if (notesModal && notesModal.classList.contains("annolid-open")) _annolidRenderNotesUi();
        } catch (e) { }
        if (window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(500);
        try {
          const bridge = window.__annolidBridge;
          if (bridge && typeof bridge.logEvent === "function") {
            const kind = (existingIdx >= 0) ? "bookmark_remove" : "bookmark_add";
            const anchor = (typeof _annolidGetScrollAnchor === "function") ? _annolidGetScrollAnchor() : { pageNum: p, offsetFrac: 0 };
            bridge.logEvent({
              type: kind,
              label: (kind === "bookmark_add") ? "Bookmark added" : "Bookmark removed",
              pageNum: anchor.pageNum || p,
              offsetFrac: anchor.offsetFrac || 0,
            });
          }
        } catch (e) { }
      }

      function _annolidOpenNotesModal() {
        if (!notesModal) return;
        notesModal.classList.add("annolid-open");
        _annolidRenderNotesUi();
        try {
          if (notesSearch) notesSearch.focus();
        } catch (e) { }
      }

      function _annolidCloseNotesModal() {
        if (!notesModal) return;
        notesModal.classList.remove("annolid-open");
      }

      function _annolidSetActiveNote(noteId) {
        _annolidActiveNoteId = noteId ? String(noteId) : null;
        const state = _annolidEnsureUserState();
        const note = (state.notes || []).find((n) => String(n.id || "") === String(_annolidActiveNoteId || ""));
        if (noteEditor) {
          noteEditor.value = note ? String(note.text || "") : "";
        }
        if (noteMeta) {
          if (!note) {
            noteMeta.textContent = "Select a note to view/edit.";
          } else {
            const pageNum = parseInt(note.pageNum, 10) || 1;
            const snippet = String(note.snippet || "").trim();
            const created = note.createdAt ? new Date((Number(note.createdAt) || 0) * 1000).toLocaleString() : "";
            noteMeta.textContent = `Page ${pageNum}\n${created}\n\n${snippet || "(no selection)"}`;
          }
        }
        _annolidRenderNotesUi();
      }

      function _annolidJumpToPage(pageNum) {
        try {
          const p = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
          _annolidGoToPage(p);
        } catch (e) { }
      }

      function _annolidRenderNotesUi() {
        const state = _annolidEnsureUserState();
        const q = notesSearch ? String(notesSearch.value || "").trim().toLowerCase() : "";

        function matches(text) {
          if (!q) return true;
          return String(text || "").toLowerCase().includes(q);
        }

        if (bookmarksList) {
          bookmarksList.innerHTML = "";
          const list = (state.bookmarks || []).filter((b) => matches(b.title) || matches("page " + b.pageNum));
          if (!list.length) {
            const empty = document.createElement("div");
            empty.className = "annolid-muted";
            empty.textContent = "No bookmarks yet.";
            bookmarksList.appendChild(empty);
          } else {
            list.forEach((b) => {
              const btn = document.createElement("button");
              btn.className = "annolid-notes-item";
              const pageNum = parseInt(b.pageNum, 10) || 1;
              const safeTitle = _annolidEscapeHtml(_annolidNormalizeText(b.title || ("Page " + pageNum)));
              btn.innerHTML = `<div style="min-width:0"><div class="annolid-notes-item-title">★ ${safeTitle}</div></div><div class="annolid-notes-item-meta">p${pageNum}</div>`;
              btn.addEventListener("click", () => _annolidJumpToPage(pageNum));
              bookmarksList.appendChild(btn);
            });
          }
        }

        if (notesList) {
          notesList.innerHTML = "";
          const list = (state.notes || []).filter((n) => matches(n.text) || matches(n.snippet) || matches("page " + n.pageNum));
          if (!list.length) {
            const empty = document.createElement("div");
            empty.className = "annolid-muted";
            empty.textContent = "No notes yet. Select text and click Add.";
            notesList.appendChild(empty);
          } else {
            list.forEach((n) => {
              const btn = document.createElement("button");
              const active = _annolidActiveNoteId && String(n.id || "") === String(_annolidActiveNoteId);
              btn.className = "annolid-notes-item" + (active ? " annolid-active" : "");
              const pageNum = parseInt(n.pageNum, 10) || 1;
              const title = _annolidEscapeHtml(_annolidNormalizeText((n.text || n.snippet || "").toString()).slice(0, 70) || "Note");
              const sub = _annolidEscapeHtml(_annolidNormalizeText((n.snippet || "").toString()).slice(0, 90));
              btn.innerHTML = `<div style="min-width:0"><div class="annolid-notes-item-title">${title}</div><div class="annolid-notes-item-sub">${sub}</div></div><div class="annolid-notes-item-meta">p${pageNum}</div>`;
              btn.addEventListener("click", () => {
                _annolidSetActiveNote(n.id);
                const frac = parseFloat(n.offsetFrac || 0) || 0;
                if (window.__annolidScrollToAnchor) {
                  window.__annolidScrollToAnchor(pageNum, frac);
                } else {
                  _annolidJumpToPage(pageNum);
                }
              });
              notesList.appendChild(btn);
            });
          }
        }

        if (noteDeleteBtn) {
          noteDeleteBtn.disabled = !_annolidActiveNoteId;
        }
        if (noteSaveBtn) {
          noteSaveBtn.disabled = !_annolidActiveNoteId;
        }
      }

      function _annolidAddNoteFromSelection() {
        const state = _annolidEnsureUserState();
        const anchor = (typeof _annolidGetScrollAnchor === "function") ? _annolidGetScrollAnchor() : { pageNum: (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1, offsetFrac: 0 };
        const selectionText = _annolidNormalizeText(window.__annolidSelection || "");
        const id = _annolidRandomId("note");
        const createdAt = _annolidNowSec();
        const note = {
          id,
          pageNum: anchor.pageNum || 1,
          page: Math.max(0, (anchor.pageNum || 1) - 1),
          offsetFrac: (typeof anchor.offsetFrac === "number" && isFinite(anchor.offsetFrac)) ? anchor.offsetFrac : 0,
          snippet: selectionText.slice(0, 400),
          text: "",
          createdAt,
          updatedAt: createdAt,
        };

        // Optionally attach a light highlight to the selected text for context.
        try {
          const indices = window.__annolidSelectionSpans || [];
          if (indices && indices.length) {
            const grouped = {};
            for (const idx of indices) {
              const meta = _annolidGetSpanMeta(idx);
              if (!meta) continue;
              const key = String(meta.pageNum);
              if (!grouped[key]) grouped[key] = [];
              grouped[key].push({ x: meta.x, y: meta.y, w: meta.w, h: meta.h });
            }
            const color = window.__annolidMarks.color || "#ffb300";
            for (const key of Object.keys(grouped)) {
              const pageNum = parseInt(key, 10) || 0;
              if (!pageNum) continue;
              const st = _annolidGetPageState(pageNum);
              st.marks.highlights.push({
                id,
                kind: "note",
                rects: grouped[key],
                color,
                alpha: 0.18,
              });
              _annolidRenderMarks(pageNum);
            }
          }
        } catch (e) { }

        state.notes.unshift(note);
        window.__annolidUserState = state;
        _annolidUpdatePersistenceButtons();
        if (window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(450);
        try {
          const bridge = window.__annolidBridge;
          if (bridge && typeof bridge.logEvent === "function") {
            bridge.logEvent({
              type: "note_add",
              label: "Note added",
              noteId: id,
              pageNum: note.pageNum || 1,
              offsetFrac: note.offsetFrac || 0,
              snippet: note.snippet || "",
            });
          }
        } catch (e) { }
        _annolidOpenNotesModal();
        _annolidSetActiveNote(id);
        try {
          if (noteEditor) noteEditor.focus();
        } catch (e) { }
      }

      function _annolidSaveActiveNote() {
        const state = _annolidEnsureUserState();
        if (!_annolidActiveNoteId) return;
        const idx = (state.notes || []).findIndex((n) => String(n.id || "") === String(_annolidActiveNoteId));
        if (idx < 0) return;
        const note = state.notes[idx];
        note.text = noteEditor ? String(noteEditor.value || "") : String(note.text || "");
        note.updatedAt = _annolidNowSec();
        state.notes[idx] = note;
        window.__annolidUserState = state;
        if (window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(450);
        _annolidRenderNotesUi();
        try {
          const bridge = window.__annolidBridge;
          if (bridge && typeof bridge.logEvent === "function") {
            bridge.logEvent({
              type: "note_save",
              label: "Note saved",
              noteId: note.id || "",
              pageNum: parseInt(note.pageNum, 10) || 1,
              offsetFrac: parseFloat(note.offsetFrac || 0) || 0,
              snippet: note.snippet || "",
            });
          }
        } catch (e) { }
      }

      function _annolidDeleteActiveNote() {
        const state = _annolidEnsureUserState();
        if (!_annolidActiveNoteId) return;
        const id = String(_annolidActiveNoteId);
        state.notes = (state.notes || []).filter((n) => String(n.id || "") !== id);
        window.__annolidUserState = state;
        // Remove associated highlights.
        try {
          const pages = window.__annolidPages || {};
          Object.keys(pages).forEach((key) => {
            const st = pages[key];
            if (!st || !st.marks || !Array.isArray(st.marks.highlights)) return;
            st.marks.highlights = st.marks.highlights.filter((hl) => String(hl.id || "") !== id);
            _annolidRenderMarks(st.pageNum);
          });
        } catch (e) { }
        _annolidActiveNoteId = null;
        if (noteEditor) noteEditor.value = "";
        if (noteMeta) noteMeta.textContent = "Select a note to view/edit.";
        _annolidUpdatePersistenceButtons();
        if (window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(450);
        _annolidRenderNotesUi();
        try {
          const bridge = window.__annolidBridge;
          if (bridge && typeof bridge.logEvent === "function") {
            bridge.logEvent({
              type: "note_delete",
              label: "Note deleted",
              noteId: id,
            });
          }
        } catch (e) { }
      }

      window.__annolidOpenNotesAndSelect = function (noteId) {
        try {
          _annolidOpenNotesModal();
          if (noteId) {
            _annolidSetActiveNote(String(noteId));
          }
        } catch (e) { }
      };

      if (bookmarkBtn) bookmarkBtn.addEventListener("click", _annolidToggleBookmark);
      if (notesBtn) notesBtn.addEventListener("click", _annolidOpenNotesModal);
      if (noteCloseBtn) noteCloseBtn.addEventListener("click", _annolidCloseNotesModal);
      if (noteAddBtn) noteAddBtn.addEventListener("click", _annolidAddNoteFromSelection);
      if (noteSaveBtn) noteSaveBtn.addEventListener("click", _annolidSaveActiveNote);
      if (noteDeleteBtn) noteDeleteBtn.addEventListener("click", _annolidDeleteActiveNote);
      if (notesSearch) notesSearch.addEventListener("input", _annolidRenderNotesUi);
      if (noteEditor) noteEditor.addEventListener("input", () => {
        const state = _annolidEnsureUserState();
        if (!_annolidActiveNoteId) return;
        const idx = (state.notes || []).findIndex((n) => String(n.id || "") === String(_annolidActiveNoteId));
        if (idx < 0) return;
        const note = state.notes[idx];
        note.text = String(noteEditor.value || "");
        note.updatedAt = _annolidNowSec();
        state.notes[idx] = note;
        window.__annolidUserState = state;
        _annolidRenderNotesUi();
        if (window.__annolidRequestSaveUserState) window.__annolidRequestSaveUserState(900);
      });
      if (notesModal) {
        notesModal.addEventListener("click", (ev) => {
          // Only close on backdrop clicks for real modals (not popups).
          if (notesModal.classList && notesModal.classList.contains("annolid-modal")) {
            if (ev.target === notesModal) _annolidCloseNotesModal();
          }
        });
      }
      document.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape") {
          _annolidCloseNotesModal();
        }
      });
      _annolidUpdateBookmarkButton();

      function _annolidNormalizeText(text) {
        if (typeof _speech.normalizeText === "function") return _speech.normalizeText(text);
        return String(text || "").replace(/\u00ad/g, "").replace(/\s+/g, " ").trim();
      }

      function _annolidMergeHyphenated(prevText, nextText) {
        if (typeof _speech.mergeHyphenated === "function") return _speech.mergeHyphenated(prevText, nextText);
        return _annolidNormalizeText(String(prevText || "") + " " + String(nextText || ""));
      }

      function _annolidMedian(values) {
        if (typeof _speech.median === "function") return _speech.median(values);
        if (!values || !values.length) return 0;
        const sorted = values.slice().sort((a, b) => a - b);
        return sorted[Math.floor(sorted.length / 2)];
      }

      function _annolidGroupLinesIntoColumns(lines, pageWidth) {
        if (typeof _speech.groupLinesIntoColumns === "function") {
          return _speech.groupLinesIntoColumns(lines, pageWidth, true);
        }
        return [lines || []];
      }

      function _annolidBuildLinesFromEntries(entries) {
        if (typeof _speech.buildLinesFromDomEntries === "function") {
          return _speech.buildLinesFromDomEntries(entries);
        }
        return [];
      }

      function _annolidLinesToParagraphs(lines, pageNum) {
        if (typeof _speech.linesToParagraphs === "function") {
          return _speech.linesToParagraphs(lines, pageNum, true);
        }
        return [];
      }

      function _annolidBuildParagraphsForPage(pageNum) {
        const state = _annolidGetPageState(pageNum);
        if (!state || !state.pageDiv) return [];
        const pageDiv = state.pageDiv;
        const spans = Array.from(pageDiv.querySelectorAll(".textLayer span"));
        if (!spans.length) return [];
        const pageRect = pageDiv.getBoundingClientRect();
        const entries = [];
        spans.forEach((span) => {
          const text = _annolidNormalizeText(span.textContent || "");
          if (!text) return;
          const idx = parseInt(span.dataset.annolidIndex || "-1", 10);
          const cachedMeta = (idx >= 0 && window.__annolidSpanMeta) ? window.__annolidSpanMeta[idx] : null;
          let x, y, w, h;
          if (cachedMeta && cachedMeta.isOcrBox && isFinite(cachedMeta.w) && cachedMeta.w > 0) {
            x = cachedMeta.x;
            y = cachedMeta.y;
            w = cachedMeta.w;
            h = cachedMeta.h;
          } else {
            const rect = span.getBoundingClientRect();
            x = rect.left - pageRect.left;
            y = rect.top - pageRect.top;
            w = rect.width;
            h = rect.height;
          }
          const entry = { idx, text, x, y, w, h };
          if (span.dataset && span.dataset.annolidOcrLine != null && span.dataset.annolidOcrLine !== "") {
            const lid = parseInt(span.dataset.annolidOcrLine, 10);
            if (!Number.isNaN(lid) && lid >= 0) entry.ocrLineId = lid;
          }
          if (span.dataset && span.dataset.annolidOcrBlock != null && span.dataset.annolidOcrBlock !== "") {
            const bid = parseInt(span.dataset.annolidOcrBlock, 10);
            if (!Number.isNaN(bid) && bid >= 0) entry.ocrBlockId = bid;
          }
          if (span.dataset && span.dataset.annolidOcrClass) {
            entry.layoutClass = String(span.dataset.annolidOcrClass);
          }
          entries.push(entry);
        });
        if (!entries.length) return [];
        const pageWidth = Math.max(1, pageRect.width || state.width || 1);
        const pageHeight = Math.max(1, pageRect.height || state.height || 1);
        const ocrPage = window.__annolidOcrPages && window.__annolidOcrPages[String(pageNum)];
        if (
          ocrPage &&
          ocrPage.replaceExisting === false &&
          typeof _speech.attachOcrLayoutToDomEntries === "function"
        ) {
          _speech.attachOcrLayoutToDomEntries(entries, ocrPage, pageWidth, pageHeight);
        }
        // Build lines first, then partition into layout blocks / columns / spanning bands.
        const rawLines = _annolidBuildLinesFromEntries(entries);
        // Propagate layout block IDs onto DOM-built lines in O(N) when enriched by OCR LayoutNet.
        const entryByIdx = new Map();
        for (let ei = 0; ei < entries.length; ei++) {
          if (entries[ei] && entries[ei].idx >= 0) entryByIdx.set(entries[ei].idx, entries[ei]);
        }
        for (let li = 0; li < rawLines.length; li++) {
          const ln = rawLines[li];
          if (!ln || ln.ocrBlockId != null || !Array.isArray(ln.spans) || !ln.spans.length) continue;
          const counts = new Map();
          let bestBlk = null;
          let bestCnt = 0;
          let bestCls = "";
          for (let si = 0; si < ln.spans.length; si++) {
            const ent = entryByIdx.get(ln.spans[si]);
            if (ent && ent.ocrBlockId != null) {
              const c = (counts.get(ent.ocrBlockId) || 0) + 1;
              counts.set(ent.ocrBlockId, c);
              if (c > bestCnt) {
                bestCnt = c;
                bestBlk = ent.ocrBlockId;
                if (ent.layoutClass) bestCls = ent.layoutClass;
              }
            }
          }
          if (bestBlk != null) {
            ln.ocrBlockId = bestBlk;
            if (bestCls && !ln.layoutClass) ln.layoutClass = bestCls;
          }
        }
        const colLines = _annolidGroupLinesIntoColumns(rawLines, pageWidth);

        const paragraphs = [];
        colLines.forEach((lines) => {
          const colParas = _annolidLinesToParagraphs(lines, pageNum);
          colParas.forEach((p) => paragraphs.push(p));
        });

        window.__annolidParagraphsByPage[String(pageNum)] = paragraphs;
        return paragraphs;
      }

      function _annolidRebuildParagraphIndex() {
        const totalPages = window.__annolidTotalPages || 0;
        const paragraphs = [];
        const offsets = {};
        let offset = 0;
        for (let p = 1; p <= totalPages; p++) {
          offsets[p] = offset;
          const pageList = window.__annolidParagraphsByPage[String(p)] || [];
          pageList.forEach((para) => paragraphs.push(para));
          offset += pageList.length;
        }
        window.__annolidParagraphs = paragraphs;
        window.__annolidParagraphOffsets = offsets;
        window.__annolidParagraphTotal = offset;
      }

      function _annolidFindParagraphIndexBySpan(pageNum, spanIdx) {
        const list = window.__annolidParagraphsByPage[String(pageNum)] || [];
        for (let i = 0; i < list.length; i++) {
          const spans = list[i].spans || [];
          if (spans.indexOf(spanIdx) >= 0) return i;
        }
        return -1;
      }

      function _annolidInferColumnCutFromParagraphs(paras, pageWidth) {
        if (!Array.isArray(paras) || paras.length < 10) return null;
        if (!isFinite(pageWidth) || pageWidth <= 1) return null;
        const wideLimit = pageWidth * 0.82;
        const leftXMax = [];
        const rightXMin = [];
        for (const p of paras) {
          if (!p) continue;
          const xMin = (p.xMin == null) ? NaN : p.xMin;
          const xMax = (p.xMax == null) ? NaN : p.xMax;
          if (!isFinite(xMin) || !isFinite(xMax) || xMax <= xMin) continue;
          const w = xMax - xMin;
          // Ignore full-width blocks (titles, figures, centered headers).
          if (w >= wideLimit) continue;
          const c = (xMin + xMax) * 0.5;
          if (!isFinite(c)) continue;
          if (c < pageWidth * 0.5) leftXMax.push(xMax);
          else rightXMin.push(xMin);
        }
        if (leftXMax.length < 3 || rightXMin.length < 3) return null;
        leftXMax.sort((a, b) => a - b);
        rightXMin.sort((a, b) => a - b);
        // Robust quantiles to reduce outlier influence (indentation, footnotes).
        const q = (arr, t) => arr[Math.max(0, Math.min(arr.length - 1, Math.round(t * (arr.length - 1))))];
        const leftEdge = q(leftXMax, 0.70);
        const rightEdge = q(rightXMin, 0.30);
        if (!isFinite(leftEdge) || !isFinite(rightEdge) || rightEdge <= leftEdge) return null;
        const gap = rightEdge - leftEdge;
        const minGap = Math.max(26, pageWidth * 0.06);
        if (gap < minGap) return null;
        const cut = (leftEdge + rightEdge) * 0.5;
        // Two-column cut is usually near the center; keep this conservative.
        if (cut < pageWidth * 0.35 || cut > pageWidth * 0.65) return null;
        return cut;
      }

      function _annolidFindParagraphIndexByPoint(pageNum, x, y) {
        const list = window.__annolidParagraphsByPage[String(pageNum)] || [];
        let pageWidth = null;
        try {
          const state = _annolidGetPageState(pageNum);
          if (state && state.pageDiv && state.pageDiv.getBoundingClientRect) {
            const r = state.pageDiv.getBoundingClientRect();
            if (r && isFinite(r.width) && r.width > 1) pageWidth = r.width;
          }
        } catch (e) { }
        if (!isFinite(pageWidth) || pageWidth <= 1) {
          let maxX = 0;
          for (const p of list) {
            if (p && isFinite(p.xMax)) maxX = Math.max(maxX, p.xMax);
          }
          pageWidth = Math.max(1, maxX || 1);
        }
        const columnCut = _annolidInferColumnCutFromParagraphs(list, pageWidth);
        const clickIsLeft = (columnCut != null) ? (x < columnCut) : null;
        const wideLimit = (isFinite(pageWidth) && pageWidth > 1) ? (pageWidth * 0.82) : Infinity;
        let candidateIdxs = null;
        if (columnCut != null && clickIsLeft != null) {
          candidateIdxs = [];
          for (let i = 0; i < list.length; i++) {
            const para = list[i];
            if (!para) continue;
            const xMin0 = (para.xMin == null) ? NaN : para.xMin;
            const xMax0 = (para.xMax == null) ? NaN : para.xMax;
            if (!isFinite(xMin0) || !isFinite(xMax0) || xMax0 <= xMin0) continue;
            const w = xMax0 - xMin0;
            const c = (xMin0 + xMax0) * 0.5;
            const isWide = (w >= wideLimit);
            const sameSide = isWide || ((clickIsLeft && c < columnCut) || (!clickIsLeft && c >= columnCut));
            if (sameSide) candidateIdxs.push(i);
          }
          if (candidateIdxs.length < 3) candidateIdxs = null;
        }
        let best = -1;
        let bestDist = Infinity;
        const scan = (candidateIdxs && candidateIdxs.length) ? candidateIdxs : null;
        const total = scan ? scan.length : list.length;
        for (let k = 0; k < total; k++) {
          const i = scan ? scan[k] : k;
          const para = list[i];
          if (para.yMin == null || para.yMax == null) continue;
          const xMin = (para.xMin == null) ? -Infinity : para.xMin;
          const xMax = (para.xMax == null) ? Infinity : para.xMax;
          const yMin = para.yMin;
          const yMax = para.yMax;
          const dx = (x < xMin) ? (xMin - x) : ((x > xMax) ? (x - xMax) : 0);
          const dy = (y < yMin) ? (yMin - y) : ((y > yMax) ? (y - yMax) : 0);
          if (dx === 0 && dy === 0) return i;
          const dist = dx + dy;
          if (dist < bestDist) {
            best = i;
            bestDist = dist;
          }
        }
        return best;
      }

      async function _annolidBuildTextParagraphsForPage(pageNum) {
        if (!window.__annolidPdf) return;
        const existing = window.__annolidParagraphsByPage[String(pageNum)];
        if (existing && existing.length) return;
        // Prefer cached OCR lines when present for unrendered pages.
        const ocrPage = window.__annolidOcrPages && window.__annolidOcrPages[String(pageNum)];
        if (ocrPage && Array.isArray(ocrPage.lines) && ocrPage.lines.length) {
          const normLines = [];
          for (let i = 0; i < ocrPage.lines.length; i++) {
            const ln = ocrPage.lines[i];
            if (!ln || !Array.isArray(ln.bbox) || ln.bbox.length < 4) continue;
            const text = _annolidNormalizeText(ln.text || "");
            if (!text) continue;
            const xMin = Number(ln.bbox[0]) * 1000;
            const yMin = Number(ln.bbox[1]) * 1000;
            const xMax = Number(ln.bbox[2]) * 1000;
            const yMax = Number(ln.bbox[3]) * 1000;
            normLines.push({
              text,
              spans: [],
              xMin,
              yMin,
              xMax,
              yMax,
              yCenter: (yMin + yMax) * 0.5,
              h: Math.max(1, yMax - yMin),
              ocrLineId: ln.lineId != null ? Number(ln.lineId) : i,
              ocrBlockId: ln.blockId != null ? Number(ln.blockId) : null,
              layoutClass: ln.layoutClass || "",
            });
          }
          if (normLines.length) {
            const colGroups = (typeof _speech.groupLinesIntoColumns === "function")
              ? _speech.groupLinesIntoColumns(normLines, 1000, true)
              : [normLines];
            const paragraphs = [];
            for (let g = 0; g < colGroups.length; g++) {
              const groupParas = (typeof _speech.linesToParagraphs === "function")
                ? _speech.linesToParagraphs(colGroups[g], pageNum, true)
                : [];
              for (let k = 0; k < groupParas.length; k++) paragraphs.push(groupParas[k]);
            }
            window.__annolidParagraphsByPage[String(pageNum)] = paragraphs;
            return;
          }
        }
        const page = await window.__annolidPdf.getPage(pageNum);
        const textContent = await page.getTextContent();
        const viewport1 = page.getViewport({ scale: 1, rotation: 0 });
        const linesRaw = _annolidExtractLinesFromTextContent(textContent);
        const colGroups = (typeof _speech.groupLinesIntoColumns === "function")
          ? _speech.groupLinesIntoColumns(linesRaw, viewport1.width || 1, false)
          : [_annolidOrderLinesForReading(linesRaw, viewport1.width || 1)];
        const paragraphs = [];
        for (let g = 0; g < colGroups.length; g++) {
          const groupParas = (typeof _speech.linesToParagraphs === "function")
            ? _speech.linesToParagraphs(colGroups[g], pageNum, false)
            : [];
          for (let k = 0; k < groupParas.length; k++) paragraphs.push(groupParas[k]);
        }
        window.__annolidParagraphsByPage[String(pageNum)] = paragraphs;
      }

      async function _annolidEnsureParagraphsFrom(pageNum) {
        const totalPages = window.__annolidTotalPages || 0;
        for (let p = pageNum; p <= totalPages; p++) {
          const existing = window.__annolidParagraphsByPage[String(p)];
          if (!existing || !existing.length) {
            try {
              await _annolidBuildTextParagraphsForPage(p);
            } catch (pageErr) {
              console.warn("Skipping text extraction failure on page", p, pageErr);
            }
            await new Promise(r => setTimeout(r, 0));
          }
        }
        _annolidRebuildParagraphIndex();
      }

      document.addEventListener("selectionchange", () => {
        try {
          const sel = window.getSelection ? window.getSelection() : null;
          window.__annolidSelection = sel ? sel.toString() : "";
          window.__annolidSelectionSpans = [];
          if (sel && !sel.isCollapsed && window.__annolidSpans.length) {
            const ranges = [];
            for (let i = 0; i < sel.rangeCount; i++) {
              ranges.push(sel.getRangeAt(i));
            }
            window.__annolidSpans.forEach((span, idx) => {
              for (const range of ranges) {
                if (range.intersectsNode(span)) {
                  window.__annolidSelectionSpans.push(idx);
                  break;
                }
              }
            });
          }
        } catch (e) {
          window.__annolidSelection = "";
          window.__annolidSelectionSpans = [];
        }
      });
      let loadingTask = null;
      const loadingConfig = {
        // Keep rendering resilient for malformed PDFs; surface hard failures
        // via promise rejection while avoiding noisy worker warnings.
        stopAtErrors: false,
        verbosity: (pdfjsLib.VerbosityLevel && typeof pdfjsLib.VerbosityLevel.ERRORS === "number")
          ? pdfjsLib.VerbosityLevel.ERRORS
          : 0,
      };
      if (pdfBase64 && pdfBase64.length > 0) {
        const raw = atob(pdfBase64);
        const bytes = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) {
          bytes[i] = raw.charCodeAt(i) & 0xff;
        }
        loadingTask = pdfjsLib.getDocument({
          ...loadingConfig,
          data: bytes,
        });
      } else {
        loadingTask = pdfjsLib.getDocument({
          ...loadingConfig,
          url: pdfUrl,
        });
      }
      const pdf = await loadingTask.promise;
      window.__annolidPdf = pdf;
      window.__annolidPdfLoaded = true;
      var container = document.getElementById("viewerContainer");
      const MIN_SCALE = 0.25;
      const MAX_SCALE = 4.0;
      const DEFAULT_SCALE = 1.25;
      let scale = DEFAULT_SCALE;
      let rotation = 0;
      let nextPage = 1;
      let renderEpoch = 0;
      let renderChain = Promise.resolve();
      let zoomBusy = false;
      let pendingZoom = null;
      let renderFailureCounts = {};
      const total = pdf.numPages || 1;
      window.__annolidTotalPages = total;
      // Load persisted user state (disk via Qt bridge, plus localStorage).
      const initialStateRaw = (window.__annolidInitialUserState && typeof window.__annolidInitialUserState === "object")
        ? window.__annolidInitialUserState
        : null;
      const localStateRaw = _annolidGetStoredUserState();
      let annolidUserState = _annolidNormalizeUserState(
        _annolidPickNewestState(
          _annolidNormalizeUserState(initialStateRaw || {}),
          _annolidNormalizeUserState(localStateRaw || {}),
        ) || (initialStateRaw || localStateRaw || {})
      );
      try {
        const bridgeStateRaw = await _annolidFetchBridgeUserState();
        if (bridgeStateRaw) {
          const bridgeState = _annolidNormalizeUserState(bridgeStateRaw);
          const chosen = _annolidPickNewestState(annolidUserState, bridgeState) || annolidUserState;
          annolidUserState = _annolidNormalizeUserState(_annolidMergeUserState(chosen, bridgeState));
          annolidUserState.updatedAt = Math.max(
            annolidUserState.updatedAt || 0,
            bridgeState.updatedAt || 0,
          );
        }
      } catch (e) { }
      window.__annolidUserState = annolidUserState;
      // Apply persisted reading view (scale/rotation) early so rendering uses it.
      try {
        const reading = (annolidUserState && annolidUserState.reading) ? annolidUserState.reading : {};
        if (reading && typeof reading.zoom === "number" && isFinite(reading.zoom)) {
          scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, reading.zoom));
        }
        if (reading && typeof reading.rotation === "number" && isFinite(reading.rotation)) {
          rotation = reading.rotation;
        }
      } catch (e) { }
      // Apply persisted marks to page states (they will render as pages appear).
      try {
        const marks = (annolidUserState && annolidUserState.marks) ? annolidUserState.marks : null;
        const pages = marks && marks.pages ? marks.pages : null;
        if (pages && typeof pages === "object") {
          for (const key of Object.keys(pages)) {
            const entry = pages[key];
            const pageNum = parseInt(key, 10) || 0;
            if (!pageNum || !entry) continue;
            const st = _annolidGetPageState(pageNum);
            const strokes = entry.strokes || [];
            const highlights = entry.highlights || [];
            st.marks.strokes = Array.isArray(strokes) ? strokes : [];
            st.marks.highlights = Array.isArray(highlights) ? highlights : [];
          }
        }
      } catch (e) { }
      // Apply persisted tool defaults.
      try {
        const tool = (annolidUserState && annolidUserState.tool) ? annolidUserState.tool : {};
        if (tool && typeof tool.color === "string" && tool.color) window.__annolidMarks.color = tool.color;
        if (tool && typeof tool.size === "number" && isFinite(tool.size)) window.__annolidMarks.size = tool.size;
      } catch (e) { }
      let pdfObjectUrl = null;
      let pdfObjectUrlPromise = null;

      const titleEl = document.getElementById("annolidTitle");
      const prevPageBtn = document.getElementById("annolidPrevPage");
      const nextPageBtn = document.getElementById("annolidNextPage");
      const pageInput = document.getElementById("annolidPageInput");
      const totalPagesEl = document.getElementById("annolidTotalPages");
      const zoomOutBtn = document.getElementById("annolidZoomOut");
      const zoomInBtn = document.getElementById("annolidZoomIn");
      const zoomResetBtn = document.getElementById("annolidZoomReset");
      const zoomFitBtn = document.getElementById("annolidZoomFit");
      const rotateBtn = document.getElementById("annolidRotate");
      const zoomLabel = document.getElementById("annolidZoomLabel");
      const printBtn = document.getElementById("annolidPrint");
      const menuBtn = document.getElementById("annolidMenuBtn");
      const menuPanel = document.getElementById("annolidMenuPanel");
      const resumeBtn = document.getElementById("annolidResumeBtn");
      const clearStateBtn = document.getElementById("annolidClearStateBtn");
      const previewModal = document.getElementById("annolidPreviewModal");
      const previewCloseBtn = document.getElementById("annolidPreviewClose");
      const previewZoomOutBtn = document.getElementById("annolidPreviewZoomOut");
      const previewZoomInBtn = document.getElementById("annolidPreviewZoomIn");
      const previewZoomResetBtn = document.getElementById("annolidPreviewZoomReset");
      const previewTitleEl = document.getElementById("annolidPreviewTitle");
      const previewTextEl = document.getElementById("annolidPreviewText");
      const previewBody = document.getElementById("annolidPreviewBody");
      const previewCanvas = document.getElementById("annolidPreviewCanvas");
      const previewWrap = document.getElementById("annolidPreviewCanvasWrap");
      const previewGrid = document.getElementById("annolidPreviewGrid");
      const previewHighlight = document.getElementById("annolidPreviewHighlight");
      const previewCtx = previewCanvas ? previewCanvas.getContext("2d") : null;
      const citePopover = document.getElementById("annolidCitePopover");
      const citeTitleEl = document.getElementById("annolidCiteTitle");
      const citeBodyEl = document.getElementById("annolidCiteBody");
      const previewState = {
        open: false,
        scale: 2.0,
        pageNum: 1,
        info: null,
        title: "",
        mode: "",
        citation: null,
        autoclose: false,
      };
      const citePopoverState = {
        open: false,
        kind: "",
        key: null,
        number: null,
        anchor: null,
        autoclose: true,
      };
      let citeHoverTimer = null;
      let citeCloseTimer = null;
      let previewCloseTimer = null;

      if (titleEl) titleEl.textContent = pdfTitle || "PDF";
      if (totalPagesEl) totalPagesEl.textContent = String(total);
      if (pageInput) pageInput.setAttribute("max", String(total));
      _annolidUpdatePersistenceButtons();

      function _annolidClampScale(value) {
        const v = parseFloat(value);
        if (!isFinite(v)) return DEFAULT_SCALE;
        return Math.max(MIN_SCALE, Math.min(MAX_SCALE, v));
      }

      function _annolidNormalizeRotation(value) {
        const v = parseInt(value, 10);
        const norm = isFinite(v) ? ((v % 360) + 360) % 360 : 0;
        const steps = [0, 90, 180, 270];
        let closest = 0;
        let bestDiff = Infinity;
        steps.forEach((step) => {
          const diff = Math.abs(step - norm);
          if (diff < bestDiff) {
            bestDiff = diff;
            closest = step;
          }
        });
        return closest;
      }

      let _annolidLastReportedZoom = -1;
      function _annolidUpdateZoomLabel() {
        const pct = Math.round(_annolidClampScale(scale) * 100);
        if (zoomLabel) {
          zoomLabel.textContent = String(pct) + "%";
        }
        try {
          if (pct !== _annolidLastReportedZoom) {
            const bridge = window.__annolidBridge;
            if (bridge && typeof bridge.onZoomChanged === "function") {
              _annolidLastReportedZoom = pct;
              bridge.onZoomChanged(pct);
            }
          }
        } catch (e) { }
      }

      function _annolidCleanupObjectUrl() {
        if (pdfObjectUrl) {
          try { URL.revokeObjectURL(pdfObjectUrl); } catch (e) { }
        }
        pdfObjectUrl = null;
        pdfObjectUrlPromise = null;
      }

      async function _annolidGetPdfObjectUrl() {
        if (pdfObjectUrl) return pdfObjectUrl;
        if (!pdfObjectUrlPromise) {
          if (pdf && typeof pdf.getData === "function") {
            pdfObjectUrlPromise = pdf.getData().then((data) => {
              const blob = new Blob([data], { type: "application/pdf" });
              pdfObjectUrl = URL.createObjectURL(blob);
              return pdfObjectUrl;
            }).catch(() => {
              pdfObjectUrlPromise = null;
              return pdfUrl;
            });
          } else {
            pdfObjectUrlPromise = Promise.resolve(pdfUrl);
          }
        }
        const url = await pdfObjectUrlPromise;
        if (url) pdfObjectUrl = url;
        return url || pdfUrl;
      }

      function _annolidGetSavedAnchor() {
        const state = window.__annolidUserState || {};
        const reading = state.reading || {};
        const pageNum = parseInt(reading.pageNum || ((typeof reading.page === "number") ? (reading.page + 1) : 1), 10) || 1;
        const frac = (typeof reading.offsetFrac === "number" && isFinite(reading.offsetFrac)) ? reading.offsetFrac : 0;
        return {
          pageNum: Math.max(1, Math.min(total, pageNum)),
          offsetFrac: Math.max(0, Math.min(1, frac)),
        };
      }

      function _annolidGetStoppedAnchor() {
        const state = window.__annolidUserState || {};
        const stopped = state.readingStopped || {};
        const pageNum = parseInt(stopped.pageNum || 0, 10) || 0;
        const frac = (typeof stopped.offsetFrac === "number" && isFinite(stopped.offsetFrac)) ? stopped.offsetFrac : 0;
        if (!pageNum) return null;
        return {
          pageNum: Math.max(1, Math.min(total, pageNum)),
          offsetFrac: Math.max(0, Math.min(1, frac)),
        };
      }

      function _annolidGetResumeAnchor() {
        return _annolidGetStoppedAnchor() || _annolidGetSavedAnchor();
      }

      function _annolidHasSavedState() {
        try {
          const state = window.__annolidUserState || {};
          const anchor = _annolidGetSavedAnchor();
          const hasProgress = anchor.pageNum > 1 || anchor.offsetFrac > 0.02;
          const hasBookmarks = Array.isArray(state.bookmarks) && state.bookmarks.length > 0;
          const hasNotes = Array.isArray(state.notes) && state.notes.length > 0;
          const marks = state.marks && state.marks.pages ? state.marks.pages : null;
          const hasMarks = marks && typeof marks === "object" && Object.keys(marks).length > 0;
          return hasProgress || hasBookmarks || hasNotes || hasMarks;
        } catch (e) {
          return false;
        }
      }

      async function _annolidResumeFromSavedState(force) {
        try {
          const anchor = _annolidGetResumeAnchor();
          if (anchor.pageNum <= 1 && anchor.offsetFrac <= 0.02) return;
          if (!force && anchor.pageNum > 12) {
            // Avoid rendering hundreds of pages on startup; user can click Resume.
            return;
          }
          await _annolidEnsureRenderedThrough(anchor.pageNum);
          _annolidScrollToPage(anchor.pageNum, anchor.offsetFrac);
          _annolidUpdateNavState();
          try {
            const bridge = window.__annolidBridge;
            if (bridge && typeof bridge.logEvent === "function") {
              bridge.logEvent({
                type: "resume",
                label: "Resume reading",
                pageNum: anchor.pageNum || 1,
                offsetFrac: anchor.offsetFrac || 0,
              });
            }
          } catch (e) { }
        } catch (e) { }
      }

      function _annolidUpdatePersistenceButtons() {
        if (resumeBtn) {
          const anchor = _annolidGetResumeAnchor();
          const show = anchor.pageNum > 1 || anchor.offsetFrac > 0.02;
          resumeBtn.classList.toggle("annolid-hidden", !show);
          if (show) {
            resumeBtn.textContent = `Resume reading (page ${anchor.pageNum})`;
          }
        }
        if (clearStateBtn) {
          clearStateBtn.classList.toggle("annolid-hidden", !_annolidHasSavedState());
        }
      }

      function _annolidClearSavedState() {
        window.__annolidSuppressAutosave = true;
        try {
          if (_annolidSaveTimer) {
            clearTimeout(_annolidSaveTimer);
            _annolidSaveTimer = null;
          }
        } catch (e) { }
        try {
          if (annolidStorageKey) localStorage.removeItem(annolidStorageKey);
        } catch (e) { }
        try {
          _annolidClearBridgeUserState();
        } catch (e) { }
        try {
          window.__annolidUserState = _annolidNormalizeUserState({});
        } catch (e) { }
        try {
          _annolidClearMarks();
        } catch (e) { }
        try {
          if (typeof _annolidUpdateBookmarkButton === "function") _annolidUpdateBookmarkButton();
        } catch (e) { }
        try {
          _annolidUpdatePersistenceButtons();
        } catch (e) { }
        window.__annolidSuppressAutosave = false;
      }

      function _annolidCloseMenu() {
        if (menuPanel) menuPanel.classList.remove("annolid-open");
      }
      function _annolidToggleMenu() {
        if (!menuPanel) return;
        const open = menuPanel.classList.contains("annolid-open");
        if (open) menuPanel.classList.remove("annolid-open");
        else {
          menuPanel.classList.add("annolid-open");
        }
      }

      if (menuBtn) menuBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        _annolidToggleMenu();
      });
      if (menuPanel) menuPanel.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const target = ev.target;
        const action = target && target.dataset ? target.dataset.action : "";
        if (!action) return;
        _annolidCloseMenu();
        switch (action) {
          case "resume":
            _annolidResumeFromSavedState(true);
            break;
          case "panel-reader":
            _annolidToggleSettingsPanel("reader");
            break;
          case "panel-voice":
            _annolidToggleSettingsPanel("voice");
            break;
          case "panel-view":
            _annolidToggleSettingsPanel("view");
            break;
          case "panel-log":
            _annolidToggleSettingsPanel("log");
            break;
          case "panel-files":
            _annolidToggleSettingsPanel("files");
            break;
          case "first-page":
            _annolidGoToPage(1);
            break;
          case "fit":
            _annolidZoomFitWidth();
            break;
          case "reset":
            _annolidRerenderAll(1.0);
            break;
          case "print":
            _annolidPrintPdf().catch(() => { });
            break;
          case "clear-state":
            _annolidClearSavedState();
            break;
          default:
            break;
        }
      });
      document.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape") {
          _annolidCloseMenu();
        }
      });
      document.addEventListener("click", () => {
        _annolidCloseMenu();
      });
      window.addEventListener("beforeunload", _annolidCleanupObjectUrl);

      function _annolidOpenPreviewModal(title) {
        if (!previewModal) return;
        if (previewCloseTimer) {
          clearTimeout(previewCloseTimer);
          previewCloseTimer = null;
        }
        previewState.open = true;
        previewState.title = String(title || "Preview");
        if (previewTitleEl) previewTitleEl.textContent = previewState.title;
        _annolidSetPreviewLayout(previewState.mode || "");
        previewModal.classList.add("annolid-open");
      }

      function _annolidClosePreviewModal() {
        if (!previewModal) return;
        previewState.open = false;
        previewModal.classList.remove("annolid-open");
        previewState.info = null;
        previewState.mode = "";
        previewState.citation = null;
        previewState.autoclose = false;
        if (previewHighlight) previewHighlight.style.display = "none";
        _annolidSetPreviewLayout("");
      }

      function _annolidEscapeHtml(text) {
        return String(text || "")
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }

      function _annolidSetPreviewText(text) {
        if (!previewTextEl) return;
        const t = String(text || "").trim();
        if (!t) {
          previewTextEl.innerHTML = '<span class="annolid-muted">No preview available.</span>';
          return;
        }
        previewTextEl.textContent = t;
      }

      function _annolidSetPreviewMessage(message) {
        if (!previewTextEl) return;
        previewTextEl.innerHTML = '<span class="annolid-muted">' + _annolidEscapeHtml(message) + "</span>";
      }

      function _annolidSetPreviewLayout(mode) {
        const isCitation = mode === "citation";
        if (previewWrap) previewWrap.style.display = isCitation ? "none" : "";
        if (previewGrid) {
          previewGrid.classList.toggle("annolid-preview-citation", isCitation);
        }
        if (previewHighlight) previewHighlight.style.display = "none";
      }

      function _annolidShowCitePopover(title, text, anchorEl, kind, key, number) {
        if (!citePopover || !citeBodyEl) return;
        if (citeCloseTimer) {
          clearTimeout(citeCloseTimer);
          citeCloseTimer = null;
        }
        citePopoverState.open = true;
        citePopoverState.kind = kind || "";
        citePopoverState.key = (key != null) ? String(key) : null;
        citePopoverState.number = (number != null) ? number : null;
        citePopoverState.anchor = anchorEl || null;
        if (citeTitleEl) {
          citeTitleEl.textContent = String(title || "Citation");
        }
        citeBodyEl.textContent = String(text || "").trim() || "No preview available.";
        citePopover.classList.add("annolid-open");
        _annolidPositionCitePopover(anchorEl);
      }

      function _annolidShowCitationPopover(number, text, anchorEl) {
        const n = parseInt(number, 10);
        if (!n) return;
        _annolidShowCitePopover(
          "Reference [" + String(n) + "]",
          text,
          anchorEl,
          "numeric",
          "ref:" + String(n),
          n
        );
      }

      function _annolidHideCitationPopover() {
        if (!citePopover) return;
        citePopoverState.open = false;
        citePopoverState.kind = "";
        citePopoverState.key = null;
        citePopoverState.number = null;
        citePopoverState.anchor = null;
        citePopover.classList.remove("annolid-open");
      }

      function _annolidPositionCitePopover(anchorEl) {
        if (!citePopover || !anchorEl) return;
        if (!document.body.contains(anchorEl)) {
          _annolidHideCitationPopover();
          return;
        }
        const rect = anchorEl.getBoundingClientRect();
        citePopover.style.visibility = "hidden";
        citePopover.classList.add("annolid-open");
        const popRect = citePopover.getBoundingClientRect();
        const margin = 8;
        const viewportW = window.innerWidth || document.documentElement.clientWidth || 1;
        const viewportH = window.innerHeight || document.documentElement.clientHeight || 1;
        let left = rect.left + rect.width / 2 - popRect.width / 2;
        left = Math.max(margin, Math.min(left, viewportW - popRect.width - margin));
        let top = rect.bottom + margin;
        if (top + popRect.height > viewportH - margin) {
          top = rect.top - popRect.height - margin;
        }
        if (top < margin) {
          top = Math.min(viewportH - popRect.height - margin, rect.bottom + margin);
        }
        citePopover.style.left = Math.round(left) + "px";
        citePopover.style.top = Math.round(top) + "px";
        citePopover.style.visibility = "visible";
      }

      function _annolidUpdateCitePopoverPosition() {
        if (!citePopoverState.open) return;
        _annolidPositionCitePopover(citePopoverState.anchor);
      }

      const referenceIndex = {
        built: false,
        building: false,
        promise: null,
        byNumber: {},
        byAuthorYear: {},
        authorYearPromises: {},
        pageTextCache: {},
        startPage: null,
      };

      function _annolidSimplifyAlpha(text) {
        return String(text || "").toLowerCase().replace(/[^a-z]/g, "");
      }

      function _annolidIsReferencesHeading(text) {
        const t = _annolidSimplifyAlpha(text);
        return (
          t.startsWith("references") ||
          t.startsWith("bibliography") ||
          t.startsWith("literaturecited")
        );
      }

      function _annolidParseReferenceStart(text) {
        const t = String(text || "").trim();
        if (!t) return null;
        let m = /^\[\s*(\d{1,4})\s*\]/.exec(t);
        if (m) return parseInt(m[1], 10);
        m = /^\(\s*(\d{1,4})\s*\)/.exec(t);
        if (m) return parseInt(m[1], 10);
        m = /^(\d{1,4})$/.exec(t);
        if (m) {
          const n = parseInt(m[1], 10);
          if (n >= 1 && n <= 999) return n;
        }
        m = /^(\d{1,4})\s*[\.)]\s*/.exec(t);
        if (m) {
          const n = parseInt(m[1], 10);
          if (n >= 1 && n <= 999) return n;
        }
        m = /^(\d{1,4})\s+(?=[A-Za-z])/.exec(t);
        if (m) {
          const n = parseInt(m[1], 10);
          if (n >= 1 && n <= 999) return n;
        }
        return null;
      }

      function _annolidParseCitationNumber(text) {
        const raw = String(text || "").replace(/\s+/g, "");
        if (!raw) return null;
        let m = /^\[(\d{1,4})\]$/.exec(raw);
        if (m) return parseInt(m[1], 10);
        m = /^\[(\d{1,4})[,;\]]/.exec(raw);
        if (m) return parseInt(m[1], 10);
        m = /^\((\d{1,4})\)$/.exec(raw);
        if (m) return parseInt(m[1], 10);
        return null;
      }

      function _annolidExtractAuthorYearPairs(text) {
        const out = [];
        const s = String(text || "");
        if (!s) return out;
        // Patterns like: Bordes et al., 2024; Chen et al., 2025b
        const re = /([A-Z][A-Za-z\u00c0-\u017f'\u2019\u2018\u2010\u2011\u2012\u2013\u2014-]{2,})(?:\s+(et\s+al\.)\s*)?(?:,|\()\s*((?:19|20)\d{2})([a-z])?\s*\)?/g;
        let m;
        while ((m = re.exec(s)) !== null) {
          const author = String(m[1] || "").trim();
          const etal = String(m[2] || "").trim();
          const year = parseInt(m[3], 10);
          const suffix = (m[4] || "").trim();
          if (!author || !isFinite(year)) continue;
          const start = (typeof m.index === "number") ? m.index : 0;
          const end = (typeof re.lastIndex === "number") ? re.lastIndex : (start + String(m[0] || "").length);
          out.push({
            author,
            year,
            suffix,
            key: (author.toLowerCase() + ":" + String(year) + suffix.toLowerCase()),
            display: author + (etal ? " et al." : "") + ", " + String(year) + suffix,
            start,
            end,
          });
        }
        return out;
      }

      function _annolidFindCitationFromSpan(span, clientX = null, clientY = null) {
        if (!span) return null;
        const lineSpans = _annolidGetLineSpansForSpan(span);
        const lineInfo = _annolidBuildLineText(lineSpans);
        const range = lineInfo.ranges.get(span);
        if (lineInfo.text && range) {
          let anchorPos = null;
          const off = _annolidTextOffsetInSpanAtPoint(span, clientX, clientY);
          if (off != null) {
            anchorPos = range.start + off;
          }
          const center = (anchorPos != null) ? anchorPos : ((range.start + range.end) * 0.5);

          function pickClosestByCenter(localCenter, entries) {
            if (!entries || !entries.length) return null;
            let best = entries[0];
            let bestDist = Infinity;
            entries.forEach((e) => {
              const s0 = (typeof e.start === "number") ? e.start : 0;
              const e0 = (typeof e.end === "number") ? e.end : s0;
              const c0 = (s0 + e0) * 0.5;
              const dist = Math.abs(c0 - localCenter);
              if (dist < bestDist) {
                bestDist = dist;
                best = e;
              }
            });
            return best;
          }

          function extractNumericTokens(groupText) {
            const tokens = [];
            const str = String(groupText || "");
            const numRe = /\d{1,4}/g;
            let mm;
            while ((mm = numRe.exec(str)) !== null) {
              const n = parseInt(mm[0], 10);
              if (!n) continue;
              const start = mm.index;
              const end = mm.index + mm[0].length;
              tokens.push({ number: n, start, end });
            }
            return tokens;
          }

          const matches = _annolidExtractCitationMatches(lineInfo.text);
          for (const match of matches) {
            if (range.start < match.end && range.end > match.start) {
              const tokens = extractNumericTokens(match.text || "");
              if (!tokens.length) return null;
              const localCenter = center - match.start;
              const picked = pickClosestByCenter(localCenter, tokens);
              const n = picked ? parseInt(picked.number || 0, 10) : 0;
              if (n) return { kind: "numeric", number: n };
            }
          }

          // Author-year citations: [Bordes et al., 2024, Chen et al., 2025b]
          const text = lineInfo.text;
          const groupRe = /\[[^\]]*(?:19|20)\d{2}[a-z]?[^\]]*\]|\([^\)]*(?:19|20)\d{2}[a-z]?[^\)]*\)/g;
          let gm;
          while ((gm = groupRe.exec(text)) !== null) {
            const gText = gm[0] || "";
            const gStart = gm.index;
            const gEnd = gm.index + gText.length;
            if (!(range.start < gEnd && range.end > gStart)) continue;
            // Require at least one letter so we don't treat (2024) as a citation.
            if (!/[A-Za-z\u00c0-\u017f]/.test(gText)) continue;
            const pairs = _annolidExtractAuthorYearPairs(gText);
            if (!pairs.length) continue;
            const localCenter = center - gStart;
            // Prefer matching the span's year if it contains one, otherwise choose closest pair by position.
            let chosen = null;
            try {
              const digits = (String(span.textContent || "").match(/\d{4}/) || [])[0] || "";
              if (digits) {
                const targetYear = parseInt(digits, 10);
                const found = pairs.find((p) => parseInt(p.year, 10) === targetYear);
                if (found) chosen = found;
              }
            } catch (e) { }
            if (!chosen) {
              // If center falls inside a pair, choose it; else closest.
              const inside = pairs.find((p) => {
                const s0 = (typeof p.start === "number") ? p.start : 0;
                const e0 = (typeof p.end === "number") ? p.end : s0;
                return localCenter >= s0 && localCenter <= e0;
              });
              chosen = inside || pickClosestByCenter(localCenter, pairs) || pairs[0];
            }
            return {
              kind: "authorYear",
              raw: gText,
              chosen,
              pairs,
            };
          }
        }

        // Fallback: only accept strict numeric bracket/paren patterns.
        const t0 = String(span.textContent || "").trim();
        const n0 = _annolidParseCitationNumber(t0);
        if (n0) return { kind: "numeric", number: n0 };
        const prev = _annolidGetSpanNeighborText(span, -1);
        const next = _annolidGetSpanNeighborText(span, 1);
        const combo = (prev || "") + (t0 || "") + (next || "");
        const n1 = _annolidParseCitationNumber(combo);
        if (n1) return { kind: "numeric", number: n1 };
        return null;
      }

      function _annolidGetSpanNeighborText(span, dir) {
        try {
          const sib = (dir < 0) ? span.previousElementSibling : span.nextElementSibling;
          if (!sib || sib.tagName !== "SPAN") return "";
          return String(sib.textContent || "").trim();
        } catch (e) {
          return "";
        }
      }

      function _annolidGetLineSpansForSpan(span) {
        if (!span) return [];
        const layer = span.closest ? span.closest(".textLayer") : null;
        if (!layer) return [span];
        let targetRect = null;
        try { targetRect = span.getBoundingClientRect(); } catch (e) { targetRect = null; }
        if (!targetRect) return [span];
        const targetY = targetRect.top + targetRect.height * 0.5;
        const tol = Math.max(2, targetRect.height * 0.6);
        const spans = Array.from(layer.querySelectorAll("span"));
        return spans.filter((s) => {
          try {
            const r = s.getBoundingClientRect();
            const y = r.top + r.height * 0.5;
            return Math.abs(y - targetY) <= tol;
          } catch (e) {
            return false;
          }
        });
      }

      function _annolidBuildLineText(spans) {
        const items = [];
        spans.forEach((s) => {
          try {
            const text = String(s.textContent || "");
            if (!text) return;
            const r = s.getBoundingClientRect();
            items.push({ span: s, rect: r, text });
          } catch (e) { }
        });
        if (!items.length) return { text: "", ranges: new Map() };
        items.sort((a, b) => a.rect.left - b.rect.left);
        let text = "";
        let cursor = 0;
        let prevRight = null;
        const ranges = new Map();
        items.forEach((item) => {
          if (!item.text) return;
          if (text && prevRight != null) {
            const gap = item.rect.left - prevRight;
            if (gap > 3) {
              text += " ";
              cursor += 1;
            }
          }
          const start = cursor;
          text += item.text;
          cursor += item.text.length;
          ranges.set(item.span, { start, end: cursor });
          prevRight = item.rect.right;
        });
        return { text, ranges };
      }

      function _annolidExtractCitationMatches(text) {
        const out = [];
        if (!text) return out;
        const re = /[\[(]\s*\d{1,4}(?:\s*[-–—]\s*\d{1,4})?(?:\s*[,;]\s*\d{1,4}(?:\s*[-–—]\s*\d{1,4})?)*\s*[\])]/g;
        let m;
        while ((m = re.exec(text)) !== null) {
          out.push({ text: m[0], start: m.index, end: m.index + m[0].length });
        }
        return out;
      }

      function _annolidFindCitationNumberFromSpan(span, clientX = null, clientY = null) {
        const c = _annolidFindCitationFromSpan(span, clientX, clientY);
        if (!c || c.kind !== "numeric") return null;
        return parseInt(c.number || 0, 10) || null;
      }

      function _annolidTextOffsetInSpanAtPoint(span, clientX, clientY) {
        try {
          if (!span) return null;
          if (clientX == null || clientY == null) return null;
          const spanText = String(span.textContent || "");
          const spanTextLen = spanText.length;
          const approxByRect = () => {
            try {
              if (!spanTextLen) return null;
              const r = span.getBoundingClientRect();
              const w = r && isFinite(r.width) ? r.width : 0;
              if (!(w > 2)) return null;
              const frac = Math.max(0, Math.min(1, (clientX - r.left) / w));
              return Math.max(0, Math.min(spanTextLen, Math.round(frac * spanTextLen)));
            } catch (e) {
              return null;
            }
          };

          const doc = document;
          let node = null;
          let offset = null;
          if (doc.caretPositionFromPoint) {
            const pos = doc.caretPositionFromPoint(clientX, clientY);
            if (pos) {
              node = pos.offsetNode;
              offset = pos.offset;
            }
          } else if (doc.caretRangeFromPoint) {
            const range = doc.caretRangeFromPoint(clientX, clientY);
            if (range) {
              node = range.startContainer;
              offset = range.startOffset;
            }
          }
          if (!node) return approxByRect();
          if (node.nodeType === Node.ELEMENT_NODE) {
            const elementNode = node;
            const idx0 = Math.max(0, Math.min(elementNode.childNodes.length, offset || 0));
            let candidate = elementNode.childNodes[idx0] || elementNode.childNodes[idx0 - 1] || null;
            if (candidate && candidate.nodeType !== Node.TEXT_NODE) {
              const tw = document.createTreeWalker(candidate, NodeFilter.SHOW_TEXT, null);
              candidate = tw.nextNode();
            }
            if (candidate && candidate.nodeType === Node.TEXT_NODE) {
              node = candidate;
              offset = 0;
            } else {
              return approxByRect();
            }
          }

          const el = (node.nodeType === Node.ELEMENT_NODE) ? node : (node.parentElement || null);
          const owner = el && el.closest ? el.closest(".textLayer span") : null;
          if (owner !== span) return approxByRect();

          let idx = 0;
          const walker = document.createTreeWalker(span, NodeFilter.SHOW_TEXT, null);
          let cur;
          while ((cur = walker.nextNode())) {
            const t = cur.nodeValue || "";
            if (cur === node) {
              idx += Math.max(0, Math.min(t.length, offset || 0));
              break;
            }
            idx += t.length;
          }
          if (!isFinite(idx)) return approxByRect();
          return Math.max(0, Math.min(spanTextLen, idx));
        } catch (e) {
          return null;
        }
      }

      function _annolidFindUnderlyingTextSpan(linkEl, clientX = null, clientY = null) {
        try {
          // Prefer the actual pointer position when available (more reliable than link center).
          if (clientX != null && clientY != null && document.elementsFromPoint) {
            const els = document.elementsFromPoint(clientX, clientY) || [];
            for (const el of els) {
              if (!el || !el.tagName) continue;
              if (el.tagName === "SPAN" && el.closest && el.closest(".textLayer")) {
                return el;
              }
            }
          }

          const pageDiv = linkEl && linkEl.closest ? linkEl.closest(".page") : null;
          const layer = pageDiv ? pageDiv.querySelector(".textLayer") : null;
          const spans = layer ? Array.from(layer.querySelectorAll("span")) : [];
          const linkRect = linkEl.getBoundingClientRect();
          const lx = linkRect.left + linkRect.width / 2;
          const ly = linkRect.top + linkRect.height / 2;
          const px = (clientX != null) ? clientX : lx;
          const py = (clientY != null) ? clientY : ly;

          function intersects(a, b) {
            return !(a.right < b.left || a.left > b.right || a.bottom < b.top || a.top > b.bottom);
          }
          function containsPoint(r, x, y) {
            return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
          }
          function intersectionArea(a, b) {
            const w = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
            const h = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
            return w * h;
          }

          let best = null;
          let bestScore = -Infinity;
          for (const s of spans) {
            let r = null;
            try { r = s.getBoundingClientRect(); } catch (e) { r = null; }
            if (!r) continue;
            if (!intersects(r, linkRect)) continue;
            const hit = containsPoint(r, px, py);
            const area = intersectionArea(r, linkRect);
            const cx = r.left + r.width / 2;
            const cy = r.top + r.height / 2;
            const dist = Math.hypot(cx - px, cy - py);
            // Prioritize direct pointer hit, then intersection area, then distance.
            const score = (hit ? 1e9 : 0) + (area * 10.0) - dist;
            if (score > bestScore) {
              bestScore = score;
              best = s;
            }
          }
          if (best) return best;

          // Last resort: link center elementsFromPoint.
          if (document.elementsFromPoint) {
            const els = document.elementsFromPoint(lx, ly) || [];
            for (const el of els) {
              if (!el || !el.tagName) continue;
              if (el.tagName === "SPAN" && el.closest && el.closest(".textLayer")) {
                return el;
              }
            }
          }
        } catch (e) { }
        return null;
      }

      function _annolidExtractLinesFromTextContent(textContent) {
        if (typeof _speech.extractLinesFromTextContent === "function") {
          return _speech.extractLinesFromTextContent(textContent);
        }
        return [];
      }

      function _annolidOrderLinesForReading(lines, pageWidth) {
        if (typeof _speech.orderLinesForReading === "function") {
          return _speech.orderLinesForReading(lines, pageWidth);
        }
        return Array.isArray(lines) ? lines.slice() : [];
      }

      async function _annolidFindReferencesStartPage() {
        const maxScan = Math.min(total, 120);
        const minP = Math.max(1, total - maxScan + 1);
        let inRefsBlock = false;
        let earliestRefsPage = null;
        let nonRefStreak = 0;
        for (let p = total; p >= minP; p--) {
          try {
            const page = await pdf.getPage(p);
            const tc = await page.getTextContent();
            const lines = _annolidExtractLinesFromTextContent(tc);
            const anyHeading = lines.some((l) => _annolidIsReferencesHeading((l.text || "").trim()));
            let starts = 0;
            for (const line of lines) {
              if (_annolidParseReferenceStart((line.text || "").trim()) != null) {
                starts += 1;
                if (starts >= 2) break;
              }
            }
            const isRefsPage = anyHeading || starts >= 2 || (inRefsBlock && starts >= 1);
            if (isRefsPage) {
              inRefsBlock = true;
              earliestRefsPage = p;
              nonRefStreak = 0;
              continue;
            }
            if (inRefsBlock) {
              nonRefStreak += 1;
              if (nonRefStreak >= 2) break;
            }
          } catch (e) { }
        }
        if (earliestRefsPage != null) return earliestRefsPage;
        return Math.max(1, total - 25);
      }

      async function _annolidBuildReferenceIndex() {
        if (referenceIndex.built || referenceIndex.building) return referenceIndex.promise;
        referenceIndex.building = true;
        referenceIndex.promise = (async () => {
          const start = await _annolidFindReferencesStartPage();
          referenceIndex.startPage = start;
          const byNum = {};
          let started = false;
          let current = null;
          for (let p = start; p <= total; p++) {
            let page = null;
            try {
              page = await pdf.getPage(p);
            } catch (e) {
              continue;
            }
            let tc = null;
            try {
              tc = await page.getTextContent();
            } catch (e) {
              continue;
            }
            const viewport1 = page.getViewport({ scale: 1, rotation: 0 });
            const linesRaw = _annolidExtractLinesFromTextContent(tc);
            const lines = _annolidOrderLinesForReading(linesRaw, viewport1.width || 1);
            for (const line of lines) {
              const text = (line.text || "").trim();
              if (!text) continue;
              if (_annolidIsReferencesHeading(text)) {
                started = true;
                continue;
              }
              if (!started) {
                const firstN = _annolidParseReferenceStart(text);
                if (firstN == null) {
                  continue;
                }
                started = true;
              }
              const n = _annolidParseReferenceStart(text);
              if (n != null && isFinite(n)) {
                if (current && current.num != null) {
                  byNum[String(current.num)] = current;
                }
                const rect = [line.xMin, line.yMin, line.xMax, line.yMax];
                current = {
                  num: n,
                  pageNum: p,
                  text: text,
                  rect,
                };
                continue;
              }
              if (current) {
                current.text = _annolidNormalizeText(current.text + " " + text);
                const r = current.rect || [0, 0, 0, 0];
                current.rect = [
                  Math.min(r[0], line.xMin),
                  Math.min(r[1], line.yMin),
                  Math.max(r[2], line.xMax),
                  Math.max(r[3], line.yMax),
                ];
              }
            }
          }
          if (current && current.num != null) {
            byNum[String(current.num)] = current;
          }
          referenceIndex.byNumber = byNum;
          referenceIndex.built = true;
          referenceIndex.building = false;
          return byNum;
        })().catch(() => {
          referenceIndex.byNumber = {};
          referenceIndex.built = true;
          referenceIndex.building = false;
          return referenceIndex.byNumber;
        });
        return referenceIndex.promise;
      }

      async function _annolidGetReference(number) {
        const key = String(parseInt(number, 10) || "");
        if (!key) return null;
        if (!referenceIndex.built) {
          await _annolidBuildReferenceIndex();
        }
        return referenceIndex.byNumber[key] || null;
      }

      async function _annolidOpenCitationPreview(number, fallbackDest, autoclose = true, anchorEl = null) {
        const n = parseInt(number, 10);
        if (!n) return false;
        if (citePopoverState.open && citePopoverState.kind === "numeric" && citePopoverState.number === n) {
          _annolidPositionCitePopover(anchorEl || citePopoverState.anchor);
          return true;
        }
        citePopoverState.autoclose = !!autoclose;
        _annolidShowCitationPopover(n, `Loading reference [${n}]…`, anchorEl);
        const ref = await _annolidGetReference(n);
        if (!ref) {
          _annolidShowCitationPopover(
            n,
            `Reference [${n}] not found in this PDF.`,
            anchorEl || citePopoverState.anchor
          );
          return false;
        }
        _annolidShowCitationPopover(
          n,
          ref.text || "",
          anchorEl || citePopoverState.anchor
        );
        return true;
      }

      function _annolidStripReferenceNumberPrefix(text) {
        const t = String(text || "").trim();
        if (!t) return "";
        return t
          .replace(/^\[\s*\d{1,4}\s*\]\s*/g, "")
          .replace(/^\(\s*\d{1,4}\s*\)\s*/g, "")
          .replace(/^\d{1,4}\s*[\.)]\s*/g, "")
          .replace(/^\d{1,4}\s+(?=[A-Za-z])/g, "")
          .trim();
      }

      function _annolidBuildScholarUrl(query) {
        const q = String(query || "").trim();
        const base = "https://scholar.google.com/scholar?hl=en&q=";
        return base + encodeURIComponent(q || "");
      }

      function _annolidBuildContextQueryFromLine(lineText, citationMatchText) {
        const text = String(lineText || "");
        const match = String(citationMatchText || "");
        if (!text) return "";
        let idx = -1;
        if (match) idx = text.indexOf(match);
        if (idx < 0) idx = Math.floor(text.length * 0.5);
        const start = Math.max(0, idx - 120);
        const end = Math.min(text.length, idx + 120);
        let snippet = text.slice(start, end);
        if (match) snippet = snippet.replace(match, " ");
        // Remove other bracketed numeric groups to keep the query focused.
        snippet = snippet.replace(/[\[(]\s*\d{1,4}(?:\s*[-–—]\s*\d{1,4})?(?:\s*[,;]\s*\d{1,4}(?:\s*[-–—]\s*\d{1,4})?)*\s*[\])]/g, " ");
        snippet = _annolidNormalizeText(snippet);
        // Drop trailing sentence fragments if the snippet is too long.
        if (snippet.length > 180) snippet = snippet.slice(0, 180).trim();
        return snippet;
      }

      function _annolidPickClosestIndex(localCenter, tokens) {
        if (!tokens || !tokens.length) return 0;
        let bestIndex = 0;
        let bestDist = Infinity;
        for (let i = 0; i < tokens.length; i++) {
          const t = tokens[i];
          const s0 = (typeof t.start === "number") ? t.start : 0;
          const e0 = (typeof t.end === "number") ? t.end : s0;
          const c0 = (s0 + e0) * 0.5;
          const dist = Math.abs(c0 - localCenter);
          if (dist < bestDist) {
            bestDist = dist;
            bestIndex = i;
          }
        }
        return bestIndex;
      }

      function _annolidFindNumericCitationGroupFromSpan(span, clientX = null, clientY = null) {
        if (!span) return null;
        const lineSpans = _annolidGetLineSpansForSpan(span);
        const lineInfo = _annolidBuildLineText(lineSpans);
        const range = lineInfo.ranges.get(span);
        if (!lineInfo.text || !range) return null;
        let anchorPos = null;
        const off = _annolidTextOffsetInSpanAtPoint(span, clientX, clientY);
        if (off != null) {
          anchorPos = range.start + off;
        }
        const center = (anchorPos != null) ? anchorPos : ((range.start + range.end) * 0.5);
        const matches = _annolidExtractCitationMatches(lineInfo.text);
        for (const match of matches) {
          if (!(range.start < match.end && range.end > match.start)) continue;
          const str = String(match.text || "");
          const tokens = [];
          const numRe = /\d{1,4}/g;
          let mm;
          while ((mm = numRe.exec(str)) !== null) {
            const n = parseInt(mm[0], 10);
            if (!n) continue;
            const start = mm.index;
            const end = mm.index + mm[0].length;
            tokens.push({ number: n, start, end });
          }
          if (!tokens.length) return null;
          const localCenter = center - match.start;
          const pickedIndex = _annolidPickClosestIndex(localCenter, tokens);
          return {
            raw: str,
            numbers: tokens.map((t) => parseInt(t.number || 0, 10)).filter((n) => n),
            pickedIndex,
            contextQuery: _annolidBuildContextQueryFromLine(lineInfo.text, str),
          };
        }
        return null;
      }

      async function _annolidOpenScholarForCitationGroup(group, anchorEl = null) {
        try {
          if (!group || !group.numbers || !group.numbers.length) return false;
          const numbers = group.numbers.map((n) => parseInt(n, 10)).filter((n) => n);
          if (!numbers.length) return false;
          const activeIndex = Math.max(0, Math.min(parseInt(group.pickedIndex || 0, 10) || 0, numbers.length - 1));
          try { await _annolidBuildReferenceIndex(); } catch (e) { }
          const refs = await Promise.all(numbers.map((n) => _annolidGetReference(n).catch(() => null)));
          const contextQuery = String(group.contextQuery || "").trim();
          const items = [];
          for (let i = 0; i < numbers.length; i++) {
            const n = numbers[i];
            const ref = refs[i];
            const refText = ref && ref.text ? String(ref.text) : "";
            const stripped = _annolidStripReferenceNumberPrefix(refText);
            const query = (stripped || refText || contextQuery || ("Reference " + String(n))).slice(0, 240);
            const title = (stripped || "").slice(0, 120);
            items.push({
              number: String(n),
              title: title,
              query: query,
              url: _annolidBuildScholarUrl(query),
            });
          }
          const payload = {
            groupLabel: String(group.raw || "").trim() || ("[" + numbers.join(", ") + "]"),
            activeIndex: activeIndex,
            items: items,
          };
          if (window.__annolidBridge && typeof window.__annolidBridge.openScholarCitations === "function") {
            window.__annolidBridge.openScholarCitations(payload);
            return true;
          }
          const first = items[activeIndex] || items[0];
          if (first && first.url) window.open(String(first.url), "_blank");
          return true;
        } catch (e) {
          return false;
        }
      }

      async function _annolidOpenScholarForAuthorYear(citation, anchorEl = null) {
        try {
          const chosen = citation && citation.chosen ? citation.chosen : null;
          const raw = citation ? String(citation.raw || "").trim() : "";
          const query = chosen && chosen.display ? String(chosen.display) : (raw || "citation");
          const item = {
            number: "",
            title: "",
            query: query,
            url: _annolidBuildScholarUrl(query),
          };
          const payload = {
            groupLabel: raw || "Citation",
            activeIndex: 0,
            items: [item],
          };
          if (window.__annolidBridge && typeof window.__annolidBridge.openScholarCitations === "function") {
            window.__annolidBridge.openScholarCitations(payload);
            return true;
          }
          window.open(String(item.url), "_blank");
          return true;
        } catch (e) {
          return false;
        }
      }

      async function _annolidResolveDestination(dest) {
        try {
          let resolved = dest;
          if (typeof resolved === "string") {
            resolved = await pdf.getDestination(resolved);
          }
          if (!resolved || !Array.isArray(resolved) || resolved.length < 2) return null;
          const ref = resolved[0];
          const kind = String(resolved[1] || "");
          let pageIndex = 0;
          try {
            pageIndex = await pdf.getPageIndex(ref);
          } catch (e) {
            pageIndex = 0;
          }
          const pageNum = (pageIndex || 0) + 1;
          const out = { pageNum, kind, left: null, top: null, right: null, bottom: null };
          if (kind === "XYZ") {
            out.left = resolved.length > 2 ? resolved[2] : null;
            out.top = resolved.length > 3 ? resolved[3] : null;
          } else if (kind === "FitH" || kind === "FitBH") {
            out.top = resolved.length > 2 ? resolved[2] : null;
          } else if (kind === "FitV" || kind === "FitBV") {
            out.left = resolved.length > 2 ? resolved[2] : null;
          } else if (kind === "FitR") {
            out.left = resolved.length > 2 ? resolved[2] : null;
            out.bottom = resolved.length > 3 ? resolved[3] : null;
            out.right = resolved.length > 4 ? resolved[4] : null;
            out.top = resolved.length > 5 ? resolved[5] : null;
          }
          return out;
        } catch (e) {
          return null;
        }
      }

      async function _annolidRenderPreview() {
        if (!previewState.open || !previewCanvas || !previewWrap || !previewBody || !previewCtx) return;
        if (previewState.mode === "citation") {
          if (previewHighlight) previewHighlight.style.display = "none";
          return;
        }
        const info = previewState.info;
        const pageNum = previewState.pageNum;
        try {
          const page = await pdf.getPage(pageNum);
          const viewport = page.getViewport({ scale: previewState.scale, rotation });
          previewCanvas.width = Math.max(1, Math.round(viewport.width));
          previewCanvas.height = Math.max(1, Math.round(viewport.height));
          previewCanvas.style.width = viewport.width + "px";
          previewCanvas.style.height = viewport.height + "px";
          if (previewCtx) {
            try { previewCtx.setTransform(1, 0, 0, 1, 0, 0); } catch (e) { }
            try { previewCtx.clearRect(0, 0, previewCanvas.width, previewCanvas.height); } catch (e) { }
          }
          await page.render({ canvasContext: previewCtx, viewport }).promise;

          let highlightRect = null;
          if (info && info.kind === "FitR" && info.left != null && info.right != null && info.bottom != null && info.top != null) {
            try {
              const rect = [info.left, info.bottom, info.right, info.top];
              const vrect = viewport.convertToViewportRectangle(rect);
              const x1 = Math.min(vrect[0], vrect[2]);
              const x2 = Math.max(vrect[0], vrect[2]);
              const y1 = Math.min(vrect[1], vrect[3]);
              const y2 = Math.max(vrect[1], vrect[3]);
              highlightRect = { x: x1, y: y1, w: Math.max(2, x2 - x1), h: Math.max(2, y2 - y1) };
            } catch (e) {
              highlightRect = null;
            }
          } else if (info && info.top != null) {
            try {
              const xPdf = (info.left != null) ? info.left : 0;
              const yPdf = info.top;
              const pt = viewport.convertToViewportPoint(xPdf, yPdf);
              const x = pt[0];
              const y = pt[1];
              highlightRect = { x: Math.max(0, x - 20), y: Math.max(0, y - 14), w: 220, h: 36 };
            } catch (e) {
              highlightRect = null;
            }
          }

          if (previewHighlight && highlightRect) {
            previewHighlight.style.display = "block";
            previewHighlight.style.left = Math.max(0, highlightRect.x) + "px";
            previewHighlight.style.top = Math.max(0, highlightRect.y) + "px";
            previewHighlight.style.width = Math.max(2, highlightRect.w) + "px";
            previewHighlight.style.height = Math.max(2, highlightRect.h) + "px";
            const targetY = Math.max(0, highlightRect.y - 90);
            try {
              previewBody.scrollTo({ top: targetY, behavior: "smooth" });
            } catch (e) {
              previewBody.scrollTop = targetY;
            }
          } else if (previewHighlight) {
            previewHighlight.style.display = "none";
          }
        } catch (e) {
          if (previewHighlight) previewHighlight.style.display = "none";
        }
      }

      async function _annolidOpenDestinationPreview(dest, title) {
        const info = await _annolidResolveDestination(dest);
        if (!info) return false;
        previewState.mode = "dest";
        previewState.citation = null;
        previewState.autoclose = false;
        previewState.pageNum = info.pageNum || 1;
        previewState.info = info;
        _annolidSetPreviewMessage("Jump target preview");
        _annolidSetPreviewLayout("dest");
        _annolidOpenPreviewModal(title || ("Page " + String(previewState.pageNum)));
        await _annolidRenderPreview();
        return true;
      }

      if (previewCloseBtn) previewCloseBtn.addEventListener("click", () => _annolidClosePreviewModal());
      if (previewModal) previewModal.addEventListener("click", (ev) => {
        if (ev.target === previewModal) _annolidClosePreviewModal();
      });
      if (previewModal) previewModal.addEventListener("mouseenter", () => {
        if (previewCloseTimer) {
          clearTimeout(previewCloseTimer);
          previewCloseTimer = null;
        }
      });
      if (previewModal) previewModal.addEventListener("mouseleave", () => {
        if (!previewState.open || !previewState.autoclose) return;
        if (previewCloseTimer) clearTimeout(previewCloseTimer);
        previewCloseTimer = setTimeout(() => _annolidClosePreviewModal(), 450);
      });
      document.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape" && previewState.open) _annolidClosePreviewModal();
      });
      if (previewZoomOutBtn) previewZoomOutBtn.addEventListener("click", async () => {
        previewState.scale = Math.max(0.6, previewState.scale / 1.15);
        await _annolidRenderPreview();
      });
      if (previewZoomInBtn) previewZoomInBtn.addEventListener("click", async () => {
        previewState.scale = Math.min(6.0, previewState.scale * 1.15);
        await _annolidRenderPreview();
      });
      if (previewZoomResetBtn) previewZoomResetBtn.addEventListener("click", async () => {
        previewState.scale = 2.0;
        await _annolidRenderPreview();
      });

      if (citePopover) {
        citePopover.addEventListener("mouseenter", () => {
          if (citeCloseTimer) {
            clearTimeout(citeCloseTimer);
            citeCloseTimer = null;
          }
        });
        citePopover.addEventListener("mouseleave", () => {
          _annolidScheduleCitationClose();
        });
      }
      if (container) {
        container.addEventListener("scroll", () => _annolidUpdateCitePopoverPosition());
      }
      window.addEventListener("resize", () => _annolidUpdateCitePopoverPosition());

      function _annolidCancelCitationHover() {
        if (citeHoverTimer) {
          clearTimeout(citeHoverTimer);
          citeHoverTimer = null;
        }
      }

      function _annolidScheduleCitationHover(span, fallbackDest, autoclose, delayMs, clientX = null, clientY = null, citeOverride = null) {
        const cite = citeOverride || _annolidFindCitationFromSpan(span, clientX, clientY);
        if (!cite) return false;
        const citeKey = (cite.kind === "numeric")
          ? ("ref:" + String(cite.number || ""))
          : ("ay:" + String((cite.chosen && cite.chosen.key) ? cite.chosen.key : ""));
        if (citePopoverState.open && citePopoverState.key && citePopoverState.key === citeKey) {
          _annolidPositionCitePopover(span);
          return true;
        }
        _annolidCancelCitationHover();
        citeHoverTimer = setTimeout(() => {
          citeHoverTimer = null;
          if (cite.kind === "numeric") {
            _annolidOpenCitationPreview(
              cite.number,
              fallbackDest,
              autoclose,
              span
            ).catch(() => { });
          } else {
            _annolidOpenAuthorYearPreview(
              cite,
              fallbackDest,
              autoclose,
              span
            ).catch(() => { });
          }
        }, Math.max(80, delayMs || 220));
        return true;
      }

      function _annolidScheduleCitationClose() {
        if (!citePopoverState.open || !citePopoverState.autoclose) return;
        if (citeCloseTimer) clearTimeout(citeCloseTimer);
        citeCloseTimer = setTimeout(() => _annolidHideCitationPopover(), 350);
      }

      let _annolidHoverSpan = null;
      let _annolidHoverCiteKey = null;
      if (container) {
        container.addEventListener("click", (ev) => {
          try {
            if (ev.button !== 0) return;
            if (ev.defaultPrevented) return;
            const tool = (window.__annolidMarks && window.__annolidMarks.tool) ? window.__annolidMarks.tool : "select";
            if (tool !== "select") return;
            const link = ev.target && ev.target.closest ? ev.target.closest(".annotationLayer a") : null;
            if (link) return;
            const span = ev.target && ev.target.closest ? ev.target.closest(".textLayer span") : null;
            if (!span) return;
            const cite = _annolidFindCitationFromSpan(span, ev.clientX, ev.clientY);
            if (!cite) return;
            ev.preventDefault();
            ev.stopPropagation();
            if (cite.kind === "numeric") {
              const group = _annolidFindNumericCitationGroupFromSpan(span, ev.clientX, ev.clientY) || {
                raw: "[" + String(cite.number || "") + "]",
                numbers: [parseInt(cite.number || 0, 10)],
                pickedIndex: 0,
              };
              _annolidOpenScholarForCitationGroup(group, span).catch(() => { });
              return;
            }
            _annolidOpenScholarForAuthorYear(cite, span).catch(() => { });
          } catch (e) { }
        });
        container.addEventListener("mousemove", (ev) => {
          try {
            if (ev.buttons && ev.buttons !== 0) return;
            const tool = (window.__annolidMarks && window.__annolidMarks.tool) ? window.__annolidMarks.tool : "select";
            if (tool !== "select") return;
            const link = ev.target && ev.target.closest ? ev.target.closest(".annotationLayer a") : null;
            if (link) return;
            const span = ev.target && ev.target.closest ? ev.target.closest(".textLayer span") : null;
            let citeKey = null;
            const cite = _annolidFindCitationFromSpan(span, ev.clientX, ev.clientY);
            if (cite) {
              citeKey = (cite.kind === "numeric")
                ? ("ref:" + String(cite.number || ""))
                : ("ay:" + String((cite.chosen && cite.chosen.key) ? cite.chosen.key : ""));
            }
            if (span === _annolidHoverSpan && citeKey === _annolidHoverCiteKey) return;
            _annolidHoverSpan = span;
            _annolidHoverCiteKey = citeKey;
            if (!span) {
              _annolidCancelCitationHover();
              _annolidScheduleCitationClose();
              return;
            }
            _annolidCancelCitationHover();
            const handled = _annolidScheduleCitationHover(span, null, true, 200, ev.clientX, ev.clientY, cite);
            if (!handled) {
              _annolidScheduleCitationClose();
            }
          } catch (e) { }
        });
        container.addEventListener("mouseleave", () => {
          _annolidHoverSpan = null;
          _annolidHoverCiteKey = null;
          _annolidCancelCitationHover();
          _annolidScheduleCitationClose();
        });
      }

      // --- Persistence helpers (progress, marks, notes, bookmarks) ---------
      let _annolidSaveTimer = null;
      function _annolidExportUserState() {
        const base = _annolidNormalizeUserState(window.__annolidUserState || {});
        const anchor = (typeof _annolidGetScrollAnchor === "function")
          ? _annolidGetScrollAnchor()
          : { pageNum: (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1, offsetFrac: 0 };
        base.updatedAt = annolidNowMs() / 1000.0;
        base.reading = base.reading || {};
        base.reading.pageNum = anchor.pageNum || 1;
        base.reading.page = Math.max(0, (anchor.pageNum || 1) - 1);
        base.reading.offsetFrac = (typeof anchor.offsetFrac === "number" && isFinite(anchor.offsetFrac)) ? anchor.offsetFrac : 0;
        base.reading.zoom = scale;
        base.reading.rotation = rotation;
        base.tool = {
          color: window.__annolidMarks && window.__annolidMarks.color ? window.__annolidMarks.color : "#ffb300",
          size: window.__annolidMarks && typeof window.__annolidMarks.size === "number" ? window.__annolidMarks.size : 10,
        };
        const pagesRaw = window.__annolidPages || {};
        const pages = {};
        for (const key of Object.keys(pagesRaw)) {
          const st = pagesRaw[key];
          if (!st || !st.marks) continue;
          const strokes = st.marks.strokes || [];
          const highlights = st.marks.highlights || [];
          if ((strokes && strokes.length) || (highlights && highlights.length)) {
            pages[String(st.pageNum || key)] = {
              strokes: strokes,
              highlights: highlights,
            };
          }
        }
        base.marks = {
          pages,
          view: { zoom: scale, rotation },
        };
        if (!Array.isArray(base.bookmarks)) base.bookmarks = [];
        if (!Array.isArray(base.notes)) base.notes = [];
        return base;
      }
      function _annolidFlushSaveUserState() {
        try {
          if (window.__annolidSuppressAutosave) return;
          const state = _annolidExportUserState();
          window.__annolidUserState = state;
          _annolidSetStoredUserState(state);
          _annolidSendBridgeUserState(state);
        } catch (e) { }
      }
      function _annolidRequestSaveUserState(delayMs) {
        if (window.__annolidSuppressAutosave) return;
        const delay = Math.max(200, parseInt(delayMs || 0, 10) || 900);
        if (_annolidSaveTimer) clearTimeout(_annolidSaveTimer);
        _annolidSaveTimer = setTimeout(() => {
          _annolidSaveTimer = null;
          _annolidFlushSaveUserState();
        }, delay);
      }
      window.__annolidExportUserState = _annolidExportUserState;
      window.__annolidRequestSaveUserState = _annolidRequestSaveUserState;
      window.addEventListener("beforeunload", () => _annolidFlushSaveUserState());

      function _annolidBuildSentencesPayload(remaining, defaultPageNum, targetOpts) {
        const opts = targetOpts || {};
        const targetSpanIdx = (opts.targetSpanIdx != null && Number.isInteger(opts.targetSpanIdx) && opts.targetSpanIdx >= 0)
          ? opts.targetSpanIdx
          : null;
        const selSpanIdx = (opts.selSpanIdx != null) ? Number(opts.selSpanIdx) : -1;
        const selOffsetIsChar = !!opts.selOffsetIsChar;
        const selCharOffset = parseInt(opts.selCharOffset || 0, 10) || 0;
        const selectedText = String(opts.selectedText || "");

        const sentences = [];
        let sentenceCursor = 0;
        let startSentenceIdx = 0;
        const stripFillers = window.__annolidSkipFillers !== false;
        const cleanSpoken = (raw) => (typeof _speech.cleanTextForSpeech === "function")
          ? _speech.cleanTextForSpeech(raw || "", stripFillers)
          : _annolidNormalizeText(raw || "");
        const isSpeakable = (raw) => (typeof _speech.isSpeakableText === "function")
          ? _speech.isSpeakableText(raw || "")
          : !!String(raw || "").trim();
        const splitFallback = (text) => {
          const rawStr = String(text || "");
          if (!rawStr.trim()) return [];
          const out = [];
          const ranges = (typeof window.__annolidSplitTextIntoSentenceRanges === "function")
            ? (window.__annolidSplitTextIntoSentenceRanges(rawStr) || [])
            : [];
          for (const r of ranges) {
            const seg = cleanSpoken(rawStr.slice(r[0], r[1]));
            if (seg && isSpeakable(seg)) out.push(seg);
          }
          if (out.length) return out;
          const whole = cleanSpoken(rawStr);
          return (whole && isSpeakable(whole)) ? [whole] : [];
        };

        remaining.forEach((p, idx) => {
          const isTargetParagraph = (idx === 0);
          const paraSentences = [];
          if (typeof window.__annolidSplitParagraphIntoSentences === "function") {
            const splits = window.__annolidSplitParagraphIntoSentences(p) || [];
            if (splits.length) {
              splits.forEach((s) => {
                if (s && s.text && isSpeakable(s.text)) paraSentences.push(s);
              });
            }
          }
          const pageForPara = (parseInt(p.pageNum || p.page || 0, 10) || defaultPageNum);
          if (!paraSentences.length) {
            const segs = splitFallback(p.text || "");
            if (segs.length) {
              segs.forEach((seg) => {
                paraSentences.push({ text: seg, spans: [], pageNum: pageForPara });
              });
            }
          }
          if (!paraSentences.length) {
            return;
          }

          if (isTargetParagraph && paraSentences.length && targetSpanIdx != null) {
            let matched = -1;
            // First prefer an exact slice offset match (handles multi-sentence single spans).
            if (selOffsetIsChar && selSpanIdx === targetSpanIdx) {
              for (let i = 0; i < paraSentences.length; i++) {
                const slices = Array.isArray(paraSentences[i].spanSlices) ? paraSentences[i].spanSlices : [];
                const hit = slices.some((sl) => (
                  sl &&
                  sl.idx === targetSpanIdx &&
                  selCharOffset >= (parseInt(sl.startOffset || 0, 10) || 0) &&
                  (sl.endOffset == null || selCharOffset <= (parseInt(sl.endOffset, 10) || 0))
                ));
                if (hit) {
                  matched = i;
                  break;
                }
              }
            }
            if (matched < 0) {
              for (let i = 0; i < paraSentences.length; i++) {
                const spans = Array.isArray(paraSentences[i].spans) ? paraSentences[i].spans : [];
                if (spans.indexOf(targetSpanIdx) >= 0) {
                  matched = i;
                  break;
                }
              }
            }
            startSentenceIdx = sentenceCursor + Math.max(0, matched);
          }

          paraSentences.forEach((s) => sentences.push(s));
          sentenceCursor += paraSentences.length;
        });

        const totalSentences = sentences.length;
        if (startSentenceIdx < 0 || startSentenceIdx >= totalSentences) {
          startSentenceIdx = 0;
        }
        // Start from the clicked word within the starting sentence when possible.
        if (totalSentences && targetSpanIdx != null) {
          try {
            const startSentence = sentences[startSentenceIdx];
            const spans = Array.isArray(startSentence.spans) ? startSentence.spans : [];
            const pos = spans.indexOf(targetSpanIdx);
            if (pos >= 0) {
              const nodes = window.__annolidSpans || [];
              const trimmedSpans = spans.slice(pos);
              const origSlices = Array.isArray(startSentence.spanSlices)
                ? startSentence.spanSlices.slice(pos)
                : null;
              const trimmedInputs = [];
              const trimmedSlices = [];
              for (let i = 0; i < trimmedSpans.length; i++) {
                const spanIndex = trimmedSpans[i];
                const node = nodes[spanIndex];
                if (!node) continue;
                const fullRaw = String(node.textContent || "");
                const baseSlice = (origSlices && origSlices[i]) ? origSlices[i] : null;
                let sliceStart = baseSlice ? (parseInt(baseSlice.startOffset || 0, 10) || 0) : 0;
                const sliceEnd = (baseSlice && baseSlice.endOffset != null)
                  ? Math.min(fullRaw.length, parseInt(baseSlice.endOffset, 10) || fullRaw.length)
                  : fullRaw.length;
                if (i === 0) {
                  let cut = (selSpanIdx === targetSpanIdx && selOffsetIsChar)
                    ? selCharOffset
                    : sliceStart;
                  if ((!selOffsetIsChar || cut >= sliceEnd) && selectedText) {
                    const idx2 = fullRaw.toLowerCase().indexOf(selectedText.toLowerCase(), sliceStart);
                    if (idx2 >= 0 && idx2 < sliceEnd) cut = idx2;
                  }
                  sliceStart = Math.max(sliceStart, Math.min(sliceEnd, cut));
                }
                if (sliceEnd > sliceStart && fullRaw.slice(sliceStart, sliceEnd).trim()) {
                  trimmedInputs.push({
                    idx: spanIndex,
                    rawText: fullRaw,
                    startOffset: sliceStart,
                    endOffset: sliceEnd,
                  });
                  trimmedSlices.push({
                    idx: spanIndex,
                    startOffset: sliceStart,
                    endOffset: sliceEnd,
                  });
                }
              }
              const joined = (typeof _speech.buildJoinedSpanModel === "function")
                ? _speech.buildJoinedSpanModel(trimmedInputs)
                : null;
              const rebuilt = joined
                ? cleanSpoken(joined.combined)
                : cleanSpoken(
                    trimmedInputs.map((x) => x.rawText.slice(x.startOffset, x.endOffset)).join(" ")
                  );
              if (rebuilt && isSpeakable(rebuilt)) {
                startSentence.text = rebuilt;
                startSentence.spans = trimmedSlices.length ? trimmedSlices.map((s) => s.idx) : trimmedSpans;
                startSentence.spanSlices = trimmedSlices.length ? trimmedSlices : null;
              }
            }
          } catch (e) { }
        }
        return { sentences, startSentenceIdx, totalSentences };
      }

      window.__annolidStartReaderAtAnchor = async function (pageNum, offsetFrac) {
        try {
          const bridge = window.__annolidBridge || (await _annolidWaitForBridge(900));
          if (!bridge || typeof bridge.onParagraphClicked !== "function") return false;
          const target = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
          const frac = isFinite(offsetFrac) ? Math.max(0, Math.min(1, offsetFrac)) : 0;
          if (window.__annolidScrollToAnchor) {
            await window.__annolidScrollToAnchor(target, frac);
          } else {
            await _annolidEnsurePageAvailable(target);
            _annolidScrollToPage(target, frac);
          }

          let pageParas = window.__annolidParagraphsByPage[String(target)];
          if (!pageParas || !pageParas.length) {
            pageParas = _annolidBuildParagraphsForPage(target);
            _annolidRebuildParagraphIndex();
          }
          if (!pageParas || !pageParas.length) {
            await _annolidBuildTextParagraphsForPage(target);
            await _annolidEnsureParagraphsFrom(target);
            pageParas = window.__annolidParagraphsByPage[String(target)] || [];
          }
          if (!pageParas || !pageParas.length) return false;

          const paraIndex = Math.max(
            0,
            Math.min(pageParas.length - 1, Math.floor(frac * pageParas.length))
          );
          await _annolidEnsureParagraphsFrom(target);
          const offset = window.__annolidParagraphOffsets[target] || 0;
          const startIndex = offset + paraIndex;
          const remaining = window.__annolidParagraphs.slice(startIndex).map((p) => ({
            text: p.text || "",
            spans: p.spans || [],
            pageNum: (parseInt(p.pageNum || p.page || 0, 10) || target),
          }));
          if (!remaining.length) return false;

          const built = _annolidBuildSentencesPayload(remaining, target, {});
          bridge.onParagraphClicked({
            startIndex,
            total: window.__annolidParagraphTotal || (startIndex + remaining.length),
            paragraphs: remaining,
            sentences: built.sentences,
            sentenceStartIndex: 0,
            sentenceLocalStartIndex: built.startSentenceIdx,
            sentenceTotal: built.totalSentences,
          });
          return true;
        } catch (e) {
          return false;
        }
      };

      function _annolidQueueRender(fn) {
        const myEpoch = renderEpoch;
        const task = renderChain.then(async () => {
          if (myEpoch !== renderEpoch) return;
          return await fn(myEpoch);
        });
        renderChain = task.catch((e) => {
          console.warn("Annolid render op failed", e);
        });
        return task;
      }

      async function _annolidRenderPageSafely(pageNum, epoch, maxRetries) {
        const retries = Math.max(0, parseInt(maxRetries, 10) || 0);
        let lastErr = null;
        for (let attempt = 0; attempt <= retries; attempt++) {
          try {
            await renderPage(pageNum, epoch);
            return true;
          } catch (e) {
            lastErr = e;
            if (attempt < retries) {
              await new Promise((r) => setTimeout(r, 120 * (attempt + 1)));
            }
          }
        }
        try {
          console.warn("Annolid renderPage failed", { pageNum, retries, error: lastErr });
        } catch (e) { }
        return false;
      }

      async function _annolidTryRenderNextPage(epoch, maxRetries) {
        const pageNum = Math.max(1, parseInt(nextPage, 10) || 1);
        const ok = await _annolidRenderPageSafely(pageNum, epoch, maxRetries);
        if (ok) {
          try { delete renderFailureCounts[pageNum]; } catch (e) { }
          nextPage += 1;
          return true;
        }
        const prev = parseInt(renderFailureCounts[pageNum] || 0, 10) || 0;
        const failures = prev + 1;
        renderFailureCounts[pageNum] = failures;
        // Keep retrying transient failures; only emit a placeholder after repeated
        // failures for the same page so first-open page holes are not created.
        if (failures >= 3) {
          try {
            if (epoch === renderEpoch) {
              _annolidInsertPageErrorPlaceholder(pageNum, {
                message: `render retry limit reached (${failures})`,
              });
            }
          } catch (e) { }
          nextPage += 1;
          return true;
        }
        try {
          console.warn("Annolid renderPage deferred for retry", { pageNum, failures });
        } catch (e) { }
        return false;
      }

      function _annolidInsertPageErrorPlaceholder(pageNum, err) {
        if (!container) return;
        const n = Math.max(1, parseInt(pageNum, 10) || 1);
        if (container.querySelector(`.page[data-page-number="${n}"]`)) return;
        const pageDiv = document.createElement("div");
        pageDiv.className = "page annolid-page-error";
        pageDiv.setAttribute("data-page-number", String(n));
        pageDiv.style.minHeight = "220px";
        pageDiv.style.display = "flex";
        pageDiv.style.alignItems = "center";
        pageDiv.style.justifyContent = "center";
        pageDiv.style.padding = "20px";
        const msg = document.createElement("div");
        msg.style.maxWidth = "720px";
        msg.style.color = "#b71c1c";
        msg.style.background = "rgba(255, 235, 238, 0.92)";
        msg.style.border = "1px solid rgba(183, 28, 28, 0.25)";
        msg.style.borderRadius = "8px";
        msg.style.padding = "12px 14px";
        msg.style.fontSize = "14px";
        msg.style.lineHeight = "1.35";
        const detail =
          (err && (err.message || err.name)) ? ` (${String(err.message || err.name)})` : "";
        msg.textContent = `Page ${n} failed to render${detail}.`;
        pageDiv.appendChild(msg);
        container.appendChild(pageDiv);
      }

      function _annolidNormalizeRefText(text) {
        return _annolidNormalizeText(String(text || "")).toLowerCase();
      }

      async function _annolidGetOrderedLinesForPage(pageNum) {
        const key = String(pageNum);
        if (referenceIndex.pageTextCache && referenceIndex.pageTextCache[key]) {
          return referenceIndex.pageTextCache[key];
        }
        let page = null;
        try { page = await pdf.getPage(pageNum); } catch (e) { page = null; }
        if (!page) return [];
        let tc = null;
        try { tc = await page.getTextContent(); } catch (e) { tc = null; }
        if (!tc) return [];
        const viewport1 = page.getViewport({ scale: 1, rotation: 0 });
        const linesRaw = _annolidExtractLinesFromTextContent(tc);
        const lines = _annolidOrderLinesForReading(linesRaw, viewport1.width || 1);
        if (referenceIndex.pageTextCache) referenceIndex.pageTextCache[key] = lines;
        return lines;
      }

      async function _annolidGetAuthorYearReference(author, year) {
        const a = String(author || "").trim();
        const y = parseInt(year, 10);
        if (!a || !isFinite(y)) return null;
        const key = a.toLowerCase() + ":" + String(y);
        if (referenceIndex.byAuthorYear && referenceIndex.byAuthorYear[key]) {
          return referenceIndex.byAuthorYear[key];
        }
        if (referenceIndex.authorYearPromises && referenceIndex.authorYearPromises[key]) {
          try {
            await referenceIndex.authorYearPromises[key];
          } catch (e) { }
          return referenceIndex.byAuthorYear[key] || null;
        }

        referenceIndex.authorYearPromises[key] = (async () => {
          const start = referenceIndex.startPage || (await _annolidFindReferencesStartPage());
          referenceIndex.startPage = start;
          const authorNorm = a.toLowerCase();
          const yearStr = String(y);
          let best = null;
          let bestScore = 0;

          for (let p = start; p <= total; p++) {
            const lines = await _annolidGetOrderedLinesForPage(p);
            if (!lines || !lines.length) continue;
            for (let i = 0; i < lines.length; i++) {
              const line = lines[i];
              let merged = String(line.text || "");
              // Merge a couple subsequent lines for context.
              for (let j = 1; j <= 3; j++) {
                const nxt = lines[i + j];
                if (!nxt || !nxt.text) break;
                const nt = String(nxt.text || "").trim();
                // Stop if it looks like a new entry (starts with surname + comma).
                if (/^[A-Z][A-Za-z\u00c0-\u017f'\u2019\u2018-]+\s*,/.test(nt)) break;
                merged = _annolidNormalizeText(merged + " " + nt);
              }
              const t = _annolidNormalizeRefText(merged);
              if (!t) continue;
              if (t.indexOf(yearStr) < 0) continue;
              if (t.indexOf(authorNorm) < 0) continue;
              let score = 0;
              if (t.startsWith(authorNorm)) score += 4;
              if (t.indexOf(authorNorm + ",") >= 0) score += 3;
              score += 2;
              score += Math.min(3, Math.floor(merged.length / 120));
              if (score > bestScore) {
                bestScore = score;
                best = {
                  key,
                  pageNum: p,
                  text: merged,
                  rect: [line.xMin, line.yMin, line.xMax, line.yMax],
                };
              }
              if (bestScore >= 8) break;
            }
            if (bestScore >= 8) break;
          }
          if (best) {
            referenceIndex.byAuthorYear[key] = best;
          }
          return referenceIndex.byAuthorYear;
        })().catch(() => {
          return referenceIndex.byAuthorYear;
        });

        try {
          await referenceIndex.authorYearPromises[key];
        } catch (e) { }
        try {
          delete referenceIndex.authorYearPromises[key];
        } catch (e) { }
        return referenceIndex.byAuthorYear[key] || null;
      }

      async function _annolidOpenAuthorYearPreview(citation, fallbackDest, autoclose = true, anchorEl = null) {
        try {
          if (!citation) return false;
          const chosen = citation.chosen || (citation.pairs ? citation.pairs[0] : null);
          if (!chosen) return false;
          const author = chosen.author || "";
          const year = chosen.year || 0;
          const raw = String(citation.raw || "").trim();
          const title = chosen.display ? ("Citation: " + String(chosen.display)) : "Citation";
          citePopoverState.autoclose = !!autoclose;
          _annolidShowCitePopover(
            title,
            raw ? raw : (String(author) + ", " + String(year)),
            anchorEl,
            "authorYear",
            "ay:" + String(chosen.key || (author.toLowerCase() + ":" + String(year))),
            null
          );
          const ref = await _annolidGetAuthorYearReference(author, year);
          if (ref && ref.text) {
            const body = (raw ? (raw + "\n\n") : "") + String(ref.text || "");
            _annolidShowCitePopover(
              title,
              body,
              anchorEl || citePopoverState.anchor,
              "authorYear",
              citePopoverState.key,
              null
            );
            return true;
          }
          // If a destination exists, fall back to showing the destination preview.
          if (fallbackDest) {
            // keep the popover message instead of opening the modal on hover
            _annolidShowCitePopover(
              title,
              (raw ? (raw + "\n\n") : "") + "No matching reference found in this PDF.",
              anchorEl || citePopoverState.anchor,
              "authorYear",
              citePopoverState.key,
              null
            );
            return false;
          }
          _annolidShowCitePopover(
            title,
            (raw ? (raw + "\n\n") : "") + "No matching reference found in this PDF.",
            anchorEl || citePopoverState.anchor,
            "authorYear",
            citePopoverState.key,
            null
          );
          return false;
        } catch (e) {
          return false;
        }
      }

      function _annolidGetCurrentPageNum() {
        if (!container) return 1;
        const pages = Array.from(container.querySelectorAll(".page"));
        if (!pages.length) return 1;
        const scrollTop = container.scrollTop;
        let bestPage = 1;
        let bestDist = Infinity;
        pages.forEach((page) => {
          const top = page.offsetTop || 0;
          const dist = Math.abs(top - scrollTop);
          if (dist < bestDist) {
            bestDist = dist;
            bestPage = parseInt(page.getAttribute("data-page-number") || "1", 10) || bestPage;
          }
        });
        return bestPage;
      }

      function _annolidSetDisabled(el, disabled) {
        if (!el) return;
        el.classList.toggle("annolid-disabled", !!disabled);
        try { el.disabled = !!disabled; } catch (e) { }
      }

      let _annolidLastReportedPage = -1;
      function _annolidNotifyBridgePage(currentPage) {
        try {
          if (currentPage === _annolidLastReportedPage) return;
          const bridge = window.__annolidBridge;
          if (bridge && typeof bridge.onPageChanged === "function") {
            _annolidLastReportedPage = currentPage;
            bridge.onPageChanged(parseInt(currentPage, 10) || 1, parseInt(total, 10) || 1);
          }
        } catch (e) { }
      }

      function _annolidUpdateNavState() {
        const current = _annolidGetCurrentPageNum();
        if (pageInput && document.activeElement !== pageInput) {
          pageInput.value = String(current);
        }
        _annolidSetDisabled(prevPageBtn, current <= 1);
        _annolidSetDisabled(nextPageBtn, current >= total);
        _annolidUpdateZoomLabel();
        _annolidNotifyBridgePage(current);
        try {
          if (typeof _annolidUpdateBookmarkButton === "function") _annolidUpdateBookmarkButton();
        } catch (e) { }
        if (window.__annolidRequestSaveUserState) {
          window.__annolidRequestSaveUserState(1200);
        }
      }

      function _annolidScrollToPage(pageNum, offsetFrac) {
        if (!container) return;
        const el = container.querySelector(`.page[data-page-number="${pageNum}"]`);
        if (!el) return;
        const frac = isFinite(offsetFrac) ? Math.max(0, Math.min(1, offsetFrac)) : 0;
        const inner = el.clientHeight || 1;
        container.scrollTop = Math.max(0, (el.offsetTop || 0) + inner * frac - 8);
      }

      function _annolidGetScrollAnchor() {
        if (!container) return { pageNum: 1, offsetFrac: 0 };
        const current = _annolidGetCurrentPageNum();
        const el = container.querySelector(`.page[data-page-number="${current}"]`);
        if (!el) return { pageNum: current, offsetFrac: 0 };
        const top = el.offsetTop || 0;
        const h = el.clientHeight || 1;
        const frac = (container.scrollTop - top) / h;
        return { pageNum: current, offsetFrac: isFinite(frac) ? frac : 0 };
      }

      async function _annolidTransformMarksForView(oldScale, newScale, oldRotation, newRotation) {
        if (!pdf) return;
        const pages = window.__annolidPages || {};
        const keys = Object.keys(pages);
        if (!keys.length) return;
        const fromScale = _annolidClampScale(oldScale);
        const toScale = _annolidClampScale(newScale);
        const fromRotation = _annolidNormalizeRotation(oldRotation);
        const toRotation = _annolidNormalizeRotation(newRotation);
        await Promise.all(keys.map(async (key) => {
          const state = pages[key];
          if (!state || !state.marks) return;
          const pageNum = parseInt(key, 10) || state.pageNum || 0;
          if (!pageNum) return;
          let pageRef = null;
          try {
            pageRef = await pdf.getPage(pageNum);
          } catch (e) {
            return;
          }
          let fromVp = null;
          let toVp = null;
          try {
            fromVp = pageRef.getViewport({ scale: fromScale, rotation: fromRotation });
            toVp = pageRef.getViewport({ scale: toScale, rotation: toRotation });
          } catch (e) {
            return;
          }
          const convertPoint = (pt) => {
            if (!pt || !fromVp || !toVp || typeof fromVp.convertToPdfPoint !== "function") return pt;
            try {
              const pdfPt = fromVp.convertToPdfPoint(pt.x, pt.y);
              const nextPt = toVp.convertToViewportPoint(pdfPt[0], pdfPt[1]);
              return { ...pt, x: nextPt[0], y: nextPt[1] };
            } catch (e) {
              return pt;
            }
          };
          const transformRect = (rect) => {
            if (!rect) return rect;
            const corners = [
              convertPoint({ x: rect.x, y: rect.y }),
              convertPoint({ x: rect.x + rect.w, y: rect.y }),
              convertPoint({ x: rect.x + rect.w, y: rect.y + rect.h }),
              convertPoint({ x: rect.x, y: rect.y + rect.h }),
            ].filter(Boolean);
            if (!corners.length) return rect;
            const xs = corners.map((c) => c.x);
            const ys = corners.map((c) => c.y);
            const minX = Math.min(...xs);
            const maxX = Math.max(...xs);
            const minY = Math.min(...ys);
            const maxY = Math.max(...ys);
            return { ...rect, x: minX, y: minY, w: maxX - minX, h: maxY - minY };
          };
          if (state.marks.strokes) {
            state.marks.strokes = state.marks.strokes.map((stroke) => ({
              ...stroke,
              points: (stroke.points || []).map((p) => convertPoint(p)),
            }));
          }
          if (state.marks.highlights) {
            state.marks.highlights = state.marks.highlights.map((hl) => ({
              ...hl,
              rects: (hl.rects || []).map((r) => transformRect(r)),
            }));
          }
        }));
      }

      async function _annolidEnsureRenderedThrough(pageNum) {
        const target = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
        return _annolidQueueRender(async (epoch) => {
          let stalls = 0;
          while (nextPage <= target && nextPage <= total) {
            const progressed = await _annolidTryRenderNextPage(epoch, 2);
            if (!progressed) {
              stalls += 1;
              if (stalls >= 3) break;
              await new Promise(r => setTimeout(r, 150 * stalls));
              continue;
            }
            stalls = 0;
            await new Promise(r => setTimeout(r, 0));
          }
        });
      }

      function _annolidIsPageRendered(pageNum) {
        if (!container) return false;
        const n = parseInt(pageNum, 10) || 1;
        return !!container.querySelector(`.page[data-page-number="${n}"]`);
      }

      function _annolidResetRenderedState(startPage) {
        if (!container) return;
        renderEpoch += 1;
        renderChain = Promise.resolve();
        nextPage = Math.max(1, Math.min(total, parseInt(startPage, 10) || 1));
        container.innerHTML = "";
        window.__annolidSpans = [];
        window.__annolidSpanCounter = 0;
        window.__annolidSpanMeta = {};
        window.__annolidLinkTargets = {};
        window.__annolidLinkTargetCounter = 0;
        window.__annolidRenderedPages = 0;
        window.__annolidParagraphsByPage = {};
        window.__annolidParagraphOffsets = {};
        window.__annolidParagraphTotal = 0;
        window.__annolidParagraphs = [];
        _annolidInvalidatePageKeywordCache(null);
        renderFailureCounts = {};
        const pages = window.__annolidPages || {};
        Object.keys(pages).forEach((key) => {
          const state = pages[key];
          if (!state) return;
          state.pageDiv = null;
          state.width = 0;
          state.height = 0;
          state.dpr = 1;
          state.ttsCanvas = null;
          state.ttsCtx = null;
          state.markCanvas = null;
          state.markCtx = null;
        });
      }

      function _annolidResetContainerForJump(startPage) {
        _annolidResetRenderedState(startPage);
      }

      async function _annolidEnsurePageAvailable(pageNum) {
        const target = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
        if (_annolidIsPageRendered(target)) return;
        const current = (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1;
        const gap = Math.abs(target - current);
        // Large jumps: render a small window around the target instead of every prior page.
        if (gap >= 12) {
          _annolidResetContainerForJump(Math.max(1, target - 1));
        }
        await _annolidEnsureRenderedThrough(target);
      }

      async function _annolidGoToPage(pageNum) {
        const target = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
        await _annolidEnsurePageAvailable(target);
        _annolidScrollToPage(target, 0);
        _annolidUpdateNavState();
      }

      window.__annolidScrollToAnchor = async function (pageNum, offsetFrac) {
        try {
          const target = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
          const frac = isFinite(offsetFrac) ? Math.max(0, Math.min(1, offsetFrac)) : 0;
          await _annolidEnsurePageAvailable(target);
          _annolidScrollToPage(target, frac);
          _annolidUpdateNavState();
        } catch (e) { }
      };

      // Expose render & reader helpers for the Qt bridge.
      window.__annolidEnsureRenderedThrough = _annolidEnsureRenderedThrough;
      window.__annolidGoToPage = _annolidGoToPage;
      window.__annolidChangePage = function (delta) {
        const cur = (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1;
        return _annolidGoToPage(cur + (parseInt(delta, 10) || 0));
      };
      window.__annolidZoomFitWidth = _annolidZoomFitWidth;
      window.__annolidSetZoom = function (newScale) {
        const val = parseFloat(newScale);
        if (!isFinite(val)) return;
        _annolidRerenderAll(_annolidClampScale(val), rotation);
      };
      window.__annolidZoomReset = function () {
        _annolidRerenderAll(1.0, rotation);
      };
      window.__annolidReadCurrentPage = async function (pageNum) {
        const cur = (pageNum != null && parseInt(pageNum, 10) > 0)
          ? parseInt(pageNum, 10)
          : ((typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1);
        const started = await window.__annolidStartReaderAtAnchor(cur, 0);
        if (!started && window.__annolidOcrAssistEnabled) {
          window.__annolidPendingOcrRead = {
            pageNum: cur,
            normX: 0,
            normY: 0,
            requestedAt: Date.now(),
          };
          await _annolidCapturePageForOcr(cur, {
            force: true,
            reason: "read-page-empty",
            autoRead: true,
          });
        }
        return started;
      };
      window.__annolidRotate = function (delta) {
        const step = isFinite(delta) ? delta : 90;
        _annolidRerenderAll(scale, rotation + step);
      };
      window.__annolidSetRotation = function (angle) {
        if (!isFinite(angle)) return;
        _annolidRerenderAll(scale, angle);
      };

      window.__annolidHighlightParagraphByText = async function (pageNum, text, options) {
        try {
          const p = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
          const wanted = _annolidNormalizeText(text || "");
          const opts = (options && typeof options === "object") ? options : {};
          if (!wanted) return;
          await _annolidEnsureRenderedThrough(p);
          if (opts.sessionId != null && _annolidEnsureTtsState().sessionId !== Number(opts.sessionId)) {
            return;
          }
          const paras = _annolidBuildParagraphsForPage(p) || [];
          if (!paras.length) return;

          const scoreCandidate = (cand) => (typeof _speech.scoreTextSimilarity === "function")
            ? _speech.scoreTextSimilarity(wanted, cand)
            : 0;

          let best = null;
          let bestScore = 0;
          for (const para of paras) {
            const s = scoreCandidate(para.text);
            if (s > bestScore) {
              bestScore = s;
              best = para;
            }
          }
          if (!best || bestScore < 0.10) return;
          const spans = best.spans || [];
          if (!spans.length) return;
          window.__annolidHighlightSentenceIndices(spans);
        } catch (e) {
          // ignore
        }
      };

      window.__annolidHighlightSentenceByText = async function (pageNum, text, options) {
        try {
          const p = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
          const wanted = _annolidNormalizeText(text || "");
          const opts = (options && typeof options === "object") ? options : {};
          const scrollPageFallback = () => {
            try {
              const container = document.getElementById("viewerContainer");
              const page = document.querySelector(`.page[data-page-number='${p}']`);
              if (!container || !page) return;
              const center = (page.offsetTop || 0) + (page.clientHeight || 0) / 2;
              const target = Math.max(0, center - container.clientHeight / 2);
              container.scrollTop = target;
            } catch (e) { }
          };
          const currentPage = (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 0;
          if (!wanted) {
            await _annolidEnsureRenderedThrough(p);
            if (currentPage !== p) scrollPageFallback();
            return;
          }

          await _annolidEnsureRenderedThrough(p);
          if (opts.sessionId != null && _annolidEnsureTtsState().sessionId !== Number(opts.sessionId)) {
            return;
          }
          const paras = _annolidBuildParagraphsForPage(p) || [];
          if (!paras.length) {
            if (currentPage !== p) scrollPageFallback();
            return;
          }

          const scoreCandidate = (cand) => (typeof _speech.scoreTextSimilarity === "function")
            ? _speech.scoreTextSimilarity(wanted, cand)
            : 0;

          let best = null;
          let bestScore = 0;
          for (const para of paras) {
            const splits = (typeof window.__annolidSplitParagraphIntoSentences === "function")
              ? (window.__annolidSplitParagraphIntoSentences(para) || [])
              : [];
            if (splits.length) {
              for (const s of splits) {
                const sc = scoreCandidate(s.text || "");
                if (sc > bestScore) {
                  bestScore = sc;
                  best = s;
                }
              }
            } else {
              const sc = scoreCandidate(para.text || "");
              if (sc > bestScore) {
                bestScore = sc;
                best = para;
              }
            }
          }

          if (!best || bestScore < 0.05) {
            if (currentPage !== p) scrollPageFallback();
            return;
          }
          const spans = best.spans || [];
          if (!spans.length) {
            if (currentPage !== p) scrollPageFallback();
            return;
          }
          const nodes = window.__annolidSpans || [];
          const slices = (Array.isArray(best.spanSlices) && best.spanSlices.length)
            ? best.spanSlices
            : spans.map((idx) => ({
                idx,
                startOffset: 0,
                endOffset: String((nodes[idx] && nodes[idx].textContent) || "").length,
              }));
          _annolidApplySpeechHighlightWithSlices(slices, best.text || wanted, opts.durationMs || 0, opts);
          window.__annolidScrollToSentence && window.__annolidScrollToSentence(spans, p);
        } catch (e) {
          try {
            const p = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
            if (typeof _annolidEnsureRenderedThrough === "function") {
              await _annolidEnsureRenderedThrough(p);
            }
          } catch (e2) { }
        }
      };

      async function _annolidRerenderAll(newScale, newRotation = rotation) {
        if (!container) return;
        const desiredScale = (newScale == null) ? scale : newScale;
        const clamped = _annolidClampScale(desiredScale);
        const targetRotation = _annolidNormalizeRotation(newRotation);
        const oldScale = scale;
        const oldRotation = rotation;
        if (Math.abs(clamped - oldScale) < 0.001 && targetRotation === oldRotation) return;
        if (zoomBusy) {
          pendingZoom = { scale: clamped, rotation: targetRotation };
          return;
        }
        zoomBusy = true;
        pendingZoom = null;

        try {
          await _annolidTransformMarksForView(oldScale, clamped, oldRotation, targetRotation);
          const anchor = _annolidGetScrollAnchor();
          scale = clamped;
          rotation = targetRotation;

          _annolidResetRenderedState(1);

          _annolidUpdateNavState();
          await _annolidEnsureRenderedThrough(anchor.pageNum);
          _annolidScrollToPage(anchor.pageNum, anchor.offsetFrac);
          _annolidUpdateNavState();
          // Restore active spoken highlight after zoom/rotation re-rendered spans.
          try {
            const tts = _annolidEnsureTtsState();
            const activeMeta = tts.activeMeta;
            if (activeMeta && activeMeta.pageNum > 0 && activeMeta.sentenceText) {
              const nowMs = (typeof performance !== "undefined" && performance.now) ? performance.now() : Date.now();
              const elapsedSinceStart = activeMeta.startedAt ? Math.max(0, nowMs - activeMeta.startedAt) : 0;
              window.__annolidHighlightSentenceByText(activeMeta.pageNum, activeMeta.sentenceText, {
                durationMs: activeMeta.durationMs || 0,
                speechSegments: activeMeta.speechSegments || null,
                initialElapsedMs: elapsedSinceStart,
                keywords: activeMeta.keywords,
                highlightKeywords: activeMeta.highlightKeywords,
                autoKeywords: activeMeta.autoKeywords,
                sessionId: tts.sessionId,
              });
            }
          } catch (e) { }
        } finally {
          zoomBusy = false;
          if (pendingZoom) {
            const next = pendingZoom;
            pendingZoom = null;
            _annolidRerenderAll(next.scale, next.rotation);
          }
        }
      }

      async function _annolidZoomFitWidth() {
        if (!container) return;
        try {
          const page = await pdf.getPage(1);
          const baseViewport = page.getViewport({ scale: 1, rotation });
          const gutter = 32;
          const available = Math.max(100, container.clientWidth - gutter);
          const target = available / Math.max(1, baseViewport.width);
          await _annolidRerenderAll(target, rotation);
        } catch (e) {
          console.warn("Zoom fit failed", e);
        }
      }

      function _annolidZoomBy(factor) {
        const next = _annolidClampScale(scale * factor);
        _annolidRerenderAll(next, rotation);
      }

      async function _annolidPrintPdf() {
        try {
          const url = await _annolidGetPdfObjectUrl();
          const iframe = document.createElement("iframe");
          iframe.style.position = "fixed";
          iframe.style.right = "0";
          iframe.style.bottom = "0";
          iframe.style.width = "1px";
          iframe.style.height = "1px";
          iframe.style.border = "0";
          iframe.src = url || pdfUrl;
          iframe.onload = () => {
            try {
              iframe.contentWindow.focus();
              iframe.contentWindow.print();
            } catch (e) {
              window.print();
            }
            setTimeout(() => {
              try { iframe.remove(); } catch (e) { }
            }, 1500);
          };
          document.body.appendChild(iframe);
        } catch (e) {
          window.print();
        }
      }

      if (prevPageBtn) prevPageBtn.addEventListener("click", () => _annolidGoToPage(_annolidGetCurrentPageNum() - 1));
      if (nextPageBtn) nextPageBtn.addEventListener("click", () => _annolidGoToPage(_annolidGetCurrentPageNum() + 1));
      if (pageInput) {
        pageInput.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter") {
            ev.preventDefault();
            _annolidGoToPage(pageInput.value);
          }
        });
        pageInput.addEventListener("change", () => _annolidGoToPage(pageInput.value));
      }
      if (zoomOutBtn) zoomOutBtn.addEventListener("click", () => _annolidZoomBy(1 / 1.1));
      if (zoomInBtn) zoomInBtn.addEventListener("click", () => _annolidZoomBy(1.1));
      if (zoomResetBtn) zoomResetBtn.addEventListener("click", () => _annolidRerenderAll(1.0));
      if (zoomFitBtn) zoomFitBtn.addEventListener("click", _annolidZoomFitWidth);
      if (rotateBtn) rotateBtn.addEventListener("click", () => _annolidRerenderAll(scale, rotation + 90));
      if (printBtn) printBtn.addEventListener("click", () => _annolidPrintPdf().catch(() => { }));
      const readPageBtn = document.getElementById("annolidReadPageBtn");
      const pauseReadBtn = document.getElementById("annolidPauseReadBtn");
      const panelButtons = {
        reader: document.getElementById("annolidReaderPanelBtn"),
        voice: document.getElementById("annolidVoicePanelBtn"),
        log: document.getElementById("annolidLogPanelBtn"),
        files: document.getElementById("annolidFilesPanelBtn"),
      };
      function _annolidToggleSettingsPanel(panelKey) {
        const key = String(panelKey || "reader").trim().toLowerCase();
        const bridge = window.__annolidBridge;
        if (bridge && typeof bridge.togglePanel === "function") {
          bridge.togglePanel(key);
        }
      }
      window.__annolidSetActivePanel = function (panelKey) {
        const active = String(panelKey || "").trim().toLowerCase();
        Object.keys(panelButtons).forEach((k) => {
          const btn = panelButtons[k];
          if (btn) btn.classList.toggle("annolid-active", !!active && active === k);
        });
      };
      Object.keys(panelButtons).forEach((k) => {
        const btn = panelButtons[k];
        if (btn) {
          btn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            _annolidToggleSettingsPanel(k);
          });
        }
      });
      const _SVG_PLAY = '<svg class="annolid-btn-svg" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M4 2.75a.75.75 0 0 1 1.14-.64l8.25 5.25a.75.75 0 0 1 0 1.28l-8.25 5.25A.75.75 0 0 1 4 13.25V2.75z"/></svg>';
      const _SVG_STOP = '<svg class="annolid-btn-svg" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><rect fill="currentColor" x="3.2" y="3.2" width="9.6" height="9.6" rx="1.6"/></svg>';
      const _SVG_PAUSE = '<svg class="annolid-btn-svg" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><rect fill="currentColor" x="3.2" y="2.6" width="3.4" height="10.8" rx="1"/><rect fill="currentColor" x="9.4" y="2.6" width="3.4" height="10.8" rx="1"/></svg>';

      function _annolidSyncReadToolbarButtons(state) {
        const norm = String(state || "idle").trim().toLowerCase();
        window.__annolidReaderState = norm;
        const active = (norm === "reading" || norm === "paused");
        if (readPageBtn) {
          readPageBtn.classList.toggle("annolid-reading-active", active);
          readPageBtn.setAttribute("data-reader-state", norm);
          if (active) {
            readPageBtn.innerHTML = _SVG_STOP + '<span>Stop</span>';
            readPageBtn.title = "Stop reading aloud";
          } else {
            readPageBtn.innerHTML = _SVG_PLAY + '<span>Read</span>';
            readPageBtn.title = "Read aloud from current page";
          }
        }
        if (pauseReadBtn) {
          pauseReadBtn.classList.toggle("annolid-hidden", !active);
          if (norm === "paused") {
            pauseReadBtn.innerHTML = _SVG_PLAY;
            pauseReadBtn.title = "Resume reading";
          } else {
            pauseReadBtn.innerHTML = _SVG_PAUSE;
            pauseReadBtn.title = "Pause reading";
          }
        }
      }
      window.__annolidSetReaderState = function (state, _current, _total) {
        _annolidSyncReadToolbarButtons(state);
      };
      _annolidSyncReadToolbarButtons(window.__annolidReaderState || "idle");

      if (readPageBtn) {
        readPageBtn.addEventListener("click", () => {
          const curState = String(window.__annolidReaderState || "idle").toLowerCase();
          if (curState === "reading" || curState === "paused") {
            const bridge = window.__annolidBridge;
            if (bridge && typeof bridge.stopReader === "function") {
              bridge.stopReader();
            }
            return;
          }
          if (typeof window.__annolidReadCurrentPage === "function") {
            window.__annolidReadCurrentPage();
          }
        });
      }
      if (pauseReadBtn) {
        pauseReadBtn.addEventListener("click", () => {
          const bridge = window.__annolidBridge;
          if (bridge && typeof bridge.togglePauseResume === "function") {
            bridge.togglePauseResume();
          }
        });
      }

      // ---- In-document Find bar (Ctrl/Cmd+F) ----
      const findBtn = document.getElementById("annolidFindBtn");
      const findBar = document.getElementById("annolidFindBar");
      const findInput = document.getElementById("annolidFindInput");
      const findPrevBtn = document.getElementById("annolidFindPrev");
      const findNextBtn = document.getElementById("annolidFindNext");
      const findCloseBtn = document.getElementById("annolidFindClose");
      const findCountEl = document.getElementById("annolidFindCount");

      function _annolidUpdateFindCounter() {
        const fs = window.__annolidFindState;
        if (!findCountEl || !fs) return;
        if (!fs.query) {
          findCountEl.textContent = "";
        } else if (!fs.matches.length) {
          findCountEl.textContent = "0 / 0";
        } else {
          findCountEl.textContent = `${fs.activeIndex + 1} / ${fs.matches.length}`;
        }
      }

      async function _annolidJumpToFindMatch(index) {
        const fs = window.__annolidFindState;
        if (!fs || !fs.matches.length) {
          _annolidUpdateFindCounter();
          if (window.__annolidRenderTts) window.__annolidRenderTts();
          return;
        }
        const wrapped = ((index % fs.matches.length) + fs.matches.length) % fs.matches.length;
        fs.activeIndex = wrapped;
        _annolidUpdateFindCounter();
        const match = fs.matches[wrapped];
        if (match && match.pageNum) {
          await _annolidEnsurePageAvailable(match.pageNum);
          _annolidScrollToPage(match.pageNum, 0);
          _annolidUpdateNavState();
        }
        if (window.__annolidRenderTts) window.__annolidRenderTts();
      }

      async function _annolidRunFind(rawQuery) {
        const fs = window.__annolidFindState;
        if (!fs) return;
        const query = String(rawQuery || "").trim();
        fs.searchGen = (fs.searchGen || 0) + 1;
        const myGen = fs.searchGen;
        fs.query = query;
        fs.matches = [];
        fs.activeIndex = -1;
        if (!query) {
          _annolidUpdateFindCounter();
          if (window.__annolidRenderTts) window.__annolidRenderTts();
          return;
        }
        const qLower = query.toLowerCase();
        const found = [];
        for (let p = 1; p <= total; p++) {
          if (fs.searchGen !== myGen) return;
          let pageText = "";
          const state = window.__annolidPages && window.__annolidPages[String(p)];
          if (state && state.pageDiv) {
            const spans = state.pageDiv.querySelectorAll(".textLayer span");
            if (spans && spans.length) {
              const parts = [];
              for (let s = 0; s < spans.length; s++) {
                parts.push(String(spans[s].textContent || ""));
              }
              pageText = parts.join(" ");
            }
          }
          if (!pageText && pdf && typeof pdf.getPage === "function") {
            try {
              const page = await pdf.getPage(p);
              const tc = await page.getTextContent();
              const items = (tc && Array.isArray(tc.items)) ? tc.items : [];
              pageText = items.map((it) => String((it && it.str) || "")).join(" ");
            } catch (e) {
              pageText = "";
            }
          }
          if (fs.searchGen !== myGen) return;
          const lowerPage = pageText.toLowerCase();
          let pos = 0;
          let occ = 0;
          while (true) {
            const hit = lowerPage.indexOf(qLower, pos);
            if (hit < 0) break;
            found.push({ pageNum: p, occurrenceOnPage: occ });
            occ += 1;
            pos = hit + Math.max(1, qLower.length);
            if (found.length >= 2000) break;
          }
          if (found.length >= 2000) break;
        }
        if (fs.searchGen !== myGen) return;
        fs.matches = found;
        if (found.length) {
          const curPage = _annolidGetCurrentPageNum();
          let startIdx = found.findIndex((m) => m.pageNum >= curPage);
          if (startIdx < 0) startIdx = 0;
          await _annolidJumpToFindMatch(startIdx);
        } else {
          _annolidUpdateFindCounter();
          if (window.__annolidRenderTts) window.__annolidRenderTts();
        }
      }

      function _annolidToggleFind(forceOpen) {
        if (!findBar) return;
        const fs = window.__annolidFindState;
        const open = (forceOpen == null) ? !findBar.classList.contains("annolid-open") : !!forceOpen;
        findBar.classList.toggle("annolid-open", open);
        if (findBtn) findBtn.classList.toggle("annolid-active", open);
        if (fs) fs.open = open;
        if (open && findInput) {
          try {
            findInput.focus();
            findInput.select();
          } catch (e) { }
        } else if (!open && fs) {
          fs.query = "";
          fs.matches = [];
          fs.activeIndex = -1;
          _annolidUpdateFindCounter();
          if (window.__annolidRenderTts) window.__annolidRenderTts();
        }
      }
      window.__annolidToggleFind = _annolidToggleFind;
      window.__annolidRunFind = _annolidRunFind;

      if (findBtn) findBtn.addEventListener("click", () => _annolidToggleFind());
      if (findCloseBtn) findCloseBtn.addEventListener("click", () => _annolidToggleFind(false));
      if (findPrevBtn) findPrevBtn.addEventListener("click", () => {
        const fs = window.__annolidFindState;
        if (fs && fs.matches.length) _annolidJumpToFindMatch(fs.activeIndex - 1);
      });
      if (findNextBtn) findNextBtn.addEventListener("click", () => {
        const fs = window.__annolidFindState;
        if (fs && fs.matches.length) _annolidJumpToFindMatch(fs.activeIndex + 1);
      });
      if (findInput) {
        let findTimer = null;
        findInput.addEventListener("input", () => {
          if (findTimer) clearTimeout(findTimer);
          findTimer = setTimeout(() => _annolidRunFind(findInput.value), 160);
        });
        findInput.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter") {
            ev.preventDefault();
            const fs = window.__annolidFindState;
            if (fs && fs.query === String(findInput.value || "").trim() && fs.matches.length) {
              _annolidJumpToFindMatch(fs.activeIndex + (ev.shiftKey ? -1 : 1));
            } else {
              _annolidRunFind(findInput.value);
            }
          } else if (ev.key === "Escape") {
            ev.preventDefault();
            _annolidToggleFind(false);
          }
        });
      }

      // ---- Table of Contents / Outline drawer ----
      const outlineBtn = document.getElementById("annolidOutlineBtn");
      const outlineDrawer = document.getElementById("annolidOutlineDrawer");
      const outlineList = document.getElementById("annolidOutlineList");
      const outlineCloseBtn = document.getElementById("annolidOutlineClose");
      let _annolidOutlineLoaded = false;

      async function _annolidResolveOutlineDestPage(dest) {
        if (!dest || !pdf) return null;
        try {
          let resolved = dest;
          if (typeof dest === "string" && typeof pdf.getDestination === "function") {
            resolved = await pdf.getDestination(dest);
          }
          if (Array.isArray(resolved) && resolved.length) {
            const ref = resolved[0];
            if (typeof ref === "number") return ref + 1;
            if (ref && typeof pdf.getPageIndex === "function") {
              const idx = await pdf.getPageIndex(ref);
              return idx + 1;
            }
          }
        } catch (e) { }
        return null;
      }

      async function _annolidPopulateOutline() {
        if (_annolidOutlineLoaded || !outlineList) return;
        _annolidOutlineLoaded = true;
        outlineList.innerHTML = '<div class="annolid-outline-empty">Loading contents…</div>';
        let items = null;
        try {
          if (pdf && typeof pdf.getOutline === "function") {
            items = await pdf.getOutline();
          }
        } catch (e) {
          items = null;
        }
        if (!Array.isArray(items) || !items.length) {
          outlineList.innerHTML = '<div class="annolid-outline-empty">This PDF has no embedded table of contents.</div>';
          return;
        }
        outlineList.innerHTML = "";
        const frag = document.createDocumentFragment();
        function renderNodes(nodes, depth) {
          for (let i = 0; i < nodes.length; i++) {
            const node = nodes[i];
            if (!node) continue;
            const title = String(node.title || "").trim();
            if (title) {
              const btn = document.createElement("button");
              btn.className = "annolid-outline-item";
              btn.style.paddingLeft = `${12 + Math.min(depth, 4) * 14}px`;
              btn.textContent = title;
              btn.title = title;
              btn.addEventListener("click", async () => {
                const targetPage = await _annolidResolveOutlineDestPage(node.dest);
                if (targetPage && targetPage >= 1 && targetPage <= total) {
                  await _annolidGoToPage(targetPage);
                }
              });
              frag.appendChild(btn);
            }
            if (Array.isArray(node.items) && node.items.length) {
              renderNodes(node.items, depth + 1);
            }
          }
        }
        renderNodes(items, 0);
        outlineList.appendChild(frag);
      }

      function _annolidToggleOutline(forceOpen) {
        if (!outlineDrawer) return;
        const open = (forceOpen == null) ? !outlineDrawer.classList.contains("annolid-open") : !!forceOpen;
        outlineDrawer.classList.toggle("annolid-open", open);
        if (outlineBtn) outlineBtn.classList.toggle("annolid-active", open);
        if (open) _annolidPopulateOutline();
      }
      window.__annolidToggleOutline = _annolidToggleOutline;

      if (outlineBtn) outlineBtn.addEventListener("click", () => _annolidToggleOutline());
      if (outlineCloseBtn) outlineCloseBtn.addEventListener("click", () => _annolidToggleOutline(false));

      document.addEventListener("keydown", (ev) => {
        const mod = ev.ctrlKey || ev.metaKey;
        if (mod && String(ev.key || "").toLowerCase() === "f") {
          ev.preventDefault();
          _annolidToggleFind(true);
        } else if (ev.key === "Escape") {
          if (findBar && findBar.classList.contains("annolid-open")) {
            _annolidToggleFind(false);
          }
        }
      });

      _annolidUpdateNavState();
      // ---- OCR-assisted text layer & accurate word/sentence highlighting ----
      let _annolidMeasureCtx = null;
      function _annolidMeasureTextWidth(text, fontSizePx, fontFamily) {
        try {
          if (!_annolidMeasureCtx) {
            const c = document.createElement("canvas");
            _annolidMeasureCtx = c.getContext("2d");
          }
          if (!_annolidMeasureCtx) return 0;
          _annolidMeasureCtx.font = `${Math.max(4, fontSizePx)}px ${fontFamily || "sans-serif"}`;
          return Number(_annolidMeasureCtx.measureText(String(text || "")).width) || 0;
        } catch (e) {
          return 0;
        }
      }

      function _annolidRetireTextLayerSpans(textLayerDiv) {
        if (!textLayerDiv) return;
        const oldSpans = textLayerDiv.querySelectorAll("span");
        for (let i = 0; i < oldSpans.length; i++) {
          const idx = parseInt(
            (oldSpans[i].dataset && oldSpans[i].dataset.annolidIndex) || "-1",
            10,
          );
          if (idx >= 0) {
            if (window.__annolidSpans) window.__annolidSpans[idx] = null;
            if (window.__annolidSpanMeta) delete window.__annolidSpanMeta[idx];
          }
        }
        textLayerDiv.innerHTML = "";
      }

      function _annolidRenderOcrTextLayer(pageNum, page, viewport, textLayerDiv, ocrPayload) {
        if (!textLayerDiv || !ocrPayload || !Array.isArray(ocrPayload.lines)) return 0;
        _annolidRetireTextLayerSpans(textLayerDiv);

        const vp0 = page.getViewport({ scale: 1, rotation: 0 });
        const pageW0 = Math.max(1, Number(vp0.width) || 1);
        const pageH0 = Math.max(1, Number(vp0.height) || 1);
        const viewRot = _annolidNormalizeRotation(rotation);

        function normBoxToViewportRect(bbox) {
          if (!Array.isArray(bbox) || bbox.length < 4) return null;
          const nx0 = Math.max(0, Math.min(1, Number(bbox[0]) || 0));
          const ny0 = Math.max(0, Math.min(1, Number(bbox[1]) || 0));
          const nx1 = Math.max(nx0, Math.min(1, Number(bbox[2]) || 0));
          const ny1 = Math.max(ny0, Math.min(1, Number(bbox[3]) || 0));
          if (nx1 <= nx0 || ny1 <= ny0) return null;
          try {
            const p0 = vp0.convertToPdfPoint(nx0 * pageW0, ny0 * pageH0);
            const p1 = vp0.convertToPdfPoint(nx1 * pageW0, ny1 * pageH0);
            const vr = viewport.convertToViewportRectangle([p0[0], p0[1], p1[0], p1[1]]);
            const x = Math.min(vr[0], vr[2]);
            const y = Math.min(vr[1], vr[3]);
            const w = Math.abs(vr[2] - vr[0]);
            const h = Math.abs(vr[3] - vr[1]);
            if (isFinite(x) && isFinite(y) && w > 0.5 && h > 0.5) {
              return { x, y, w, h };
            }
          } catch (e) { }
          return {
            x: nx0 * viewport.width,
            y: ny0 * viewport.height,
            w: Math.max(1, (nx1 - nx0) * viewport.width),
            h: Math.max(1, (ny1 - ny0) * viewport.height),
          };
        }

        const frag = document.createDocumentFragment();
        let created = 0;
        const lines = ocrPayload.lines;
        for (let li = 0; li < lines.length; li++) {
          const line = lines[li];
          if (!line) continue;
          const lineId = (line.lineId != null) ? Number(line.lineId) : li;
          const blockId = (line.blockId != null) ? Number(line.blockId) : null;
          const layoutClass = String(line.layoutClass || "");
          const rawWords = (Array.isArray(line.words) && line.words.length)
            ? line.words
            : [{ text: line.text || "", bbox: line.bbox }];

          for (let wi = 0; wi < rawWords.length; wi++) {
            const wEntry = rawWords[wi];
            const wordText = String((wEntry && wEntry.text) || "").trim();
            if (!wordText) continue;
            const rect = normBoxToViewportRect((wEntry && wEntry.bbox) || line.bbox);
            if (!rect) continue;

            const span = document.createElement("span");
            const idx = window.__annolidSpanCounter || 0;
            window.__annolidSpanCounter = idx + 1;
            const isLastWord = (wi === rawWords.length - 1);
            // Append single trailing space for smooth copy-paste while keeping exact
            // unpadded pixel geometry in window.__annolidSpanMeta[idx].
            span.textContent = isLastWord ? wordText : (wordText + " ");
            span.dataset.annolidIndex = String(idx);
            span.dataset.annolidOcr = "1";
            span.dataset.annolidOcrLine = String(lineId);
            if (blockId != null && !Number.isNaN(blockId)) {
              span.dataset.annolidOcrBlock = String(blockId);
            }
            if (layoutClass) {
              span.dataset.annolidOcrClass = layoutClass;
            }

            const fontSizePx = Math.max(6, Math.min(96, ((viewRot % 180) ? rect.w : rect.h) * 0.86));
            span.style.left = rect.x + "px";
            span.style.top = rect.y + "px";
            span.style.height = rect.h + "px";
            span.style.fontSize = fontSizePx.toFixed(2) + "px";
            span.style.lineHeight = "1";
            span.style.fontFamily = "sans-serif";
            const naturalW = _annolidMeasureTextWidth(wordText, fontSizePx, "sans-serif");
            const targetLen = (viewRot % 180) ? rect.h : rect.w;
            if (naturalW > 0.5 && targetLen > 0.5) {
              const sx = Math.max(0.2, Math.min(6.0, targetLen / naturalW));
              span.style.transform = (viewRot % 360)
                ? `rotate(${viewRot}deg) scaleX(${sx.toFixed(4)})`
                : `scaleX(${sx.toFixed(4)})`;
            } else if (viewRot % 360) {
              span.style.transform = `rotate(${viewRot}deg)`;
            }

            window.__annolidSpans[idx] = span;
            window.__annolidSpanMeta[idx] = {
              pageNum,
              x: rect.x,
              y: rect.y,
              w: rect.w,
              h: rect.h,
              isOcrBox: true,
            };
            frag.appendChild(span);
            created += 1;
          }
        }
        textLayerDiv.appendChild(frag);
        return created;
      }

      async function _annolidCapturePageForOcr(pageNum, opts) {
        try {
          const options = opts || {};
          const p = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
          const force = !!options.force;
          const isBackground = !!options.background;
          if (!force && window.__annolidOcrRequestedPages && window.__annolidOcrRequestedPages[String(p)]) {
            return false;
          }
          const bridge = window.__annolidBridge || (await _annolidWaitForBridge(900));
          if (!bridge || typeof bridge.requestPageOcr !== "function") return false;

          const page = await pdf.getPage(p);
          const baseVp = page.getViewport({ scale: 1, rotation: 0 });
          const maxDim = Math.max(1, baseVp.width || 1, baseVp.height || 1);
          // Background OCR uses a faster 1550px target + 0.84 JPEG; manual/scanned uses crisp 2000px.
          const maxSide = isBackground ? 1550 : 2000;
          const maxScale = isBackground ? 2.0 : 2.35;
          const jpegQuality = isBackground ? 0.84 : 0.90;
          const targetScale = Math.max(1.15, Math.min(maxScale, maxSide / maxDim));
          const ocrVp = page.getViewport({ scale: targetScale, rotation: 0 });
          const offscreen = document.createElement("canvas");
          if (typeof offscreen.toDataURL !== "function") return false;
          offscreen.width = Math.max(1, Math.round(ocrVp.width));
          offscreen.height = Math.max(1, Math.round(ocrVp.height));
          const octx = offscreen.getContext("2d");
          if (!octx) return false;

          if (!window.__annolidOcrRequestedPages) window.__annolidOcrRequestedPages = {};
          window.__annolidOcrRequestedPages[String(p)] = true;
          if (isBackground) window.__annolidBgOcrInFlight = true;

          octx.fillStyle = "#ffffff";
          octx.fillRect(0, 0, offscreen.width, offscreen.height);
          await page.render({ canvasContext: octx, viewport: ocrVp }).promise;
          const imageDataUrl = offscreen.toDataURL("image/jpeg", jpegQuality);
          if (!imageDataUrl || imageDataUrl.indexOf("data:image/") !== 0) {
            delete window.__annolidOcrRequestedPages[String(p)];
            if (isBackground) window.__annolidBgOcrInFlight = false;
            return false;
          }
          const replaceExisting = (options.replaceExisting != null) ? !!options.replaceExisting : true;
          const priority = (options.priority != null)
            ? parseInt(options.priority, 10)
            : (force ? 0 : (isBackground ? 10 : 2));
          bridge.requestPageOcr({
            pdfKey: annolidPdfKey || "",
            pageNum: p,
            imageDataUrl,
            force,
            background: isBackground,
            replaceExisting,
            enableLayout: true,
            priority,
            reason: String(options.reason || ""),
            autoRead: !!options.autoRead,
          });
          return true;
        } catch (e) {
          if (window.__annolidOcrRequestedPages) {
            delete window.__annolidOcrRequestedPages[String(pageNum)];
          }
          if (opts && opts.background) window.__annolidBgOcrInFlight = false;
          if (window.__annolidPendingOcrRead && window.__annolidPendingOcrRead.pageNum === (parseInt(pageNum, 10) || 0)) {
            window.__annolidPendingOcrRead = null;
          }
          console.warn("Annolid OCR capture failed", e);
          return false;
        }
      }

      function _annolidPickNextBackgroundOcrPage() {
        if (!window.__annolidOcrAssistEnabled || !total) return 0;
        const cur = (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1;
        const ocrDone = window.__annolidOcrPages || {};
        const ocrReq = window.__annolidOcrRequestedPages || {};
        // Prioritize current page first, then spiral outward (cur+1, cur-1, cur+2, ...).
        const candidates = [cur];
        const maxRadius = Math.max(cur, total - cur);
        for (let d = 1; d <= maxRadius; d++) {
          if (cur + d <= total) candidates.push(cur + d);
          if (cur - d >= 1) candidates.push(cur - d);
        }
        for (let i = 0; i < candidates.length; i++) {
          const p = candidates[i];
          if (ocrDone[String(p)] || ocrReq[String(p)]) continue;
          return p;
        }
        return 0;
      }

      async function _annolidPumpBackgroundOcr() {
        if (!window.__annolidOcrAssistEnabled) return;
        if (window.__annolidBgOcrInFlight || zoomBusy) return;
        const bridge = window.__annolidBridge;
        if (!bridge || typeof bridge.requestPageOcr !== "function") return;
        const nextP = _annolidPickNextBackgroundOcrPage();
        if (!nextP) return;

        let needsReplace = false;
        let reason = "background-layout";
        const cachedQ = window.__annolidPageTextQuality && window.__annolidPageTextQuality[String(nextP)];
        if (cachedQ) {
          needsReplace = !!cachedQ.needsOcr;
          reason = needsReplace ? (cachedQ.reason || cachedQ.status || "scanned") : "background-layout";
        } else if (typeof _speech.assessTextContentQuality === "function" && pdf && typeof pdf.getPage === "function") {
          try {
            const page = await pdf.getPage(nextP);
            const tc = await page.getTextContent();
            const q = _speech.assessTextContentQuality(tc);
            if (window.__annolidPageTextQuality) window.__annolidPageTextQuality[String(nextP)] = q;
            needsReplace = !!(q && q.needsOcr);
            reason = needsReplace ? (q.reason || q.status || "scanned") : "background-layout";
          } catch (e) {
            needsReplace = true;
            reason = "background";
          }
        }
        const cur = (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1;
        const prio = (nextP === cur) ? (needsReplace ? 1 : 4) : (needsReplace ? 3 : (8 + Math.abs(nextP - cur)));
        await _annolidCapturePageForOcr(nextP, {
          force: false,
          background: true,
          replaceExisting: needsReplace,
          priority: prio,
          reason,
          autoRead: false,
        });
      }

      window.__annolidPumpBackgroundOcr = _annolidPumpBackgroundOcr;

      function _annolidScheduleBackgroundOcr(delayMs) {
        if (!window.__annolidOcrAssistEnabled) return;
        if (window.__annolidBgOcrTimer) {
          clearTimeout(window.__annolidBgOcrTimer);
          window.__annolidBgOcrTimer = null;
        }
        const wait = Math.max(80, parseInt(delayMs == null ? 320 : delayMs, 10) || 320);
        window.__annolidBgOcrTimer = setTimeout(() => {
          window.__annolidBgOcrTimer = null;
          _annolidPumpBackgroundOcr().catch(() => { });
        }, wait);
      }

      async function _annolidTriggerClickReadAtPagePoint(pageNum, x, y, opts) {
        const clickBridge = window.__annolidBridge || (await _annolidWaitForBridge(900));
        if (!clickBridge || typeof clickBridge.onParagraphClicked !== "function") return false;
        const options = opts || {};
        let pageParas = window.__annolidParagraphsByPage[String(pageNum)];
        if (!pageParas || !pageParas.length) {
          pageParas = _annolidBuildParagraphsForPage(pageNum);
          _annolidRebuildParagraphIndex();
        }

        let spanIdx = (options.spanIdx != null && Number.isInteger(options.spanIdx)) ? options.spanIdx : -1;
        let paraIndex = -1;
        if (spanIdx >= 0) {
          paraIndex = _annolidFindParagraphIndexBySpan(pageNum, spanIdx);
        }
        if (paraIndex < 0 && isFinite(x) && isFinite(y)) {
          paraIndex = _annolidFindParagraphIndexByPoint(pageNum, x, y);
        }
        if (paraIndex < 0) {
          await _annolidBuildTextParagraphsForPage(pageNum);
          await _annolidEnsureParagraphsFrom(pageNum);
          const rebuilt = window.__annolidParagraphsByPage[String(pageNum)] || [];
          if (rebuilt.length) {
            const state = _annolidGetPageState(pageNum);
            const h = (state && state.height > 0) ? state.height : 1;
            const frac = isFinite(y) ? Math.max(0, Math.min(1, y / h)) : 0;
            paraIndex = Math.max(0, Math.min(rebuilt.length - 1, Math.floor(frac * rebuilt.length)));
          }
        }
        if (paraIndex < 0) return false;

        // If we clicked by coordinates (e.g. post-OCR resume), locate closest span inside paragraph.
        if (spanIdx < 0 && isFinite(x) && isFinite(y)) {
          const para = (window.__annolidParagraphsByPage[String(pageNum)] || [])[paraIndex];
          const pSpans = (para && Array.isArray(para.spans)) ? para.spans : [];
          let bestIdx = -1;
          let bestD = Infinity;
          for (let i = 0; i < pSpans.length; i++) {
            const m = _annolidGetSpanMeta(pSpans[i]);
            if (!m) continue;
            const dx = (x < m.x) ? (m.x - x) : ((x > m.x + m.w) ? (x - (m.x + m.w)) : 0);
            const dy = (y < m.y) ? (m.y - y) : ((y > m.y + m.h) ? (y - (m.y + m.h)) : 0);
            const d = dx + dy * 1.5;
            if (d < bestD) {
              bestD = d;
              bestIdx = pSpans[i];
            }
          }
          if (bestIdx >= 0) spanIdx = bestIdx;
        }

        await _annolidEnsureParagraphsFrom(pageNum);
        const offset = window.__annolidParagraphOffsets[pageNum] || 0;
        const startIndex = offset + paraIndex;
        const remaining = window.__annolidParagraphs.slice(startIndex).map((p) => ({
          text: p.text || "",
          spans: p.spans || [],
          pageNum: (parseInt(p.pageNum || p.page || 0, 10) || pageNum),
        }));
        if (!remaining.length) return false;

        try {
          if (typeof clickBridge.logEvent === "function") {
            const anchor = (typeof _annolidGetScrollAnchor === "function") ? _annolidGetScrollAnchor() : null;
            clickBridge.logEvent({
              type: "dblclick_read",
              label: "Read (double click)",
              pageNum,
              offsetFrac: (options.clickOffsetFrac || (anchor ? anchor.offsetFrac : 0) || 0),
              snippet: options.selectedText || (remaining[0] && remaining[0].text ? String(remaining[0].text).slice(0, 160) : ""),
            });
          }
        } catch (e) { }

        const built = _annolidBuildSentencesPayload(remaining, pageNum, {
          targetSpanIdx: (spanIdx >= 0) ? spanIdx : null,
          selSpanIdx: options.selSpanIdx,
          selOffsetIsChar: options.selOffsetIsChar,
          selCharOffset: options.selCharOffset,
          selectedText: options.selectedText,
        });
        clickBridge.onParagraphClicked({
          startIndex,
          total: window.__annolidParagraphTotal || (startIndex + remaining.length),
          paragraphs: remaining,
          sentences: built.sentences,
          sentenceStartIndex: 0,
          sentenceLocalStartIndex: built.startSentenceIdx,
          sentenceTotal: built.totalSentences,
        });
        return true;
      }

      window.__annolidSetOcrAssistEnabled = function (enabled) {
        window.__annolidOcrAssistEnabled = !!enabled;
        if (window.__annolidOcrAssistEnabled) {
          _annolidScheduleBackgroundOcr(250);
        } else if (window.__annolidBgOcrTimer) {
          clearTimeout(window.__annolidBgOcrTimer);
          window.__annolidBgOcrTimer = null;
        }
      };

      window.__annolidRequestOcrForPage = async function (pageNum, force) {
        const target = parseInt(pageNum || 0, 10) || ((typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : 1);
        return await _annolidCapturePageForOcr(target, {
          force: force !== false,
          replaceExisting: true,
          priority: 0,
          reason: "manual",
          autoRead: false,
        });
      };

      window.__annolidOnOcrPageFailed = function (pageNum, disableBackground) {
        const p = parseInt(pageNum, 10) || 0;
        window.__annolidBgOcrInFlight = false;
        if (p > 0 && window.__annolidOcrRequestedPages) {
          delete window.__annolidOcrRequestedPages[String(p)];
        }
        if (window.__annolidPendingOcrRead && window.__annolidPendingOcrRead.pageNum === p) {
          window.__annolidPendingOcrRead = null;
        }
        if (!disableBackground && window.__annolidOcrAssistEnabled) {
          _annolidScheduleBackgroundOcr(900);
        }
      };

      window.__annolidApplyOcrPage = async function (pageNum, payload) {
        try {
          window.__annolidBgOcrInFlight = false;
          const p = Math.max(1, Math.min(total, parseInt(pageNum, 10) || 1));
          if (!payload || typeof payload !== "object" || !Array.isArray(payload.lines)) {
            _annolidScheduleBackgroundOcr(350);
            return false;
          }
          if (!payload.lines.length) {
            if (window.__annolidPendingOcrRead && window.__annolidPendingOcrRead.pageNum === p) {
              window.__annolidPendingOcrRead = null;
            }
            _annolidScheduleBackgroundOcr(350);
            return false;
          }
          if (!window.__annolidOcrPages) window.__annolidOcrPages = {};
          window.__annolidOcrPages[String(p)] = payload;

          const state = _annolidGetPageState(p);
          if (state && state.pageDiv) {
            const textLayerDiv = state.pageDiv.querySelector(".textLayer");
            if (textLayerDiv) {
              const existingSpans = textLayerDiv.querySelectorAll("span");
              const shouldReplace = (payload.replaceExisting !== false) || !existingSpans || existingSpans.length < 4;
              const page = await pdf.getPage(p);
              const viewport = page.getViewport({ scale, rotation });
              if (shouldReplace) {
                _annolidRenderOcrTextLayer(p, page, viewport, textLayerDiv, payload);
              }
              _annolidBuildParagraphsForPage(p);
              _annolidRebuildParagraphIndex();
              _annolidInvalidatePageKeywordCache(p);
              if (window.__annolidRenderTts) window.__annolidRenderTts();

              // Re-anchor active speech highlight if it was targeting this page.
              const tts = _annolidEnsureTtsState();
              if (tts.activeMeta && tts.activeMeta.pageNum === p && tts.activeMeta.sentenceText) {
                const nowMs = (typeof performance !== "undefined" && performance.now) ? performance.now() : Date.now();
                const elapsed = tts.activeMeta.startedAt ? Math.max(0, nowMs - tts.activeMeta.startedAt) : 0;
                window.__annolidHighlightSentenceByText(p, tts.activeMeta.sentenceText, {
                  durationMs: tts.activeMeta.durationMs || 0,
                  speechSegments: tts.activeMeta.speechSegments || null,
                  initialElapsedMs: elapsed,
                  keywords: tts.activeMeta.keywords,
                  highlightKeywords: tts.activeMeta.highlightKeywords,
                  autoKeywords: tts.activeMeta.autoKeywords,
                  sessionId: tts.sessionId,
                });
              }

              // Resume click-to-read if the user double-clicked this scanned page waiting for OCR.
              const pending = window.__annolidPendingOcrRead;
              if (pending && pending.pageNum === p) {
                window.__annolidPendingOcrRead = null;
                const px = (Number(pending.normX) || 0) * (state.width || viewport.width || 1);
                const py = (Number(pending.normY) || 0) * (state.height || viewport.height || 1);
                await _annolidTriggerClickReadAtPagePoint(p, px, py, {
                  clickOffsetFrac: Number(pending.normY) || 0,
                });
              }
            }
          } else {
            // Unrendered page: invalidate stale cached paragraphs so OCR layout is used.
            delete window.__annolidParagraphsByPage[String(p)];
          }
          _annolidScheduleBackgroundOcr(260);
          return true;
        } catch (e) {
          window.__annolidBgOcrInFlight = false;
          console.warn("Failed applying OCR page layer", e);
          return false;
        }
      };

      if (container) {
        container.addEventListener("dblclick", async (ev) => {
          if (!window.__annolidReaderEnabled) return;
          const clickBridge = window.__annolidBridge || (await _annolidWaitForBridge(900));
          if (!clickBridge || typeof clickBridge.onParagraphClicked !== "function") return;
          if (window.__annolidMarks && window.__annolidMarks.tool && window.__annolidMarks.tool !== "select") return;
          const sel = window.getSelection ? window.getSelection() : null;
          // Capture double-click selection to start reading from the exact word position.
          let selectedText = "";
          let selSpanEl = null;
          let selSpanIdx = -1;
          let selCharOffset = 0;
          let selOffsetIsChar = false;
          try {
            if (sel && !sel.isCollapsed && sel.rangeCount) {
              selectedText = String(sel.toString() || "").trim();
              const range = sel.getRangeAt(0);
              const node = range ? range.startContainer : null;
              let el = null;
              selOffsetIsChar = !!(node && node.nodeType === 3);
              if (node && node.nodeType === 3) el = node.parentElement;
              else if (node && node.nodeType === 1) el = node;
              if (el && el.closest) {
                const closestSpan = el.closest(".textLayer span");
                if (closestSpan) {
                  selSpanEl = closestSpan;
                  if (closestSpan.dataset && closestSpan.dataset.annolidIndex) {
                    selSpanIdx = parseInt(closestSpan.dataset.annolidIndex, 10);
                  }
                  // Accumulate character offset across preceding text nodes inside the span.
                  if (selOffsetIsChar && range && typeof range.startOffset === "number") {
                    let acc = 0;
                    const walker = document.createTreeWalker(closestSpan, NodeFilter.SHOW_TEXT, null);
                    let cur = null;
                    while ((cur = walker.nextNode())) {
                      if (cur === node) {
                        acc += range.startOffset;
                        break;
                      }
                      acc += (cur.nodeValue || "").length;
                    }
                    selCharOffset = acc;
                  }
                }
              }
            }
          } catch (e) {
            selectedText = "";
            selSpanEl = null;
            selSpanIdx = -1;
            selCharOffset = 0;
            selOffsetIsChar = false;
          }
          // Allow double-click to trigger reading even if the browser selects a word.
          if (sel && !sel.isCollapsed) {
            try { sel.removeAllRanges(); } catch (e) { }
          }
          const pageDiv = ev.target && ev.target.closest ? ev.target.closest(".page") : null;
          if (!pageDiv) return;
          const pageNum = parseInt(pageDiv.getAttribute("data-page-number") || "0", 10);
          if (!pageNum) return;
          const pageRect = pageDiv.getBoundingClientRect();
          const x = ev.clientX - pageRect.left;
          const y = ev.clientY - pageRect.top;
          const clickOffsetFrac = (pageRect.height > 0) ? Math.max(0, Math.min(1, y / pageRect.height)) : 0;
          const clickNormX = (pageRect.width > 0) ? Math.max(0, Math.min(1, x / pageRect.width)) : 0;

          let spanIdx = -1;
          let spanEl = ev.target && ev.target.closest ? ev.target.closest(".textLayer span") : null;
          if (selSpanIdx >= 0 && selSpanEl) {
            spanIdx = selSpanIdx;
            spanEl = selSpanEl;
          } else if (spanEl && spanEl.dataset && spanEl.dataset.annolidIndex) {
            spanIdx = parseInt(spanEl.dataset.annolidIndex, 10);
          }

          const started = await _annolidTriggerClickReadAtPagePoint(pageNum, x, y, {
            spanIdx,
            selSpanIdx,
            selOffsetIsChar,
            selCharOffset,
            selectedText,
            clickOffsetFrac,
          });
          if (!started && window.__annolidOcrAssistEnabled) {
            window.__annolidPendingOcrRead = {
              pageNum,
              normX: clickNormX,
              normY: clickOffsetFrac,
              requestedAt: Date.now(),
            };
            await _annolidCapturePageForOcr(pageNum, {
              force: true,
              reason: "dblclick-empty",
              autoRead: true,
            });
          }
        });
      }

      async function renderPage(pageNum, epoch) {
        if (epoch !== renderEpoch) return;
        const page = await pdf.getPage(pageNum);
        if (epoch !== renderEpoch) return;
        const viewport = page.getViewport({ scale, rotation });

        const pageDiv = document.createElement("div");
        pageDiv.className = "page";
        pageDiv.setAttribute("data-page-number", String(pageNum));
        pageDiv.style.width = viewport.width + "px";
        pageDiv.style.height = viewport.height + "px";

        const canvas = document.createElement("canvas");
        canvas.width = viewport.width;
        canvas.height = viewport.height;
        pageDiv.appendChild(canvas);

        const textLayerDiv = document.createElement("div");
        textLayerDiv.className = "textLayer";
        pageDiv.appendChild(textLayerDiv);

        const annotationLayerDiv = document.createElement("div");
        annotationLayerDiv.className = "annotationLayer";
        annotationLayerDiv.style.pointerEvents = "none";
        pageDiv.appendChild(annotationLayerDiv);

        const ttsLayer = document.createElement("canvas");
        ttsLayer.className = "annolid-tts-layer";
        pageDiv.appendChild(ttsLayer);

        const markLayer = document.createElement("canvas");
        markLayer.className = "annolid-mark-layer";
        pageDiv.appendChild(markLayer);

        if (epoch !== renderEpoch) return;
        container.appendChild(pageDiv);

        const ctx = canvas.getContext("2d");
        if (epoch !== renderEpoch) return;
        await page.render({ canvasContext: ctx, viewport }).promise;
        if (epoch !== renderEpoch) return;
        window.__annolidRenderedPages = (window.__annolidRenderedPages || 0) + 1;

        try {
          const annots = await page.getAnnotations({ intent: "display" });
          if (epoch !== renderEpoch) return;
          annotationLayerDiv.innerHTML = "";
          (annots || []).forEach((a) => {
            if (!a || a.subtype !== "Link" || !a.rect) return;
            let dest = a.dest || null;
            const url = a.url || a.unsafeUrl || null;
            const action = a.action || null;
            if (!dest && action && typeof action === "object") {
              dest = action.dest || action.destination || null;
            }
            if (!dest && !url && !action) return;
            let rect = null;
            try {
              const vrect = viewport.convertToViewportRectangle(a.rect);
              const x1 = Math.min(vrect[0], vrect[2]);
              const x2 = Math.max(vrect[0], vrect[2]);
              const y1 = Math.min(vrect[1], vrect[3]);
              const y2 = Math.max(vrect[1], vrect[3]);
              rect = { left: x1, top: y1, width: Math.max(1, x2 - x1), height: Math.max(1, y2 - y1) };
            } catch (e) {
              rect = null;
            }
            if (!rect) return;
            const id = String(window.__annolidLinkTargetCounter || 0);
            window.__annolidLinkTargetCounter = (window.__annolidLinkTargetCounter || 0) + 1;
            window.__annolidLinkTargets[id] = { dest, url, action, pageNum };
            const link = document.createElement("a");
            link.setAttribute("data-annolid-link-id", id);
            link.style.pointerEvents = "auto";
            link.style.left = rect.left + "px";
            link.style.top = rect.top + "px";
            link.style.width = rect.width + "px";
            link.style.height = rect.height + "px";
            link.href = url ? String(url) : "#";
            if (url) link.target = "_blank";
            link.addEventListener("click", async (ev) => {
              try {
                const tool = (window.__annolidMarks && window.__annolidMarks.tool) ? window.__annolidMarks.tool : "select";
                if (tool !== "select") return;
                const payload = window.__annolidLinkTargets[id] || null;
                if (!payload || !payload.dest) return; // allow external links
                ev.preventDefault();
                ev.stopPropagation();
                const span = _annolidFindUnderlyingTextSpan(link, ev.clientX, ev.clientY);
                const cite = _annolidFindCitationFromSpan(span, ev.clientX, ev.clientY);
                if (cite) {
                  if (cite.kind === "numeric") {
                    const group = _annolidFindNumericCitationGroupFromSpan(span, ev.clientX, ev.clientY) || {
                      raw: "[" + String(cite.number || "") + "]",
                      numbers: [parseInt(cite.number || 0, 10)],
                      pickedIndex: 0,
                    };
                    await _annolidOpenScholarForCitationGroup(group, span || link);
                    return;
                  }
                  await _annolidOpenScholarForAuthorYear(cite, span || link);
                  return;
                }
                await _annolidOpenDestinationPreview(payload.dest, "Link preview");
              } catch (e) { }
            });
            link.addEventListener("mouseenter", (ev) => {
              try {
                const tool = (window.__annolidMarks && window.__annolidMarks.tool) ? window.__annolidMarks.tool : "select";
                if (tool !== "select") return;
                const payload = window.__annolidLinkTargets[id] || null;
                if (!payload || !payload.dest) return;
                const span = _annolidFindUnderlyingTextSpan(link, ev.clientX, ev.clientY);
                _annolidScheduleCitationHover(span, payload.dest, true, 200, ev.clientX, ev.clientY);
              } catch (e) { }
            });
            link.addEventListener("mouseleave", () => {
              try {
                _annolidCancelCitationHover();
                _annolidScheduleCitationClose();
              } catch (e) { }
            });
            annotationLayerDiv.appendChild(link);
          });
        } catch (e) {
          try { annotationLayerDiv.innerHTML = ""; } catch (e2) { }
        }

        // Initialize page state & HiDPI canvases BEFORE building paragraphs so
        // _annolidBuildParagraphsForPage immediately finds state.pageDiv.
        try {
          const state = _annolidGetPageState(pageNum);
          const ttsSetup = _annolidSetupHiDpiCanvas(ttsLayer, viewport.width, viewport.height);
          const markSetup = _annolidSetupHiDpiCanvas(markLayer, viewport.width, viewport.height);
          state.pageDiv = pageDiv;
          state.width = viewport.width;
          state.height = viewport.height;
          state.dpr = markSetup.dpr || 1;
          state.ttsCanvas = ttsLayer;
          state.ttsCtx = ttsSetup.ctx;
          state.markCanvas = markLayer;
          state.markCtx = markSetup.ctx;
          _annolidBindMarkCanvas(state);
          const drawing = (window.__annolidMarks && window.__annolidMarks.tool) ? window.__annolidMarks.tool !== "select" : false;
          markLayer.style.pointerEvents = drawing ? "auto" : "none";
          markLayer.style.cursor = drawing ? "crosshair" : "default";
        } catch (e) {
          console.warn("Annolid page layer init failed", e);
        }

        const cachedOcr = window.__annolidOcrPages && window.__annolidOcrPages[String(pageNum)];
        let usedOcrLayer = false;
        if (cachedOcr && Array.isArray(cachedOcr.lines) && cachedOcr.lines.length && cachedOcr.replaceExisting !== false) {
          _annolidRenderOcrTextLayer(pageNum, page, viewport, textLayerDiv, cachedOcr);
          usedOcrLayer = true;
        } else {
          let textContent = null;
          try {
            textContent = await page.getTextContent();
            if (epoch !== renderEpoch) return;
            if (pdfjsLib.renderTextLayer) {
              const task = pdfjsLib.renderTextLayer({
                textContent,
                container: textLayerDiv,
                viewport,
                textDivs: [],
                enhanceTextSelection: false,
              });
              if (task && task.promise) {
                await task.promise;
              }
            }
          } catch (e) {
            console.warn("PDF.js text layer failed", e);
          }
          if (epoch !== renderEpoch) return;
          const newSpans = Array.from(textLayerDiv.querySelectorAll("span"));
          newSpans.forEach((span) => {
            if (!span.dataset.annolidIndex) {
              const nextIdx = window.__annolidSpanCounter || 0;
              span.dataset.annolidIndex = String(nextIdx);
              window.__annolidSpanCounter = nextIdx + 1;
            }
            const idx = parseInt(span.dataset.annolidIndex, 10);
            if (!Number.isNaN(idx)) {
              window.__annolidSpans[idx] = span;
            }
          });
          if (window.__annolidOcrAssistEnabled && typeof _speech.assessTextContentQuality === "function") {
            const quality = _speech.assessTextContentQuality(textContent);
            if (window.__annolidPageTextQuality) {
              window.__annolidPageTextQuality[String(pageNum)] = quality;
            }
            if (quality && quality.needsOcr) {
              _annolidCapturePageForOcr(pageNum, {
                force: false,
                background: false,
                replaceExisting: true,
                priority: 2,
                reason: quality.reason || quality.status,
                autoRead: false,
              });
            } else {
              _annolidScheduleBackgroundOcr(450);
            }
          }
        }

        if (epoch !== renderEpoch) return;
        _annolidBuildParagraphsForPage(pageNum);
        _annolidRebuildParagraphIndex();
        _annolidInvalidatePageKeywordCache(pageNum);
        try {
          _annolidRenderMarks(pageNum);
          if (window.__annolidRenderTts) window.__annolidRenderTts();
        } catch (e) {
          console.warn("Annolid page render refresh failed", e);
        }
        if (usedOcrLayer) {
          try {
            const bridge = window.__annolidBridge;
            if (bridge && typeof bridge.onPageChanged === "function" && window.__annolidTotalPages) {
              const cur = (typeof _annolidGetCurrentPageNum === "function") ? _annolidGetCurrentPageNum() : pageNum;
              bridge.onPageChanged(parseInt(cur, 10) || 1, parseInt(window.__annolidTotalPages, 10) || 1);
            }
          } catch (e) { }
        }
      }

      function renderMore(maxCount) {
        return _annolidQueueRender(async (epoch) => {
          let count = 0;
          while (nextPage <= total && count < maxCount) {
            const progressed = await _annolidTryRenderNextPage(epoch, 2);
            if (!progressed) break;
            count += 1;
            await new Promise(r => setTimeout(r, 0));
          }
        });
      }

      function _annolidScheduleBackgroundRender(startDelayMs) {
        const myEpoch = renderEpoch;
        const delay = Math.max(0, parseInt(startDelayMs, 10) || 0);
        const tick = () => {
          if (myEpoch !== renderEpoch) return;
          if (nextPage > total) return;
          renderMore(2).then(() => {
            if (myEpoch !== renderEpoch) return;
            if (nextPage > total) return;
            setTimeout(tick, 120);
          }).catch(() => {
            if (myEpoch !== renderEpoch) return;
            setTimeout(tick, 300);
          });
        };
        setTimeout(tick, delay);
      }

      await renderMore(2);
      await _annolidResumeFromSavedState(false);
      _annolidScheduleBackgroundRender(300);
      _annolidScheduleBackgroundOcr(500);
      _annolidUpdatePersistenceButtons();
      if (container) {
        let scrollScheduled = false;
        container.addEventListener("scroll", () => {
          if (scrollScheduled) return;
          scrollScheduled = true;
          requestAnimationFrame(() => {
            scrollScheduled = false;
            _annolidUpdateNavState();
            _annolidScheduleBackgroundOcr(400);
            const nearBottom = container.scrollTop + container.clientHeight >= container.scrollHeight - 600;
            if (nearBottom) {
              renderMore(2);
            }
          });
        });
      }
    } catch (err) {
      console.error("PDF.js render failed", err);
      try {
        const msg = (err && err.message) ? err.message : String(err);
        document.body.setAttribute("data-pdfjs-error", msg);
      } catch (e) {
        document.body.setAttribute("data-pdfjs-error", "PDF.js render failed");
      }
    }
  });
})();
