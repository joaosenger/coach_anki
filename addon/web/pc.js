(function () {
  "use strict";

  function getPanel() {
    return document.getElementById("pc-panel");
  }

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function sendCmd(cmd) {
    if (typeof pycmd === "function") {
      pycmd(cmd);
    }
  }

  function bindActionButtons(panel) {
    panel.querySelectorAll("[data-pc-cmd]").forEach(function (btn) {
      btn.addEventListener("click", function (ev) {
        ev.preventDefault();
        sendCmd(btn.getAttribute("data-pc-cmd"));
      });
    });
  }

  function renderMeterHtml() {
    return (
      '<span class="pc-meter-wrap" id="pc-meter">' +
      '<span class="pc-meter-bar"></span>'.repeat(6) +
      "</span>"
    );
  }

  window.pcSetState = function (info) {
    var panel = getPanel();
    if (!panel) return;
    var state = info.state || "idle";
    var msg = info.message || "";
    var shortcut = info.shortcut || "Ctrl+R";
    panel.dataset.shortcut = shortcut;

    if (state === "idle") {
      panel.className = "pc-panel";
      panel.innerHTML =
        '<div class="pc-status-row">' +
        '<span class="pc-status-left">🎙️ Pronunciation Coach</span>' +
        '<button type="button" class="pc-btn" data-pc-cmd="pc:retry">[' +
        esc(shortcut) +
        "] gravar</button>" +
        "</div>";
      bindActionButtons(panel);
      return;
    }

    panel.className = "pc-panel";

    if (state === "waiting") {
      panel.innerHTML =
        '<div class="pc-status-row">' +
        '<span class="pc-status-left">🔊 ' +
        esc(msg || "Aguardando áudio da frase…") +
        "</span>" +
        '<button type="button" class="pc-btn" data-pc-cmd="pc:retry">[' +
        esc(shortcut) +
        "] gravar agora</button>" +
        "</div>";
      bindActionButtons(panel);
      return;
    }

    if (state === "listening") {
      panel.innerHTML =
        '<div class="pc-status-row">' +
        '<span class="pc-status-left"><span class="pc-dot-pulse"></span> 🎙️ ' +
        esc(msg || "Ouvindo…") +
        renderMeterHtml() +
        "</span>" +
        '<button type="button" class="pc-btn" data-pc-cmd="pc:stop">Parar e avaliar</button>' +
        "</div>";
      bindActionButtons(panel);
      return;
    }

    if (state === "evaluating") {
      panel.innerHTML =
        '<div class="pc-status-row">' +
        '<span class="pc-status-left">⏳ ' +
        esc(msg || "Avaliando na GPU (Whisper local)…") +
        "</span>" +
        "</div>";
      return;
    }

    if (state === "error") {
      panel.innerHTML =
        '<div class="pc-error">⚠️ ' +
        esc(msg) +
        "</div>" +
        '<div class="pc-actions">' +
        '<button type="button" class="pc-btn" data-pc-cmd="pc:retry">[' +
        esc(shortcut) +
        "] tentar de novo</button>" +
        '<button type="button" class="pc-btn" data-pc-cmd="pc:settings">Configurações</button>' +
        "</div>";
      bindActionButtons(panel);
    }
  };

  window.pcSetLevel = function (level) {
    var meter = document.getElementById("pc-meter");
    if (!meter) return;
    var bars = meter.querySelectorAll(".pc-meter-bar");
    var weights = [0.45, 0.75, 1.0, 0.9, 0.65, 0.4];
    for (var i = 0; i < bars.length; i++) {
      var h = Math.max(4, Math.min(18, Math.round(4 + level * 14 * weights[i])));
      bars[i].style.height = h + "px";
    }
  };

  window.pcRenderReport = function (data) {
    var panel = getPanel();
    if (!panel) return;
    panel.className = "pc-panel";
    var shortcut = data.shortcut || panel.dataset.shortcut || "Ctrl+R";
    panel.dataset.shortcut = shortcut;

    var html = "";

    if (data.no_speech) {
      html += '<div class="pc-error">🔇 ' + esc(data.reason) + "</div>";
    } else {
      html += '<div class="pc-words">';
      (data.words || []).forEach(function (w) {
        var cls = "pc-word pc-word-" + esc(w.status || "good");
        if (w.is_target) cls += " pc-word-target";

        var tipParts = [w.word + ": " + w.accuracy + "/100"];
        if (w.error_type === "Mispronunciation" && w.heard && w.heard.toLowerCase() !== w.word.toLowerCase()) {
          tipParts.push('Whisper ouviu: "' + w.heard + '"');
        } else if (w.error_type && w.error_type !== "None") {
          tipParts.push("Erro: " + w.error_type);
        }
        if (w.is_target) {
          tipParts.push("Palavra-alvo");
        }

        var badgeText =
          w.status === "omission"
            ? "omitida"
            : w.status === "insertion"
              ? "+extra"
              : w.error_type === "Mispronunciation" && w.heard && w.heard.toLowerCase() !== w.word.toLowerCase()
                ? "≠ " + w.heard
                : String(w.accuracy);

        html +=
          '<span class="' +
          cls +
          '" title="' +
          esc(tipParts.join(" · ")) +
          '">' +
          esc(w.word) +
          '<span class="pc-word-score">' +
          esc(badgeText) +
          "</span></span>";
      });
      html += "</div>";

      html += '<div class="pc-metrics">';
      html += "<span><b>Nota:</b> " + esc(data.pron_score) + "</span>";
      html += "<span><b>Precisão:</b> " + esc(data.accuracy) + "</span>";
      html += "<span><b>Fluência:</b> " + esc(data.fluency) + "</span>";
      html += "<span><b>Completude:</b> " + esc(data.completeness) + "</span>";
      if (data.elapsed_ms != null) {
        var gpuTag = data.device_info ? " · " + data.device_info : "";
        html += "<span>⚡ " + esc(data.elapsed_ms) + " ms" + esc(gpuTag) + "</span>";
      }
      html += "</div>";

      if (data.target_phrases && data.target_phrases.length && data.target_score != null) {
        html +=
          '<div class="pc-target-line">🎯 <b>Destaque</b> ("' +
          esc(data.target_phrases.join(" / ")) +
          '"): <b>' +
          esc(data.target_score) +
          "/100</b></div>";
      }
    }

    html += '<div class="pc-actions">';
    html +=
      '<button type="button" class="pc-btn pc-retry-btn" data-pc-cmd="pc:retry">[' +
      esc(shortcut) +
      "] tentar de novo</button>";
    if (data.has_replay) {
      html +=
        '<button type="button" class="pc-btn" data-pc-cmd="pc:replay">▶️ Ouvir minha voz</button>';
    }
    html += "</div>";

    if (data.show_suggestion) {
      html +=
        '<div class="pc-suggestion">' +
        '<span>💡 Sugestão:</span>' +
        '<span class="pc-badge pc-badge-' +
        esc(data.button) +
        '">' +
        esc(data.button) +
        "</span>" +
        '<span class="pc-suggestion-reason">' +
        esc(data.reason) +
        "</span>" +
        "</div>";
    }

    panel.innerHTML = html;
    bindActionButtons(panel);
  };

  window.pcUpdateShortcut = function (info) {
    var panel = getPanel();
    if (!panel || !info || !info.shortcut) return;
    panel.dataset.shortcut = info.shortcut;
    panel.querySelectorAll(".pc-retry-btn").forEach(function (btn) {
      btn.textContent = "[" + info.shortcut + "] tentar de novo";
    });
  };

  function hydratePanel() {
    var panel = getPanel();
    if (!panel || panel.dataset.pcHydrated === "1") return;
    panel.dataset.pcHydrated = "1";

    if (panel.dataset.initialReport) {
      try {
        window.pcRenderReport(JSON.parse(panel.dataset.initialReport));
        return;
      } catch (e) {}
    }
    if (panel.dataset.initialError) {
      window.pcSetState({
        state: "error",
        message: panel.dataset.initialError,
        shortcut: panel.dataset.shortcut || "Ctrl+R",
      });
      return;
    }
    if (panel.dataset.initialState) {
      window.pcSetState({
        state: panel.dataset.initialState,
        shortcut: panel.dataset.shortcut || "Ctrl+R",
      });
    }
  }

  if (typeof onUpdateHook !== "undefined" && Array.isArray(onUpdateHook)) {
    onUpdateHook.push(hydratePanel);
  }
  document.addEventListener("DOMContentLoaded", hydratePanel);
  hydratePanel();
})();
