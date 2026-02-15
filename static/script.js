(function () {
  const messageEl = document.getElementById("message");
  const classifyBtn = document.getElementById("classify");
  const clearBtn = document.getElementById("clear");
  const resultCard = document.getElementById("result-card");
  const resultBadge = document.getElementById("result-badge");
  const confidenceEl = document.getElementById("confidence");
  const processedTextEl = document.getElementById("processed-text");
  const errorCard = document.getElementById("error-card");
  const errorMessageEl = document.getElementById("error-message");

  function hideError() {
    errorCard.hidden = true;
  }

  function showError(msg) {
    errorMessageEl.textContent = msg;
    errorCard.hidden = false;
    resultCard.hidden = true;
  }

  function showResult(data) {
    hideError();
    resultCard.hidden = false;
    resultBadge.textContent = data.label === "spam" ? "Spam" : "Not spam (ham)";
    resultBadge.className = "result-badge " + data.label;
    confidenceEl.textContent = "Confidence: " + (data.confidence * 100).toFixed(1) + "%";
    processedTextEl.textContent = data.processed || "(empty after preprocessing)";
  }

  async function classify() {
    const text = (messageEl.value || "").trim();
    if (!text) {
      showError("Please enter a message to classify.");
      return;
    }

    classifyBtn.disabled = true;
    hideError();
    resultCard.hidden = true;

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });
      const data = await res.json();

      if (!res.ok) {
        showError(data.error || "Classification failed.");
        return;
      }
      showResult(data);
    } catch (e) {
      showError("Network error. Is the server running?");
    } finally {
      classifyBtn.disabled = false;
    }
  }

  function clearInput() {
    messageEl.value = "";
    resultCard.hidden = true;
    errorCard.hidden = true;
    messageEl.focus();
  }

  classifyBtn.addEventListener("click", classify);
  clearBtn.addEventListener("click", clearInput);
})();
