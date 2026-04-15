const form = document.getElementById("prediction-form");
const textarea = document.getElementById("email-text");
const button = document.getElementById("submit-btn");
const loading = document.getElementById("loading");
const result = document.getElementById("result");

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const text = textarea.value.trim();
  if (!text) {
    showResult("Please enter some email text before submitting.", "spam");
    return;
  }

  setLoading(true);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ text }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Prediction request failed.");
    }

    const label = data.prediction === "spam" ? "Spam" : "Not Spam";
    const confidence = (data.confidence * 100).toFixed(2);
    showResult(`${label} (${confidence}% confidence)`, data.prediction);
  } catch (error) {
    showResult(error.message || "Something went wrong.", "spam");
  } finally {
    setLoading(false);
  }
});

function setLoading(isLoading) {
  loading.classList.toggle("hidden", !isLoading);
  button.disabled = isLoading;
  button.textContent = isLoading ? "Analyzing..." : "Analyze Email";
}

function showResult(message, prediction) {
  result.classList.remove("hidden", "spam", "ham");
  result.classList.add(prediction === "spam" ? "spam" : "ham");
  result.textContent = message;
}

