const API_URL = "http://127.0.0.1:8000";
const form = document.getElementById("askForm");
const questionEl = document.getElementById("question");
const button = document.getElementById("askButton");
const statusEl = document.getElementById("status");
const answerCard = document.getElementById("answerCard");
const answerEl = document.getElementById("answer");
const videoTitle = document.getElementById("videoTitle");
let currentUrl = "";

function isYouTubeVideo(url) {
  try {
    const u = new URL(url);
    return (u.hostname.includes("youtube.com") && (u.pathname === "/watch" || u.pathname.startsWith("/shorts/"))) || u.hostname === "youtu.be";
  } catch { return false; }
}

async function detectTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  currentUrl = tab?.url || "";
  if (!isYouTubeVideo(currentUrl)) {
    videoTitle.textContent = "Open a YouTube video first.";
    button.disabled = true;
    return;
  }
  videoTitle.textContent = tab.title?.replace(/ - YouTube$/, "") || "YouTube video";
  button.disabled = false;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionEl.value.trim();
  if (!question || !currentUrl) return;
  button.disabled = true;
  answerCard.classList.add("hidden");
  statusEl.className = "status";
  statusEl.textContent = "Reading transcript, building/reusing the index, and searching…";
  try {
    const response = await fetch(`${API_URL}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_url: currentUrl, question })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Request failed.");
    answerEl.textContent = data.answer;
    answerCard.classList.remove("hidden");
    statusEl.textContent = "Answered from transcript context.";
  } catch (error) {
    statusEl.className = "status error";
    statusEl.textContent = error.message.includes("Failed to fetch")
      ? "Cannot reach the backend. Start it on port 8000 first."
      : error.message;
  } finally {
    button.disabled = false;
  }
});

detectTab();
