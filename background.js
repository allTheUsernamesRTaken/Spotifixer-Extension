chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.type === "fetchLyricsPage") {
    console.log("Background received request to fetch:", request.url);

    fetch(request.url)
      .then(res => {
        console.log("Fetch success:", request.url);
        return res.text();
      })
      .then(html => {
        sendResponse({ success: true, html });
      })
      .catch(err => {
        console.error("Fetch error:", err);
        sendResponse({ success: false, error: err.toString() });
      });

    return true;
  }
});
