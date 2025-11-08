let hasAlreadyFetchedLyrics = false;

function formatArtistUrlFragment(name) {// this will be used to format the artists name as a search query for lyrics.com later
  return encodeURIfix(name.trim().replace(/\s+/g, '-'));
}

function encodeURIfix(str) { //for some reason encodeURI doesnt replace these characters correctly so i do this
    return encodeURIComponent(str)
        .replace(/!/g, '%21')
        .replace(/\(/g, '%28')
        .replace(/\)/g, '%29')
        .replace(/\./g, '%2E');
}


//encodeURIfix('!'); // %21

function formatSongUrlFragment(name) {
  //encode everything at once, then replace encoded spaces with +
  return encodeURIfix(name.trim()).replace(/%20/g, '+');
}
//console.log('Encoded test:', formatSongUrlFragment("ME!")); // should log "ME%21"
//console.log('Encoded test:', formatSongUrlFragment("Piazza, New York Catcher")); // should log "Piazza%2C+New+York+Catcher"
//console.log('Encoded test:', formatSongUrlFragment("Bad Blood (feat. Kendrick Lamar)")); // "Bad+Blood+%28feat.+Kendrick+Lamar%29"



function escapeRegExp(str) {
  return str.replace(/[-[\]{}()*+?.,\\^$|#\s]/g, '\\$&');
}

function fetchViaBackground(url) {
  return new Promise((resolve, reject) => {
    chrome.runtime.sendMessage({ type: "fetchLyricsPage", url }, response => {
      if (!response || !response.success) {
        reject(response?.error || "No response");
      } else {
        resolve(response.html);
      }
    });
  });
}


// extract artists from spotify’s context-item-info-subtitles
function getPrimaryArtist() {
  const subtitlesDiv = document.querySelector('[data-testid="context-item-info-subtitles"]');
  if (!subtitlesDiv) return null;

  const spanEls = subtitlesDiv.querySelectorAll('span');
  const firstArtistAnchor = spanEls[0]?.querySelector('a');

  if (!firstArtistAnchor) return null;

  const rawArtist = firstArtistAnchor.textContent?.trim();
  const tempDiv = document.createElement('div');
  tempDiv.innerHTML = rawArtist;
  return tempDiv.textContent; // decode
}


async function replaceUnavailableLyricsMessage() {
  if (hasAlreadyFetchedLyrics) return;
  hasAlreadyFetchedLyrics = true;

  setTimeout(async () => {
    const lyricsContainer = document.querySelector('[data-testid="fullscreen-lyric"]');
    if (lyricsContainer) return;

    const parentDivs = document.querySelectorAll('div[style*="--lyrics-color-background"]');
    for (const div of parentDivs) {
      const spans = div.querySelectorAll('span');
      for (const span of spans) {
        const rawTitle = document.title;
        let songTitle = 'Unknown Title';
        let artistName = 'Unknown Artist';

        if (rawTitle.includes('•')) {
          const parts = rawTitle.split('•');
          songTitle = parts[0].trim();
          artistName = getPrimaryArtist() || 'Unknown Artist';
          //artistName = parts[1].trim();
        }

        span.innerHTML = 'Fetching lyrics...';

        let debugLog = [];
        const logUrl = (label, url) => {
          debugLog.push(`<b>${label}:</b> <a href="${url}" target="_blank" style="color:#88f;">${url}</a>`);
        };

        try {
          //search for artist on lyrics.com
          const artistSearchUrl = `https://www.lyrics.com/serp.php?st=${encodeURIfix(artistName)}&qtype=2`;
          logUrl('Artist search URL', artistSearchUrl);
          const searchHtml = await fetchViaBackground(artistSearchUrl);

          const formattedArtistNameForHref = formatArtistUrlFragment(artistName);
          const artistLinkRegex = new RegExp(`<a href="artist\\/${formattedArtistNameForHref}\\/\\d+"[^>]*>`, 'i');
          const artistLinkMatch = searchHtml.match(artistLinkRegex);
          if (!artistLinkMatch) throw new Error("Could not find artist link");

          const artistPath = artistLinkMatch[0].match(/href="([^"]+)"/)[1];
          const artistPageUrl = `https://www.lyrics.com/${artistPath}`;

          logUrl('Artist page URL', artistPageUrl);
          const artistHtml = await fetchViaBackground(artistPageUrl);

          //find song on artist page
function generateTitleVariants(title) { //lyrics.com might store title differently than spotify's dom
  const variants = [title.trim()];

  //remove after "-"
  const dashSplit = title.split(/\s*-\s*/)[0];
  if (dashSplit && dashSplit !== title) {
    variants.push(dashSplit.trim());
  }

  //remove trailing ()
  const parenRemoved = title.replace(/\s*\(.*?\)\s*$/, '');
  if (parenRemoved && !variants.includes(parenRemoved.trim())) {
    variants.push(parenRemoved.trim());
  }

  //remove both
  const combined = dashSplit.replace(/\s*\(.*?\)\s*$/, '');
  if (combined && !variants.includes(combined.trim())) {
    variants.push(combined.trim());
  }

  return [...new Set(variants)];
}

const titleVariants = generateTitleVariants(songTitle);
let songLinkMatch = null;
let triedSongTitles = [];

for (const variant of titleVariants) {
  const rawFormattedSongName = formatSongUrlFragment(variant);
  const formattedSongName = escapeRegExp(rawFormattedSongName);
  
  triedSongTitles.push(variant);

  const regexPattern = `<a href="(\\/lyric(?:-lf)?\\/\\d+\\/[^"]*\\/${formattedSongName})"[^>]*>`;
  const songLinkRegex = new RegExp(regexPattern, 'i');

  songLinkMatch = artistHtml.match(songLinkRegex);
  if (songLinkMatch) {
    songTitle = variant; //use matched title for display/lyrics
    debugLog.push(`<b>Matched with alternate title:</b> ${variant}`);
    break;
  } else {
    debugLog.push(`<i>Failed with variant:</i> ${formattedSongName}`);
  }
}

debugLog.push(`<b>Tried song title variants:</b> ${triedSongTitles.join(' → ')}`);

if (!songLinkMatch) {
  throw new Error(`Could not find song link for any of the variants`);
}

const songUrl = `https://www.lyrics.com${songLinkMatch[1]}`;
logUrl('Song page URL', songUrl);
const songHtml = await fetchViaBackground(songUrl);


          //extracts lyrics
const preMatch = songHtml.match(/<pre id="lyric-body-text"[^>]*>([\s\S]*?)<\/pre>/);
if (!preMatch) throw new Error("Could not extract lyrics from song page");

const rawLyrics = preMatch[1];
const cleanedLyrics = rawLyrics
  .replace(/<a[^>]*>/g, '')
  .replace(/<\/a>/g, '')
  .trim();

  ///// DEBUG STUFF IGNORE THIS
  const debugHtml = `<details style="margin-top:10px;"><summary style="color:#ccc;"> Debug URLs</summary><div style="font-size: 0.75em; margin-top: 5px;">${debugLog.join('<br>')}</div></details>`;
  span.innerHTML = `<div style="white-space: pre-wrap; font-size: 0.5em;"><strong>${cleanedLyrics}</strong></div>`;
  } catch (err) {
    //error + debug links
    const debugHtml = `<details open style="margin-top:10px;"><summary style="color:#ccc;"> Debug Info</summary><div style="font-size: 0.75em; margin-top: 5px;">${debugLog.join('<br>')}</div><div style="color:#f88;"><b>Error:</b> ${err.message}</div></details>`;
    span.innerHTML = `Lyrics not found for<br><b>${songTitle}</b> by <b>${artistName}</b><br>`;
  }

  span.style.color = '#eeeeee';
  span.style.fontWeight = 'normal';
  return;
  }
  }
}, 1500);
}

function observeLyricsButton() {
  const observer = new MutationObserver(() => {
    const lyricsButton = document.querySelector('[data-testid="lyrics-button"]');
    if (!lyricsButton) return;

    const isActive = lyricsButton.getAttribute('data-active') === 'true';
    if (isActive) {
      replaceUnavailableLyricsMessage();
    }
  });

  observer.observe(document.body, { childList: true, subtree: true });
}

let lastTitle = document.title;

function watchTitleChanges() {
  setInterval(() => {
    if (document.title !== lastTitle) {
      lastTitle = document.title;
      hasAlreadyFetchedLyrics = false;
      replaceUnavailableLyricsMessage();
    }
  }, 1000); // once per second
}

window.addEventListener('load', () => {
  observeLyricsButton();
  watchTitleChanges(); 
});

