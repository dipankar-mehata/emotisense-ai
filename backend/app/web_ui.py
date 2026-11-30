"""Pure Python + HTML/CSS web UI for EmotiSense AI (no JavaScript/Node.js)."""

from __future__ import annotations

import html
from typing import Dict, Optional

from .cpp_bridge import get_engine_version

EMOTION_COLORS = {
    "angry": "#ef4444",
    "disgust": "#84cc16",
    "fear": "#a855f7",
    "happy": "#facc15",
    "sad": "#3b82f6",
    "surprise": "#f97316",
    "neutral": "#94a3b8",
}


def render_page(
    input_text: str = "",
    dominant_emotion: Optional[str] = None,
    confidence: Optional[float] = None,
    probs: Optional[Dict[str, float]] = None,
    valence: Optional[float] = None,
    arousal: Optional[float] = None,
    reply_text: Optional[str] = None,
) -> str:
    engine_ver = html.escape(get_engine_version())
    safe_input = html.escape(input_text)

    result_block = ""
    if dominant_emotion and probs:
        bars_html = ""
        for emo, score in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            pct = max(0.0, min(100.0, score * 100.0))
            color = EMOTION_COLORS.get(emo, "#94a3b8")
            bars_html += f"""
            <div class="bar-row">
              <span class="bar-label">{html.escape(emo.title())}</span>
              <div class="bar-track">
                <div class="bar-fill" style="width: {pct:.1f}%; background: {color};"></div>
              </div>
              <span class="bar-pct">{pct:.1f}%</span>
            </div>
            """

        reply_html = ""
        if reply_text:
            reply_html = f"""
            <div class="reply-box">
              <div class="reply-title">Empathetic Companion Response</div>
              <p>{html.escape(reply_text)}</p>
            </div>
            """

        result_block = f"""
        <section class="card results">
          <div class="result-header">
            <div>
              <span class="badge">Dominant Emotion</span>
              <h2>{html.escape(dominant_emotion.title())}</h2>
            </div>
            <div class="metrics">
              <div><small>Confidence</small><strong>{(confidence or 0.0) * 100:.1f}%</strong></div>
              <div><small>Valence</small><strong>{(valence or 0.0):+.2f}</strong></div>
              <div><small>Arousal</small><strong>{(arousal or 0.0):.2f}</strong></div>
            </div>
          </div>
          <div class="bars">{bars_html}</div>
          {reply_html}
        </section>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>EmotiSense AI — Python &amp; C++ Edition</title>
  <style>
    :root {{
      --bg: #0b1120;
      --card: #111827;
      --border: #1f2937;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 2rem 1rem;
    }}
    .container {{ max-width: 780px; margin: 0 auto; }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.75rem;
      margin-bottom: 1.5rem;
    }}
    h1 {{ margin: 0; font-size: 1.6rem; }}
    .engine-pill {{
      background: #0f172a;
      border: 1px solid #334155;
      color: var(--accent);
      padding: 0.3rem 0.75rem;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      margin-bottom: 1.25rem;
    }}
    textarea {{
      width: 100%;
      min-height: 100px;
      background: #0f172a;
      color: var(--text);
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 0.75rem;
      font-size: 1rem;
      font-family: inherit;
      resize: vertical;
    }}
    button {{
      margin-top: 0.75rem;
      background: var(--accent);
      color: #0b1120;
      border: none;
      border-radius: 8px;
      padding: 0.65rem 1.25rem;
      font-size: 0.95rem;
      font-weight: 700;
      cursor: pointer;
    }}
    button:hover {{ opacity: 0.9; }}
    .result-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 1rem;
      margin-bottom: 1rem;
    }}
    .result-header h2 {{ margin: 0.2rem 0 0; font-size: 1.5rem; }}
    .badge {{
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }}
    .metrics {{ display: flex; gap: 1.25rem; }}
    .metrics small {{ display: block; color: var(--muted); font-size: 0.75rem; }}
    .metrics strong {{ font-size: 1.05rem; }}
    .bar-row {{
      display: grid;
      grid-template-columns: 90px 1fr 56px;
      align-items: center;
      gap: 0.75rem;
      margin-bottom: 0.5rem;
    }}
    .bar-label {{ font-size: 0.9rem; }}
    .bar-track {{
      height: 10px;
      background: #1f2937;
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    .bar-pct {{ text-align: right; font-size: 0.85rem; color: var(--muted); }}
    .reply-box {{
      margin-top: 1.25rem;
      padding: 1rem;
      background: #0f172a;
      border-left: 3px solid var(--accent);
      border-radius: 6px;
    }}
    .reply-title {{ font-size: 0.8rem; color: var(--accent); font-weight: 700; margin-bottom: 0.35rem; }}
    .reply-box p {{ margin: 0; }}
    footer {{ text-align: center; color: var(--muted); font-size: 0.8rem; margin-top: 2rem; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>EmotiSense AI</h1>
      <span class="engine-pill">Engine: {engine_ver}</span>
    </header>

    <section class="card">
      <form method="post" action="/">
        <label for="text" style="display:block; margin-bottom:0.5rem; font-weight:600;">
          Share how you're feeling or enter text to analyze
        </label>
        <textarea id="text" name="text" placeholder="Type a message..." required>{safe_input}</textarea>
        <button type="submit">Analyze Emotion</button>
      </form>
    </section>

    {result_block}

    <footer>
      Strictly powered by Python (FastAPI) &amp; C++17 (libemotisense)
    </footer>
  </div>
</body>
</html>
"""
