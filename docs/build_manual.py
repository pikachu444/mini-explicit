# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Build standalone single-file `docs/manual.html` from Markdown + inline SVGs.

Uses only the Python standard library. Inline SVGs are embedded directly so
all diagrams work 100% offline. LaTeX math (`$...$`, `$$...$$`) is preserved
verbatim for KaTeX auto-render.
"""

from __future__ import annotations

import html
from pathlib import Path
import re
from typing import List, Tuple

DOCS_DIR = Path(__file__).resolve().parent


def _slugify(title: str) -> str:
    clean = re.sub(r"[`*_]", "", title).strip().lower()
    clean = re.sub(r"[^0-9a-z가-힣]+", "-", clean).strip("-")
    return clean or "section"


def _protect_math(text: str) -> Tuple[str, List[str]]:
    tokens: List[str] = []

    def _stash(m: re.Match[str]) -> str:
        idx = len(tokens)
        tokens.append(m.group(0))
        return f"\x00MATH{idx}\x00"

    text = re.sub(r"\$\$[\s\S]*?\$\$", _stash, text)
    text = re.sub(r"(?<!\\)\$(?!\s)([^\n$]+?)(?<!\s)\$", _stash, text)
    return text, tokens


def _restore_math(text: str, tokens: List[str]) -> str:
    for idx, raw in enumerate(tokens):
        text = text.replace(f"\x00MATH{idx}\x00", html.escape(raw, quote=False))
    return text


def _inline_md(text: str) -> str:
    protected, math_tokens = _protect_math(text)
    # Protect inline code spans before bold/italic/links so underscores inside code stay literal
    code_tokens: List[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(m.group(1))
        return f"\x00CODE{idx}\x00"

    s = re.sub(r"`([^`]+)`", _stash_code, protected)
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    for idx, raw_code in enumerate(code_tokens):
        s = s.replace(f"\x00CODE{idx}\x00", f"<code>{html.escape(raw_code, quote=False)}</code>")
    return _restore_math(s, math_tokens)


def _clean_toc_label(raw: str) -> str:
    s = re.sub(r"[`*$]", "", raw)
    s = s.replace(r"\Delta ", "Δ").replace(r"\Delta", "Δ")
    s = s.replace(r"\times", "×")
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _render_markdown(md: str, doc_prefix: str) -> Tuple[str, List[Tuple[int, str, str]]]:
    lines = md.splitlines()
    out: List[str] = []
    toc: List[Tuple[int, str, str]] = []
    i = 0
    in_code = False
    code_lang = ""
    code_buf: List[str] = []
    in_math_block = False
    math_buf: List[str] = []
    list_tag: str | None = None

    def _close_list() -> None:
        nonlocal list_tag
        if list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None

    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()

        if in_code:
            if stripped.startswith("```"):
                out.append(
                    '<div class="code-wrap">'
                    '<button class="copy-btn" onclick="copyCode(this)">복사</button>'
                    f'<pre><code class="lang-{html.escape(code_lang)}">'
                    f"{html.escape(chr(10).join(code_buf))}</code></pre></div>"
                )
                in_code = False
                code_buf = []
            else:
                code_buf.append(ln)
            i += 1
            continue

        if in_math_block:
            if stripped == "$$":
                out.append('<div class="math-block">$$\n' + html.escape("\n".join(math_buf), quote=False) + "\n$$</div>")
                in_math_block = False
                math_buf = []
            else:
                math_buf.append(ln)
            i += 1
            continue

        if stripped.startswith("```"):
            _close_list()
            in_code = True
            code_lang = stripped[3:].strip()
            code_buf = []
            i += 1
            continue

        if stripped == "$$":
            _close_list()
            in_math_block = True
            math_buf = []
            i += 1
            continue

        if not stripped:
            _close_list()
            i += 1
            continue

        if stripped == "---":
            _close_list()
            out.append("<hr>")
            i += 1
            continue

        # Image / inline SVG embedding
        m_img = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if m_img:
            _close_list()
            alt, src = m_img.group(1), m_img.group(2)
            svg_path = DOCS_DIR / src
            if svg_path.suffix.lower() == ".svg":
                svg_xml = svg_path.read_text(encoding="utf-8")
                out.append(
                    f'<figure class="svg-figure">{svg_xml}'
                    f"<figcaption>{html.escape(alt)}</figcaption></figure>"
                )
            else:
                out.append(f'<figure><img src="{html.escape(src)}" alt="{html.escape(alt)}"></figure>')
            i += 1
            continue

        # Headings
        m_h = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m_h:
            _close_list()
            lvl = len(m_h.group(1))
            raw_title = m_h.group(2).strip()
            hid = f"{doc_prefix}-{_slugify(raw_title)}"
            if lvl in (1, 2, 3):
                toc.append((lvl, hid, _clean_toc_label(raw_title)))
            out.append(f'<h{lvl} id="{hid}">{_inline_md(raw_title)}</h{lvl}>')
            i += 1
            continue

        # Tables
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1]):
            _close_list()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            out.append('<div class="table-wrap"><table><thead><tr>')
            for h in headers:
                out.append(f"<th>{_inline_md(h)}</th>")
            out.append("</tr></thead><tbody>")
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                out.append("<tr>" + "".join(f"<td>{_inline_md(c)}</td>" for c in cells) + "</tr>")
                i += 1
            out.append("</tbody></table></div>")
            continue

        # Blockquote
        if stripped.startswith(">"):
            _close_list()
            q_lines: List[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip()[1:].lstrip())
                i += 1
            out.append(f'<blockquote><p>{_inline_md(" ".join(q_lines))}</p></blockquote>')
            continue

        # Unordered / Ordered lists
        m_ul = re.match(r"^[-*]\s+(.*)$", stripped)
        m_ol = re.match(r"^\d+\.\s+(.*)$", stripped)
        if m_ul:
            if list_tag != "ul":
                _close_list()
                out.append("<ul>")
                list_tag = "ul"
            out.append(f"<li>{_inline_md(m_ul.group(1))}</li>")
            i += 1
            continue
        if m_ol:
            if list_tag != "ol":
                _close_list()
                out.append("<ol>")
                list_tag = "ol"
            out.append(f"<li>{_inline_md(m_ol.group(1))}</li>")
            i += 1
            continue

        _close_list()
        p_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt or nxt.startswith(("#", "```", "$$", ">", "|", "- ", "* ", "![")) or nxt == "---":
                break
            if re.match(r"^\d+\.\s+", nxt):
                break
            p_lines.append(nxt)
            i += 1
        out.append(f'<p>{_inline_md(" ".join(p_lines))}</p>')

    _close_list()
    return "\n".join(out), toc


def build_manual(output_path: Path | None = None) -> Path:
    theory_md = (DOCS_DIR / "theory.md").read_text(encoding="utf-8")
    arch_md = (DOCS_DIR / "architecture.md").read_text(encoding="utf-8")
    verification_md = (DOCS_DIR / "verification.md").read_text(encoding="utf-8")
    theory_html, theory_toc = _render_markdown(theory_md, "theory")
    arch_html, arch_toc = _render_markdown(arch_md, "arch")
    verification_html, verification_toc = _render_markdown(verification_md, "verification")

    def _render_toc(items: List[Tuple[int, str, str]], doc_id: str) -> str:
        return "\n".join(
            f'<a class="toc-l{lvl}" data-doc="{doc_id}" href="#{hid}" onclick="jumpTo(\'{doc_id}\', \'{hid}\'); return false;">'
            f"{html.escape(label)}</a>"
            for lvl, hid, label in items
        )

    page = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>mini-explicit — Theory, Architecture &amp; Verification Manual</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" onload="renderAllMath()"></script>
<style>
  :root {{
    --bg: #ffffff; --fg: #0f172a; --muted: #475569; --card: #f8fafc;
    --border: #cbd5e1; --accent: #1d4ed8; --code-bg: #f1f5f9;
  }}
  [data-theme="dark"] {{
    --bg: #0f172a; --fg: #e2e8f0; --muted: #94a3b8; --card: #1e293b;
    --border: #334155; --accent: #60a5fa; --code-bg: #1e293b;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0; font-family: "Segoe UI", "Malgun Gothic", system-ui, sans-serif;
    background: var(--bg); color: var(--fg); line-height: 1.72; display: flex;
  }}
  aside {{
    width: 296px; min-width: 296px; height: 100vh; position: sticky; top: 0;
    overflow-y: auto; border-right: 1px solid var(--border); background: var(--card); padding: 18px 14px;
  }}
  aside h2 {{ font-size: 12px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin: 16px 0 6px; }}
  aside a {{ display: block; color: var(--fg); text-decoration: none; font-size: 13px; padding: 3px 6px; border-radius: 5px; }}
  aside a:hover {{ background: rgba(37,99,235,0.12); color: var(--accent); }}
  aside a.toc-l2 {{ padding-left: 14px; }}
  aside a.toc-l3 {{ padding-left: 26px; font-size: 12px; color: var(--muted); }}
  aside a.hidden {{ display: none; }}
  .brand {{ font-weight: 800; font-size: 18px; color: var(--accent); margin-bottom: 10px; }}
  .nav-tabs {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
  .toc-search {{
    width: 100%; padding: 6px 9px; margin-bottom: 8px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--bg); color: var(--fg); font-size: 12.5px;
  }}
  button {{
    cursor: pointer; border: 1px solid var(--border); background: var(--bg); color: var(--fg);
    padding: 5px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;
  }}
  button.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  main {{ flex: 1; min-width: 0; max-width: 980px; padding: 34px 48px 90px; margin: 0 auto; }}
  section.doc {{ display: none; }}
  section.doc.active {{ display: block; }}
  h1 {{ font-size: 28px; border-bottom: 2px solid var(--border); padding-bottom: 8px; }}
  h2 {{ font-size: 21px; margin-top: 38px; border-bottom: 1px solid var(--border); padding-bottom: 4px; }}
  h3 {{ font-size: 17px; margin-top: 24px; color: var(--accent); }}
  main a {{ color: var(--accent); text-decoration: underline; text-underline-offset: 2px; }}
  code {{ background: var(--code-bg); padding: 1px 5px; border-radius: 4px; font-size: 0.9em; }}
  .code-wrap {{ position: relative; margin: 14px 0; }}
  pre {{ background: var(--code-bg); padding: 14px; border-radius: 8px; overflow-x: auto; border: 1px solid var(--border); margin: 0; }}
  .copy-btn {{ position: absolute; top: 8px; right: 8px; padding: 2px 8px; font-size: 11px; opacity: 0.85; }}
  blockquote {{ border-left: 4px solid var(--accent); background: var(--card); margin: 16px 0; padding: 8px 16px; border-radius: 0 8px 8px 0; }}
  .table-wrap {{ overflow-x: auto; margin: 16px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ border: 1px solid var(--border); padding: 8px 10px; text-align: left; }}
  th {{ background: var(--card); }}
  .math-block {{ overflow-x: auto; padding: 10px 0; text-align: center; }}
  .svg-figure {{ margin: 22px 0; text-align: center; padding: 8px; background: #f8fafc; border-radius: 12px; border: 1px solid var(--border); }}
  .svg-figure svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  .svg-figure figcaption {{ font-size: 12.5px; color: #475569; margin-top: 6px; }}
  @media screen and (max-width: 760px) {{
    body {{ display: block; }}
    aside {{ position: static; width: 100%; min-width: 0; height: auto; max-height: 40vh; }}
    main {{ padding: 16px; overflow-wrap: anywhere; }}
  }}
  @media print {{
    aside, .copy-btn {{ display: none; }}
    section.doc {{ display: block !important; page-break-after: always; }}
    main {{ max-width: none; padding: 0; }}
  }}
</style>
</head>
<body>
<aside>
  <div class="brand">mini-explicit</div>
  <div class="nav-tabs">
    <button id="btn-theory" class="active" onclick="showDoc('theory')">이론 매뉴얼</button>
    <button id="btn-arch" onclick="showDoc('arch')">아키텍처</button>
    <button id="btn-verification" onclick="showDoc('verification')">검증</button>
    <button onclick="toggleTheme()" title="테마 전환">◐</button>
  </div>
  <input class="toc-search" type="search" placeholder="목차 검색..." oninput="filterToc(this.value)">
  <nav data-doc="theory">
    <h2>Theory Manual</h2>
    {_render_toc(theory_toc, "theory")}
  </nav>
  <nav data-doc="arch" hidden>
    <h2>Architecture Manual</h2>
    {_render_toc(arch_toc, "arch")}
  </nav>
  <nav data-doc="verification" hidden>
    <h2>Verification Manual</h2>
    {_render_toc(verification_toc, "verification")}
  </nav>
</aside>
<main>
  <section id="doc-theory" class="doc active">{theory_html}</section>
  <section id="doc-arch" class="doc">{arch_html}</section>
  <section id="doc-verification" class="doc">{verification_html}</section>
</main>
<script>
  function renderAllMath() {{
    if (typeof renderMathInElement === 'function') {{
      renderMathInElement(document.body, {{
        delimiters: [
          {{ left: '$$', right: '$$', display: true }},
          {{ left: '$', right: '$', display: false }}
        ],
        throwOnError: false
      }});
    }}
  }}
  function showDoc(id) {{
    document.querySelectorAll('section.doc').forEach(s => s.classList.remove('active'));
    document.querySelectorAll('.nav-tabs button').forEach(b => b.classList.remove('active'));
    document.getElementById('doc-' + id).classList.add('active');
    document.getElementById('btn-' + id).classList.add('active');
    document.querySelector('.toc-search').value = '';
    filterToc('');
    document.querySelector('aside').scrollTop = 0;
    renderAllMath();
    window.scrollTo(0, 0);
  }}
  function jumpTo(docId, targetId) {{
    showDoc(docId);
    const el = document.getElementById(targetId);
    if (el) el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  }}
  function filterToc(q) {{
    const needle = (q || '').trim().toLowerCase();
    document.querySelectorAll('aside a').forEach(a => {{
      const match = !needle || a.textContent.toLowerCase().includes(needle);
      a.classList.toggle('hidden', !match);
    }});
    document.querySelectorAll('aside nav').forEach(nav => {{
      nav.hidden = needle ? !nav.querySelector('a:not(.hidden)')
                          : !document.getElementById('doc-' + nav.dataset.doc).classList.contains('active');
    }});
  }}
  function toggleTheme() {{
    const cur = document.documentElement.getAttribute('data-theme');
    document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
  }}
  function copyCode(btn) {{
    const code = btn.parentElement.querySelector('code');
    if (!code) return;
    navigator.clipboard.writeText(code.innerText).then(() => {{
      const old = btn.textContent;
      btn.textContent = '복사됨';
      setTimeout(() => btn.textContent = old, 1200);
    }});
  }}
</script>
</body>
</html>
"""
    out = output_path or (DOCS_DIR / "manual.html")
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    dest = build_manual()
    print(f"Generated {dest} ({dest.stat().st_size:,} bytes)")
