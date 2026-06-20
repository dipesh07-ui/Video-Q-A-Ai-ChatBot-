from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import io, tempfile, os
import html as html_lib
import re

from utils.audio_processor import process_input as process_audio
from core.transcriber import transcribe_all
from core.rag_engine import build_rag_chain, ask_question
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_key_questions


def safe_html(text: str) -> str:
    """Escape HTML special chars so model output can't break the page layout,
    then convert basic markdown to safe HTML."""
    text = str(text).strip()
    # Strip any stray HTML tags first (prevent double-encoding)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)   # **bold**
    text = text.replace("\n", "<br>")
    return text


def markdown_to_html(text: str) -> str:
    """Convert LLM markdown output (###, -, **, newlines) to clean HTML
    for the summary block. No raw markdown leaks through."""
    text = str(text).strip()
    # Strip stray HTML tags from model output
    text = re.sub(r"<[^>]+>", "", text)

    lines = text.splitlines()
    html_parts = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # ### Heading → bold label
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            content = html_lib.escape(m.group(1).strip())
            content = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", content)
            html_parts.append(f'<p style="margin:0 0 6px 0;"><b>{content}</b></p>')
            continue

        # - bullet / • bullet
        m = re.match(r"^[-•]\s+(.*)", line)
        if m:
            content = html_lib.escape(m.group(1).strip())
            content = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", content)
            html_parts.append(
                f'<p style="margin:0 0 4px 0; padding-left:12px;">'
                f'<span style="color:var(--ink-mute);margin-right:6px;">–</span>{content}</p>'
            )
            continue

        # Plain line
        content = html_lib.escape(line)
        content = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", content)
        html_parts.append(f'<p style="margin:0 0 6px 0;">{content}</p>')

    return "\n".join(html_parts)


# Headings that signal cross-section bleed
_SECTION_HEADERS = (
    "key points discussed", "key points", "key point", "action items",
    "action item", "next steps", "next step", "additional notes",
    "additional note", "decisions", "decision", "open questions",
    "open question", "key questions", "key question", "meeting summary",
    "final meeting summary", "summary", "topics discussed",
)

_PREAMBLE_PREFIXES = (
    "here's", "here is", "below is", "this is",
    "final meeting summary", "based on the provided",
)

# Regex to strip stray HTML tags from extractor output
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _norm_header(line: str) -> str:
    return line.strip().lower().lstrip("#").lstrip("-").strip().rstrip(":").strip()


def _is_other_section_header(line: str) -> bool:
    return _norm_header(line) in _SECTION_HEADERS


def clean_bullets(raw) -> list[str]:
    """Turn extractor output (list OR messy prose) into clean card strings."""
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw if str(x).strip()]
        return items if items else ["No items identified."]

    text = str(raw).strip()
    # Strip stray HTML tags before processing
    text = _HTML_TAG_RE.sub("", text)

    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l]

    groups: list[str] = []
    current: list[str] = []

    def flush():
        if current:
            joined = " ".join(current).strip()
            if joined:
                groups.append(joined)
        current.clear()

    for line in lines:
        stripped_md = re.sub(r"^#{1,6}\s*", "", line)
        stripped_md = re.sub(r"^[-•]\s*", "", stripped_md)
        stripped_md = stripped_md.strip()

        if not stripped_md:
            continue

        # Drop preamble lines like "Here's the final summary..." or
        # "Final Meeting Summary Action Items: None..."
        norm = stripped_md.lower()
        if any(norm.startswith(p) for p in _PREAMBLE_PREFIXES):
            # But keep the trailing content after a colon if meaningful
            if ":" in stripped_md:
                after_colon = stripped_md.split(":", 1)[1].strip()
                if after_colon and not _is_other_section_header(after_colon):
                    current.append(after_colon)
            flush()
            continue

        if _is_other_section_header(stripped_md):
            flush()
            continue

        is_bold_header = bool(re.match(r"^\*\*.+\*\*:?\s*$", stripped_md))
        if is_bold_header:
            flush()
            current.append(stripped_md)
        else:
            current.append(stripped_md)

    flush()

    if not groups:
        groups = ["No items identified."]
    return groups


def render_items(raw, css_class="item-card"):
    """Render extractor output as separate clean item cards."""
    items = clean_bullets(raw)
    return "".join(
        f'<div class="{css_class}">{safe_html(i)}</div>'
        for i in items
    )


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Minutes", page_icon="📝", layout="wide")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --paper:    #fafaf7;
    --paper2:   #f3f1ea;
    --ink:      #1c1c1e;
    --ink-dim:  #6b6a66;
    --ink-mute: #a8a6a0;
    --line:     #e3e0d6;
    --blue:     #2563eb;
    --blue-lt:  #dbe7fe;
    --green:    #059669;
    --green-lt: #d6f0e4;
    --amber:    #d97706;
    --amber-lt: #fbecd2;
    --red:      #dc2626;
    --red-lt:   #fde2e1;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: var(--paper) !important;
    color: var(--ink) !important;
}
.stApp { background: var(--paper) !important; }
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 2.5rem 3rem 4rem !important;
    max-width: 1080px !important;
}

/* ── Masthead ── */
.masthead {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    border-bottom: 2px solid var(--ink);
    padding-bottom: 14px;
    margin-bottom: 30px;
}
.masthead-title {
    font-family: 'Source Serif 4', serif;
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.01em;
}
.masthead-meta {
    font-size: 0.7rem;
    color: var(--ink-mute);
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

/* ── Source input card ── */
.input-card {
    background: var(--paper2);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 22px 24px;
    margin-bottom: 24px;
}
.input-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--ink-dim);
    margin-bottom: 10px;
}

div[data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--line) !important;
    gap: 4px !important;
}
div[data-baseweb="tab-list"] button {
    background: transparent !important;
    opacity: 1 !important;
}
div[data-baseweb="tab-list"] button * {
    color: var(--ink-dim) !important;
    opacity: 1 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}
div[data-baseweb="tab-list"] button:hover * { color: var(--ink) !important; }
div[data-baseweb="tab-list"] button[aria-selected="true"] * {
    color: var(--blue) !important;
    font-weight: 600 !important;
}
div[data-baseweb="tab-highlight"] { background-color: var(--blue) !important; }
div[data-baseweb="tab-border"] { background-color: var(--line) !important; }

input[type="text"], textarea {
    font-family: 'Inter', sans-serif !important;
    background: var(--paper) !important;
    border: 1px solid var(--line) !important;
    border-radius: 5px !important;
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    caret-color: var(--blue) !important;
    font-size: 0.9rem !important;
}
input[type="text"]:focus, textarea:focus {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px var(--blue-lt) !important;
}
input::placeholder, textarea::placeholder { color: var(--ink-mute) !important; }

[data-testid="stTextInput"] input,
[data-testid="stTextInputRootElement"] input,
div[data-baseweb="input"] input {
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    caret-color: var(--blue) !important;
    background: var(--paper) !important;
}

[data-testid="stFileUploader"] {
    background: var(--paper) !important;
    border: 1.5px dashed var(--line) !important;
    border-radius: 5px !important;
}
[data-testid="stFileUploader"] * { color: var(--ink-dim) !important; }

/* ── Run button ── */
.stButton > button {
    background: var(--blue) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 5px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    padding: 9px 26px !important;
    transition: background 0.15s !important;
    box-shadow: none !important;
}
.stButton > button:hover { background: #1d4fd1 !important; }
.stButton > button:disabled { background: var(--ink-mute) !important; color: #fff !important; }
.stButton > button p { color: inherit !important; }

.stDownloadButton > button {
    background: var(--paper) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line) !important;
    border-radius: 5px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    padding: 7px 16px !important;
    box-shadow: none !important;
}
.stDownloadButton > button:hover { border-color: var(--ink) !important; }

/* ── Timeline rail layout ── */
.rail-section {
    display: flex;
    gap: 18px;
    margin-bottom: 4px;
    max-width: 100%;
    overflow: hidden;
}
.rail-marker {
    width: 22px;
    flex-shrink: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
}
.rail-dot {
    width: 12px; height: 12px;
    border-radius: 50%;
    border: 2.5px solid var(--ink);
    background: var(--paper);
    flex-shrink: 0;
    margin-top: 4px;
}
.rail-dot.filled { background: var(--ink); }
.rail-line {
    width: 2px;
    flex: 1;
    background: var(--line);
    margin-top: 4px;
}
.rail-content {
    flex: 1;
    padding-bottom: 28px;
    min-width: 0;
    max-width: 100%;
    overflow-wrap: break-word;
}
.rail-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--ink-dim);
    margin-bottom: 8px;
}

/* ── Title block ── */
.doc-title {
    font-family: 'Source Serif 4', serif;
    font-size: 1.9rem;
    font-weight: 700;
    line-height: 1.2;
    color: var(--ink);
    word-wrap: break-word;
    overflow-wrap: break-word;
    max-width: 100%;
}

/* ── Summary text ── */
.doc-summary {
    font-family: 'Source Serif 4', serif;
    font-size: 1.05rem;
    line-height: 1.8;
    color: var(--ink);
    word-wrap: break-word;
    overflow-wrap: break-word;
    max-width: 100%;
}

/* ── List cards ── */
.item-card {
    background: var(--paper2);
    border-left: 3px solid var(--blue);
    border-radius: 4px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 0.9rem;
    line-height: 1.6;
    color: var(--ink);
    word-break: break-word;
    overflow-wrap: anywhere;
    white-space: normal;
    width: 100%;
    max-width: 100%;
    box-sizing: border-box;
    overflow: hidden;
}
.item-card.decision { border-left-color: var(--green); }
.item-card.question { border-left-color: var(--amber); }

/* ── Chat ── */
.chat-msg { margin-bottom: 14px; }
.chat-label {
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-mute);
    margin-bottom: 4px;
}
.chat-bubble {
    background: var(--paper2);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 10px 14px;
    font-size: 0.88rem;
    line-height: 1.6;
    color: var(--ink);
}
.chat-bubble.user { background: var(--blue-lt); border-color: #b9cefb; }

.stChatInput textarea {
    background: var(--paper) !important;
    border: 1px solid var(--line) !important;
    border-radius: 6px !important;
    color: var(--ink) !important;
    caret-color: var(--blue) !important;
    -webkit-text-fill-color: var(--ink) !important;
}
.stChatInput textarea::placeholder { color: var(--ink-mute) !important; }
.stChatInput textarea:focus {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px var(--blue-lt) !important;
}
.stChatInput button { background: var(--blue) !important; }
.stChatInput button svg { fill: #ffffff !important; }
[data-testid="stChatInput"] { background: var(--paper) !important; }
[data-testid="stChatInputTextArea"] {
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    caret-color: var(--blue) !important;
}

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 70px 20px;
    color: var(--ink-mute);
}
.empty-state .e-icon { font-size: 2.4rem; margin-bottom: 14px; }
.empty-state h3 {
    font-family: 'Source Serif 4', serif;
    font-size: 1.1rem;
    color: var(--ink);
    margin-bottom: 6px;
}
.empty-state p { font-size: 0.85rem; }

/* ── st.status widget ── */
[data-testid="stStatusWidget"],
[data-testid="stStatusWidget"] > div,
[data-testid="stStatusWidget"] details,
[data-testid="stStatusWidget"] summary {
    background: var(--paper2) !important;
    color: var(--ink) !important;
}
[data-testid="stStatusWidget"] * {
    color: var(--ink) !important;
    background: transparent !important;
}
[data-testid="stStatusWidget"] svg { color: var(--blue) !important; fill: var(--blue) !important; }
[data-testid="stStatusWidget"] {
    border: 1px solid var(--line) !important;
    border-radius: 6px !important;
}

[data-testid="stExpander"],
[data-testid="stExpander"] > div,
[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {
    background: var(--paper2) !important;
    color: var(--ink) !important;
}
[data-testid="stExpander"] * {
    color: var(--ink) !important;
    background: transparent !important;
}
[data-testid="stExpander"] {
    border: 1px solid var(--line) !important;
    border-radius: 6px !important;
}
details summary p { color: var(--ink) !important; }
details summary span { color: var(--ink) !important; }

/* ── Alerts ── */
[data-testid="stAlert"] { border-radius: 5px !important; }
[data-testid="stAlert"] * { color: var(--ink) !important; }
[data-testid="stAlert"] a { color: var(--blue) !important; text-decoration: underline !important; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: var(--blue) !important; }

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--paper); }
::-webkit-scrollbar-thumb { background: var(--line); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Pipeline ──────────────────────────────────────────────────────────────────
def run_pipeline(source: str, status) -> dict:
    status.update(label="Loading Whisper model… this may take a moment", state="running")
    audio_chunks = process_audio(source)

    status.update(label=f"Transcribing audio ({len(audio_chunks)} chunk(s))…", state="running")
    full_transcript = transcribe_all(audio_chunks)

    status.update(label="Summarizing meeting…", state="running")
    summary_stream = summarize(full_transcript)
    summary = ""
    for chunk in summary_stream:
        summary += chunk

    status.update(label="Generating title…", state="running")
    title = generate_title(full_transcript)

    status.update(label="Extracting key questions…", state="running")
    key_questions = extract_key_questions(full_transcript)

    status.update(label="Extracting decisions…", state="running")
    decisions = extract_decisions(full_transcript)

    status.update(label="Extracting action items…", state="running")
    action_items = extract_action_items(full_transcript)

    status.update(label="Building RAG index for chat…", state="running")
    rag_chain = build_rag_chain(full_transcript)

    status.update(label="Done!", state="complete")

    return {
        "title": title,
        "summary": summary,
        "action_items": action_items,
        "decisions": decisions,
        "key_questions": key_questions,
        "rag_chain": rag_chain,
        "transcript": full_transcript,
    }


# ── Export helpers ─────────────────────────────────────────────────────────────
def build_text_export(r: dict) -> str:
    lines = [
        f"MEETING MINUTES — {r['title']}",
        "=" * 60,
        "\nSUMMARY\n" + "-" * 20,
        r["summary"],
        "\nDECISIONS\n" + "-" * 20,
    ]
    lines += [f"- {i}" for i in clean_bullets(r["decisions"])]
    lines.append("\nACTION ITEMS\n" + "-" * 20)
    lines += [f"- {i}" for i in clean_bullets(r["action_items"])]
    lines.append("\nOPEN QUESTIONS\n" + "-" * 20)
    lines += [f"- {i}" for i in clean_bullets(r["key_questions"])]
    return re.sub(r"\*\*(.+?)\*\*", r"\1", "\n".join(str(l) for l in lines))


def build_pdf_export(r: dict) -> bytes:
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, r["title"])
    pdf.ln(2)

    def section(title, content):
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 8, title)
        pdf.set_font("Helvetica", "", 10)
        for c in clean_bullets(content):
            c = re.sub(r"\*\*(.+?)\*\*", r"\1", c)
            pdf.multi_cell(0, 6, f"- {c}")
        pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(0, 8, "Summary")
    pdf.set_font("Helvetica", "", 10)
    # Strip markdown for PDF plain text
    plain_summary = re.sub(r"#{1,6}\s*", "", r["summary"])
    plain_summary = re.sub(r"\*\*(.+?)\*\*", r"\1", plain_summary)
    plain_summary = re.sub(r"<[^>]+>", "", plain_summary)
    pdf.multi_cell(0, 6, plain_summary.strip())
    pdf.ln(3)

    section("Decisions", r["decisions"])
    section("Action Items", r["action_items"])
    section("Open Questions", r["key_questions"])

    return bytes(pdf.output(dest="S"))


# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {
    "results": None,
    "chat_history": [],
    "processing": False,
    "pending_source": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Masthead ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="masthead">
    <div class="masthead-title">📝 Minutes</div>
    <div class="masthead-meta">Local Whisper · Mistral · RAG</div>
</div>
""", unsafe_allow_html=True)

# ── Input section ─────────────────────────────────────────────────────────────
if st.session_state.results is None:
    st.markdown('<div class="input-label">Meeting Source</div>', unsafe_allow_html=True)

    tab_yt, tab_file = st.tabs(["YouTube URL", "Upload File"])
    source = None

    with tab_yt:
        yt_url = st.text_input(
            "yt", label_visibility="collapsed",
            placeholder="https://youtube.com/watch?v=…",
            disabled=st.session_state.processing,
        )
        if yt_url:
            source = yt_url

    with tab_file:
        uploaded = st.file_uploader(
            "file", label_visibility="collapsed",
            type=["mp3", "wav", "m4a", "mp4", "mov"],
            disabled=st.session_state.processing,
        )
        if uploaded:
            suffix = os.path.splitext(uploaded.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.read())
                source = tmp.name

    if source:
        st.session_state.pending_source = source

    run_clicked = st.button(
        "▶  Process Meeting",
        disabled=(not source) or st.session_state.processing,
        key="process_btn",
    )

    if run_clicked and source and not st.session_state.processing:
        st.session_state.processing = True
        st.rerun()

    if st.session_state.processing:
        with st.status("Starting pipeline…", expanded=True) as status:
            try:
                st.session_state.results = run_pipeline(st.session_state.pending_source, status)
            except Exception as e:
                status.update(label=f"Failed: {e}", state="error")
                st.session_state.processing = False
                st.error(f"Pipeline failed: {e}")
                st.stop()
        st.session_state.processing = False
        st.rerun()

    st.markdown("""
    <div class="empty-state">
        <div class="e-icon">📝</div>
        <h3>No meeting processed yet</h3>
        <p>Paste a YouTube URL or upload a recording to generate minutes.</p>
    </div>
    """, unsafe_allow_html=True)

# ── Results ───────────────────────────────────────────────────────────────────
else:
    r = st.session_state.results

    col_export1, col_export2, col_reset = st.columns([1, 1, 4])
    with col_export1:
        st.download_button("⬇ Export .txt", build_text_export(r),
                           file_name="minutes.txt", use_container_width=True)
    with col_export2:
        try:
            pdf_bytes = build_pdf_export(r)
            st.download_button("⬇ Export .pdf", pdf_bytes,
                               file_name="minutes.pdf", mime="application/pdf",
                               use_container_width=True)
        except Exception:
            st.button("PDF unavailable", disabled=True, use_container_width=True)
    with col_reset:
        if st.button("↺ New meeting"):
            st.session_state.results = None
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Timeline rail ─────────────────────────────────────────────────────────
    # Summary uses markdown_to_html so ### headings and - bullets render cleanly
    sections = [
        ("TITLE",         f'<div class="doc-title">{safe_html(r["title"])}</div>'),
        ("SUMMARY",       f'<div class="doc-summary">{markdown_to_html(r["summary"])}</div>'),
        ("DECISIONS",     render_items(r["decisions"],     "item-card decision")),
        ("ACTION ITEMS",  render_items(r["action_items"],  "item-card")),
        ("OPEN QUESTIONS",render_items(r["key_questions"], "item-card question")),
    ]

    for i, (label, content) in enumerate(sections):
        is_last = i == len(sections) - 1
        st.markdown(f"""
        <div class="rail-section">
            <div class="rail-marker">
                <div class="rail-dot filled"></div>
                {'<div class="rail-line"></div>' if not is_last else ''}
            </div>
            <div class="rail-content">
                <div class="rail-label">{label}</div>
                {content}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Chat (RAG) ────────────────────────────────────────────────────────────
    st.markdown("<hr style='border-color:var(--line);margin:30px 0'>", unsafe_allow_html=True)
    st.markdown('<div class="input-label">Ask About This Meeting</div>', unsafe_allow_html=True)

    for msg in st.session_state.chat_history:
        role = "you" if msg["role"] == "user" else "assistant"
        cls = "user" if msg["role"] == "user" else ""
        st.markdown(f"""
        <div class="chat-msg">
            <div class="chat-label">{role}</div>
            <div class="chat-bubble {cls}">{safe_html(msg["content"])}</div>
        </div>
        """, unsafe_allow_html=True)

    question = st.chat_input("Ask anything about this meeting…")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.spinner("Thinking…"):
            answer = ask_question(r["rag_chain"], question)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()