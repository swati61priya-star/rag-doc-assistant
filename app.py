"""
app.py
Streamlit UI for the RAG Document Assistant.

Retrieval/reliability logic is unchanged from the last working version - this
revision is a visual redesign only:
  - Pastel color system (periwinkle / mint / coral / sunny yellow) on a soft
    lavender-white background, replacing the earlier plain dark theme.
  - Sora (display) + Inter (body) typefaces for a friendlier, less generic
    default-Streamlit look.
  - Signature element: a gradient "match meter" bar instead of a plain %
    badge - the visual focal point of each answer.
  - Each source document gets a consistent pastel color tag (hashed from its
    filename) so multi-document answers are easy to scan at a glance.
"""

import os
import streamlit as st

from src.retrieve import retrieve_baseline
from src.rerank import retrieve_reranked
from src.config import CONFIDENCE_THRESHOLD, DEFAULT_CANDIDATE_POOL, DEFAULT_TOP_K

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="🪄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# DESIGN TOKENS
# ---------------------------------------------------------------------------
DOC_PALETTE = [
    ("#EDE9FE", "#7C6FF0"),  # periwinkle
    ("#D1FAE5", "#10B981"),  # mint
    ("#FFE4E0", "#FB7168"),  # coral
    ("#FEF3C7", "#D97706"),  # sunny yellow
]


def doc_color(doc_name: str):
    """Deterministically assigns each source document a consistent pastel
    (background, text) color pair, so the same doc always gets the same tag
    color across the whole session."""
    idx = sum(ord(c) for c in doc_name) % len(DOC_PALETTE)
    return DOC_PALETTE[idx]


# ---------------------------------------------------------------------------
# THEME / CSS
# ---------------------------------------------------------------------------
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@600;700;800&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
    :root {
        --bg: #F7F5FF;
        --bg-card: #FFFFFF;
        --bg-card-alt: #F1EEFB;
        --accent: #7C6FF0;
        --accent-soft: #EDE9FE;
        --mint: #10B981;
        --mint-soft: #D1FAE5;
        --coral: #FB7168;
        --coral-soft: #FFE4E0;
        --yellow: #D97706;
        --yellow-soft: #FEF3C7;
        --text-main: #2D2A3D;
        --text-dim: #7A7690;
        --border-soft: #E8E4F7;
    }

    .stApp { background-color: var(--bg); }
    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; color: var(--text-main); }
    #MainMenu, footer, header {visibility: hidden;}

    .main-title {
        font-family: 'Sora', sans-serif;
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #7C6FF0, #FB7168);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: var(--text-dim);
        font-size: 1.08rem;
        margin-bottom: 1.6rem;
    }

    .chat-user {
        background-color: var(--accent);
        border-radius: 18px 18px 4px 18px;
        padding: 0.9rem 1.3rem;
        margin: 0.7rem 0 0.7rem auto;
        max-width: 78%;
        color: #ffffff;
        font-weight: 500;
        box-shadow: 0 4px 14px rgba(124,111,240,0.25);
    }

    .chat-assistant {
        background-color: var(--bg-card);
        border-radius: 18px 18px 18px 4px;
        padding: 1.1rem 1.4rem;
        margin: 0.7rem auto 0.7rem 0;
        max-width: 88%;
        border: 1px solid var(--border-soft);
        box-shadow: 0 4px 18px rgba(124,111,240,0.08);
    }

    .chat-refused {
        background-color: var(--coral-soft);
        border: 1px solid rgba(251,113,104,0.25);
        border-radius: 18px 18px 18px 4px;
        padding: 1.1rem 1.4rem;
        margin: 0.7rem auto 0.7rem 0;
        max-width: 88%;
        color: #B5453E;
    }

    /* Signature element: the gradient match meter */
    .meter-label { font-size: 0.78rem; font-weight: 600; color: var(--text-dim); margin-bottom: 0.3rem; display: flex; justify-content: space-between; }
    .meter-track { background: var(--bg-card-alt); border-radius: 999px; height: 10px; width: 100%; overflow: hidden; margin-bottom: 0.9rem; }
    .meter-fill-high { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #10B981, #7C6FF0); transition: width 0.4s ease; }
    .meter-fill-low { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #FB7168, #FCA5A5); transition: width 0.4s ease; }

    .source-doc-tag {
        display: inline-block;
        border-radius: 8px;
        padding: 0.15rem 0.65rem;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.3rem;
    }

    section[data-testid="stSidebar"] {
        background-color: #FBFAFF;
        border-right: 1px solid var(--border-soft);
    }
    section[data-testid="stSidebar"] h3 { font-family: 'Sora', sans-serif; color: var(--text-main) !important; }
    section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] span {
        color: var(--text-main) !important;
    }

    /* Slider value + track labels */
    div[data-testid="stSlider"] label { color: var(--text-main) !important; }
    div[data-testid="stSlider"] div[data-baseweb="slider"] div { color: var(--text-main) !important; }

    /* st.info() box */
    div[data-testid="stAlert"] {
        background-color: var(--accent-soft) !important;
        color: var(--text-main) !important;
        border-radius: 14px !important;
    }
    div[data-testid="stAlert"] p { color: var(--text-main) !important; }

    /* Chat input text */
    .stChatInput textarea {
        color: var(--text-main) !important;
        background-color: var(--bg-card) !important;
    }
    div[data-baseweb="input"] { border-radius: 14px !important; }

    .stButton button {
        border-radius: 12px !important;
        border: 1px solid var(--border-soft) !important;
        background-color: var(--bg-card) !important;
        color: var(--text-main) !important;
        transition: all 0.2s ease;
    }
    .stButton button:hover {
        border-color: var(--accent) !important;
        color: var(--accent) !important;
        transform: translateY(-1px);
    }

    div[data-testid="stExpander"] {
        border-radius: 14px !important;
        border: 1px solid var(--border-soft) !important;
        background-color: var(--bg-card) !important;
    }
    div[data-testid="stExpander"] summary { color: var(--text-main) !important; }
</style>
""", unsafe_allow_html=True)


def render_match_meter(score: float, is_relevant: bool, max_scale: float = 0.5):
    """Renders the gradient match-score meter - the visual signature element
    of the UI. Score is scaled against max_scale (typical top-of-range
    similarity for this corpus) purely for a readable bar width; the exact
    numeric score is always shown alongside it too."""
    pct = min(100, max(2, (score / max_scale) * 100))
    fill_class = "meter-fill-high" if is_relevant else "meter-fill-low"
    label = "✨ Match score" if is_relevant else "🔎 Match score (below threshold)"
    st.markdown(f"""
        <div class="meter-label"><span>{label}</span><span>{score:.3f}</span></div>
        <div class="meter-track"><div class="{fill_class}" style="width:{pct}%;"></div></div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 💜 About")
    st.markdown(
        "A Retrieval-Augmented Generation assistant that answers questions "
        "grounded in a document corpus, comparing baseline embedding search "
        "against cross-encoder reranking."
    )

    st.markdown("---")
    st.markdown("### 🧩 Model & Retrieval Info")
    st.markdown("""
    - **Embeddings:** `all-MiniLM-L6-v2`
    - **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
    - **Generator:** Claude ✨ (optional, needs API key)
    """)

    st.markdown("---")
    st.markdown("### 🎛️ Settings")
    confidence_threshold = st.slider(
        "Similarity threshold",
        min_value=0.0, max_value=0.6,
        value=CONFIDENCE_THRESHOLD, step=0.01,
        help="Below this embedding similarity score, the app will say it couldn't find a relevant answer instead of guessing. Lower = more permissive, Higher = stricter."
    )
    top_k = st.slider("Results to show", min_value=1, max_value=10, value=DEFAULT_TOP_K)

    st.markdown("---")
    debug_mode = st.toggle("🔍 Debug mode", value=False, help="Show raw retrieval scores and the exact context sent to the model.")

    st.markdown("---")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
st.markdown('<div class="main-title">🪄 RAG Document Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Ask questions from your documents using retrieval augmented generation</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# CORE LOGIC (unchanged)
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


def answer_query(query: str, threshold: float, k: int):
    """
    Runs the full pipeline and applies the reliability gate.
    Relevance is decided using the baseline embedding similarity score (a
    plain cosine similarity bounded to [0, 1]). The reranker still runs and
    reorders the shortlist, but no longer decides yes/no - see src/config.py
    for why.
    """
    baseline_results = retrieve_baseline(query, top_k=k)
    reranked_results = retrieve_reranked(query, top_k=k, candidate_pool=DEFAULT_CANDIDATE_POOL)

    top_similarity = baseline_results[0]["score"] if baseline_results else 0.0
    is_relevant = top_similarity >= threshold

    result = {
        "query": query,
        "baseline_results": baseline_results,
        "reranked_results": reranked_results,
        "top_confidence": top_similarity,
        "is_relevant": is_relevant,
        "answer": None,
        "selected_context": None,
    }

    if not is_relevant:
        result["answer"] = "I couldn't find a relevant answer in the provided documents."
        return result

    selected_context = "\n\n".join(r["text"] for r in reranked_results)
    result["selected_context"] = selected_context

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        prompt = (
            "Answer the question using ONLY the context below. "
            "If the context doesn't fully answer it, say what's missing. "
            "Do not use outside knowledge.\n\n"
            f"Context:\n{selected_context}\n\nQuestion: {query}"
        )
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}]
        )
        result["answer"] = response.content[0].text
    else:
        result["answer"] = (
            "Relevant context was found (see sources below), but no ANTHROPIC_API_KEY "
            "is set, so a generated answer isn't available. Set the environment "
            "variable to enable full answer generation."
        )

    return result


# ---------------------------------------------------------------------------
# CHAT HISTORY RENDER
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-user">🙋 {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        result = msg["result"]

        if result["is_relevant"]:
            st.markdown('<div class="chat-assistant">', unsafe_allow_html=True)
            render_match_meter(result["top_confidence"], is_relevant=True)
            st.markdown(f'🪄 {result["answer"]}</div>', unsafe_allow_html=True)

            if result["reranked_results"]:
                with st.expander("📄 Sources used"):
                    for r in result["reranked_results"]:
                        bg, fg = doc_color(r["doc"])
                        st.markdown(
                            f'<span class="source-doc-tag" style="background:{bg};color:{fg};">📘 {r["doc"]}</span>',
                            unsafe_allow_html=True
                        )
                        st.caption(r["text"][:300] + ("..." if len(r["text"]) > 300 else ""))
                        st.markdown("---")
        else:
            st.markdown('<div class="chat-refused">', unsafe_allow_html=True)
            render_match_meter(result["top_confidence"], is_relevant=False)
            st.markdown(f'🙅 {result["answer"]}</div>', unsafe_allow_html=True)

        with st.expander("📊 Retrieval comparison (baseline vs reranked)"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**🔹 Baseline (embedding similarity)**")
                for r in result["baseline_results"][:5]:
                    bg, fg = doc_color(r["doc"])
                    st.markdown(f'<span class="source-doc-tag" style="background:{bg};color:{fg};">{r["doc"]}</span> score: **{r["score"]:.3f}**', unsafe_allow_html=True)
                    st.caption(r["text"][:150] + "...")
            with col2:
                st.markdown("**🔸 Reranked (cross-encoder)**")
                for r in result["reranked_results"][:5]:
                    bg, fg = doc_color(r["doc"])
                    st.markdown(f'<span class="source-doc-tag" style="background:{bg};color:{fg};">{r["doc"]}</span> rerank score: **{r["rerank_score"]:.3f}**', unsafe_allow_html=True)
                    st.caption(r["text"][:150] + "...")

        if debug_mode:
            with st.expander("🔍 Debug info"):
                st.markdown("**Selected context sent to model:**")
                st.code(result["selected_context"] or "(none - below similarity threshold)")
                st.markdown("**All reranked candidates (raw scores):**")
                st.caption("margin_confidence = how much this chunk's rerank score stands out vs the rest of its candidate pool (diagnostic only, not used for the gate)")
                for r in result["reranked_results"]:
                    st.text(f"id={r['id']} | doc={r['doc']} | base_score={r['score']:.4f} | rerank_score={r['rerank_score']:.4f} | margin_confidence={r['confidence']:.4f}")

# ---------------------------------------------------------------------------
# INPUT
# ---------------------------------------------------------------------------
query = st.chat_input("Ask a question about your documents...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.spinner("✨ Retrieving and reranking..."):
        result = answer_query(query, threshold=confidence_threshold, k=top_k)
    st.session_state.messages.append({"role": "assistant", "result": result})
    st.rerun()

if not st.session_state.messages:
    st.info("💡 Try: *'How does a leader get elected in a distributed system?'* or an off-topic question like *'What is photosynthesis?'* to see the match meter in action.")
