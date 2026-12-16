00import streamlit as st
import pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="TalentLens · Resume review",
    page_icon="✳️",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Bodoni+Moda:wght@500;600;700&display=swap');

:root {
    --ink: #17324d;
    --muted: #64748b;
    --green: #2563eb;
    --line: #dbeafe;
}

.stApp {
    background: linear-gradient(125deg, #d8ccff 0%, #f7d2e8 48%, #ffe0bd 100%);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1180px;
    padding-top: 2rem;
    animation: page-enter .7s cubic-bezier(.2, .7, .2, 1) both;
}

@keyframes page-enter {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes float {
    from { transform: translateY(-5px) rotate(-8deg); }
    to { transform: translateY(12px) rotate(8deg); }
}

h1, h2, h3 {
    font-family: 'Bodoni Moda', Georgia, serif !important;
    color: var(--ink) !important;
    letter-spacing: -.035em;
}

.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    color: #1d4ed8;
    font-weight: 700;
    letter-spacing: .08em;
    margin-bottom: 29px;
}

.brand-icon {
    display: grid;
    place-items: center;
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: #2563eb;
    color: white;
    font-size: 19px;
    box-shadow: 0 5px 12px #2563eb35;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 38px 42px 35px;
    margin: 0 0 28px;
    border: 1px solid #bfdbfe;
    border-radius: 5px;
    background: linear-gradient(115deg, #fffdfb 0%, #fff7f8 55%, #f5f0ff 100%);
    box-shadow: 0 18px 45px #1d4ed814;
    color: var(--ink);
}

.hero::after {
    content: "✳";
    position: absolute;
    right: 8%;
    top: 8%;
    color: #3b82f624;
    font-size: 230px;
    line-height: 1;
    animation: float 8s ease-in-out infinite alternate;
}

.eyebrow {
    margin-bottom: 12px;
    color: #2563eb;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .13em;
    text-transform: uppercase;
}

.hero .eyebrow {
    position: relative;
    z-index: 1;
}

.hero h1 {
    position: relative;
    z-index: 1;
    max-width: 780px;
    margin: 0 0 17px;
    color: #000000 !important;
    font-family: 'Bodoni Moda', Georgia, serif !important;
    font-size: clamp(3.2rem, 6.2vw, 5.8rem);
    line-height: 1.02;
}

.hero p {
    position: relative;
    z-index: 1;
    max-width: 650px;
    color: #64748b;
    font-size: 17px;
    line-height: 1.7;
}

.note {
    position: relative;
    z-index: 1;
    display: inline-flex;
    align-items: center;
    gap: 9px;
    margin-top: 22px;
    padding: 10px 14px;
    border: 1px solid #bfdbfe;
    border-radius: 99px;
    background: #dbeafe;
    color: #1e40af;
    font-size: 13px;
}

.section-card {
    margin: 18px 0 10px;
    padding: 25px 27px;
    border: 1px solid #e8ddff;
    border-radius: 5px;
    background: linear-gradient(145deg, rgba(255,255,255,.99), rgba(250,245,255,.97));
    box-shadow: 0 12px 30px #1e3a8a0d, inset 0 1px 0 white;
    transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
}

.section-card:hover {
    transform: translateY(-2px);
    border-color: #93c5fd;
    box-shadow: 0 18px 38px #1e3a8a16;
}

.step {
    margin-bottom: 6px;
    color: #3b82f6;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .12em;
    text-transform: uppercase;
}

.card-title {
    margin-bottom: 5px;
    color: #17324d;
    font: 600 22px 'Bodoni Moda', Georgia, serif;
}

.card-help {
    margin-bottom: 18px;
    color: #64748b;
    font-size: 13px;
}

label {
    color: #1e3a8a !important;
    font-weight: 600 !important;
}

[data-testid="stTextArea"] textarea {
    min-height: 145px;
    border: 1px solid #bfdbfe !important;
    border-radius: 5px !important;
    background: #ffffff !important;
    color: #17324d !important;
    transition: border-color .2s ease, box-shadow .2s ease;
}

[data-testid="stTextArea"] textarea::placeholder {
    color: #94a3b8 !important;
    opacity: 1 !important;
}

[data-testid="stTextArea"] textarea:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 4px #3b82f620 !important;
}

[data-testid="stFileUploader"] section {
    border: 1px dashed #93c5fd !important;
    border-radius: 6px !important;
    background: linear-gradient(135deg, #ffffff, #eff6ff) !important;
    transition: background .2s ease, border-color .2s ease;
}

[data-testid="stFileUploader"] section:hover {
    border-color: #2563eb !important;
    background: #dbeafe !important;
}

[data-testid="stSlider"] [role="slider"] {
    background: #2563eb !important;
}

.stButton button[kind="primary"] {
    padding: .72rem 1.35rem !important;
    border: 0 !important;
    border-radius: 4px !important;
    background: linear-gradient(135deg, #3b82f6, #1d4ed8) !important;
    box-shadow: 0 7px 17px #1d4ed825, inset 0 1px 0 #ffffff30;
    color: white !important;
    font-weight: 700 !important;
    transition: transform .2s ease, box-shadow .2s ease, filter .2s ease;
}

.stButton button[kind="primary"]:hover {
    transform: translateY(-2px);
    filter: brightness(1.07);
    box-shadow: 0 11px 22px #1d4ed845;
}

.stButton button[kind="primary"]:active {
    transform: translateY(0) scale(.99);
}

.metric-box {
    padding: 16px 18px;
    border: 1px solid var(--line);
    border-radius: 5px;
    background: #ffffff;
}

.metric-label {
    color: #64748b;
    font-size: 12px;
}

.metric-value {
    margin-top: 4px;
    color: #1e40af;
    font: 800 25px 'Bodoni Moda', Georgia, serif;
}

.footer-note {
    margin-top: 20px;
    padding: 14px 16px;
    border-radius: 4px;
    background: #dbeafe;
    color: #475569;
    font-size: 13px;
    line-height: 1.6;
}

@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] {
        padding: 1.2rem 1rem;
    }

    .section-card {
        padding: 20px 17px;
    }

    .hero {
        padding: 30px 22px;
        border-radius: 5px;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        scroll-behavior: auto !important;
        transition-duration: .01ms !important;
    }
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="brand">'
    '<span class="brand-icon">✳</span> TALENTLENS '
    '<span style="color:#93c5fd;font-weight:500">/ RESUME REVIEW</span>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">A clearer first look</div>
        <h1>Find the right fit,<br>with more clarity.</h1>
        <p>Compare resumes against the role requirements in one focused workspace.
        Every score is a starting point for thoughtful human review.</p>
        <div class="note">✦ &nbsp;Designed to support fair, human-led decisions</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-card">'
    '<div class="step">01 — Role details</div>'
    '<div class="card-title">What are you looking for?</div>'
    '<div class="card-help">Add the skills, experience, and qualifications that matter for this role.</div>',
    unsafe_allow_html=True,
)

job_description = st.text_area(
    "Job description",
    height=150,
    placeholder="Example: We’re looking for a Python developer with SQL experience, strong communication skills, and a background in building data pipelines...",
    label_visibility="collapsed",
)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-card">'
    '<div class="step">02 — Candidate resumes</div>'
    '<div class="card-title">Bring your shortlist together</div>'
    '<div class="card-help">Upload one or more PDF resumes to compare them with the role.</div>',
    unsafe_allow_html=True,
)

uploaded_files = st.file_uploader(
    "PDF resumes",
    type=["pdf"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

if uploaded_files:
    st.caption(
        f"{len(uploaded_files)} resume"
        f"{'s' if len(uploaded_files) != 1 else ''} ready to review"
    )

st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-card">'
    '<div class="step">03 — Review settings</div>'
    '<div class="card-title">Set your match threshold</div>'
    '<div class="card-help">Choose a minimum similarity score for the matching list.</div>',
    unsafe_allow_html=True,
)

min_score = st.slider(
    "Minimum similarity score (%)",
    min_value=0,
    max_value=100,
    value=5,
)
st.markdown("</div>", unsafe_allow_html=True)


def extract_pdf_text(pdf_file):
    """Extract selectable text from each page of a PDF."""
    reader = PdfReader(pdf_file)
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def similarity_score(job_text, resume_text):
    """Calculate TF-IDF cosine similarity as a percentage."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform([job_text, resume_text])
    score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
    return round(float(score) * 100, 2)


if st.button("✦  Analyze resumes", type="primary"):
    if not job_description.strip():
        st.error("Please add a job description before analyzing.")
    elif not uploaded_files:
        st.error("Please upload at least one PDF resume.")
    else:
        results = []
        progress = st.progress(0, text="Reading resumes...")

        for index, pdf_file in enumerate(uploaded_files):
            try:
                resume_text = extract_pdf_text(pdf_file)

                if not resume_text:
                    results.append({
                        "Resume": pdf_file.name,
                        "Similarity score (%)": None,
                        "Status": "No text found; OCR may be needed",
                    })
                else:
                    score = similarity_score(job_description, resume_text)
                    results.append({
                        "Resume": pdf_file.name,
                        "Similarity score (%)": score,
                        "Status": "Ready for human review",
                    })
            except Exception:
                results.append({
                    "Resume": pdf_file.name,
                    "Similarity score (%)": None,
                    "Status": "Could not read PDF",
                })

            progress.progress(
                (index + 1) / len(uploaded_files),
                text=f"Reviewed {index + 1} of {len(uploaded_files)} resumes",
            )

        df = pd.DataFrame(results).sort_values(
            by="Similarity score (%)",
            ascending=False,
            na_position="last",
        )

        matching_resumes = df[
            df["Similarity score (%)"].notna()
            & (df["Similarity score (%)"] >= min_score)
        ]

        st.markdown("### Your review snapshot")
        col1, col2, col3 = st.columns(3)

        metrics = [
            (col1, "Resumes reviewed", len(df)),
            (col2, "Above threshold", len(matching_resumes)),
            (col3, "Review threshold", f"{min_score}%"),
        ]

        for column, label, value in metrics:
            column.markdown(
                f'<div class="metric-box">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown(f"### Stronger matches ({len(matching_resumes)})")

        if matching_resumes.empty:
            st.info(
                f"No resumes scored {min_score}% or higher. "
                "You can lower the threshold to see more results."
            )
        else:
            st.dataframe(
                matching_resumes,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Download matching resumes as CSV",
                data=matching_resumes.to_csv(index=False).encode("utf-8"),
                file_name="matching_resumes.csv",
                mime="text/csv",
            )

        with st.expander("View all analyzed resumes"):
            st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown(
            '<div class="footer-note">'
            'Similarity scores are an initial review aid, not a hiring decision. '
            'Review the original resumes and assess candidates consistently.'
            '</div>',
            unsafe_allow_html=True,
        )