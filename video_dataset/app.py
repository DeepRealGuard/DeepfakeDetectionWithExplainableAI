import streamlit as st
import tempfile
import os

from video_detector import analyze_video


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DeepRealGuard | AI Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

header[data-testid="stHeader"] {
    background: #0b1120;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

#MainMenu, footer {
    visibility: hidden;
}

.hero {
    background: linear-gradient(120deg, #172554, #172033 65%, #111827);
    border: 1px solid #263858;
    border-radius: 18px;
    padding: 30px;
    margin-bottom: 28px;
}

.hero-title {
    font-size: 34px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.hero-subtitle {
    color: #a5b4cc;
    font-size: 15px;
}

.hero-tag {
    display: inline-block;
    background: #1e3a5f;
    color: #93c5fd;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 12px;
    margin-top: 15px;
}

.section-title {
    color: #f8fafc;
    font-size: 21px;
    font-weight: 700;
    margin-top: 28px;
    margin-bottom: 6px;
}

.section-subtitle {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 18px;
}

.flow-container {
    display: flex;
    align-items: center;
    gap: 9px;
    overflow-x: auto;
    padding: 18px 8px 24px 8px;
    background: #111c30;
    border: 1px solid #26364f;
    border-radius: 16px;
}

.flow-card {
    min-width: 145px;
    max-width: 145px;
    min-height: 112px;
    background: #17243a;
    border: 1px solid #334765;
    border-radius: 12px;
    padding: 14px 10px;
    text-align: center;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.flow-number {
    color: #60a5fa;
    font-size: 12px;
    font-weight: 800;
    margin-bottom: 8px;
}

.flow-name {
    color: #f1f5f9;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 5px;
}

.flow-description {
    color: #94a3b8;
    font-size: 11px;
}

.flow-arrow {
    color: #60a5fa;
    font-size: 22px;
    font-weight: bold;
}

.panel {
    background: #111c30;
    border: 1px solid #26364f;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 18px;
}

.metric-card {
    background: #14223a;
    border: 1px solid #2b405f;
    border-radius: 13px;
    padding: 18px;
    text-align: center;
}

.metric-label {
    color: #94a3b8;
    font-size: 12px;
    margin-bottom: 8px;
}

.metric-value {
    color: #f8fafc;
    font-size: 27px;
    font-weight: 800;
}

.result-real {
    background: #102e2a;
    border: 1px solid #16836c;
    border-radius: 16px;
    padding: 25px;
    text-align: center;
}

.result-fake {
    background: #351b27;
    border: 1px solid #be4965;
    border-radius: 16px;
    padding: 25px;
    text-align: center;
}

.result-heading {
    color: #ffffff;
    font-size: 27px;
    font-weight: 800;
}

.result-description {
    color: #cbd5e1;
    font-size: 14px;
    margin-top: 8px;
}

.status-pending {
    background: #29243a;
    border: 1px solid #66538d;
    color: #c4b5fd;
    border-radius: 10px;
    padding: 13px;
    font-size: 13px;
}

.footer {
    border-top: 1px solid #26364f;
    margin-top: 40px;
    padding-top: 18px;
    color: #64748b;
    text-align: center;
    font-size: 12px;
}

.stButton > button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 24px;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover {
    background: #1d4ed8;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #111c30;
    border: 1px dashed #476080;
    border-radius: 13px;
    padding: 15px;
}

[data-testid="stFileUploader"] label {
    color: #e2e8f0;
}

h1, h2, h3 {
    color: #f8fafc;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-title">🛡️ DeepRealGuard</div>
    <div class="hero-subtitle">
        Multi-Modal Deepfake Detection with Explainable AI
    </div>
    <div class="hero-tag">
        VIDEO INTELLIGENCE MODULE &nbsp; | &nbsp; TUNED RBF SVM
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PROCESS FLOW
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Video Detection Pipeline</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="section-subtitle">
    Follow the complete workflow from video input to deepfake classification.
</div>
""", unsafe_allow_html=True)

stages = [
    ("01", "Input Video", "Upload video"),
    ("02", "Frame Extraction", "Select 3 frames"),
    ("03", "Face Detection", "Haar Cascade"),
    ("04", "Feature Extraction", "HOG + LBP"),
    ("05", "Model Prediction", "Tuned RBF SVM"),
    ("06", "Classification", "Real / Fake"),
    ("07", "Explainability", "SHAP analysis"),
    ("08", "Provenance", "Future integration"),
    ("09", "Final Output", "Detection summary")
]

flow_html = '<div class="flow-container">'

for i, stage in enumerate(stages):

    flow_html += f"""
    <div class="flow-card">
        <div class="flow-number">{stage[0]}</div>
        <div class="flow-name">{stage[1]}</div>
        <div class="flow-description">{stage[2]}</div>
    </div>
    """

    if i < len(stages) - 1:
        flow_html += '<div class="flow-arrow">→</div>'

flow_html += '</div>'

st.markdown(flow_html, unsafe_allow_html=True)


# --------------------------------------------------
# VIDEO UPLOAD
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Upload Video for Analysis</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="section-subtitle">
    Upload a video file to detect possible facial manipulation.
    Supported formats: MP4, AVI, MOV and MKV.
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"]
)


if uploaded_file is not None:

    st.markdown(
        '<div class="panel">',
        unsafe_allow_html=True
    )

    st.write("**Selected video:**", uploaded_file.name)

    st.video(uploaded_file)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    if st.button("🔍  Analyze Video", width="stretch"):

        temp_path = None

        try:

            file_suffix = os.path.splitext(uploaded_file.name)[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=file_suffix
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            with st.spinner("Analyzing video... Please wait."):

                results = analyze_video(temp_path)

            st.success("Video analysis completed successfully!")


            # ------------------------------------------
            # PROCESSING METRICS
            # ------------------------------------------

            st.markdown(
                '<div class="section-title">Video Processing Results</div>',
                unsafe_allow_html=True
            )

            col1, col2, col3 = st.columns(3)

            metrics = [
                (
                    col1,
                    "SELECTED FRAMES",
                    results["total_selected_frames"]
                ),
                (
                    col2,
                    "FACES DETECTED",
                    results["detected_frames"]
                ),
                (
                    col3,
                    "EXTRACTED FEATURES",
                    results["feature_count"]
                )
            ]

            for col, label, value in metrics:

                with col:

                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>
                    """, unsafe_allow_html=True)


            # ------------------------------------------
            # FRAME VISUALIZATION
            # ------------------------------------------

            st.markdown(
                '<div class="section-title">Frame Extraction & Face Detection</div>',
                unsafe_allow_html=True
            )

            st.markdown("""
            <div class="section-subtitle">
                Selected video frames with detected face locations.
            </div>
            """, unsafe_allow_html=True)

            frame_images = results["frame_images"]

            frame_columns = st.columns(len(frame_images))

            for i, frame in enumerate(frame_images):

                with frame_columns[i]:

                    st.image(
                        frame,
                        caption=f"Selected Frame {i + 1}",
                        width="stretch"
                    )


            # ------------------------------------------
            # FACE CROPS
            # ------------------------------------------

            if results["face_images"]:

                st.markdown(
                    '<div class="section-title">Detected Face Regions</div>',
                    unsafe_allow_html=True
                )

                face_columns = st.columns(
                    min(4, len(results["face_images"]))
                )

                for i, face in enumerate(results["face_images"]):

                    with face_columns[i % len(face_columns)]:

                        st.image(
                            face,
                            caption=f"Detected Face {i + 1}",
                            width="stretch"
                        )


            # ------------------------------------------
            # FINAL PREDICTION
            # ------------------------------------------

            st.markdown(
                '<div class="section-title">Final Prediction</div>',
                unsafe_allow_html=True
            )

            prediction = results["result"]
            score = results["decision_score"]

            # Match the exact labels returned by video_detector.py
            if prediction == "REAL VIDEO":

                st.markdown("""
                <div class="result-real">
                    <div class="result-heading">✓ REAL VIDEO</div>
                    <div class="result-description">
                        The tuned SVM model classified this video as Real.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown("""
                <div class="result-fake">
                    <div class="result-heading">⚠ FAKE VIDEO</div>
                    <div class="result-description">
                        The tuned SVM model classified this video as Fake.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("")

            score_col1, score_col2 = st.columns(2)

            with score_col1:

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">SVM DECISION SCORE</div>
                    <div class="metric-value">{score:.4f}</div>
                </div>
                """, unsafe_allow_html=True)

            with score_col2:

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">FACE DETECTION</div>
                    <div class="metric-value">
                        {results["detected_frames"]}/{results["total_selected_frames"]}
                    </div>
                </div>
                """, unsafe_allow_html=True)


            # ------------------------------------------
            # EXPLAINABILITY
            # ------------------------------------------

            st.markdown(
                '<div class="section-title">Explainable AI</div>',
                unsafe_allow_html=True
            )

            if results.get("shap_plot") is not None:

                st.success(
                    "SHAP explanation generated successfully!"
                )

                st.markdown("""
                <div class="section-subtitle">
                    The waterfall plot shows how individual HOG and LBP
                    features influence the SVM decision score.
                </div>
                """, unsafe_allow_html=True)

                st.image(
                    results["shap_plot"],
                    caption="SHAP Waterfall Explanation",
                    width="stretch"
                )

                st.info(
                    "Positive SHAP values push the prediction toward Fake, "
                    "while negative SHAP values push it toward Real."
                )

            else:

                st.warning(
                    "SHAP explanation could not be generated."
                )

                st.write(
                    results.get(
                        "shap_error",
                        "Unknown SHAP error."
                    )
                )


            # ------------------------------------------
            # PROVENANCE
            # ------------------------------------------

            st.markdown(
                '<div class="section-title">Provenance Tracking</div>',
                unsafe_allow_html=True
            )

            st.markdown("""
            <div class="status-pending">
                <b>Future integration</b><br>
                Video provenance and authenticity tracking have not
                yet been implemented.
            </div>
            """, unsafe_allow_html=True)


            # ------------------------------------------
            # FINAL SUMMARY
            # ------------------------------------------

            st.markdown(
                '<div class="section-title">Detection Summary</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="panel">',
                unsafe_allow_html=True
            )

            st.write("**Input Video:**", uploaded_file.name)

            st.write("**Prediction:**", prediction)

            st.write(
                "**Faces Detected:**",
                f'{results["detected_frames"]}/{results["total_selected_frames"]}'
            )

            st.write(
                "**Extracted Features:**",
                results["feature_count"]
            )

            st.write(
                "**SVM Decision Score:**",
                f"{score:.4f}"
            )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )


        except Exception as e:

            st.error(f"Video analysis failed: {e}")


        finally:

            if temp_path and os.path.exists(temp_path):

                os.remove(temp_path)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    DeepRealGuard &nbsp; | &nbsp;
    Video Deepfake Detection &nbsp; | &nbsp;
    HOG + LBP + Tuned RBF SVM
</div>
""", unsafe_allow_html=True)