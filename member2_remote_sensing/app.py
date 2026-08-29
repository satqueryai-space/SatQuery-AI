import streamlit as st
import numpy as np
from pathlib import Path
from PIL import Image
from scipy import ndimage


# ============================================================
# SATQUERY-AI
# CUSTOMER-FACING APPLICATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="SatQuery-AI",
    page_icon="🛰️",
    layout="wide"
)


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    .title {
        font-size: 44px;
        font-weight: 700;
        margin-bottom: 0px;
    }

    .subtitle {
        font-size: 18px;
        color: #888888;
        margin-bottom: 30px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="title">🛰️ SatQuery-AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Multitemporal Satellite Image Analysis'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🛰️ SatQuery-AI")

    st.write(
        """
        Upload two satellite images from different
        dates and SatQuery-AI will automatically
        detect significant changes.
        """
    )

    st.divider()

    st.markdown(
        """
        **Analysis Pipeline**

        📤 Upload Earlier Image

        ↓

        📤 Upload Later Image

        ↓

        🔄 Image Preprocessing

        ↓

        🔍 Change Detection

        ↓

        🧹 Noise Removal

        ↓

        🗺️ Change Map

        ↓

        📊 Statistics

        ↓

        🤖 AI Interpretation
        """
    )


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.header("📤 Upload Satellite Images")

st.write(
    "Upload the same geographical area from two different dates."
)

st.info(
    "Supported formats: PNG, JPG, JPEG and TIFF"
)


col1, col2 = st.columns(2)


# ============================================================
# EARLIER IMAGE
# ============================================================

with col1:

    st.subheader("🕐 Earlier Image")

    earlier_image = st.file_uploader(
        "Upload earlier satellite image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key="earlier"
    )

    if earlier_image is not None:

        st.image(
            earlier_image,
            caption="Earlier Image",
            use_container_width=True
        )


# ============================================================
# LATER IMAGE
# ============================================================

with col2:

    st.subheader("🕑 Later Image")

    later_image = st.file_uploader(
        "Upload later satellite image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key="later"
    )

    if later_image is not None:

        st.image(
            later_image,
            caption="Later Image",
            use_container_width=True
        )


# ============================================================
# QUERY
# ============================================================

st.divider()

st.header("💬 Ask SatQuery-AI")

query = st.text_input(
    "Ask something about the detected changes",
    placeholder="Example: Where are the major changes?"
)


# ============================================================
# ANALYZE BUTTON
# ============================================================

analyze = st.button(
    "🚀 Analyze Changes",
    type="primary",
    use_container_width=True
)


# ============================================================
# IMAGE READER
# ============================================================

def read_image(uploaded_file):

    uploaded_file.seek(0)

    image = Image.open(uploaded_file)

    # Convert image to RGB
    image = image.convert("RGB")

    image_array = np.array(image).astype(
        np.float32
    )

    return image_array


# ============================================================
# PROCESSING
# ============================================================

if analyze:

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    if earlier_image is None:

        st.error(
            "❌ Please upload the Earlier Image."
        )

        st.stop()


    if later_image is None:

        st.error(
            "❌ Please upload the Later Image."
        )

        st.stop()


    # --------------------------------------------------------
    # PROGRESS
    # --------------------------------------------------------

    st.subheader("🔄 Processing Images")

    progress = st.progress(0)


    # ========================================================
    # STEP 1 — READ IMAGES
    # ========================================================

    try:

        earlier = read_image(
            earlier_image
        )

        progress.progress(20)

        later = read_image(
            later_image
        )

        progress.progress(35)

    except Exception as e:

        st.error(
            f"❌ Could not read the images: {e}"
        )

        st.stop()


    # ========================================================
    # STEP 2 — DISPLAY IMAGE INFORMATION
    # ========================================================

    st.write(
        "Earlier image shape:",
        earlier.shape
    )

    st.write(
        "Later image shape:",
        later.shape
    )


    # ========================================================
    # STEP 3 — CHECK IMAGE SIZE
    # ========================================================

    if earlier.shape != later.shape:

        st.warning(
            "⚠️ The two images have different dimensions. "
            "The later image will be resized to match "
            "the earlier image."
        )

        target_width = earlier.shape[1]
        target_height = earlier.shape[0]

        later_pil = Image.fromarray(
            later.astype(np.uint8)
        )

        later_pil = later_pil.resize(
            (
                target_width,
                target_height
            ),
            Image.Resampling.BILINEAR
        )

        later = np.array(
            later_pil
        ).astype(
            np.float32
        )


    progress.progress(45)


    # ========================================================
    # STEP 4 — CONVERT TO GRAYSCALE
    # ========================================================

    # RGB → grayscale

    earlier_gray = (
        0.299 * earlier[:, :, 0]
        +
        0.587 * earlier[:, :, 1]
        +
        0.114 * earlier[:, :, 2]
    )


    later_gray = (
        0.299 * later[:, :, 0]
        +
        0.587 * later[:, :, 1]
        +
        0.114 * later[:, :, 2]
    )


    # ========================================================
    # STEP 5 — CALCULATE DIFFERENCE
    # ========================================================

    st.write(
        "🔍 Detecting pixel-level changes..."
    )


    difference = np.abs(
        later_gray -
        earlier_gray
    )


    progress.progress(60)


    # ========================================================
    # STEP 6 — AUTOMATIC THRESHOLD
    # ========================================================

    valid_difference = difference[
        np.isfinite(difference)
    ]


    if valid_difference.size == 0:

        st.error(
            "❌ No valid pixel data was found."
        )

        st.stop()


    mean_difference = float(
        np.mean(valid_difference)
    )


    std_difference = float(
        np.std(valid_difference)
    )


    # Adaptive threshold

    threshold = (
        mean_difference
        +
        2.0 * std_difference
    )


    # Limit threshold

    threshold = max(
        threshold,
        10.0
    )


    change = (
        difference >= threshold
    )


    progress.progress(70)


    # ========================================================
    # STEP 7 — REMOVE SMALL NOISY REGIONS
    # ========================================================

    st.write(
        "🧹 Removing small noisy regions..."
    )


    labeled, num_features = ndimage.label(
        change
    )


    sizes = np.bincount(
        labeled.ravel()
    )


    min_size = 20


    clean_change = np.zeros_like(
        change,
        dtype=bool
    )


    for i in range(
        1,
        num_features + 1
    ):

        if sizes[i] >= min_size:

            clean_change[
                labeled == i
            ] = True


    progress.progress(82)


    # ========================================================
    # STEP 8 — CREATE CHANGE MAP
    # ========================================================

    change_map = (
        clean_change * 255
    ).astype(
        np.uint8
    )


    output_png = (
        OUTPUT_DIR /
        "customer_change_map.png"
    )


    Image.fromarray(
        change_map
    ).save(
        output_png
    )


    progress.progress(90)


    # ========================================================
    # STEP 9 — STATISTICS
    # ========================================================

    total_pixels = clean_change.size


    changed_pixels = int(
        clean_change.sum()
    )


    unchanged_pixels = (
        total_pixels -
        changed_pixels
    )


    change_percentage = (
        changed_pixels
        /
        total_pixels
        *
        100
    )


    progress.progress(100)


    # ========================================================
    # RESULTS
    # ========================================================

    st.divider()

    st.header(
        "🗺️ Final Change Detection Result"
    )


    result_col1, result_col2 = st.columns(
        [2, 1]
    )


    # ========================================================
    # CHANGE MAP
    # ========================================================

    with result_col1:

        st.image(
            str(output_png),
            caption="Detected Change Map",
            use_container_width=True
        )


    # ========================================================
    # STATISTICS
    # ========================================================

    with result_col2:

        st.subheader("📊 Statistics")


        st.metric(
            "Changed Pixels",
            f"{changed_pixels:,}"
        )


        st.metric(
            "Unchanged Pixels",
            f"{unchanged_pixels:,}"
        )


        st.metric(
            "Change Percentage",
            f"{change_percentage:.2f}%"
        )


        st.metric(
            "Threshold",
            f"{threshold:.2f}"
        )


    # ========================================================
    # INTERPRETATION
    # ========================================================

    st.divider()

    st.header(
        "🤖 SatQuery-AI Interpretation"
    )


    if change_percentage < 1:

        interpretation = (
            "Very little significant change was "
            "detected between the two images."
        )

    elif change_percentage < 5:

        interpretation = (
            "A small amount of significant change "
            "was detected in the analyzed area."
        )

    elif change_percentage < 15:

        interpretation = (
            "Moderate changes were detected across "
            "the analyzed area."
        )

    else:

        interpretation = (
            "A substantial amount of change was "
            "detected between the two dates."
        )


    st.info(
        interpretation
    )


    # ========================================================
    # QUERY RESULT
    # ========================================================

    if query:

        st.subheader(
            "💬 Query Result"
        )

        st.write(
            f"**Your question:** {query}"
        )

        st.write(
            f"""
            Based on the current change-detection
            analysis, approximately
            **{change_percentage:.2f}%** of the image
            shows significant change.

            The detected changed region contains
            **{changed_pixels:,} pixels**.
            """
        )


    # ========================================================
    # DOWNLOAD
    # ========================================================

    st.divider()

    st.header(
        "📥 Download Result"
    )


    with open(
        output_png,
        "rb"
    ) as f:

        st.download_button(
            "⬇️ Download Change Map",
            data=f,
            file_name="satquery_change_map.png",
            mime="image/png",
            use_container_width=True
        )


    # ========================================================
    # COMPLETE
    # ========================================================

    st.success(
        "✅ Satellite image analysis completed successfully!"
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "SatQuery-AI • Multitemporal Remote Sensing Analysis"
)