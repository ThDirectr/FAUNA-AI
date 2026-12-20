
import streamlit as st
import numpy as np
import tempfile
import os
import hashlib

from PIL import Image, ImageOps
from src.predict import predict


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Fauna AI | Animal Recognition",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)



# ==========================================
# CUSTOM CSS — LIGHT / DARK THEME SUPPORT
# ==========================================

st.markdown("""
<style>

    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main application */

    .stApp {
        background-color: var(--background-color);
        color: var(--text-color);
    }

    header[data-testid="stHeader"] {
        background-color: transparent;
    }

    /* Sidebar */

    [data-testid="stSidebar"] {
        background-color: var(--secondary-background-color);
        border-right: 1px solid var(--border-color, rgba(128,128,128,0.2));
    }

    /* Hero section */

    .hero {
        padding: 28px 0 22px 0;
    }

    .hero-title {
        font-size: 42px;
        font-weight: 800;
        letter-spacing: -1.5px;
        color: var(--text-color);
        margin-bottom: 5px;
    }

    .hero-subtitle {
        font-size: 15px;
        color: var(--secondary-text-color);
    }

    /* Section headings */

    .section-title {
        font-size: 19px;
        font-weight: 700;
        color: var(--text-color);
        margin-bottom: 12px;
    }

    /* Metric cards */

    .metric-card {
        background: var(--secondary-background-color);
        border: 1px solid var(--border-color, rgba(128,128,128,0.2));
        border-radius: 12px;
        padding: 17px;
    }

    .metric-label {
        color: var(--secondary-text-color);
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }

    .metric-value {
        color: var(--text-color);
        font-size: 25px;
        font-weight: 800;
        margin-top: 5px;
    }

    /* Main prediction card */

    .result-card {
        background: var(--secondary-background-color);
        border: 1px solid var(--primary-color);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-top: 12px;
    }

    .result-label {
        color: var(--primary-color);
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 700;
    }

    .result-animal {
        color: var(--text-color);
        font-size: 31px;
        font-weight: 800;
        margin: 10px 0;
    }

    .result-confidence {
        color: var(--primary-color);
        font-size: 35px;
        font-weight: 800;
    }

    /* General information */

    .info-text {
        color: var(--secondary-text-color);
        font-size: 13px;
        line-height: 1.7;
    }

    /* Footer */

    .footer {
        text-align: center;
        color: var(--secondary-text-color);
        font-size: 12px;
        padding: 30px 0 10px 0;
    }

    /* Image uploader */

    div[data-testid="stFileUploader"] {
        background: var(--secondary-background-color);
        border: 1px dashed var(--primary-color);
        border-radius: 12px;
        padding: 15px;
    }

    /* Buttons */

    .stButton > button {
        border-radius: 9px;
        font-weight: 600;
        min-height: 45px;
    }

    /* Progress bars */

    div[data-testid="stProgress"] > div {
        background-color: var(--secondary-background-color);
    }

</style>
""", unsafe_allow_html=True)


if "result" not in st.session_state:
    st.session_state.result = None

if "image_hash" not in st.session_state:
    st.session_state.image_hash = None


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🐾 FAUNA AI")
    st.caption("ANIMAL RECOGNITION SYSTEM")

    st.divider()

    st.markdown("### About the project")

    st.markdown("""
    <div class="info-text">
    Fauna AI is an image classification system
    powered by deep learning.

    Upload an animal photograph and let the
    model identify its most likely species.
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Model specifications")

    st.markdown("""
    **Architecture:** ResNet18

    **Inference:** ONNX Runtime

    **Supported classes:** 90

    **Input resolution:** 224 × 224

    **Reported test accuracy:** 93.33%
    """)

    st.divider()

    st.markdown("### How to use")

    st.markdown("""
    1. Upload an animal image.
    2. Preview your image.
    3. Click Classify Animal.
    4. Explore the prediction results.
    """)

    st.divider()

    st.caption("FAUNA AI · Image Classification")


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-title">Animal Recognition</div>
    <div class="hero-subtitle">
        Discover the animal behind any photograph using
        artificial intelligence.
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# METRICS
# ==========================================

m1, m2, m3 = st.columns(3)

metrics = [
    (m1, "ANIMAL CLASSES", "90"),
    (m2, "TEST ACCURACY", "93.33%"),
    (m3, "MODEL ARCHITECTURE", "ResNet18")
]

for column, label, value in metrics:
    with column:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)


st.write("")
st.divider()


# ==========================================
# IMAGE UPLOAD
# ==========================================

st.markdown(
    '<div class="section-title">Upload your image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose an animal photograph",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG.",
    key="animal_uploader"
)


if uploaded_file:

    image_bytes = uploaded_file.getvalue()
    current_hash = hashlib.md5(image_bytes).hexdigest()

    # Reset previous results when image changes
    if current_hash != st.session_state.image_hash:
        st.session_state.result = None
        st.session_state.image_hash = current_hash

    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        left, right = st.columns([1, 1], gap="large")

        # -------------------------
        # IMAGE PREVIEW
        # -------------------------

        with left:

            st.markdown(
                '<div class="section-title">02 — Image preview</div>',
                unsafe_allow_html=True
            )

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                f"{image.width} × {image.height} pixels"
            )

        # -------------------------
        # CLASSIFICATION
        # -------------------------

        with right:

            st.markdown(
                '<div class="section-title">03 — AI prediction</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="info-text">'
                'Ready to analyze your image? '
                'The model will identify the most likely '
                'animal among its 90 supported classes.'
                '</div>',
                unsafe_allow_html=True
            )

            st.write("")

            if st.button(
                "🔍  Classify Animal",
                type="primary",
                use_container_width=True
            ):

                temp_path = None

                try:

                    with st.spinner("Analyzing image..."):

                        with tempfile.NamedTemporaryFile(
                            suffix=".jpg",
                            delete=False
                        ) as temp_file:

                            image.save(
                                temp_file,
                                format="JPEG"
                            )

                            temp_path = temp_file.name

                        predictions, top_class, top_probability = predict(
                            temp_path
                        )

                        # Convert logits to probabilities
                        scores = np.array(
                            list(predictions.values()),
                            dtype=np.float64
                        )

                        if not np.all(np.isfinite(scores)):
                            raise ValueError(
                                "The model returned invalid prediction scores."
                            )

                        scores = scores - np.max(scores)
                        probabilities = np.exp(scores)
                        probabilities /= probabilities.sum()

                        results = dict(
                            zip(
                                predictions.keys(),
                                probabilities
                            )
                        )

                        sorted_results = sorted(
                            results.items(),
                            key=lambda x: x[1],
                            reverse=True
                        )

                        st.session_state.result = sorted_results

                except Exception as error:

                    st.error(f"Classification failed: {error}")

                finally:

                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)

            # -------------------------
            # DISPLAY RESULTS
            # -------------------------

            if st.session_state.result:

                results = st.session_state.result

                predicted_animal = results[0][0]
                confidence = results[0][1] * 100

                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">
                        MOST LIKELY IDENTIFICATION
                    </div>
                    <div class="result-animal">
                        {predicted_animal.capitalize()}
                    </div>
                    <div class="result-confidence">
                        {confidence:.2f}%
                    </div>
                    <div class="result-label">
                        MODEL CONFIDENCE
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # -------------------------
        # TOP 5 PREDICTIONS
        # -------------------------

        if st.session_state.result:

            st.write("")
            st.divider()

            st.markdown(
                '<div class="section-title">04 — Alternative predictions</div>',
                unsafe_allow_html=True
            )

            st.caption(
                "The five most likely classifications returned by the model."
            )

            for index, (animal, probability) in enumerate(
                st.session_state.result[:5],
                start=1
            ):

                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown(
                        f"**{index}. {animal.capitalize()}**"
                    )

                with col2:
                    st.markdown(
                        f"<div style='text-align:right;color:var(--primary-color);"
                        f"font-weight:700'>{probability*100:.2f}%</div>",
                        unsafe_allow_html=True
                    )

                st.progress(float(probability))

    except Exception as error:
        st.error(f"Unable to process this image: {error}")


else:

    st.info(
        "👆 Upload an image above to begin animal classification."
    )


# ==========================================
# SUPPORTED ANIMALS
# ==========================================

st.write("")
st.divider()

st.markdown(
    '<div class="section-title">Supported Animals</div>',
    unsafe_allow_html=True
)

st.caption(
    "Explore all 90 animal classes that Fauna AI can recognize."
)

SUPPORTED_ANIMALS = [
    "Antelope", "Badger", "Bat", "Bear", "Bee",
    "Beetle", "Bison", "Boar", "Butterfly", "Cat",
    "Caterpillar", "Chimpanzee", "Cockroach", "Cow",
    "Coyote", "Crab", "Crow", "Deer", "Dog", "Dolphin",
    "Donkey", "Dragonfly", "Duck", "Eagle", "Elephant",
    "Flamingo", "Fly", "Fox", "Goat", "Goldfish", "Goose",
    "Gorilla", "Grasshopper", "Hamster", "Hare",
    "Hedgehog", "Hippopotamus", "Hornbill", "Horse",
    "Hummingbird", "Hyena", "Jellyfish", "Kangaroo",
    "Koala", "Ladybugs", "Leopard", "Lion", "Lizard",
    "Lobster", "Mosquito", "Moth", "Mouse", "Octopus",
    "Okapi", "Orangutan", "Otter", "Owl", "Ox", "Oyster",
    "Panda", "Parrot", "Pelecaniformes", "Penguin", "Pig",
    "Pigeon", "Porcupine", "Possum", "Raccoon", "Rat",
    "Reindeer", "Rhinoceros", "Sandpiper", "Seahorse",
    "Seal", "Shark", "Sheep", "Snake", "Sparrow", "Squid",
    "Squirrel", "Starfish", "Swan", "Tiger", "Turkey",
    "Turtle", "Whale", "Wolf", "Wombat", "Woodpecker",
    "Zebra"
]

with st.expander("🐾 View all supported animals (90)", expanded=False):

    search_animal = st.text_input(
        "Search for an animal",
        placeholder="e.g. Lion, Elephant, Wolf..."
    )

    filtered_animals = [
        animal for animal in SUPPORTED_ANIMALS
        if search_animal.lower() in animal.lower()
    ]

    st.caption(
        f"Showing {len(filtered_animals)} of "
        f"{len(SUPPORTED_ANIMALS)} animals"
    )

    columns = st.columns(3)

    for index, animal in enumerate(filtered_animals):
        with columns[index % 3]:
            st.markdown(f"🐾 {animal}")


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    FAUNA AI · POWERED BY RESNET18 & ONNX RUNTIME
    <br>
    Artificial Intelligence · Computer Vision · Image Classification
</div>
""", unsafe_allow_html=True)
