import streamlit as st
from PIL import Image
import numpy as np
import cv2
import time
import tempfile
import os
import random
from ultralytics import YOLO

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Papaya Harvest Estimation",
    page_icon="assets/emojis.com papaya-fruits.png",
    layout="wide"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* =====================================================
MAIN APP
===================================================== */

.stApp {

    background:
        linear-gradient(
            135deg,
            #0f172a 0%,
            #111827 50%,
            #1e293b 100%
        );

    color: #ffffff;

    font-family: "Segoe UI", sans-serif;
}

/* =====================================================
REMOVE STREAMLIT DEFAULTS
===================================================== */

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* =====================================================
GLOBAL TEXT
===================================================== */

html,
body,
[class*="css"] {

    color: white;

    font-family: "Segoe UI", sans-serif;
}

/* =====================================================
HERO TITLE
===================================================== */

.hero-title {

    font-size: 68px;

    font-weight: 900;

    text-align: center;

    background:
        linear-gradient(
            to right,
            #86efac,
            #22c55e
        );

    -webkit-background-clip: text;

    -webkit-text-fill-color: transparent;
}

.hero-subtitle {

    text-align: center;

    font-size: 24px;

    color: #f8fafc;
}

/* =====================================================
GLASS CONTAINER
===================================================== */

.glass {

    background:
        rgba(255,255,255,0.06);

    backdrop-filter: blur(14px);

    border-radius: 24px;

    padding: 28px;

    border:
        1px solid rgba(255,255,255,0.12);

    box-shadow:
        0 8px 32px rgba(0,0,0,0.35);
}

/* =====================================================
BUTTONS
===================================================== */

.stButton > button {

    width: 100%;

    height: 56px;

    border-radius: 18px;

    border: none;

    font-size: 18px;

    font-weight: 700;

    color: white;

    background:
        linear-gradient(
            90deg,
            #22c55e,
            #16a34a
        );

    transition: 0.3s;
}

/* =========================================
DOWNLOAD BUTTON - REMOVE HOVER
========================================= */

.stDownloadButton button {

    background: #16a34a !important;

    color: white !important;

    border: none !important;

    transition: none !important;

    transform: none !important;

    box-shadow: none !important;
}

.stDownloadButton button:hover {

    background: #16a34a !important;

    color: white !important;

    border: none !important;

    transition: none !important;

    transform: none !important;

    box-shadow: none !important;

    filter: none !important;
}

.stDownloadButton button:focus {

    outline: none !important;

    box-shadow: none !important;
}

/* =====================================================
UPLOAD AREA
===================================================== */

[data-testid="stFileUploader"] {

    background:
        rgba(255,255,255,0.05);

    border-radius: 20px;

    padding: 20px;

    border:
        1px dashed rgba(255,255,255,0.25);
}

/* =====================================================
CAMERA AREA
===================================================== */

[data-testid="stCameraInput"] {

    background:
        rgba(255,255,255,0.05);

    border-radius: 20px;

    padding: 20px;

    border:
        1px dashed rgba(255,255,255,0.25);
}

/* =====================================================
SIDEBAR
===================================================== */

section[data-testid="stSidebar"] {

    background: #0f172a;

    border-right:
        1px solid rgba(255,255,255,0.08);
}

/* =====================================================
SUCCESS BOX
===================================================== */

.success-box {

    background:
        rgba(34,197,94,0.12);

    border:
        1px solid rgba(34,197,94,0.4);

    border-radius: 22px;

    padding: 24px;

    margin-top: 20px;

    color: white;

    font-size: 18px;
}

/* =====================================================
CUSTOM METRIC CARD
===================================================== */

.metric-card {

    background:#111827;

    padding:30px;

    border-radius:22px;

    text-align:center;

    border:2px solid rgba(255,255,255,0.12);

    box-shadow:0 6px 24px rgba(0,0,0,0.35);
}

.metric-title {

    color:#FFFFFF;

    font-size:20px;

    font-weight:900;

    margin-bottom:15px;
}

.metric-value {

    color:#4ade80;

    font-size:40px;

    font-weight:900;
}

/* =====================================================
IMAGES
===================================================== */

img {

    border-radius: 20px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODEL
# =====================================================

model = YOLO(
    "model/best.pt"
)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.image(
        "assets/emojis.com papaya-fruits.png",
        width=120
    )

    st.markdown("## ⚙ Detection Settings")

    confidence = st.slider(
        "Confidence Threshold",
        0.1,
        1.0,
        0.5,
        0.05
    )

    iou = st.slider(
        "IOU Threshold",
        0.1,
        1.0,
        0.6,
        0.05
    )

    st.markdown("---")

    st.markdown("""
    ## 📘 About System

    This system uses YOLO segmentation
    for real-time papaya fruit detection
    and harvest estimation.

    ### Capabilities

    ✔ Object Detection  
    ✔ Instance Segmentation  
    ✔ Fruit Counting  
    ✔ Real-Time Processing  

    """)

    st.markdown("---")

    st.markdown("""
    ## 🚀 Features

    ✔ Image Upload  
    ✔ Camera Capture  
    ✔ Segmentation Masks  
    ✔ Bounding Boxes  
    ✔ Download Detection Result  
    ✔ Confidence Adjustment  
    ✔ IOU Threshold Control  

    """)

# =====================================================
# HERO SECTION
# =====================================================

st.markdown('<div class="glass">', unsafe_allow_html=True)

col1, col2, col3 = st.columns([2,1,2])

with col2:

    st.image(
        "assets/emojis.com papaya-fruits.png",
        width=220
    )

st.markdown("""

<div class="hero-title">
Papaya Harvest Estimation
</div>

<br>

<div class="hero-subtitle">
AI-Powered Detection and Segmentation System
</div>

<br>

<div style='text-align:center;color:#94a3b8;font-size:18px;'>

Real-Time Papaya Fruit Detection using YOLO Segmentation

</div>

""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =====================================================
# INPUT SECTION
# =====================================================

st.markdown("""
<div class="glass">
<h2 style='text-align:center;'>📸 Upload or Capture Image</h2>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:

    camera = st.camera_input(
        "📷 Capture Photo"
    )

with col2:

    uploaded = st.file_uploader(
        "📂 Upload Image",
        type=["jpg", "jpeg", "png"]
    )

image = None

if camera:
    image = Image.open(camera)

elif uploaded:
    image = Image.open(uploaded)

# =====================================================
# DETECTION
# =====================================================

if image:

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class="glass">
    <h2 style='text-align:center;'>🖼 Input Image</h2>
    </div>
    """, unsafe_allow_html=True)

    st.image(
        image,
        use_container_width=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍 Run Detection"):

        start = time.time()

        progress = st.progress(0)

        for i in range(100):

            time.sleep(0.01)

            progress.progress(i + 1)

        with st.spinner(
            "Detecting papaya fruits..."
        ):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".jpg"
            ) as tmp:

                image.save(tmp.name)

                temp_path = tmp.name

            # =================================================
            # MODEL INFERENCE
            # =================================================

            results = model(
                temp_path,
                conf=confidence,
                iou=iou,
                device="cpu"
            )[0]

            img = cv2.imread(temp_path)

            box_count = 0
            mask_count = 0

            # =================================================
            # DRAW BOXES
            # =================================================

            if results.boxes is not None:

                boxes = results.boxes.xyxy.cpu().numpy()

                box_count = len(boxes)

                for box in boxes:

                    x1, y1, x2, y2 = map(
                        int,
                        box
                    )

                    cv2.rectangle(
                        img,
                        (x1, y1),
                        (x2, y2),
                        (0,0,0),
                        8
                    )

            # =================================================
            # DRAW MASKS
            # =================================================

            if results.masks is not None:

                masks = results.masks.data.cpu().numpy()

                mask_count = len(masks)

                colors = [
                    (0,255,0),
                    (255,0,0),
                    (0,255,255),
                    (255,0,255),
                    (255,255,0)
                ]

                for mask in masks:

                    mask = (
                        mask * 255
                    ).astype(np.uint8)

                    mask = cv2.resize(
                        mask,
                        (
                            img.shape[1],
                            img.shape[0]
                        )
                    )

                    color = random.choice(colors)

                    alpha = 0.45

                    img[mask > 0] = (

                        (1 - alpha)
                        * img[mask > 0]

                        + alpha
                        * np.array(color)

                    ).astype(np.uint8)

                    contours, _ = cv2.findContours(
                        mask,
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE
                    )

                    cv2.drawContours(
                        img,
                        contours,
                        -1,
                        (0,0,0),
                        16
                    )

                    cv2.drawContours(
                        img,
                        contours,
                        -1,
                        color,
                        8
                    )

        process_time = round(
            time.time() - start,
            2
        )

        # =================================================
        # RESULT IMAGE
        # =================================================

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="glass">
        <h2 style='text-align:center;'>
        ✅ Detection Result
        </h2>
        </div>
        """, unsafe_allow_html=True)

        st.image(
            cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            ),
            use_container_width=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # =================================================
        # METRIC CARDS
        # =================================================

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(f"""
            <div class="metric-card">

            <div class="metric-title">
            📦 Boxes
            </div>

            <div class="metric-value">
            {box_count}
            </div>

            </div>
            """, unsafe_allow_html=True)

        with col2:

            st.markdown(f"""
            <div class="metric-card">

            <div class="metric-title">
            🎭 Masks
            </div>

            <div class="metric-value">
            {mask_count}
            </div>

            </div>
            """, unsafe_allow_html=True)

        # with col3:

        #     st.markdown(f"""
        #     <div class="metric-card">

        #     <div class="metric-title">
        #     ⚡ Processing Time
        #     </div>

        #     <div class="metric-value">
        #     {process_time}s
        #     </div>

        #     </div>
        #     """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # =================================================
        # SUCCESS BOX
        # =================================================

        st.markdown(f"""
        <div class="success-box">

        <div style="
            text-align:center;
            font-size:34px;
            font-weight:900;
            color:#4ade80;
            margin-bottom:25px;
        ">

        🎉 Detection Completed Successfully

        </div>

        <div style="
            text-align:center;
            color:white;
            font-size:28px;
            font-weight:700;
            margin-bottom:10px;
        ">

        Detected Fruits

        </div>

        <div style="
            text-align:center;
            color:#4ade80;
            font-size:90px;
            font-weight:900;
            line-height:1;
            margin-bottom:25px;
        ">

        {mask_count}

        </div>

        <div style="
            text-align:center;
            color:white;
            font-size:24px;
            font-weight:600;
        ">

        ⚡ Processing Time:
        <b style="color:#4ade80;">
        {process_time}s
        </b>

        </div>

        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # =================================================
        # DOWNLOAD BUTTON
        # =================================================

        result_rgb = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        _, buffer = cv2.imencode(
            ".png",
            result_rgb
        )

        st.download_button(
            label="📥 Download Detection Result",
            data=buffer.tobytes(),
            file_name="papaya_detection.png",
            mime="image/png"
        )

        os.remove(temp_path)

# =====================================================
# FOOTER
# =====================================================

st.markdown("<br><br>", unsafe_allow_html=True)

col1, col2, col3 = st.columns([4,3,2])

with col2:

    st.image(
        "assets/emojis.com papaya-fruits.png",
        width=90
    )

st.markdown("""

<center>

<h3>
Papaya Harvest Estimation System
</h3>

<br>

Powered by YOLO Segmentation

</center>

""", unsafe_allow_html=True)