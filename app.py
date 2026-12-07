
import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from collections import Counter

# -------------------- CONFIG --------------------

st.set_page_config(
    page_title="Fire & Smoke Detection",
    page_icon="🔥",
    layout="wide"
)

MODEL_PATH = "FireAndSmokeYolo12l.pt"

IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp"]
VIDEO_EXTENSIONS = ["mp4", "avi", "mov", "mkv"]

# -------------------- LOAD MODEL --------------------

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# -------------------- HEADER --------------------

st.title("🔥 Fire & Smoke Detection")
st.markdown(
    "### AI-Powered Fire and Smoke Detection System"
)
st.divider()

# -------------------- SIDEBAR --------------------

st.sidebar.title("⚙️ Settings")

conf = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.25,
    step=0.05
)

mode = st.sidebar.radio(
    "Select Input Type",
    ["Image", "Video"]
)

# -------------------- DETECTION FUNCTION --------------------

def detect_image(image):
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    results = model.predict(
        image_bgr,
        conf=conf,
        verbose=False
    )

    output = results[0].plot()

    detections = []

    for box in results[0].boxes:
        cls = int(box.cls.item())
        confidence = float(box.conf.item())

        detections.append({
            "Class": model.names[cls],
            "Confidence": round(confidence, 3)
        })

    return output, detections


# -------------------- IMAGE DETECTION --------------------

if mode == "Image":

    uploaded_file = st.file_uploader(
        "Upload an Image",
        type=IMAGE_EXTENSIONS
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image_array, use_container_width=True)

        if st.button("🚀 Detect Objects", type="primary"):

            with st.spinner("Detecting Fire and Smoke..."):

                output, detections = detect_image(image_array)

            output_rgb = cv2.cvtColor(
                output,
                cv2.COLOR_BGR2RGB
            )

            with col2:
                st.subheader("Detection Result")
                st.image(output_rgb, use_container_width=True)

            st.divider()
            st.subheader("📊 Detection Statistics")

            if detections:

                counts = Counter(
                    item["Class"] for item in detections
                )

                cols = st.columns(len(counts))

                for col, (class_name, count) in zip(
                    cols, counts.items()
                ):
                    col.metric(class_name, count)

                st.dataframe(
                    detections,
                    use_container_width=True
                )

            else:
                st.warning("No objects detected!")

            # Download Result
            success, encoded = cv2.imencode(
                ".jpg",
                output
            )

            if success:
                st.download_button(
                    "⬇️ Download Detection Image",
                    data=encoded.tobytes(),
                    file_name="fire_smoke_detection.jpg",
                    mime="image/jpeg"
                )


# -------------------- VIDEO DETECTION --------------------

elif mode == "Video":

    uploaded_file = st.file_uploader(
        "Upload a Video",
        type=VIDEO_EXTENSIONS
    )

    if uploaded_file is not None:

        st.video(uploaded_file)

        if st.button("🚀 Start Video Detection", type="primary"):

            input_path = None
            output_path = None

            try:
                # Save Uploaded Video
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(uploaded_file.name).suffix
                ) as temp_input:

                    temp_input.write(uploaded_file.getbuffer())
                    input_path = temp_input.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    st.error("Could not open video!")
                    st.stop()

                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                if fps <= 0:
                    fps = 25.0

                # Output Video
                output_path = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ).name

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                writer = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    raise RuntimeError("Could not create output video!")

                progress_bar = st.progress(0)
                status = st.empty()

                frame_count = 0
                all_detections = Counter()

                with st.spinner("Processing video..."):

                    while True:

                        ret, frame = cap.read()

                        if not ret:
                            break

                        results = model.predict(
                            frame,
                            conf=conf,
                            verbose=False
                        )

                        annotated_frame = results[0].plot()

                        writer.write(annotated_frame)

                        for box in results[0].boxes:
                            cls = int(box.cls.item())
                            all_detections[model.names[cls]] += 1

                        frame_count += 1

                        if total_frames > 0:
                            progress = min(
                                frame_count / total_frames,
                                1.0
                            )
                            progress_bar.progress(progress)

                        status.write(
                            f"Processed frames: {frame_count}/{total_frames}"
                        )

                cap.release()
                writer.release()

                st.success("Video Detection Completed!")

                st.subheader("🎬 Detection Output")

                st.video(output_path)

                st.subheader("📊 Detection Statistics")

                if all_detections:

                    cols = st.columns(len(all_detections))

                    for col, (name, count) in zip(
                        cols, all_detections.items()
                    ):
                        col.metric(name, count)

                else:
                    st.info("No objects detected!")

                # Download Processed Video
                with open(output_path, "rb") as video_file:

                    st.download_button(
                        "⬇️ Download Processed Video",
                        data=video_file,
                        file_name="fire_smoke_detection.mp4",
                        mime="video/mp4"
                    )

            except Exception as e:
                st.error(f"Video processing error: {e}")

            finally:
                if "cap" in locals():
                    cap.release()

                if "writer" in locals():
                    writer.release()

                for path in [input_path, output_path]:
                    if path and os.path.exists(path):
                        os.remove(path)


# -------------------- FOOTER --------------------

st.divider()

st.caption(
    "Fire & Smoke Detection | YOLO + OpenCV + Streamlit"
)
