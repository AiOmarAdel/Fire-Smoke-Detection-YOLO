# 🔥 Fire & Smoke Detection using YOLO

A Computer Vision project for detecting **Fire and Smoke** in images and videos using YOLO, OpenCV, and Streamlit.

The project provides an interactive interface where users can upload images or videos and automatically detect fire and smoke with visual bounding boxes and confidence scores.

## 🚀 Features

- 🔥 Fire Detection
- 💨 Smoke Detection
- 🖼️ Image Upload and Detection
- 🎥 Video Upload and Frame-by-Frame Detection
- 📦 Bounding Boxes around detected objects
- 📊 Confidence Scores for each detection
- ⚡ YOLO-based Object Detection
- 🖥️ Interactive Streamlit Web Interface

## 🛠️ Technologies Used

- Python
- YOLO (Ultralytics)
- OpenCV
- Streamlit
- NumPy
- Pillow

## 📂 Project Structure

```text
Fire-Smoke-Detection-YOLO/
│
├── app.py
├── FireAndSmokeYOLO12l.pt
├── Notebook.ipynb
├── Fire_And_Smoke_YOLO12l.txt
├── README.md
├── .gitignore
│
├── images/
│   └── demo.jpg
```

## ⚙️ Installation

**1. Clone the repository**

```bash
git clone https://github.com/USERNAME/Fire-Smoke-Detection-YOLO.git
```

**2. Navigate to the project directory**

```bash
cd Fire-Smoke-Detection-YOLO
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

## 📸 Project Demo

### Application Interface

Add your Streamlit application screenshot here.

```markdown
![Application Interface](screenshots/app.png)
```

### Detection Results

Add sample detection images here.

```markdown
![Fire and Smoke Detection](images/demo.jpg)
```

## 🧠 Model Information

The project uses a trained YOLO model to detect two classes:

| Class ID | Class Name |
|---|---|
| 0 | Fire |
| 1 | Smoke |

*Note: Update the class IDs if your trained model uses a different class order.*

## 🔮 Future Improvements

- Real-time webcam detection.
- Live fire and smoke monitoring.
- Detection alerts and notifications.
- Model performance evaluation.
- Deployment to a cloud platform.

## 👨‍💻 Author

**Omar Adel Abdul Hakam**

AI Student | Computer Vision | Deep Learning | Machine Learning

- GitHub: [AiOmarAdel](https://github.com/AiOmarAdel)

---

⭐ If you find this project interesting, don't forget to give it a star!
