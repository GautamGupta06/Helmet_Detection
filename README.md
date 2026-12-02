# 🪖 Smart Helmet Detection System (Google Colab + Desktop YOLO App)

Train your custom Helmet Detection YOLO model for free on **Google Colab's cloud GPU (T4)**, download **`best.pt`**, and run it locally in the included **Desktop YOLO App**!

---

## 📁 Project Architecture

```text
├── helmet_detection.ipynb      # Optimized Google Colab notebook for GPU training
├── app.py                      # Modern Desktop GUI Application (Webcam, Video, Images)
├── detect_webcam.py            # Terminal webcam script with live HUD dashboard
├── data.yaml                   # YOLO dataset configuration
└── requirements.txt            # Python dependencies
```

---

## ⚡ Step-by-Step Workflow

### Step 1: Train on Google Colab (Free GPU)
1. Go to [Google Colab](https://colab.research.google.com/).
2. Click **Upload** and upload [`helmet_detection.ipynb`](file:///g:/AI%20Projects/hemet%20detection/helmet_detection.ipynb).
3. Set your runtime to GPU:
   - Click **Runtime** ➔ **Change runtime type** ➔ Select **T4 GPU** ➔ Click **Save**.
4. Run the cells:
   - It will install packages, load the dataset, train YOLO on cloud GPU, and display training curves.
5. In **Step 6**, Colab will automatically download your trained model file (**`best.pt`**) directly to your computer!

---

### Step 2: Move `best.pt` to this Project Directory
Move the downloaded **`best.pt`** from your computer's `Downloads` folder into:
```text
g:\AI Projects\hemet detection\best.pt
```

---

### Step 3: Run the Desktop YOLO App!
Launch the interactive app by running:
```bash
python app.py
```

### Features of `app.py`:
- 📂 **Auto-loads `best.pt`** (or click "Browse Model" to choose any `.pt` model file).
- 🎥 **Live Webcam Detection**: Real-time bounding boxes with safety violation tracking.
- 🎬 **Video File Testing**: Test on any `.mp4` / `.avi` file.
- 🖼️ **Image Testing**: Inspect any picture.
- 🎚️ **Confidence Slider**: Adjust detection threshold in real-time.
- 🚨 **Live Safety Dashboard**:
  - 🟩 **With Helmet**: Compliant count
  - 🟥 **Without Helmet**: Violation alert count
  - ⚡ **Real-time FPS**
