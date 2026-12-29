<h1 align="center">🎭 Real-time Emotion Detector</h1>

<h3 align="center">7 facial expressions from a photo or live webcam · A learning project</h3>

<p align="center">
  <a href="https://colab.research.google.com/github/Kezia1403/emotion-detector/blob/main/notebooks/emotion_detector.ipynb"><img src="https://img.shields.io/badge/OPEN_IN-COLAB-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <img src="https://img.shields.io/badge/PYTHON-3-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PYTORCH-RESNET18-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/ONNX-RUNTIME-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX">
  <img src="https://img.shields.io/badge/OPENCV-WEBCAM-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
</p>

---

## 🧠 The Problem

Facial expression images are small, noisy and unevenly spread across classes, so overall accuracy alone can mislead.

### ⚡ Challenge 1: Imbalanced classes
*Disgust* has far fewer images than *happy*. This project uses class weights and reports macro F1.

### 📦 Challenge 2: Size vs accuracy
A smaller model is faster, but what does it cost? Both versions are measured below.

## ⚙️ How It Works

```mermaid
flowchart LR
    A[📷 Photo or webcam] --> B[Haar face detection]
    B --> C[48×48 grayscale crop]
    C --> D[ResNet18 on ONNX]
    D --> E[Smoothing over 8 video frames]
    E --> F[🎭 Emotion label]
```

## 📊 Results (test set)

| Model | Accuracy | Macro F1 | Size (MB) | CPU FPS |
|---|---|---|---|---|
| Majority class | 0.247 | 0.057 | - | - |
| Small CNN | 0.637 | 0.559 | 5.9 | 466 |
| **ResNet18 fine-tuned** | **0.689** | **0.680** | 44.7 | 42 |
| ResNet18 INT8 | 0.631 | 0.622 | 11.3 | 78 |

FPS is for the model only, without face detection. INT8 is about 4x smaller but loses about 6 points of accuracy.

![Confusion matrices](assets/confusion_matrices.png)

## 🚀 Run the Live Demo

```bash
git clone https://github.com/Kezia1403/emotion-detector.git
cd emotion-detector
pip install -r requirements.txt
python demo.py   # press q to quit
```

## 🗂️ Data

[FER-2013](https://www.kaggle.com/datasets/msambare/fer2013), not stored in this repo.

## ⚠️ Limits and Responsible Use

- Expressions are not feelings. Do not use this for decisions about people.
- FER-2013 labels are noisy, so check per-class recall too.
- Accuracy across age, gender or skin tone was not measured.
- Tilted, side-on or poorly lit faces may be missed.
- The demo stores no frames.

## 🙏 Credits

FER-2013 dataset and pretrained weights from torchvision.