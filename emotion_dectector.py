"""Live webcam demo. Run locally: python demo.py   (press q to quit). Frames are never saved."""
import time
from collections import deque
import cv2, numpy as np, onnxruntime as ort

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
sess = ort.InferenceSession('models/resnet.onnx', providers=['CPUExecutionProvider'])
detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
history = deque(maxlen=8)  # temporal smoothing over 8 frames
cap, last = cv2.VideoCapture(0), time.time()
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces):
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])  # largest face only
        inp = cv2.resize(gray[y:y+h, x:x+w], (48, 48)).astype(np.float32)[None, None] / 255
        z = sess.run(None, {'input': inp})[0][0]
        e = np.exp(z - z.max())
        history.append(e / e.sum())
        p = np.mean(history, axis=0)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f'{CLASSES[p.argmax()]} {p.max():.0%}', (x, y-8), 0, 0.8, (0, 255, 0), 2)
    else:
        history.clear()
    now = time.time()
    cv2.putText(frame, f'FPS {1 / max(now - last, 1e-6):.1f}', (10, 30), 0, 0.8, (255, 255, 255), 2)
    last = now
    cv2.imshow('Emotion detector', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
