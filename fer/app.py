from flask import Flask, render_template, request, make_response, Response
import os
from model import emotion
from PIL import Image
import torch
from torchvision import transforms
from config import device
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")

print("Upload Path =", UPLOAD_FOLDER)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Model Path
model_path = os.path.join(BASE_DIR, "model_saved", "Emotion_Model1.pt")
print("Model Path =", model_path)
print("Exists? ", os.path.exists(model_path))

# Load model
num_classes = 7
class_names = ["surprise", "fear", "disgust", "happy", "sad", "angry", "neutral"]

model = emotion(num_classes=num_classes).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def predict_image(img_path):
    img = Image.open(img_path).convert('RGB')
    img = img.resize((48, 48))
    tensor = val_transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        preds = model(tensor)
        confidence = torch.nn.functional.softmax(preds, dim=1)
        class_idx = torch.argmax(confidence).item()
        prob = float(confidence[0][class_idx])
    return class_names[class_idx], prob

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    filename = None

    if request.method == "POST":
        if "image" not in request.files:
            return "No file uploaded!", 400
        file = request.files["image"]
        if file.filename == "":
            return "No file selected!", 400
        filename = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filename)
        prediction, probability = predict_image(filename)

    theme = request.cookies.get("theme", "light")
    return render_template("index.html", prediction=prediction, prob=probability, image=filename, theme=theme)

@app.route("/toggle-theme", methods=["POST"])
def toggle_theme():
    current_theme = request.cookies.get("theme", "light")
    new_theme = "dark" if current_theme == "light" else "light"
    resp = make_response({"status": "ok", "theme": new_theme})
    resp.set_cookie("theme", new_theme)
    return resp


# Preprocess PIL image for inference

def preprocess_for_inference(pil_img):
    tensor = val_transform(pil_img)
    tensor = tensor.unsqueeze(0)
    return tensor.to(device)


# Camera generator

def gen_frame():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    last_label = "neutral"
    stable_label = "neutral"
    same_count = 0
    THRESHOLD = 5

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            face_pil = Image.fromarray(cv2.resize(face_roi, (48,48)))
            input_tensor = preprocess_for_inference(face_pil)
            with torch.no_grad():
                outputs = model(input_tensor)
                pred_idx = int(outputs.argmax().cpu())
            current_label = class_names[pred_idx]
            if current_label == last_label:
                same_count += 1
            else:
                same_count = 0
            if same_count >= THRESHOLD:
                stable_label = current_label
            last_label = current_label
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, stable_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/camera')
def camera():
    return Response(gen_frame(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    import webbrowser
    webbrowser.open("http://127.0.0.1:5000")
    app.run(debug=True)
