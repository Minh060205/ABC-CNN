from flask import Flask, render_template, request, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import json
import os

# ===== Load model + labels =====
MODEL_PATH = "cake_cnn.h5"
LABELS_PATH = "cake_labels.json"

model = load_model(MODEL_PATH)
with open(LABELS_PATH, "r", encoding="utf-8") as f:
    class_labels = json.load(f)

IMG_SIZE = (128, 128)

# Description ví dụ cho từng loại bánh
cake_facts = {
    "banh_me": "Bánh mè giòn thơm, vỏ ngoài phủ mè đen, thích hợp dùng cho bữa trà chiều hay dịp lễ truyền thống.",
    "donut": "Donut ngọt mềm, có lớp phủ đường hoặc socola, mang đến cảm giác vừa ăn vừa vui vẻ.",
    "hotdog": "Bánh mì kẹp xúc xích nóng hổi, thơm phức với lớp sốt đặc trưng, món ăn nhanh quen thuộc của nhiều người.",
    "muffin": "Muffin mềm xốp, thơm vị vani hoặc socola, lý tưởng cho bữa sáng đầy năng lượng.",
    "pia": "Bánh pía dẻo ngọt, nhân thơm béo, món bánh truyền thống đặc trưng của Việt Nam.",
    "su_kem": "Bánh su kem Pháp với nhân kem béo ngậy tan chảy trong miệng là món ăn vặt yêu thích của nhiều người..",
    "tart_trung": "Tart trứng vàng ươm, vỏ giòn nhẹ, nhân custard thơm béo, là sự kết hợp hoàn hảo.",
    "banh_mi_bo_toi": "Bánh mì bơ tỏi thơm lừng, mềm bên trong, giòn bên ngoài, ăn kèm bữa chính cực ngon.",
    "bong_lan_cuon": "Bông lan cuộn mềm mại, hương vị phong phú, lý tưởng cho các buổi tiệc hoặc trà chiều.",
    "croissant": "Croissant giòn tan, nhiều lớp, thơm bơ, biểu tượng của ẩm thực Pháp đầy tinh tế."
}

def predict_img(path):
    img = image.load_img(path, target_size=IMG_SIZE)
    x = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)
    probs = model.predict(x, verbose=0)[0]

    idx = int(np.argmax(probs))
    label = class_labels[str(idx)]
    conf = probs[idx] * 100

    prob_list = [
        {"label": class_labels[str(i)], "conf": f"{probs[i]*100:.2f}%"}
        for i in range(len(class_labels))
    ]

    return label, conf, prob_list

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", result=None)

        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", result=None)

        upload_dir = os.path.join("static", "uploads")
        if not os.path.exists(upload_dir):
            os.makedirs(upload_dir)

        filename = file.filename
        filepath = os.path.join(upload_dir, filename)
        file.save(filepath)

        label, conf, probs = predict_img(filepath)
        description = cake_facts.get(label, "No description available.")

        result = {
            "label": label,
            "conf": f"{conf:.2f}%",
            "description": description,
            "img": f"uploads/{filename}",
            "probs": probs
        }

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
