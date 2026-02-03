import os
import numpy as np
from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import io
import base64 # <-- Giữ lại thư viện này để hiển thị ảnh preview

app = Flask(__name__)

# --- CẤU HÌNH THEO CODE CỦA BẠN ---
# Lưu ý: Python chuỗi r"..." giúp tránh lỗi đường dẫn Windows
MODEL_PATH = r"E:\PTDLMXH\flask\cat_dog\model\model.h5"
INPUT_SHAPE = (128, 128) # <-- Đã cập nhật thành 128x128

# Load model
print("Đang load model...")
try:
    model = load_model(MODEL_PATH)
    print(f"Model đã load thành công từ: {MODEL_PATH}")
    # In thử input shape của model để chắc chắn
    print(f"Model Input Shape yêu cầu: {model.input_shape}")
except Exception as e:
    print(f"LỖI LOAD MODEL: {e}")
    print("Hãy kiểm tra lại đường dẫn file .h5")

def prepare_image(img_bytes):
    img = Image.open(io.BytesIO(img_bytes))
    
    # Chuyển sang RGB để tránh lỗi ảnh PNG trong suốt hoặc Grayscale
    if img.mode != "RGB":
        img = img.convert("RGB")
        
    img = img.resize(INPUT_SHAPE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    # --- QUAN TRỌNG: CHIA 255 (RESCALE) ---
    img_array = img_array / 255.0  
    
    return img_array

@app.route("/", methods=["GET"])
def index():
    return render_template("upload.html")

@app.route("/predict", methods=["POST"])
def predict():
    if 'file' not in request.files:
        return "Không có file nào được upload", 400
    
    file = request.files['file']
    
    if file.filename == '':
        return "Chưa chọn file", 400

    try:
        # 1. Đọc file ảnh
        img_bytes = file.read()
        
        # 2. Xử lý ảnh để đưa vào Model
        processed_image = prepare_image(img_bytes)
        
        # 3. Dự đoán
        prediction = model.predict(processed_image)
        
        # --- DEBUG LOG ---
        print("="*30)
        print(f"RAW PREDICTION: {prediction}")
        print("="*30)

        # 4. Logic xử lý kết quả (Sigmoid vs Softmax)
        label = ""
        prob = ""
        is_cat = False
        score_val = 0.0

        # Trường hợp 1: Sigmoid (1 output)
        if prediction.shape[-1] == 1:
            score = float(prediction[0][0])
            score_val = score
            # Logic: < 0.5 là Mèo (Class 0), > 0.5 là Chó (Class 1)
            if score < 0.5:
                label = "LÀ MÈO 🐱 (Class 0)"
                prob = f"{(1-score)*100:.2f}%"
                is_cat = True
            else:
                label = "LÀ CHÓ 🐶 (Class 1)"
                prob = f"{score*100:.2f}%"
                is_cat = False

        # Trường hợp 2: Softmax (2 outputs) -> [[Prob_Meo, Prob_Cho]]
        else:
            class_idx = np.argmax(prediction)
            score = float(prediction[0][class_idx])
            score_val = score
            
            if class_idx == 0:
                label = "LÀ MÈO 🐱 (Class 0)"
                is_cat = True
            else:
                label = "LÀ CHÓ 🐶 (Class 1)"
                is_cat = False
            
            prob = f"{score*100:.2f}%"

        # 5. Xử lý hiển thị ảnh lại cho User (Base64)
        image_base64 = base64.b64encode(img_bytes).decode('utf-8')

        # --- TÍNH NĂNG API (CHO POSTMAN JSON) ---
        # Nếu URL có ?format=json (Ví dụ: http://.../predict?format=json)
        if request.args.get('format') == 'json':
            return jsonify({
                "result": label,
                "probability": prob,
                "raw_score": score_val,
                "is_cat": is_cat
            })
        
        # --- MẶC ĐỊNH: TRẢ VỀ GIAO DIỆN HTML ---
        return render_template("upload.html", 
                               label=label, 
                               probability=prob,
                               image_data=image_base64) # Gửi ảnh lại để hiện preview

    except Exception as e:
        print(f"LỖI XỬ LÝ: {e}")
        return f"Lỗi Server: {str(e)}", 500

if __name__ == "__main__":
    # Nên để debug=True trong quá trình dev để dễ sửa lỗi
    app.run(debug=True, port=5000)