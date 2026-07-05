from flask import Flask, render_template, request
import pickle
import os
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# 1. Load Model ANN dan Scaler yang sudah dilatih
# Pastikan nama file ini sama persis dengan yang kamu download dari Colab
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = load_model(os.path.join(BASE_DIR, "model_ann.h5"))

with open(os.path.join(BASE_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)

# Rute utama (Halaman Form)
@app.route('/')
def home():
    return render_template('index.html')

# Rute untuk memproses prediksi
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Mengambil input dari form HTML (nama 'name' harus sama dengan di index.html)
        temp = float(request.form['temp'])
        rain = float(request.form['rain_1h'])
        snow = float(request.form['snow_1h'])
        clouds = float(request.form['clouds_all'])
        hour = float(request.form['hour'])
        day = float(request.form['day'])
        
        # Mengubah input menjadi array untuk model
        input_data = np.array([[temp, rain, snow, clouds, hour, day]])
        
        # Normalisasi data (menggunakan scaler yang sama saat training)
        input_scaled = scaler.transform(input_data)
        
        # Melakukan prediksi
        prediction_probs = model.predict(input_scaled)
        predicted_class = np.argmax(prediction_probs, axis=1)[0]
        
        # Mapping hasil prediksi ke kategori dan rentang volume
        kategori = ['Lancar', 'Sedang', 'Macet']
        ranges = ['< 2.000', '2.000 - 3.999', '>= 4.000']
        
        hasil = kategori[predicted_class]
        estimasi = ranges[predicted_class]
        
        # Mengirim hasil ke HTML
        return render_template('index.html', 
                               prediction_text=f'Kondisi: {hasil}',
                               volume_text=f'Estimasi Volume: {estimasi} kendaraan/jam')
    
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
