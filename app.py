import os
import pandas as pd
import numpy as np
import requests
from flask import Flask, request, jsonify, render_template
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score as calc_r2

# ─── Flask App ───────────────────────────────────────────────
app = Flask(__name__)

# ─── Load & Preprocess Data ─────────────────────────────────
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'Du_lieu_quan_tra_sua_250_dong.csv')

df = pd.read_csv(CSV_PATH)

# Strip hidden whitespace from column names
df.columns = df.columns.str.strip()

# Mapping binary columns: 'Có' -> 1, 'Không' -> 0
binary_cols = ['Co_cho_ngoi', 'Co_delivery', 'Cho_sinh_vien_ngoi_hoc_lau']
for col in binary_cols:
    df[col] = df[col].str.strip().map({'Có': 1, 'Không': 0})

# Mapping location column
vi_tri_map = {
    'Gần trung tâm thương mại': 5,
    'Gần trường đại học': 4,
    'Khu văn phòng': 3,
    'Mặt tiền đường lớn': 2,
    'Khu dân cư': 1
}
df['Vi_tri'] = df['Vi_tri'].str.strip().map(vi_tri_map)

# ─── Train Model ────────────────────────────────────────────
feature_cols = [
    'Gia_trung_binh_1_ly_VND',
    'Luong_khach_moi_ngay',
    'Vi_tri',
    'Co_cho_ngoi',
    'Co_delivery',
    'So_nhan_vien',
    'Cho_sinh_vien_ngoi_hoc_lau',
    'Dien_tich_quan_m2',
    'So_doi_thu_trong_ban_kinh_500m'
]
target_col = 'Doanh_thu_uoc_tinh_moi_ngay_VND'

X = df[feature_cols].values
y = df[target_col].values

# Train Linear Regression model
lr_model = LinearRegression()
lr_model.fit(X, y)
lr_r2 = calc_r2(y, lr_model.predict(X))
lr_r2_display = f"{lr_r2 * 100:.1f}%"

# Train Random Forest model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X, y)
rf_r2 = calc_r2(y, rf_model.predict(X))
rf_r2_display = f"{rf_r2 * 100:.1f}%"

print(f"[OK] LR model trained on {len(df)} records | R2 = {lr_r2_display}")
print(f"[OK] RF model trained on {len(df)} records | R2 = {rf_r2_display}")

# ─── Routes ─────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', r2_score=rf_r2_display, lr_r2=lr_r2_display, rf_r2=rf_r2_display)


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Map Vi_tri string -> number
        vi_tri_val = vi_tri_map.get(data.get('Vi_tri', '').strip(), 1)

        # Map binary strings -> 0/1
        def to_binary(val):
            if isinstance(val, (int, float)):
                return int(val)
            return 1 if str(val).strip() == 'Có' else 0

        features = [
            float(data['Gia_trung_binh_1_ly_VND']),
            float(data['Luong_khach_moi_ngay']),
            float(vi_tri_val),
            to_binary(data['Co_cho_ngoi']),
            to_binary(data['Co_delivery']),
            float(data['So_nhan_vien']),
            to_binary(data['Cho_sinh_vien_ngoi_hoc_lau']),
            float(data['Dien_tich_quan_m2']),
            float(data['So_doi_thu_trong_ban_kinh_500m'])
        ]

        model_type = data.get('model_type', 'rf')
        if model_type == 'lr':
            prediction = lr_model.predict([features])[0]
            r2_val = lr_r2_display
        else:
            prediction = rf_model.predict([features])[0]
            r2_val = rf_r2_display

        prediction = max(prediction, 0)  # ensure non-negative

        return jsonify({
            'doanh_thu_ngay': round(prediction),
            'doanh_thu_thang': round(prediction * 30),
            'r2_score': r2_val
        })

    except KeyError as e:
        return jsonify({'error': f'Thiếu trường dữ liệu: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/overpass', methods=['POST'])
def proxy_overpass():
    try:
        query = request.form.get('data') or request.json.get('data')
        if not query:
            return jsonify({"error": "No query provided"}), 400
            
        url = 'https://overpass-api.de/api/interpreter'
        headers = {'User-Agent': 'TeaShopApp/1.0'}
        response = requests.post(url, data={'data': query}, headers=headers, timeout=20)
        
        return jsonify(response.json()), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
