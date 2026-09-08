import numpy as np
import pandas as pd
import torch
import joblib
import os
from sklearn.model_selection import train_test_split

# =========================
# 1. Load dataset asli dan split ulang (sama seperti training)
# =========================
DATASET_PATH = r"D:\semester 7\skripsi\code\xai new\data\crop_recommendation\BackupCrop_Recommendation.csv"
df = pd.read_csv(DATASET_PATH)
df.columns = df.columns.str.strip().str.lower()

feature_names = ['n','p','k','temperature','humidity','ph','rainfall']
X = df[feature_names].values.astype(np.float32)
y = df['label'].values

# Load label encoder yang sudah disimpan
MODEL_DIR = r"D:\semester 7\skripsi\code\xai new\models\pretrained"
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
le = joblib.load(ENCODER_PATH)
y_enc = le.transform(y)

# Split dengan random_state=537 dan stratify untuk mendapatkan test set yang identik
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y_enc,
    test_size=0.25,
    random_state=537,
    stratify=y_enc
)

print(f"Test set size: {len(X_test_raw)}")

# =========================
# 2. Load model dan scaler yang sudah disimpan
# =========================
device = torch.device("cpu")

# Definisikan ulang arsitektur model (harus persis sama dengan training)
class ANN(torch.nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)

# Load checkpoint
MODEL_PATH = os.path.join(MODEL_DIR, "ann_crop_recommendation.pt")
checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)  # ← tambahkan parameter ini
input_dim = checkpoint['input_dim']
num_classes = checkpoint['num_classes']
model = ANN(input_dim, num_classes).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load scaler
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
scaler = joblib.load(SCALER_PATH)

# =========================
# 3. Pilih 15 sampel acak dari test set (seed 42 agar konsisten)
# =========================
np.random.seed(42)
n_samples = 30
indices = np.random.choice(len(X_test_raw), n_samples, replace=False)

# Data asli (belum dinormalisasi) untuk ditampilkan di tabel
sample_inputs_raw = X_test_raw[indices]
sample_labels_true = le.inverse_transform(y_test[indices])  # tanaman aktual

# Normalisasi data untuk prediksi
sample_inputs_norm = scaler.transform(sample_inputs_raw)

# =========================
# 4. Prediksi dengan model
# =========================
with torch.no_grad():
    inputs_t = torch.tensor(sample_inputs_norm, dtype=torch.float32).to(device)
    logits = model(inputs_t)
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

predicted_crops = le.inverse_transform(preds)

# =========================
# 5. Buat tabel hasil
# =========================
df_result = pd.DataFrame({
    'No': range(1, n_samples+1),
    'N (kg/ha)': sample_inputs_raw[:, 0].astype(int),
    'P (kg/ha)': sample_inputs_raw[:, 1].astype(int),
    'K (kg/ha)': sample_inputs_raw[:, 2].astype(int),
    'Suhu (°C)': sample_inputs_raw[:, 3].round(1),
    'Kelembapan (%)': sample_inputs_raw[:, 4].astype(int),
    'pH': sample_inputs_raw[:, 5].round(1),
    'Curah Hujan (mm)': sample_inputs_raw[:, 6].astype(int),
    'Rekomendasi Sistem': predicted_crops,
    'Tanaman Aktual': sample_labels_true,
    'Confidence': confidences.round(4)
})

print("\n=== Tabel Hasil Pengujian Sistem (Test Set) ===")
print(df_result.to_string(index=False))

# Simpan ke CSV untuk dokumentasi
OUTPUT_CSV = os.path.join(MODEL_DIR, "testing_system_results.csv")
df_result.to_csv(OUTPUT_CSV, index=False)
print(f"\nHasil disimpan ke {OUTPUT_CSV}")