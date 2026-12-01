import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. FUNGSI KEANGGOTAAN (MEMBERSHIP FUNCTIONS)
# ==========================================

# note: fungsi segitiga (triangular) umum untuk domain [a, b, c]
def trimf(x, a, b, c):
    return np.maximum(0, np.minimum((x - a) / (b - a), (c - x) / (c - b)))

# note: fungsi bahu kiri (turun dari 1 ke 0 di antara a dan b)
def left_shoulder(x, a, b):
    return np.clip((b - x) / (b - a), 0, 1)

# note: fungsi bahu kanan (naik dari 0 ke 1 di antara a dan b)
def right_shoulder(x, a, b):
    return np.clip((x - a) / (b - a), 0, 1)

# ==========================================
# 2. LOGIKA FUZZY MAMDANI (MAX-MIN + CENTROID)
# ==========================================
def fuzzy_ac_controller(temp, hum):
    # --- STEP 1: FUZZIFICATION ---
    # note: hitung derajat keanggotaan input Temperature
    t_low = float(left_shoulder(temp, 10, 20))
    t_med = float(trimf(temp, 15, 25, 35))
    t_high = float(right_shoulder(temp, 30, 40))

    # note: hitung derajat keanggotaan input Humidity
    h_low = float(left_shoulder(hum, 20, 40))
    h_med = float(trimf(hum, 30, 50, 70))
    h_high = float(right_shoulder(hum, 60, 80))

    # --- STEP 2: INFERENCE (MAMDANI MAX-MIN) ---
    # note: 9 aturan sesuai tabel Figure 3 (operator AND menggunakan min)
    r1 = min(t_low, h_low)    # -> FS_Slow
    r2 = min(t_low, h_med)    # -> FS_Slow
    r3 = min(t_low, h_high)   # -> FS_Medium
    r4 = min(t_med, h_low)    # -> FS_Slow
    r5 = min(t_med, h_med)    # -> FS_Medium
    r6 = min(t_med, h_high)   # -> FS_Fast
    r7 = min(t_high, h_low)   # -> FS_Medium
    r8 = min(t_high, h_med)   # -> FS_Fast
    r9 = min(t_high, h_high)  # -> FS_Fast

    # note: agregasi per kategori output (operator OR menggunakan max)
    alpha_slow = max(r1, r2, r4)
    alpha_med  = max(r3, r5, r7)
    alpha_fast = max(r6, r8, r9)

    # --- STEP 3: AGGREGATION & DEFUZZIFICATION (CENTROID) ---
    # note: buat grid sumbu-x output Fan Speed [0, 3] dengan resolusi tinggi agar akurat
    y_grid = np.linspace(0, 3.0, 3001)

    # note: kurva OMF asli sebelum dipotong (clipping)
    mf_slow = left_shoulder(y_grid, 1.0, 1.5)
    mf_med  = trimf(y_grid, 1.0, 1.5, 2.0)
    mf_fast = right_shoulder(y_grid, 1.5, 2.0)

    # note: potong (clipping) tiap kurva OMF sesuai nilai alpha masing-masing
    clip_slow = np.minimum(alpha_slow, mf_slow)
    clip_med  = np.minimum(alpha_med, mf_med)
    clip_fast = np.minimum(alpha_fast, mf_fast)

    # note: gabungkan ketiga area terpotong menggunakan operator MAX
    aggregated = np.maximum(clip_slow, np.maximum(clip_med, clip_fast))

    # note: hitung centroid (Center of Gravity) dengan integrasi numerik trapesium (NumPy 2.0+)
    area = np.trapezoid(aggregated, y_grid)
    if area == 0:
        centroid = 0.0
    else:
        centroid = np.trapezoid(aggregated * y_grid, y_grid) / area

    details = {
        "temp_mf": (t_low, t_med, t_high),
        "hum_mf": (h_low, h_med, h_high),
        "alphas": (alpha_slow, alpha_med, alpha_fast),
        "y_grid": y_grid,
        "omf": (mf_slow, mf_med, mf_fast),
        "aggregated": aggregated
    }
    return centroid, details

# ==========================================
# 3. ANTARMUKA STREAMLIT (UI)
# ==========================================
st.set_page_config(page_title="Fuzzy Logic AC Fan Speed", layout="centered")
st.title("❄️ Fuzzy Logic Controller: AC Fan Speed")
st.write("Menentukan kecepatan kipas AC (Mamdani Max-Min & Centroid) berdasarkan Temperature dan Humidity.")

# note: sidebar untuk input user (default diset ke nilai soal HW#1: 32.9°C dan 64%)
st.sidebar.header("Parameter Input")
temp_input = st.sidebar.slider("Temperature (°C)", 0.0, 50.0, 32.9, 0.1)
hum_input  = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 64.0, 0.5)

# note: jalankan perhitungan fuzzy
fan_speed, res = fuzzy_ac_controller(temp_input, hum_input)

# note: tampilkan hasil utama
st.metric(label="Output Fan Speed (Y)", value=f"{fan_speed:.4f}")

# note: tampilkan detail fuzzifikasi & inferensi dalam 2 kolom
col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Fuzzification")
    t_l, t_m, t_h = res["temp_mf"]
    h_l, h_m, h_h = res["hum_mf"]
    st.write(f"**Temperature ({temp_input}°C):** Low={t_l:.2f}, Med={t_m:.2f}, High={t_h:.2f}")
    st.write(f"**Humidity ({hum_input}%):** Low={h_l:.2f}, Med={h_m:.2f}, High={h_h:.2f}")

with col2:
    st.subheader("2. Hasil Agregasi (Alpha)")
    a_s, a_m, a_f = res["alphas"]
    st.write(f"**FS_Slow:** {a_s:.2f}")
    st.write(f"**FS_Medium:** {a_m:.2f}")
    st.write(f"**FS_Fast:** {a_f:.2f}")

# note: visualisasi grafik agregasi dan titik centroid
st.subheader("3. Grafik Agregasi & Defuzzifikasi (Centroid)")
fig, ax = plt.subplots(figsize=(8, 4))
y_grid = res["y_grid"]
mf_s, mf_m, mf_f = res["omf"]

# plot kurva OMF asli (garis putus-putus tipis)
ax.plot(y_grid, mf_s, '--', alpha=0.4, label='FS_Slow')
ax.plot(y_grid, mf_m, '--', alpha=0.4, label='FS_Medium')
ax.plot(y_grid, mf_f, '--', alpha=0.4, label='FS_Fast')

# plot area agregasi yang diarsir
ax.fill_between(y_grid, 0, res["aggregated"], color='skyblue', alpha=0.6, label='Aggregated Area')
ax.plot(y_grid, res["aggregated"], color='blue', linewidth=2)

# plot garis vertikal titik centroid
ax.axvline(fan_speed, color='red', linestyle='-', linewidth=2, label=f'Centroid = {fan_speed:.4f}')

ax.set_xlim(0, 3.0)
ax.set_ylim(0, 1.05)
ax.set_xlabel("Fan Speed")
ax.set_ylabel("Membership Value (μ)")
ax.grid(True, linestyle=':', alpha=0.6)
ax.legend(loc='upper left')

st.pyplot(fig)
