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

# note: aturan trapesium manual untuk integrasi numerik tanpa np.trapezoid
def manual_trapz(f_values, grid):
    dy = float(grid[1] - grid[0])
    return float(sum((a + b) * 0.5 * dy for a, b in zip(f_values[:-1], f_values[1:])))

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

    # note: hitung centroid (Center of Gravity) secara manual dengan aturan trapesium
    area = manual_trapz(aggregated, y_grid)
    if area == 0:
        centroid = 0.0
    else:
        moment = manual_trapz(aggregated * y_grid, y_grid)
        centroid = moment / area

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
# note: layout diubah ke "wide" agar 2 grafik IMF bisa tampil berdampingan dengan lega
st.set_page_config(page_title="Fuzzy Logic AC Fan Speed", layout="wide")
st.title("❄️ Fuzzy Logic Controller: AC Fan Speed")
st.write("Menentukan kecepatan kipas AC (Mamdani Max-Min & Centroid) berdasarkan Temperature dan Humidity.")

# note: sidebar untuk input user (default diset ke nilai soal HW#1: 32.9°C dan 64%)
st.sidebar.header("Parameter Input")
temp_input = st.sidebar.slider("Temperature (°C)", 0.0, 50.0, 32.9, 0.1)
hum_input  = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 64.0, 0.5)

# note: jalankan perhitungan fuzzy
fan_speed, res = fuzzy_ac_controller(temp_input, hum_input)
t_l, t_m, t_h = res["temp_mf"]
h_l, h_m, h_h = res["hum_mf"]
a_s, a_m, a_f = res["alphas"]

# note: tampilkan hasil utama
st.metric(label="Output Fan Speed (Y)", value=f"{fan_speed:.4f}")

# note: tampilkan detail fuzzifikasi & inferensi dalam 2 kolom
col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Fuzzification")
    st.write(f"**Temperature ({temp_input}°C):** Low={t_l:.2f}, Med={t_m:.2f}, High={t_h:.2f}")
    st.write(f"**Humidity ({hum_input}%):** Low={h_l:.2f}, Med={h_m:.2f}, High={h_h:.2f}")

with col2:
    st.subheader("2. Hasil Agregasi (Alpha)")
    st.write(f"**FS_Slow:** {a_s:.2f}")
    st.write(f"**FS_Medium:** {a_m:.2f}")
    st.write(f"**FS_Fast:** {a_f:.2f}")

st.divider()

# ==========================================
# 4. GRAFIK IMF (INPUT MEMBERSHIP FUNCTION)
# ==========================================
st.subheader("3. Grafik Input Membership Function (IMF)")
imf_col1, imf_col2 = st.columns(2)

# --- GRAFIK IMF TEMPERATURE ---
with imf_col1:
    fig_t, ax_t = plt.subplots(figsize=(6, 3.5))
    t_grid = np.linspace(0, 50, 501)

    ax_t.plot(t_grid, left_shoulder(t_grid, 10, 20), label='T_Low', color='tab:blue')
    ax_t.plot(t_grid, trimf(t_grid, 15, 25, 35), label='T_Medium', color='tab:orange')
    ax_t.plot(t_grid, right_shoulder(t_grid, 30, 40), label='T_High', color='tab:green')

    # note: garis vertikal penanda posisi input suhu saat ini
    ax_t.axvline(temp_input, color='red', linestyle='--', linewidth=1.5, label=f'Input = {temp_input}°C')

    # note: tandai titik potong yang aktif (> 0) dengan titik merah
    for val, name in [(t_l, 'Low'), (t_m, 'Med'), (t_h, 'High')]:
        if val > 0:
            ax_t.scatter([temp_input], [val], color='red', zorder=5)
            ax_t.annotate(f"{name}: {val:.2f}", (temp_input, val),
                          textcoords="offset points", xytext=(8, 4), fontsize=9, fontweight='bold')

    ax_t.set_title("IMF Temperature")
    ax_t.set_xlim(0, 50)
    ax_t.set_ylim(0, 1.1)
    ax_t.set_xlabel("Temperature (°C)")
    ax_t.set_ylabel("Membership Value (μ)")
    ax_t.grid(True, linestyle=':', alpha=0.6)
    ax_t.legend(loc='upper right', fontsize=8)
    st.pyplot(fig_t)

# --- GRAFIK IMF HUMIDITY ---
with imf_col2:
    fig_h, ax_h = plt.subplots(figsize=(6, 3.5))
    h_grid = np.linspace(0, 100, 501)

    ax_h.plot(h_grid, left_shoulder(h_grid, 20, 40), label='H_Low', color='tab:blue')
    ax_h.plot(h_grid, trimf(h_grid, 30, 50, 70), label='H_Medium', color='tab:orange')
    ax_h.plot(h_grid, right_shoulder(h_grid, 60, 80), label='H_High', color='tab:green')

    # note: garis vertikal penanda posisi input kelembapan saat ini
    ax_h.axvline(hum_input, color='red', linestyle='--', linewidth=1.5, label=f'Input = {hum_input}%')

    # note: tandai titik potong yang aktif (> 0) dengan titik merah
    for val, name in [(h_l, 'Low'), (h_m, 'Med'), (h_h, 'High')]:
        if val > 0:
            ax_h.scatter([hum_input], [val], color='red', zorder=5)
            ax_h.annotate(f"{name}: {val:.2f}", (hum_input, val),
                          textcoords="offset points", xytext=(8, 4), fontsize=9, fontweight='bold')

    ax_h.set_title("IMF Humidity")
    ax_h.set_xlim(0, 100)
    ax_h.set_ylim(0, 1.1)
    ax_h.set_xlabel("Humidity (%)")
    ax_h.set_ylabel("Membership Value (μ)")
    ax_h.grid(True, linestyle=':', alpha=0.6)
    ax_h.legend(loc='upper right', fontsize=8)
    st.pyplot(fig_h)

# ==========================================
# 5. GRAFIK AGREGASI & DEFUZZIFIKASI (CENTROID)
# ==========================================
st.subheader("4. Grafik Agregasi & Defuzzifikasi (Centroid)")
fig, ax = plt.subplots(figsize=(10, 4))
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
