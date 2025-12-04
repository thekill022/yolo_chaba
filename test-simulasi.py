import asyncio
import cv2
import base64
import numpy as np
import time
import aiohttp
from ultralytics import YOLO

# --- KONFIGURASI ---
YOLO_POST_URL = "https://103-181-183-233.nevacloud.net/yolo"
MODEL_PATH = "runs/detect/train/weights/best.pt"
TEST_IMAGE = "test.jpg"  # Pastikan file ini ada

last_sent = 0
session = None

# --- FUNGSI UTILITIES (SAMA PERSIS DENGAN KODE ASLI) ---
async def init_session():
    global session
    if session is None:
        session = aiohttp.ClientSession()

async def close_session():
    global session
    if session:
        await session.close()

def check_hsv_correction(image_crop):
    if image_crop.size == 0:
        return None, 0
    hsv = cv2.cvtColor(image_crop, cv2.COLOR_BGR2HSV)
    mean_hue = np.mean(hsv[:, :, 0]) 
    if 35 < mean_hue < 95: # Range Hijau
        return "hijau", mean_hue
    return None, mean_hue

async def send_to_server(label, conf, frame):
    # Kita bypass rate limit khusus untuk testing ini agar kelihatan hasilnya
    # global last_sent
    # now = time.time()
    # if now - last_sent < 1: return
    # last_sent = now

    print(f"🚀 Mencoba mengirim data '{label}' ke server...")
    
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    payload = {
        "label": label,
        "image": img_b64,
        "timestamp": int(time.time() * 1000),
        "confidence": conf,
    }

    try:
        async with session.post(YOLO_POST_URL, json=payload) as resp:
            response_text = await resp.text()
            print(f"✅ SUKSES KIRIM: {response_text}")
    except Exception as e:
        print("❌ POST error:", e)

# --- FUNGSI UTAMA TESTER ---
async def run_static_test():
    await init_session()

    print(f"⏳ Loading model: {MODEL_PATH}...")
    try:
        model = YOLO(MODEL_PATH)
        print("✅ Model loaded!")
    except Exception as e:
        print(f"❌ Gagal load model: {e}")
        return

    # 1. LOAD GAMBAR STATIS
    print(f"📂 Membaca gambar: {TEST_IMAGE}")
    frame = cv2.imread(TEST_IMAGE)
    
    if frame is None:
        print("❌ Error: Gambar tidak ditemukan! Pastikan nama file benar.")
        await close_session()
        return

    # 2. RUN YOLO
    print("🧠 Menjalankan deteksi...")
    results = await asyncio.to_thread(
        model.predict, frame, conf=0.25, verbose=False
    )

    deteksi_ditemukan = False

    for r in results:
        for box in r.boxes:
            deteksi_ditemukan = True
            
            # Ambil data asli
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Debugging awal
            print(f"🔍 Deteksi Awal: {label} ({conf:.2f})")

            # --- LOGIC KOREKSI WARNA ---
            final_label = label
            color_box = (255, 0, 0) # Default Biru

            if label == "biru":
                obj_crop = frame[y1:y2, x1:x2]
                corrected_label, hue_val = check_hsv_correction(obj_crop)
                
                if corrected_label == "hijau":
                    print(f"   ⚠️ KOREKSI BERHASIL: Terbaca 'Biru', dikoreksi jadi 'Hijau' (Hue: {hue_val:.1f})")
                    final_label = "hijau"
                    color_box = (0, 255, 0) # Jadi Hijau
                else:
                    print(f"   ℹ️ Validasi HSV: Tetap Biru (Hue: {hue_val:.1f})")

            elif label == "hijau":
                color_box = (0, 255, 0)

            # --- VISUALISASI DI GAMBAR ---
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_box, 2)
            cv2.putText(frame, f"{final_label} {conf:.2f}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_box, 2)

            # --- SIMULASI KIRIM KE SERVER ---
            if final_label == "hijau" and conf >= 0.6:
                await send_to_server(final_label, conf, frame)
            elif final_label == "biru" and conf >= 0.9:
                await send_to_server(final_label, conf, frame)

    if not deteksi_ditemukan:
        print("⚠️ Tidak ada objek yang terdeteksi di gambar ini.")

    # 3. TAMPILKAN HASIL
    cv2.imshow("Test Simulation Result", frame)
    print("\nTekan tombol apapun di keyboard pada jendela gambar untuk keluar...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    await close_session()

if __name__ == "__main__":
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(run_static_test())