from ultralytics import YOLO
import cv2
import numpy as np

# 1. Load Model
model = YOLO('runs/detect/train/weights/best.pt') 

# Load gambar mentah untuk dianalisis warnanya
image_path = 'test-2.jpg'
frame = cv2.imread(image_path)

# 2. Predict
# show=False, save=False (Kita akan proses manual)
results = model.predict(source=frame, show=False) 

# Loop setiap hasil deteksi
for result in results:
    boxes = result.boxes
    for box in boxes:
        # A. Ambil Koordinat & Label Asli
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        label_yolo = model.names[cls_id] # Label dari YOLO (misal: "biru")
        conf = float(box.conf[0])

        # B. LOGIKA KOREKSI WARNA (HSV Check)
        # Ambil potongan gambar (crop) sesuai kotak deteksi
        obj_crop = frame[y1:y2, x1:x2]
        
        final_label = label_yolo
        box_color = (255, 0, 0) # Default Biru (Format BGR: Blue, Green, Red)

        if obj_crop.size > 0:
            # Ubah ke format warna HSV untuk membaca Hue (Warna Dasar)
            hsv = cv2.cvtColor(obj_crop, cv2.COLOR_BGR2HSV)
            mean_hue = np.mean(hsv[:, :, 0]) # Ambil rata-rata Hue
            
            # --- RUMUS KOREKSI ---
            # Range Hijau di OpenCV biasanya Hue: 35 s/d 85
            # Jika YOLO bilang "biru" TAPI Hue-nya masuk range Hijau -> Ganti Label
            if label_yolo == 'biru' and (35 < mean_hue < 90):
                final_label = 'hijau (fixed)'
                box_color = (0, 255, 0) # Ganti warna kotak jadi Hijau
                print(f"⚠️ KOREKSI: Deteksi Biru diubah ke Hijau (Hue: {mean_hue:.1f})")
            
            # Jika YOLO memang mendeteksi hijau dari awal
            elif label_yolo == 'hijau':
                box_color = (0, 255, 0)

        # C. GAMBAR MANUAL (TIMPA GAMBAR ASLI)
        # Gambar Kotak
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        
        # Gambar Label di atas kotak
        text_label = f"{final_label} {conf:.2f}"
        
        # (Opsional) Bikin background hitam tipis buat tulisan biar kebaca
        (w, h), _ = cv2.getTextSize(text_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), box_color, -1)
        
        # Tulis Text
        cv2.putText(frame, text_label, (x1, y1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

# 4. Tampilkan manual pakai OpenCV
# Note: variable 'frame' sekarang sudah penuh coretan kotak hasil koreksi
cv2.imshow("Hasil Deteksi Mr. Chaba (Corrected)", frame)

print("Tekan tombol apapun di keyboard pada gambar untuk menutup...")

# 5. Tahan window
cv2.waitKey(0) 

cv2.destroyAllWindows()