import asyncio
import websockets
import cv2
import base64
import numpy as np
import json
import time
import aiohttp
from ultralytics import YOLO

WS_URL = "wss://103-181-183-233.nevacloud.net/video"
YOLO_POST_URL = "https://103-181-183-233.nevacloud.net/yolo"

MODEL_PATH = "runs/detect/train/weights/best.pt"

last_sent = 0
session = None

async def init_session():
    global session
    if session is None:
        session = aiohttp.ClientSession()

async def send_to_server(label, conf, frame):
    global last_sent
    now = time.time()
    # Rate limit: max 1 request per detik agar server tidak down
    if now - last_sent < 1:
        return
    last_sent = now

    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    if len(img_b64) < 5000:
        return

    payload = {
        "label": label,
        "image": img_b64,
        "timestamp": int(time.time() * 1000),
        "confidence": conf,
    }

    try:
        async with session.post(YOLO_POST_URL, json=payload) as resp:
            print(f"📤 Sent {label}:", await resp.text())
    except Exception as e:
        print("❌ POST error:", e)

# --- FUNGSI TAMBAHAN: CEK WARNA ---
def check_hsv_correction(image_crop):
    """
    Mengembalikan 'hijau' jika rata-rata Hue masuk range hijau.
    Mengembalikan None jika tidak yakin.
    """
    if image_crop.size == 0:
        return None
        
    hsv = cv2.cvtColor(image_crop, cv2.COLOR_BGR2HSV)
    mean_hue = np.mean(hsv[:, :, 0])
    
    if 35 < mean_hue < 95:
        return "hijau", mean_hue
    
    return None, mean_hue

async def run_inference():
    await init_session()

    print("⏳ Loading model...")
    model = YOLO(MODEL_PATH)
    print("✅ Model loaded!")

    async for websocket in websockets.connect(WS_URL):
        try:
            print("🔌 Connected to stream.")

            while True:
                msg = await websocket.recv()

                try:
                    data = json.loads(msg)
                    frame_b64 = data.get("frame")
                    if not frame_b64:
                        continue

                    img_bytes = base64.b64decode(frame_b64)
                    nparr = np.frombuffer(img_bytes, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                except:
                    continue

                if frame is None:
                    continue

                # --------------------------
                # ✨ KIRIM KEMBALI KE HTML (Preview)
                # --------------------------
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                base64_img = base64.b64encode(buf).decode()
                await websocket.send("data:image/jpeg;base64," + base64_img)
                # --------------------------

                results = await asyncio.to_thread(
                    model.predict, frame, conf=0.25, verbose=False
                )

                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        label = model.names[cls_id]
                        
                        x1, y1, x2, y2 = map(int, box.xyxy[0])

                        if label == "biru":
                            obj_crop = frame[y1:y2, x1:x2]
                            
                            corrected_label, hue_val = check_hsv_correction(obj_crop)
                            
                            if corrected_label == "hijau":
                                print(f"⚠️ KOREKSI: YOLO 'biru' ({conf:.2f}) -> OpenCV 'hijau' (Hue: {hue_val:.1f})")
                                label = "hijau"

                        if label == "hijau" and conf >= 0.6:
                            await send_to_server(label, conf, frame)

                        elif label == "biru" and conf >= 0.9:
                            await send_to_server(label, conf, frame)

        except websockets.ConnectionClosed:
            print("⚠️ WS Closed, reconnecting...")
            await asyncio.sleep(2)

if __name__ == "__main__":
    try:
        asyncio.run(run_inference())
    except KeyboardInterrupt:
        print("Program stopped manually")