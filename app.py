# app.py - FIXED VERSION
from flask import Flask, render_template, Response, jsonify, request
import cv2
import threading
import time
from datetime import datetime
import numpy as np
from detector import AnimalDetector
from database import DatabaseManager
from analysis import HealthAnalyzer
import json
import os

app = Flask(__name__)

# Inisialisasi komponen dengan error handling
try:
    detector = AnimalDetector()
    print("✓ Detector initialized successfully")
except Exception as e:
    print(f"✗ Error initializing detector: {e}")
    detector = None

try:
    db_manager = DatabaseManager()
    print("✓ Database manager initialized successfully")
except Exception as e:
    print(f"✗ Error initializing database: {e}")
    db_manager = None

try:
    analyzer = HealthAnalyzer()
    print("✓ Health analyzer initialized successfully")
except Exception as e:
    print(f"✗ Error initializing analyzer: {e}")
    analyzer = None

# Variabel global untuk streaming
camera = None
frame_lock = threading.Lock()
current_frame = None
detection_results = []
last_detection_time = time.time()
analysis_interval = 10  # detik
last_analysis_time = time.time()

# Status aplikasi
app_status = {
    "camera": False,
    "detector": detector is not None,
    "database": db_manager is not None,
    "analyzer": analyzer is not None,
    "last_detection": None
}

# Daftar hewan yang didukung (dari detector.py)
SUPPORTED_ANIMALS = [
    "kucing", "burung","kelinci",
]

def init_camera():
    """Inisialisasi kamera CCTV"""
    global camera, app_status
    
    # Coba berbagai sumber kamera
    sources = [
        "test_videos/sample.mp4"  # Another video file
    ]
    
    for source in sources:
        try:
            cap = cv2.VideoCapture(source)
            if isinstance(source, int):
                print(f"  Mencoba kamera USB index {source}...")
            else:
                print(f"  Mencoba sumber: {source}...")
            
            time.sleep(1)  # Beri waktu untuk inisialisasi
            
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"✓ Kamera berhasil dibuka: {source}")
                    camera = cap
                    
                    # Set resolusi
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    
                    app_status["camera"] = True
                    return True
                else:
                    cap.release()
                    print(f"  Tidak bisa membaca frame dari {source}")
            else:
                print(f"  Tidak bisa membuka {source}")
                
        except Exception as e:
            print(f"  Error dengan sumber {source}: {e}")
    
    print("✗ Tidak ada kamera yang bisa dibuka")
    print("  Menggunakan mode demo...")
    
    # Buat kamera dummy untuk demo
    app_status["camera"] = False
    camera = None
    return False

def generate_frames():
    """Generator untuk video streaming"""
    global current_frame
    
    while True:
        with frame_lock:
            if current_frame is None:
                # Frame demo jika tidak ada deteksi
                demo_frame = create_demo_frame()
                _, buffer = cv2.imencode('.jpg', demo_frame)
                frame_bytes = buffer.tobytes()
            else:
                _, buffer = cv2.imencode('.jpg', current_frame)
                frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

def create_demo_frame():
    """Buat frame demo untuk testing"""
    frame = np.ones((720, 1280, 3), dtype=np.uint8) * 50
    
    # Tambahkan grid
    for i in range(0, 1280, 50):
        cv2.line(frame, (i, 0), (i, 720), (70, 70, 70), 1)
    for i in range(0, 720, 50):
        cv2.line(frame, (0, i), (1280, i), (70, 70, 70), 1)
    
    # Tambahkan informasi status
    cv2.putText(frame, "MODE DEMO - ANIMAL DETECTION SYSTEM", (300, 100),
               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    
    cv2.putText(frame, "Status:", (50, 200),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    status_y = 240
    for key, value in app_status.items():
        if key != "last_detection":
            status_text = f"  {key}: {'✓' if value else '✗'}"
            color = (0, 255, 0) if value else (0, 0, 255)
            cv2.putText(frame, status_text, (50, status_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            status_y += 30
    
    # Tambahkan daftar hewan yang dideteksi
    if detection_results:
        cv2.putText(frame, "Hewan yang terdeteksi:", (50, 400),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        animal_list = {}
        for det in detection_results:
            animal = det['animal_type']
            if animal in animal_list:
                animal_list[animal] += 1
            else:
                animal_list[animal] = 1
        
        list_y = 440
        for animal, count in animal_list.items():
            cv2.putText(frame, f"  • {animal}: {count}", (70, list_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            list_y += 30
    else:
        cv2.putText(frame, "Tidak ada hewan terdeteksi", (50, 400),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # Tambahkan timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, f"Timestamp: {timestamp}", (50, 680),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    
    return frame

def detection_thread():
    """Thread untuk deteksi real-time"""
    global current_frame, detection_results, last_detection_time, last_analysis_time, app_status
    
    if detector is None:
        print("✗ Detector tidak tersedia, thread deteksi dihentikan")
        return
    
    print("✓ Thread deteksi dimulai")
    
    frame_count = 0
    fps_counter = time.time()
    fps = 0
    
    while True:
        try:
            frame_start = time.time()
            frame_count += 1
            
            # Hitung FPS
            if time.time() - fps_counter > 1:
                fps = frame_count
                frame_count = 0
                fps_counter = time.time()
            
            # Capture frame dari kamera atau buat frame demo
            if camera is not None and camera.isOpened():
                ret, frame = camera.read()
                if not ret:
                    print("✗ Gagal membaca frame dari kamera")
                    time.sleep(0.5)
                    
                    # Coba reconnect
                    try:
                        camera.release()
                        time.sleep(1)
                        init_camera()
                    except:
                        pass
                    continue
            else:
                # Buat frame demo dengan hewan dummy
                frame = create_detection_demo_frame()
            
            # Resize jika terlalu besar
            if frame.shape[1] > 1280:
                scale = 1280 / frame.shape[1]
                new_width = 1280
                new_height = int(frame.shape[0] * scale)
                frame = cv2.resize(frame, (new_width, new_height))
            
            # Deteksi hewan
            detections = []
            try:
                detections = detector.detect_animals(frame)
            except Exception as e:
                print(f"✗ Error deteksi: {e}")
            
            # Visualisasi hasil deteksi
            visualized_frame = frame.copy()
            if detections:
                try:
                    visualized_frame = detector.visualize_detections(frame.copy(), detections)
                except Exception as e:
                    print(f"✗ Error visualisasi: {e}")
                    visualized_frame = frame.copy()
            
            # Tambahkan overlay status
            h, w = visualized_frame.shape[:2]
            cv2.putText(visualized_frame, f"FPS: {fps}", (w - 150, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(visualized_frame, f"Deteksi: {len(detections)}", (w - 150, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Update global frame
            with frame_lock:
                current_frame = visualized_frame
                detection_results = detections
            
            # Simpan ke database jika ada deteksi
            if detections and db_manager is not None:
                try:
                    save_detection_to_db(detections)
                    last_detection_time = time.time()
                    app_status["last_detection"] = datetime.now().strftime("%H:%M:%S")
                    
                    # Print summary setiap 10 deteksi
                    if len(detections) > 0 and frame_count % 10 == 0:
                        print(f"✓ Deteksi frame {frame_count}: {len(detections)} hewan")
                        for det in detections[:3]:  # Tampilkan 3 pertama
                            print(f"  • {det['animal_type']} ({det['confidence']:.2f})")
                except Exception as e:
                    print(f"✗ Error menyimpan ke database: {e}")
            
            # Analisis kesehatan secara berkala
            current_time = time.time()
            if current_time - last_analysis_time > analysis_interval and analyzer is not None:
                try:
                    perform_health_analysis()
                    last_analysis_time = current_time
                except Exception as e:
                    print(f"✗ Error analisis kesehatan: {e}")
            
            # Kontrol FPS
            processing_time = time.time() - frame_start
            target_fps = 10 if camera is None else 30
            sleep_time = max(0.001, (1.0/target_fps) - processing_time)
            time.sleep(sleep_time)
            
        except Exception as e:
            print(f"✗ Error dalam thread deteksi: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(1)

def create_detection_demo_frame():
    """Buat frame demo dengan hewan acak untuk testing"""
    import random
    
    # Buat frame dasar
    frame = np.ones((720, 1280, 3), dtype=np.uint8) * 40
    
    # Tambahkan latar belakang
    cv2.rectangle(frame, (0, 0), (1280, 720), (50, 50, 50), -1)
    
    # Tambahkan beberapa "hewan" acak
    animals_to_draw = random.sample(SUPPORTED_ANIMALS[:10], min(3, len(SUPPORTED_ANIMALS[:10])))
    
    animal_colors = {
        "kucing": (0, 255, 0),
        "burung": (0, 255, 255),
        "kelinci": (255, 182, 193),
    }
    
    positions = [
        (200, 200, 400, 400),
        (600, 300, 800, 500),
        (900, 150, 1100, 350),
        (300, 450, 500, 650)
    ]
    
    for i, animal in enumerate(animals_to_draw):
        if i >= len(positions):
            break
            
        x1, y1, x2, y2 = positions[i]
        color = animal_colors.get(animal, (255, 255, 255))
        
        # Gambar "bounding box"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        
        # Gambar label
        label = f"{animal} {random.uniform(0.7, 0.95):.2f}"
        cv2.putText(frame, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Gambar "keypoints" acak
        for j in range(5):
            kp_x = random.randint(x1 + 20, x2 - 20)
            kp_y = random.randint(y1 + 20, y2 - 20)
            cv2.circle(frame, (kp_x, kp_y), 4, (0, 0, 255), -1)
    
    # Tambahkan info
    cv2.putText(frame, "MODE DEMO - DETEKSI HEWAN", (400, 50),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, f"Waktu: {timestamp}", (50, 680),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    
    return frame

def save_detection_to_db(detections):
    """Simpan hasil deteksi ke database"""
    if db_manager is None:
        return
    
    for det in detections:
        try:
            # Hitung tingkat aktivitas
            activity_score = detector.calculate_activity_score(det['keypoints'])
            
            # Deteksi apakah sedang makan (sederhana)
            is_eating = detect_eating_behavior(det['keypoints'], det['animal_type'])
            
            # Konversi bbox dan keypoints ke JSON
            bbox_json = json.dumps(det['bbox'])
            keypoints_json = json.dumps(det['keypoints'])
            
            # Simpan ke database
            detection_id = db_manager.save_detection(
                animal_class=det['animal_type'],
                confidence=float(det['confidence']),
                bbox_coords=det['bbox'],
                keypoints=det['keypoints'],
                pose="berdiri",  # Default pose
                movement_pattern="normal",  # Default movement
                health_status="sehat"  # Default health
            )
            
            if detection_id:
                print(f"✓ Deteksi disimpan: {det['animal_type']} (ID: {detection_id})")
            
            # Jika sedang makan, simpan juga sebagai deteksi makan
            if is_eating:
                db_manager.save_eating_detection(
                    animal_class=det['animal_type'],
                    bbox_coords=det['bbox'],
                    keypoints=det['keypoints']
                )
                print(f"✓ Deteksi makan: {det['animal_type']}")
                
        except Exception as e:
            print(f"✗ Error menyimpan deteksi {det['animal_type']}: {e}")

def detect_eating_behavior(keypoints, animal_type):
    """Deteksi sederhana apakah hewan sedang makan"""
    if not keypoints or len(keypoints) < 5:
        return False
    
    # Untuk hewan dengan keypoints hidung (index 0)
    if len(keypoints) > 0:
        nose_conf = keypoints[0][2] if keypoints[0][2] > 0 else 0
        
        # Jika confidence hidung tinggi, mungkin sedang makan
        if nose_conf > 0.5:
            # Cek posisi kepala (untuk mamalia)
            if animal_type in ["kucing", "anjing", "kelinci", "hamster"]:
                if len(keypoints) > 3:
                    head_y = keypoints[0][1]  # Posisi Y hidung
                    # Jika kepala di posisi bawah, mungkin sedang makan
                    return head_y > 300  # Threshold sederhana
    
    return False

def perform_health_analysis():
    """Analisis kesehatan berdasarkan data terbaru"""
    if analyzer is None or db_manager is None:
        return
    
    try:
        # Ambil deteksi terakhir dari semua hewan
        all_animals = SUPPORTED_ANIMALS[:10]  # Ambil 10 hewan pertama untuk demo
        
        for animal_type in all_animals:
            try:
                # Dapatkan deteksi terakhir untuk hewan ini
                recent_detections = db_manager.get_recent_detections(animal_type, limit=10)
                
                if recent_detections and len(recent_detections) >= 3:
                    # Konversi format deteksi
                    formatted_detections = []
                    for det in recent_detections:
                        formatted_detections.append({
                            'animal_type': det['jenis_hewan'],
                            'confidence': det['tingkat_kepercayaan'],
                            'activity_score': det.get('tingkat_aktivitas', 0.5),
                            'is_eating': det.get('is_eating', False),
                            'waktu_deteksi': det.get('timestamp_deteksi', datetime.now()),
                            'keypoints': json.loads(det['pose_keypoints']) if 'pose_keypoints' in det else [],
                            'bbox': json.loads(det['bounding_box']) if 'bounding_box' in det else [0, 0, 100, 100]
                        })
                    
                    # Analisis kesehatan
                    health_result = analyzer.analyze_health(formatted_detections)
                    
                    # Analisis pola makan
                    eating_pattern = analyzer.analyze_eating_pattern(formatted_detections)
                    
                    # Tentukan kesehatan final
                    final_health = analyzer.determine_final_health(health_result, eating_pattern)
                    
                    print(f"✓ Analisis kesehatan untuk {animal_type}: {final_health['status']}")
                    
            except Exception as e:
                print(f"✗ Error analisis untuk {animal_type}: {e}")
                continue
                
    except Exception as e:
        print(f"✗ Error dalam analisis kesehatan: {e}")

def get_animal_display_info(animal_type):
    """Dapatkan informasi tampilan untuk hewan"""
    display_info = {
        "kucing": {
            "display_name": "Kucing",
            "icon": "🐱",
            "category": "Mamalia",
            "description": "Hewan peliharaan yang lincah dan mandiri",
            "color": "#00FF00"
        },
        "burung": {
            "display_name": "Burung",
            "icon": "🐦",
            "category": "Unggas",
            "description": "Hewan bersayap dan berkicau",
            "color": "#00FFFF"
        },
        "kelinci": {
            "display_name": "Kelinci",
            "icon": "🐰",
            "category": "Mamalia",
            "description": "Hewan herbivora yang lincah",
            "color": "#FFB6C1"
        }
    }
    
    # Default jika hewan tidak ditemukan
    default_info = {
        "display_name": animal_type.capitalize(),
        "icon": "🐾",
        "category": "Hewan",
        "description": f"Hewan jenis {animal_type}",
        "color": "#808080"
    }
    
    return display_info.get(animal_type.lower(), default_info)

# ==================== ROUTES FLASK ====================

@app.route('/')
def index():
    """Halaman utama dashboard"""
    return render_template('index.html', 
                         title='Dashboard Monitoring Hewan',
                         status=app_status,
                         supported_animals=SUPPORTED_ANIMALS[:15])

@app.route('/video_feed')
def video_feed():
    """Streaming video"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def api_status():
    """API untuk status sistem"""
    return jsonify({
        "status": "online",
        "timestamp": datetime.now().isoformat(),
        "components": app_status,
        "detections": len(detection_results),
        "supported_animals": len(SUPPORTED_ANIMALS)
    })

@app.route('/api/detections')
def api_detections():
    """API untuk deteksi terbaru"""
    try:
        formatted_detections = []
        for det in detection_results[:10]:  # Batasi 10 terbaru
            formatted_detections.append({
                "animal": det['animal_type'],
                "confidence": det['confidence'],
                "bbox": det['bbox'],
                "timestamp": det['timestamp'].isoformat() if hasattr(det['timestamp'], 'isoformat') else str(det['timestamp']),
                "keypoints_count": len(det['keypoints']),
                "display_info": get_animal_display_info(det['animal_type'])
            })
        
        return jsonify({
            "count": len(detection_results),
            "detections": formatted_detections,
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            "error": str(e),
            "count": 0,
            "detections": []
        })

@app.route('/api/animal/<animal_type>')
def api_animal_info(animal_type):
    """API untuk informasi hewan spesifik"""
    try:
        display_info = get_animal_display_info(animal_type)
        
        # Hitung statistik dari deteksi terkini
        animal_detections = [d for d in detection_results if d['animal_type'] == animal_type]
        
        if animal_detections:
            avg_confidence = sum([d['confidence'] for d in animal_detections]) / len(animal_detections)
            latest_detection = max(animal_detections, key=lambda x: x['timestamp'])
        else:
            avg_confidence = 0
            latest_detection = None
        
        return jsonify({
            "animal": animal_type,
            "display_info": display_info,
            "statistics": {
                "total_detections": len(animal_detections),
                "average_confidence": avg_confidence,
                "last_detected": latest_detection['timestamp'].isoformat() if latest_detection else None
            },
            "supported": animal_type.lower() in [a.lower() for a in SUPPORTED_ANIMALS]
        })
    except Exception as e:
        return jsonify({
            "error": str(e),
            "animal": animal_type
        })

@app.route('/api/health')
def api_health():
    """API untuk status kesehatan"""
    try:
        if analyzer is None or db_manager is None:
            return jsonify({
                "status": "analyzer_not_available",
                "message": "Health analyzer tidak tersedia"
            })
        
        # Dapatkan data terbaru dari database
        health_summary = db_manager.get_health_summary("kucing")  # Contoh untuk kucing
        
        return jsonify({
            "status": "success",
            "summary": health_summary,
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        })

@app.route('/api/supported_animals')
def api_supported_animals():
    """API untuk daftar hewan yang didukung"""
    try:
        # Kelompokkan hewan berdasarkan kategori
        categories = {
            "Peliharaan": ["kucing", "kelinci", "hamster", "burung"]
        }
        
        # Buat daftar hewan dengan informasi lengkap
        animals_list = []
        for category, animals in categories.items():
            for animal in animals:
                if animal in SUPPORTED_ANIMALS:
                    info = get_animal_display_info(animal)
                    animals_list.append({
                        "name": animal,
                        "category": category,
                        "display_name": info["display_name"],
                        "icon": info["icon"],
                        "description": info["description"]
                    })
        
        return jsonify({
            "total": len(SUPPORTED_ANIMALS),
            "categories": categories,
            "animals": animals_list
        })
    except Exception as e:
        return jsonify({
            "error": str(e),
            "total": 0,
            "animals": []
        })

@app.route('/api/test_detection')
def api_test_detection():
    """API untuk testing deteksi"""
    try:
        # Buat frame demo
        test_frame = create_detection_demo_frame()
        
        # Deteksi hewan
        if detector is not None:
            detections = detector.detect_animals(test_frame)
            
            return jsonify({
                "status": "success",
                "detections": len(detections),
                "animals": [d['animal_type'] for d in detections],
                "timestamp": datetime.now().isoformat()
            })
        else:
            return jsonify({
                "status": "detector_not_available",
                "message": "Detector tidak tersedia"
            })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        })

@app.route('/history')
def history_page():
    """Halaman riwayat"""
    return render_template('history.html', 
                         title='Riwayat Deteksi',
                         animals=SUPPORTED_ANIMALS[:20])

@app.route('/schedule')
def schedule_page():
    """Halaman jadwal"""
    return render_template('schedule.html', 
                         title='Jadwal Makan/Minum',
                         animals=SUPPORTED_ANIMALS[:15])

@app.route('/animals')
def animals_page():
    """Halaman daftar hewan"""
    return render_template('animals.html',
                         title='Daftar Hewan',
                         supported_animals=SUPPORTED_ANIMALS)

@app.route('/dashboard')
def dashboard_page():
    """Halaman dashboard lengkap"""
    # Hitung statistik
    total_detections = len(detection_results)
    unique_animals = len(set([d['animal_type'] for d in detection_results]))
    
    return render_template('dashboard.html',
                         title='Dashboard Lengkap',
                         total_detections=total_detections,
                         unique_animals=unique_animals,
                         app_status=app_status,
                         detection_results=detection_results[:5])

# ==================== MAIN EXECUTION ====================

if __name__ == '__main__':
    print("=" * 50)
    print("ANIMAL DETECTION MONITORING SYSTEM")
    print("=" * 50)
    
    # Cek folder model
    model_path = "animal_models"
    if not os.path.exists(model_path):
        print(f"✗ Folder '{model_path}' tidak ditemukan")
        print("  Buat folder dan tambahkan model YOLO (best.pt)")
        os.makedirs(model_path, exist_ok=True)
        print(f"  ✓ Folder '{model_path}' dibuat")
    
    # Inisialisasi kamera
    print("\n[1] Inisialisasi Kamera...")
    init_camera()
    
    print(f"\n[2] Status Sistem:")
    for key, value in app_status.items():
        status_icon = "✓" if value else "✗"
        print(f"  {status_icon} {key}: {value}")
    
    print(f"\n[3] Hewan yang didukung: {len(SUPPORTED_ANIMALS)} jenis")
    print("  " + ", ".join(SUPPORTED_ANIMALS[:10]) + "...")
    
    print("\n[4] Memulai thread deteksi...")
    detection_thread = threading.Thread(target=detection_thread, daemon=True)
    detection_thread.start()
    
    print("\n[5] Starting Flask server...")
    print("    URL: http://localhost:5000")
    print("    Dashboard: http://localhost:5000/dashboard")
    print("    API Status: http://localhost:5000/api/status")
    print("    API Detections: http://localhost:5000/api/detections")
    print("\n" + "=" * 50)
    
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True, use_reloader=False)