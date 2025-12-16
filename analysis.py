# analysis.py
import numpy as np
from datetime import datetime, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

class HealthAnalyzer:
    def __init__(self, model_path="health_model.pkl"):
        """
        Inisialisasi analyzer kesehatan dengan machine learning
        """
        self.model_path = model_path
        self.scaler = StandardScaler()
        
        # Threshold untuk klasifikasi
        self.health_thresholds = {
            'sehat': 0.7,
            'kurang_sehat': 0.4,
            'sakit': 0.0
        }
        
        # Load atau buat model ML
        self.ml_model = self._load_or_create_model()
        
        # Waktu makan normal
        self.normal_eating_times = {
            'pagi': time(6, 0, 0),   # 06:00 - 09:00
            'siang': time(12, 0, 0), # 12:00 - 14:00
            'sore': time(17, 0, 0)   # 17:00 - 19:00
        }
        
        # Hewan nokturnal
        self.nocturnal_animals = ['hamster', 'tikus', 'kelelawar']
    
    def _load_or_create_model(self):
        """
        Load model ML atau buat baru jika belum ada
        """
        try:
            if os.path.exists(self.model_path):
                model = joblib.load(self.model_path)
                print(f"Model ML berhasil dimuat dari {self.model_path}")
            else:
                # Buat model Random Forest baru
                model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42
                )
                print("Model Random Forest baru dibuat")
            
            return model
        except Exception as e:
            print(f"Error loading ML model: {e}")
            # Fallback ke model sederhana
            return None
    
    def analyze_health(self, detections):
        """
        Analisis kesehatan berdasarkan data deteksi
        
        Args:
            detections: List deteksi hewan
            
        Returns:
            Dictionary hasil analisis
        """
        if not detections:
            return {
                'sehat_percent': 0,
                'kurang_sehat_percent': 0,
                'sakit_percent': 0,
                'status': 'tidak_terdeteksi'
            }
        
        # Ekstrak fitur dari deteksi
        features = self._extract_features(detections)
        
        # Klasifikasi menggunakan ML model jika ada
        if self.ml_model is not None and len(features) > 0:
            try:
                # Scale features
                if hasattr(self.scaler, 'mean_'):
                    features_scaled = self.scaler.transform([features])
                else:
                    self.scaler.fit([features])
                    features_scaled = self.scaler.transform([features])
                
                # Prediksi
                prediction = self.ml_model.predict(features_scaled)[0]
                confidence = np.max(self.ml_model.predict_proba(features_scaled))
                
                status_map = {0: 'sakit', 1: 'kurang_sehat', 2: 'sehat'}
                status = status_map.get(prediction, 'unknown')
                
                # Hitung persentase berdasarkan confidence
                if status == 'sehat':
                    sehat_percent = confidence * 100
                    kurang_sehat_percent = (1 - confidence) * 50
                    sakit_percent = (1 - confidence) * 50
                elif status == 'kurang_sehat':
                    sehat_percent = (1 - confidence) * 50
                    kurang_sehat_percent = confidence * 100
                    sakit_percent = (1 - confidence) * 50
                else:  # sakit
                    sehat_percent = (1 - confidence) * 50
                    kurang_sehat_percent = (1 - confidence) * 50
                    sakit_percent = confidence * 100
                
            except Exception as e:
                print(f"ML prediction error: {e}")
                # Fallback ke metode rule-based
                return self._rule_based_analysis(detections)
        else:
            # Gunakan metode rule-based
            return self._rule_based_analysis(detections)
        
        # Normalisasi persentase
        total = sehat_percent + kurang_sehat_percent + sakit_percent
        if total > 0:
            sehat_percent = (sehat_percent / total) * 100
            kurang_sehat_percent = (kurang_sehat_percent / total) * 100
            sakit_percent = (sakit_percent / total) * 100
        
        return {
            'sehat_percent': round(sehat_percent, 1),
            'kurang_sehat_percent': round(kurang_sehat_percent, 1),
            'sakit_percent': round(sakit_percent, 1),
            'status': status,
            'confidence': float(confidence) if 'confidence' in locals() else 0.5
        }
    
    def _extract_features(self, detections):
        """
        Ekstrak fitur dari data deteksi untuk ML
        
        Args:
            detections: List deteksi hewan
            
        Returns:
            Array fitur
        """
        features = []
        
        if not detections:
            return np.zeros(10)  # Return array kosong
        
        # 1. Rata-rata aktivitas
        activities = [d.get('activity_score', 0) for d in detections]
        avg_activity = np.mean(activities) if activities else 0
        
        # 2. Variasi aktivitas
        activity_var = np.var(activities) if len(activities) > 1 else 0
        
        # 3. Persentase deteksi makan
        eating_count = sum(1 for d in detections if d.get('is_eating', False))
        eating_percent = eating_count / len(detections) if detections else 0
        
        # 4. Rata-rata confidence deteksi
        confidences = [d.get('confidence', 0) for d in detections]
        avg_confidence = np.mean(confidences) if confidences else 0
        
        # 5. Frekuensi deteksi per menit
        if len(detections) > 1:
            times = [d.get('waktu_deteksi') for d in detections if 'waktu_deteksi' in d]
            if times:
                try:
                    time_diffs = [(times[i+1] - times[i]).total_seconds() 
                                 for i in range(len(times)-1)]
                    avg_frequency = 60 / np.mean(time_diffs) if np.mean(time_diffs) > 0 else 0
                except:
                    avg_frequency = 0
            else:
                avg_frequency = len(detections) / 10  # Estimasi
        else:
            avg_frequency = 0
        
        # 6. Konsistensi pose (variance keypoint positions)
        keypoint_variances = []
        for det in detections:
            if 'keypoints' in det and det['keypoints']:
                kps = det['keypoints']
                x_coords = [kp[0] for kp in kps if kp[2] > 0.3]
                y_coords = [kp[1] for kp in kps if kp[2] > 0.3]
                if x_coords and y_coords:
                    var_x = np.var(x_coords)
                    var_y = np.var(y_coords)
                    keypoint_variances.append((var_x + var_y) / 2)
        
        pose_consistency = np.mean(keypoint_variances) if keypoint_variances else 0
        
        # 7. Rasio keypoint terdeteksi
        keypoint_ratios = []
        for det in detections:
            if 'keypoints' in det and det['keypoints']:
                total_kps = len(det['keypoints'])
                detected_kps = sum(1 for kp in det['keypoints'] if kp[2] > 0.3)
                keypoint_ratios.append(detected_kps / total_kps if total_kps > 0 else 0)
        
        avg_keypoint_ratio = np.mean(keypoint_ratios) if keypoint_ratios else 0
        
        # 8. Waktu aktivitas (siang/malam)
        daytime_count = 0
        for det in detections:
            if 'waktu_deteksi' in det:
                det_time = det['waktu_deteksi']
                if isinstance(det_time, str):
                    try:
                        det_time = datetime.strptime(det_time, "%Y-%m-%d %H:%M:%S")
                    except:
                        continue
                
                hour = det_time.hour if hasattr(det_time, 'hour') else 12
                if 6 <= hour <= 18:  # Siang hari
                    daytime_count += 1
        
        daytime_ratio = daytime_count / len(detections) if detections else 0.5
        
        # 9. Variasi bounding box size
        bbox_sizes = []
        for det in detections:
            if 'bbox' in det:
                x1, y1, x2, y2 = det['bbox']
                size = (x2 - x1) * (y2 - y1)
                bbox_sizes.append(size)
        
        bbox_size_var = np.var(bbox_sizes) if len(bbox_sizes) > 1 else 0
        
        # 10. Persentase deteksi dengan confidence tinggi
        high_conf_count = sum(1 for d in detections if d.get('confidence', 0) > 0.7)
        high_conf_ratio = high_conf_count / len(detections) if detections else 0
        
        features = [
            avg_activity,
            activity_var,
            eating_percent,
            avg_confidence,
            avg_frequency,
            pose_consistency,
            avg_keypoint_ratio,
            daytime_ratio,
            bbox_size_var,
            high_conf_ratio
        ]
        
        return np.array(features)
    
    def _rule_based_analysis(self, detections):
        """
        Analisis berbasis aturan (fallback jika ML tidak tersedia)
        
        Args:
            detections: List deteksi hewan
            
        Returns:
            Dictionary hasil analisis
        """
        if not detections:
            return {
                'sehat_percent': 0,
                'kurang_sehat_percent': 0,
                'sakit_percent': 0,
                'status': 'tidak_terdeteksi'
            }
        
        # Hitung metrik kesehatan
        total = len(detections)
        
        # 1. Aktivitas rata-rata
        activities = [d.get('activity_score', 0) for d in detections]
        avg_activity = np.mean(activities) if activities else 0
        
        # 2. Persentase makan
        eating_count = sum(1 for d in detections if d.get('is_eating', False))
        eating_percent = eating_count / total
        
        # 3. Confidence rata-rata
        confidences = [d.get('confidence', 0) for d in detections]
        avg_confidence = np.mean(confidences) if confidences else 0
        
        # Hitung skor kesehatan
        health_score = (avg_activity * 0.4 + 
                       eating_percent * 0.3 + 
                       avg_confidence * 0.3)
        
        # Klasifikasi berdasarkan skor
        if health_score >= self.health_thresholds['sehat']:
            status = 'sehat'
            sehat_percent = 70 + (health_score * 30)
            kurang_sehat_percent = 20 - (health_score * 10)
            sakit_percent = 10 - (health_score * 5)
        elif health_score >= self.health_thresholds['kurang_sehat']:
            status = 'kurang_sehat'
            sehat_percent = 30
            kurang_sehat_percent = 50 + (health_score * 20)
            sakit_percent = 20
        else:
            status = 'sakit'
            sehat_percent = 10
            kurang_sehat_percent = 30
            sakit_percent = 60 + (health_score * 40)
        
        # Normalisasi
        total_percent = sehat_percent + kurang_sehat_percent + sakit_percent
        if total_percent > 0:
            sehat_percent = (sehat_percent / total_percent) * 100
            kurang_sehat_percent = (kurang_sehat_percent / total_percent) * 100
            sakit_percent = (sakit_percent / total_percent) * 100
        
        return {
            'sehat_percent': round(sehat_percent, 1),
            'kurang_sehat_percent': round(kurang_sehat_percent, 1),
            'sakit_percent': round(sakit_percent, 1),
            'status': status,
            'confidence': float(health_score)
        }
    
    def analyze_eating_pattern(self, detections):
        """
        Analisis pola makan hewan
        
        Args:
            detections: List deteksi hewan
            
        Returns:
            Dictionary pola makan
        """
        if not detections:
            return {
                'pattern_consistent': False,
                'eating_times': [],
                'total_eating_events': 0,
                'score': 0
            }
        
        # Filter deteksi makan
        eating_detections = [d for d in detections if d.get('is_eating', False)]
        
        if not eating_detections:
            return {
                'pattern_consistent': False,
                'eating_times': [],
                'total_eating_events': 0,
                'score': 0
            }
        
        # Ekstrak waktu makan
        eating_times = []
        for det in eating_detections:
            if 'waktu_deteksi' in det:
                det_time = det['waktu_deteksi']
                if isinstance(det_time, str):
                    try:
                        det_time = datetime.strptime(det_time, "%Y-%m-%d %H:%M:%S")
                    except:
                        continue
                
                eating_times.append(det_time.time() if hasattr(det_time, 'time') else time(12, 0))
        
        # Kategorikan waktu makan
        time_categories = {'pagi': 0, 'siang': 0, 'sore': 0, 'malam': 0}
        
        for t in eating_times:
            if isinstance(t, time):
                hour = t.hour
                if 5 <= hour < 10:
                    time_categories['pagi'] += 1
                elif 10 <= hour < 14:
                    time_categories['siang'] += 1
                elif 14 <= hour < 20:
                    time_categories['sore'] += 1
                else:
                    time_categories['malam'] += 1
        
        # Hitung konsistensi
        total_eating = sum(time_categories.values())
        consistency_score = 0
        
        if total_eating > 0:
            # Hewan diurnal (aktif siang)
            if any(time_categories[cat] > 0 for cat in ['pagi', 'siang', 'sore']):
                expected_categories = 3  # Harus makan pagi, siang, sore
                actual_categories = sum(1 for cat in ['pagi', 'siang', 'sore'] 
                                      if time_categories[cat] > 0)
                consistency_score = actual_categories / expected_categories
            # Hewan nokturnal
            elif time_categories['malam'] > 0:
                consistency_score = min(time_categories['malam'] / 2, 1.0)
        
        pattern_consistent = consistency_score >= 0.7
        
        return {
            'pattern_consistent': pattern_consistent,
            'eating_times': eating_times,
            'time_categories': time_categories,
            'total_eating_events': total_eating,
            'score': consistency_score
        }
    
    def determine_final_health(self, health_analysis, eating_pattern):
        """
        Tentukan kesehatan final berdasarkan analisis kesehatan dan pola makan
        
        Args:
            health_analysis: Hasil dari analyze_health()
            eating_pattern: Hasil dari analyze_eating_pattern()
            
        Returns:
            Dictionary kesehatan final
        """
        # Bobot untuk keputusan final
        health_weight = 0.7
        eating_weight = 0.3
        
        # Skor kesehatan
        health_status = health_analysis['status']
        health_confidence = health_analysis.get('confidence', 0.5)
        
        if health_status == 'sehat':
            health_score = 0.8 + (health_confidence * 0.2)
        elif health_status == 'kurang_sehat':
            health_score = 0.4 + (health_confidence * 0.3)
        else:  # sakit
            health_score = 0.1 + (health_confidence * 0.2)
        
        # Skor pola makan
        eating_score = eating_pattern['score']
        
        # Hitung skor final
        final_score = (health_score * health_weight + 
                      eating_score * eating_weight)
        
        # Tentukan status final
        if final_score >= 0.7:
            final_status = 'sehat'
            recommendation = "Hewan dalam kondisi sehat. Pertahankan pola makan dan aktivitas."
        elif final_score >= 0.4:
            final_status = 'kurang_sehat'
            recommendation = "Hewan kurang sehat. Perhatikan pola makan dan tingkat aktivitas. Monitor lebih lanjut."
        else:
            final_status = 'sakit'
            recommendation = "Hewan menunjukkan tanda-tanda sakit. Segera konsultasikan dengan dokter hewan."
        
        # Tambahkan rekomendasi spesifik berdasarkan pola makan
        if not eating_pattern['pattern_consistent'] and eating_pattern['total_eating_events'] > 0:
            recommendation += " Pola makan tidak konsisten, pastikan jadwal makan teratur."
        
        if eating_pattern['total_eating_events'] == 0:
            recommendation += " Hewan tidak terdeteksi makan. Periksa kondisi makanan dan nafsu makan."
        
        return {
            'status': final_status,
            'score': final_score,
            'health_score': health_score,
            'eating_score': eating_score,
            'recommendation': recommendation,
            'confidence': final_score
        }
    
    def train_model(self, X_train, y_train):
        """
        Train model ML dengan data baru
        
        Args:
            X_train: Fitur training
            y_train: Label training
        """
        try:
            # Scale data
            X_scaled = self.scaler.fit_transform(X_train)
            
            # Train model
            self.ml_model.fit(X_scaled, y_train)
            
            # Save model
            joblib.dump(self.ml_model, self.model_path)
            print(f"Model berhasil di-train dan disimpan ke {self.model_path}")
            
            return True
        except Exception as e:
            print(f"Error training model: {e}")
            return False