# database.py - DATABASE INTERFACE
import mysql.connector
import json
from datetime import datetime, date
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, host="localhost", user="root", password="", database="monitoring_hewan"):
        self.config = {
            'host': host,
            'user': user,
            'password': password,
            'database': database
        }
        self.connect()
    
    def connect(self):
        try:
            self.conn = mysql.connector.connect(**self.config)
            self.cursor = self.conn.cursor(dictionary=True)
            logger.info("✅ Database connected successfully")
        except mysql.connector.Error as err:
            logger.error(f"❌ Database connection error: {err}")
            raise
    
    def reconnect(self):
        try:
            self.conn.ping(reconnect=True, attempts=3, delay=5)
        except:
            self.connect()
    
    def save_detection(self, animal_class: str, confidence: float, bbox_coords: tuple, 
                      keypoints: List[Dict], pose: str, movement_pattern: str, health_status: str) -> int:
        """Save detection data to database"""
        try:
            self.reconnect()
            
            # Prepare data
            bbox_json = json.dumps(bbox_coords) if bbox_coords else "{}"
            keypoints_json = json.dumps(keypoints)
            
            # Calculate activity level
            activity_level = self.calculate_activity_level(keypoints)
            
            query = """
            INSERT INTO deteksi_hewan 
            (jenis_hewan, tingkat_kepercayaan, bounding_box, pose_keypoints, 
             kondisi_kesehatan, tingkat_aktivitas, status_pose, movement_pattern)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """
            
            values = (
                animal_class, confidence, bbox_json, keypoints_json,
                health_status, activity_level, pose, movement_pattern
            )
            
            self.cursor.execute(query, values)
            self.conn.commit()
            
            detection_id = self.cursor.lastrowid
            logger.info(f"✅ Detection saved - ID: {detection_id}, Animal: {animal_class}")
            
            # Check for periodic analysis
            self.check_for_periodic_analysis(animal_class)
            
            return detection_id
            
        except mysql.connector.Error as err:
            logger.error(f"❌ Error saving detection: {err}")
            return None
    
    def calculate_activity_level(self, keypoints: List[Dict]) -> float:
        """Calculate activity level from keypoints (0-1 scale)"""
        try:
            if not keypoints:
                return 0.0
            
            # Count keypoints with reasonable confidence
            active_points = sum(1 for kp in keypoints if kp.get('confidence', 0) > 0.3)
            
            # Calculate activity level
            activity_level = active_points / len(keypoints) if keypoints else 0
            
            return round(activity_level, 2)
        except Exception as e:
            print(f"⚠️ Activity level calculation error: {e}")
            return 0.5
    
    def save_eating_detection(self, animal_class: str, bbox_coords: tuple, keypoints: List[Dict]):
        """Save eating detection to database"""
        try:
            bbox_json = json.dumps(bbox_coords) if bbox_coords else "{}"
            keypoints_json = json.dumps(keypoints)
            
            query = """
            INSERT INTO deteksi_makan 
            (jenis_hewan, bounding_box, pose_selama_makan)
            VALUES (%s, %s, %s)
            """
            
            values = (animal_class, bbox_json, keypoints_json)
            
            self.cursor.execute(query, values)
            self.conn.commit()
            
            logger.info(f"🍽️ Eating detection saved for {animal_class}")
            
        except mysql.connector.Error as err:
            logger.error(f"❌ Error saving eating detection: {err}")
    
    def save_health_analysis(self, animal_class: str, total_detections: int,
                            percent_sehat: float, percent_kurang_sehat: float, 
                            percent_sakit: float, final_status: str, 
                            avg_confidence: float, eating_summary: Dict = None) -> int:
        """Save health analysis results"""
        try:
            query = """
            INSERT INTO analisis_kesehatan 
            (jenis_hewan, tanggal_analisis, total_data, 
             persentase_sehat, persentase_kurang_sehat, persentase_sakit,
             status_akhir, confidence_score)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """
            
            values = (
                animal_class, date.today(), total_detections,
                round(percent_sehat, 2), round(percent_kurang_sehat, 2), round(percent_sakit, 2),
                final_status, round(avg_confidence, 2)
            )
            
            self.cursor.execute(query, values)
            self.conn.commit()
            
            analysis_id = self.cursor.lastrowid
            logger.info(f"📊 Health analysis saved - ID: {analysis_id}, Animal: {animal_class}")
            
            # Save eating analysis if available
            if eating_summary:
                self.save_eating_analysis(animal_class, eating_summary)
            
            # Run final assessment
            self.run_final_assessment(animal_class)
            
            return analysis_id
            
        except mysql.connector.Error as err:
            logger.error(f"❌ Error saving health analysis: {err}")
            return None
    
    def save_eating_analysis(self, animal_class: str, eating_summary: Dict):
        """Save eating analysis"""
        try:
            jumlah_makan = eating_summary.get('jumlah_makan', 0)
            total_durasi = eating_summary.get('total_durasi', 0)
            rata_durasi = eating_summary.get('rata_durasi', 0)
            
            query = """
            INSERT INTO jumlah_makan_harian 
            (jenis_hewan, tanggal, jumlah_makan, total_durasi, rata_rata_durasi)
            VALUES (%s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
            jumlah_makan = VALUES(jumlah_makan),
            total_durasi = VALUES(total_durasi),
            rata_rata_durasi = VALUES(rata_rata_durasi)
            """
            
            values = (
                animal_class, date.today(), 
                jumlah_makan, total_durasi, round(rata_durasi, 2)
            )
            
            self.cursor.execute(query, values)
            self.conn.commit()
            
            logger.info(f"🍽️ Eating analysis saved for {animal_class}")
            
        except mysql.connector.Error as err:
            logger.error(f"❌ Error saving eating analysis: {err}")
    
    def run_final_assessment(self, animal_class: str):
        """Run final health assessment"""
        try:
            # Get latest health analysis
            health_query = """
            SELECT * FROM analisis_kesehatan 
            WHERE jenis_hewan = %s 
            AND tanggal_analisis = CURDATE()
            ORDER BY id DESC LIMIT 1
            """
            
            self.cursor.execute(health_query, (animal_class,))
            health_data = self.cursor.fetchone()
            
            # Get eating summary
            eating_query = """
            SELECT * FROM jumlah_makan_harian 
            WHERE jenis_hewan = %s 
            AND tanggal = CURDATE()
            """
            
            self.cursor.execute(eating_query, (animal_class,))
            eating_data = self.cursor.fetchone()
            
            if not health_data:
                return
            
            # Determine assessment
            final_status = self.assess_final_health(health_data, eating_data)
            recommendation = self.generate_final_recommendation(animal_class, health_data, eating_data)
            
            # Save final assessment
            insert_query = """
            INSERT INTO kesehatan_final 
            (jenis_hewan, tanggal, status_akhir, rekomendasi, confidence_score)
            VALUES (%s, %s, %s, %s, %s)
            """
            
            confidence_score = health_data.get('confidence_score', 0.5)
            
            values = (
                animal_class, date.today(),
                final_status, recommendation, round(confidence_score, 2)
            )
            
            self.cursor.execute(insert_query, values)
            self.conn.commit()
            
            logger.info(f"🏥 Final assessment saved for {animal_class}: {final_status}")
            
        except mysql.connector.Error as err:
            logger.error(f"❌ Error running final assessment: {err}")
    
    def assess_final_health(self, health_data: Dict, eating_data: Dict = None) -> str:
        """Assess final health status"""
        percent_sehat = health_data.get('persentase_sehat', 0)
        
        if eating_data:
            jumlah_makan = eating_data.get('jumlah_makan', 0)
            
            if percent_sehat >= 70 and jumlah_makan >= 3:
                return "Sangat Sehat"
            elif percent_sehat >= 50 and jumlah_makan >= 2:
                return "Sehat"
            elif percent_sehat >= 30:
                return "Kurang Sehat"
            else:
                return "Perlu Perhatian"
        else:
            if percent_sehat >= 70:
                return "Sehat"
            elif percent_sehat >= 50:
                return "Cukup Sehat"
            elif percent_sehat >= 30:
                return "Kurang Sehat"
            else:
                return "Sakit"
    
    def generate_final_recommendation(self, animal_class: str, health_data: Dict, eating_data: Dict = None) -> str:
        """Generate final recommendation"""
        status = self.assess_final_health(health_data, eating_data)
        
        recommendations = {
            "Sangat Sehat": f"{animal_class} dalam kondisi sangat sehat. Lanjutkan pola perawatan saat ini.",
            "Sehat": f"{animal_class} sehat. Pantau secara berkala.",
            "Cukup Sehat": f"{animal_class} cukup sehat. Perlu sedikit perhatian.",
            "Kurang Sehat": f"{animal_class} kurang sehat. Perlu pemantauan intensif.",
            "Sakit": f"{animal_class} sakit. Butuh perawatan medis.",
            "Perlu Perhatian": f"{animal_class} perlu perhatian segera."
        }
        
        return recommendations.get(status, f"Pantau kondisi {animal_class}.")
    
    def check_for_periodic_analysis(self, animal_class: str):
        """Check if enough data for periodic analysis"""
        try:
            query = """
            SELECT COUNT(*) as count FROM deteksi_hewan 
            WHERE jenis_hewan = %s 
            AND DATE(timestamp_deteksi) = CURDATE()
            """
            
            self.cursor.execute(query, (animal_class,))
            result = self.cursor.fetchone()
            
            if result and result['count'] >= 10:  # Run analysis every 10 detections
                # Trigger analysis via external system
                logger.info(f"📈 Enough data for {animal_class} analysis ({result['count']} detections)")
                
        except mysql.connector.Error as err:
            logger.error(f"❌ Error checking for periodic analysis: {err}")
    
    def get_recent_detections(self, animal_class: str, limit: int = 50) -> List[Dict]:
        """Get recent detections for an animal"""
        try:
            query = """
            SELECT * FROM deteksi_hewan 
            WHERE jenis_hewan = %s 
            ORDER BY timestamp_deteksi DESC 
            LIMIT %s
            """
            
            self.cursor.execute(query, (animal_class, limit))
            return self.cursor.fetchall()
            
        except mysql.connector.Error as err:
            logger.error(f"❌ Error getting recent detections: {err}")
            return []
    
    def get_eating_summary(self, animal_class: str) -> Dict:
        """Get eating summary for animal"""
        try:
            query = """
            SELECT COUNT(*) as jumlah_makan, 
                   COALESCE(SUM(durasi_makan), 0) as total_durasi,
                   COALESCE(AVG(durasi_makan), 0) as rata_durasi
            FROM deteksi_makan 
            WHERE jenis_hewan = %s 
            AND DATE(waktu_makan) = CURDATE()
            """
            
            self.cursor.execute(query, (animal_class,))
            result = self.cursor.fetchone()
            
            return {
                'jumlah_makan': result['jumlah_makan'] or 0,
                'total_durasi': result['total_durasi'] or 0,
                'rata_durasi': result['rata_durasi'] or 0
            }
            
        except mysql.connector.Error as err:
            logger.error(f"❌ Error getting eating summary: {err}")
            return {'jumlah_makan': 0, 'total_durasi': 0, 'rata_durasi': 0}
    
    def get_health_summary(self, animal_class: str) -> Dict:
        """Get health summary for an animal"""
        try:
            # Get latest health analysis
            query = """
            SELECT * FROM analisis_kesehatan 
            WHERE jenis_hewan = %s 
            ORDER BY tanggal_analisis DESC 
            LIMIT 1
            """
            
            self.cursor.execute(query, (animal_class,))
            health_analysis = self.cursor.fetchone()
            
            # Get latest eating summary
            eating_query = """
            SELECT * FROM jumlah_makan_harian 
            WHERE jenis_hewan = %s 
            ORDER BY tanggal DESC 
            LIMIT 1
            """
            
            self.cursor.execute(eating_query, (animal_class,))
            eating_summary = self.cursor.fetchone()
            
            # Get latest final assessment
            final_query = """
            SELECT * FROM kesehatan_final 
            WHERE jenis_hewan = %s 
            ORDER BY tanggal DESC 
            LIMIT 1
            """
            
            self.cursor.execute(final_query, (animal_class,))
            final_assessment = self.cursor.fetchone()
            
            return {
                'health_analysis': health_analysis,
                'eating_summary': eating_summary,
                'final_assessment': final_assessment
            }
            
        except mysql.connector.Error as err:
            logger.error(f"❌ Error getting health summary: {err}")
            return {}
    
    def save_schedule(self, jenis_hewan: str, waktu: str, keterangan: str):
        """Save feeding schedule to database"""
        try:
            query = """
            INSERT INTO jadwal_makan_minum 
            (jenis_hewan, waktu, keterangan, tanggal)
            VALUES (%s, %s, %s, CURDATE())
            """
            self.cursor.execute(query, (jenis_hewan, waktu, keterangan))
            self.conn.commit()
            logger.info(f"✅ Schedule saved: {jenis_hewan} at {waktu}")
        except Exception as e:
            logger.error(f"❌ Error saving schedule: {e}")
            self.conn.rollback()
            raise
    
    def get_schedules(self) -> List[Dict]:
        """Get all schedules"""
        try:
            query = """
            SELECT * FROM jadwal_makan_minum 
            ORDER BY tanggal DESC, waktu DESC
            LIMIT 50
            """
            self.cursor.execute(query)
            schedules = self.cursor.fetchall()
            
            # Convert to list of dicts
            result = []
            for schedule in schedules:
                result.append({
                    'id': schedule['id'],
                    'jenis_hewan': schedule['jenis_hewan'],
                    'waktu': str(schedule['waktu']) if schedule['waktu'] else '',
                    'keterangan': schedule['keterangan'],
                    'tanggal': schedule['tanggal'].strftime('%Y-%m-%d') if schedule['tanggal'] else ''
                })
            
            return result
        except Exception as e:
            logger.error(f"❌ Error getting schedules: {e}")
            return []
    
    def close(self):
        """Close database connection"""
        try:
            if self.cursor:
                self.cursor.close()
            if self.conn:
                self.conn.close()
            logger.info("🔌 Database connection closed")
        except:
            pass