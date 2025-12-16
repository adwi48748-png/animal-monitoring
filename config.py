# config.py - Untuk Hugging Face
import os

class Config:
    # Path ke model - untuk Hugging Face
    MODEL_PATH = "models/best.pt"
    
    # Settings untuk Hugging Face (tanpa database)
    DB_HOST = None
    DB_USER = None
    DB_PASSWORD = None
    DB_NAME = None
    
    # Detection settings
    CONFIDENCE_THRESHOLD = 0.3
    IOU_THRESHOLD = 0.45
    FRAME_WIDTH = 640  # Kurangi untuk performa lebih baik
    FRAME_HEIGHT = 480
    FPS = 10
    
    # Keypoint settings
    MAMMAL_KEYPOINTS = 20
    BIRD_KEYPOINTS = 12
    
    # File paths untuk Hugging Face
    UPLOAD_FOLDER = "/tmp/uploads"
    MODEL_SAVE_PATH = "models"
    
    @staticmethod
    def create_directories():
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.MODEL_SAVE_PATH, exist_ok=True)
        os.makedirs("models", exist_ok=True)

# Inisialisasi direktori
Config.create_directories()