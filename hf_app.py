# hf_app.py - Versi Hugging Face Spaces
import gradio as gr
import cv2
import numpy as np
from datetime import datetime
import json
import os
from detector import AnimalDetector
import tempfile

# Inisialisasi detector
print("Initializing Animal Detector...")
detector = AnimalDetector()

# Variabel global
current_detections = []
last_update = None

def process_image(input_image):
    """Process uploaded image"""
    global current_detections, last_update
    
    if input_image is None:
        return None, "Please upload an image"
    
    try:
        # Convert PIL to OpenCV
        frame = cv2.cvtColor(np.array(input_image), cv2.COLOR_RGB2BGR)
        
        # Detect animals
        detections = detector.detect_animals(frame)
        
        # Visualize detections
        result_frame = detector.visualize_detections(frame.copy(), detections)
        
        # Convert back to RGB for display
        result_frame_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
        
        # Update global variables
        current_detections = detections
        last_update = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Create detection summary
        summary = create_summary(detections)
        
        return result_frame_rgb, summary
    
    except Exception as e:
        return None, f"Error: {str(e)}"

def process_video(video_file):
    """Process uploaded video"""
    if video_file is None:
        return None, "Please upload a video"
    
    try:
        # Create temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            # Read uploaded file
            with open(video_file.name, 'rb') as f:
                tmp_file.write(f.read())
            video_path = tmp_file.name
        
        # Process video
        cap = cv2.VideoCapture(video_path)
        frames = []
        detections_list = []
        
        # Process first few frames
        for i in range(30):  # Process first 30 frames
            ret, frame = cap.read()
            if not ret:
                break
            
            if i % 5 == 0:  # Process every 5th frame
                detections = detector.detect_animals(frame)
                result_frame = detector.visualize_detections(frame, detections)
                result_frame_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
                frames.append(result_frame_rgb)
                detections_list.extend(detections)
        
        cap.release()
        os.unlink(video_path)  # Clean up temp file
        
        if not frames:
            return None, "No frames processed"
        
        # Create summary
        summary = create_summary(detections_list)
        
        return frames[0] if len(frames) == 1 else frames, summary
    
    except Exception as e:
        return None, f"Error: {str(e)}"

def create_summary(detections):
    """Create detection summary"""
    if not detections:
        return "No animals detected."
    
    # Group by animal type
    animal_counts = {}
    total_confidence = 0
    
    for det in detections:
        animal_type = det['animal_type']
        animal_counts[animal_type] = animal_counts.get(animal_type, 0) + 1
        total_confidence += det['confidence']
    
    avg_confidence = total_confidence / len(detections) if detections else 0
    
    # Build summary text
    summary_lines = [
        "## 📊 Detection Summary",
        f"**Total Detections:** {len(detections)}",
        f"**Average Confidence:** {avg_confidence:.2%}",
        "",
        "### 🐾 Animals Detected:"
    ]
    
    for animal, count in animal_counts.items():
        summary_lines.append(f"- **{animal}**: {count}")
    
    # Add keypoints info
    total_keypoints = sum(len(d.get('keypoints', [])) for d in detections)
    if total_keypoints > 0:
        summary_lines.extend([
            "",
            "### 📍 Keypoints Information",
            f"Total keypoints detected: {total_keypoints}"
        ])
    
    return "\n".join(summary_lines)

def get_animal_info(animal_type):
    """Get information about specific animal"""
    info = {
        "kucing": {
            "description": "Kucing domestik (Felis catus)",
            "keypoints": 20,
            "category": "Mamalia",
            "color": "Hijau",
            "icon": "🐱"
        },
        "burung": {
            "description": "Burung umum",
            "keypoints": 12,
            "category": "Unggas",
            "color": "Cyan",
            "icon": "🐦"
        },
        "kelinci": {
            "description": "Kelinci domestik",
            "keypoints": 20,
            "category": "Mamalia",
            "color": "Pink",
            "icon": "🐰"
        }
    }
    
    return info.get(animal_type.lower(), {
        "description": "Informasi tidak tersedia",
        "keypoints": 0,
        "category": "Unknown",
        "color": "Gray",
        "icon": "🐾"
    })

# Gradio Interface
with gr.Blocks(title="Animal Detection Monitoring", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🐾 Animal Detection Monitoring System")
    gr.Markdown("Deteksi hewan dan analisis pose menggunakan YOLOv8")
    
    with gr.Tab("📸 Image Detection"):
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="Upload Image", type="pil")
                image_button = gr.Button("Detect Animals", variant="primary")
            
            with gr.Column():
                image_output = gr.Image(label="Detection Results")
                image_summary = gr.Markdown(label="Summary")
        
        image_button.click(
            process_image,
            inputs=[image_input],
            outputs=[image_output, image_summary]
        )
    
    with gr.Tab("🎥 Video Detection"):
        with gr.Row():
            with gr.Column():
                video_input = gr.Video(label="Upload Video")
                video_button = gr.Button("Process Video", variant="primary")
            
            with gr.Column():
                video_output = gr.Gallery(label="Video Results", columns=3)
                video_summary = gr.Markdown(label="Summary")
        
        video_button.click(
            process_video,
            inputs=[video_input],
            outputs=[video_output, video_summary]
        )
    
    with gr.Tab("📊 Statistics"):
        gr.Markdown("## System Information")
        gr.Markdown(f"**Model Status:** ✅ Loaded")
        gr.Markdown(f"**Animals Supported:** Kucing, Burung, Kelinci")
        gr.Markdown(f"**Last Update:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Animal information cards
        gr.Markdown("## Animal Information")
        
        with gr.Row():
            for animal in ["Kucing", "Burung", "Kelinci"]:
                with gr.Column():
                    info = get_animal_info(animal)
                    gr.Markdown(f"""
                    ### {info['icon']} {animal}
                    **Kategori:** {info['category']}
                    **Keypoints:** {info['keypoints']}
                    **Warna:** {info['color']}
                    """)
    
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
        ## About This System
        
        **Animal Detection Monitoring System** menggunakan model YOLOv8 untuk:
        - Deteksi hewan dalam gambar/video
        - Pose estimation dengan keypoints
        - Analisis aktivitas hewan
        
        ### Model Details:
        - **Detection Model:** bboxpet.pt (custom trained)
        - **Keypoint Model:** best.pt (pose estimation)
        - **Animals:** Bird, Cat, Rabbit (Dog excluded)
        
        ### Deployment:
        - **Platform:** Hugging Face Spaces
        - **Framework:** Gradio
        - **Backend:** Flask + PyTorch
        
        ### Note:
        Sistem ini berjalan di CPU pada Hugging Face Spaces. Performa mungkin lebih lambat dibanding GPU.
        """)

# Launch the app
if __name__ == "__main__":
    demo.launch(debug=True, share=False)