# detector.py - MODIFIED TO EXCLUDE DOGS
import cv2
import numpy as np
from ultralytics import YOLO
import torch
import time
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

class AnimalDetector:
    def __init__(self, 
                 detection_model_path="animal_models/bboxpet.pt",
                 keypoint_model_path="animal_models/best.pt",
                 conf_threshold=0.3):
        """Initialize animal detector with custom models - EXCLUDING DOGS"""
        print("=" * 60)
        print("INITIALIZING ANIMAL DETECTOR (DOGS EXCLUDED)")
        print("=" * 60)
        
        # Animals to EXCLUDE (case-insensitive)
        self.excluded_animals = ["dog", "anjing", "canine", "puppy"]
        print(f"✗ Animals excluded from detection: {self.excluded_animals}")
        
        # Load detection model (bboxpet.pt - 4 classes)
        print(f"\n[1] Loading detection model: {detection_model_path}")
        try:
            self.detection_model = YOLO(detection_model_path)
            print("✓ Detection model loaded successfully")
            
            # Get detection classes from model
            self.detection_classes = self._get_detection_classes()
            print(f"✓ Original detection classes: {self.detection_classes}")
            
            # Filter out dog from detection classes
            self.filtered_detection_classes = self._filter_excluded_classes()
            print(f"✓ Filtered detection classes: {self.filtered_detection_classes}")
            
        except Exception as e:
            print(f"✗ Error loading detection model: {e}")
            self.detection_model = None
            self.detection_classes = self._get_default_detection_classes()
            self.filtered_detection_classes = self._filter_excluded_classes()
        
        # Load keypoint model (best.pt - pose estimation)
        print(f"\n[2] Loading keypoint model: {keypoint_model_path}")
        try:
            self.keypoint_model = YOLO(keypoint_model_path)
            print("✓ Keypoint model loaded successfully")
            
            # Check keypoint configuration
            if hasattr(self.keypoint_model, 'model'):
                model_info = self.keypoint_model.model.yaml
                if 'kpt_shape' in model_info:
                    self.keypoint_count = model_info['kpt_shape'][0]
                    print(f"✓ Keypoint count: {self.keypoint_count}")
                else:
                    print("⚠ Keypoint shape not found in model")
                    self.keypoint_count = 17  # Default COCO
            else:
                self.keypoint_count = 17  # Default COCO
                print(f"⚠ Using default keypoint count: {self.keypoint_count}")
                
        except Exception as e:
            print(f"✗ Error loading keypoint model: {e}")
            self.keypoint_model = None
            self.keypoint_count = 17  # Default fallback
        
        # Device configuration
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"\n[3] Device: {self.device}")
        
        # Thresholds
        self.conf_threshold = conf_threshold
        self.keypoint_conf_threshold = 0.3
        
        # Allowed animals mapping (EXCLUDING DOG)
        self.allowed_animals = {
            "bird": {
                "indonesian": "burung",
                "keypoint_type": "bird",  # 12 keypoints
                "category": "unggas",
                "color": (0, 255, 255),    # Cyan
                "display_name": "Burung",
                "icon": "🐦"
            },
            "cat": {
                "indonesian": "kucing",
                "keypoint_type": "mammal",  # 20 keypoints
                "category": "mamalia",
                "color": (0, 255, 0),       # Green
                "display_name": "Kucing",
                "icon": "🐱"
            },
            "rabbit": {
                "indonesian": "kelinci",
                "keypoint_type": "mammal",  # 20 keypoints
                "category": "mamalia",
                "color": (255, 182, 193),   # Pink
                "display_name": "Kelinci",
                "icon": "🐰"
            }
        }
        
        print(f"\n✓ Animals allowed for detection:")
        for eng_name, info in self.allowed_animals.items():
            print(f"  • {info['display_name']} ({eng_name}) - {info['indonesian']}")
        
        # Keypoint configurations
        self.keypoint_configs = {
            "bird": {
                "count": 12,
                "connections": [
                    (0, 1), (1, 2), (2, 3),  # Head to beak
                    (0, 4), (4, 5), (5, 6),  # Right wing
                    (0, 7), (7, 8), (8, 9),  # Left wing
                    (0, 10), (10, 11),       # Tail
                ],
                "names": [
                    "head", "neck", "upper_beak", "lower_beak",
                    "right_shoulder", "right_elbow", "right_wingtip",
                    "left_shoulder", "left_elbow", "left_wingtip",
                    "tail_base", "tail_tip"
                ]
            },
            "mammal": {
                "count": 20,
                "connections": [
                    (0, 1), (0, 2), (1, 3), (2, 4),  # Head and ears
                    (1, 5), (2, 6),  # Neck to shoulders
                    (5, 7), (6, 8),  # Shoulders to elbows
                    (7, 9), (8, 10),  # Elbows to front paws
                    (5, 11), (6, 12),  # Shoulders to hips
                    (11, 13), (12, 14),  # Hips to knees
                    (13, 15), (14, 16),  # Knees to back paws
                    (11, 12), (5, 6),  # Body connections
                    (0, 17), (17, 18), (18, 19)  # Tail
                ],
                "names": [
                    "nose", "left_ear", "right_ear", "left_eye", "right_eye",
                    "left_shoulder", "right_shoulder",
                    "left_elbow", "right_elbow",
                    "left_front_paw", "right_front_paw",
                    "left_hip", "right_hip",
                    "left_knee", "right_knee",
                    "left_back_paw", "right_back_paw",
                    "tail_base", "tail_middle", "tail_tip"
                ]
            }
        }
        
        print("\n" + "=" * 60)
        print("DETECTOR INITIALIZATION COMPLETE")
        print("=" * 60)
        
        # Model status
        self.models_status = {
            "detection": self.detection_model is not None,
            "keypoint": self.keypoint_model is not None
        }
        
        print(f"✓ Detection model: {'✓ Loaded' if self.models_status['detection'] else '✗ Failed'}")
        print(f"✓ Keypoint model: {'✓ Loaded' if self.models_status['keypoint'] else '✗ Failed'}")
        print(f"✗ Dog detection: DISABLED")
    
    def _get_detection_classes(self):
        """Get class names from detection model"""
        classes = {}
        
        if hasattr(self.detection_model, 'names') and self.detection_model.names:
            print("DEBUG: Found names in detection model:")
            for i, name in self.detection_model.names.items():
                clean_name = str(name).lower().strip()
                classes[i] = clean_name
                print(f"  Class {i}: '{name}' -> '{clean_name}'")
        else:
            print("DEBUG: No names found in detection model, using default")
            classes = self._get_default_detection_classes()
        
        return classes
    
    def _get_default_detection_classes(self):
        """Default classes for bboxpet.pt model"""
        # According to your training: bird, cat, dog, rabbit
        return {
            0: "bird",
            1: "cat", 
            2: "dog",    # Will be filtered out
            3: "rabbit"
        }
    
    def _filter_excluded_classes(self):
        """Filter out excluded animals from detection classes"""
        filtered = {}
        
        for class_id, class_name in self.detection_classes.items():
            # Check if this class should be excluded
            should_exclude = False
            for excluded in self.excluded_animals:
                if excluded.lower() in class_name.lower():
                    should_exclude = True
                    print(f"  Filtering out class {class_id}: '{class_name}' (matches '{excluded}')")
                    break
            
            if not should_exclude:
                filtered[class_id] = class_name
        
        return filtered
    
    def _is_animal_allowed(self, animal_name):
        """Check if an animal should be detected"""
        animal_lower = animal_name.lower()
        
        # Check if in excluded list
        for excluded in self.excluded_animals:
            if excluded.lower() in animal_lower:
                print(f"  REJECTED: '{animal_name}' matches excluded animal '{excluded}'")
                return False
        
        # Check if in allowed list
        for allowed in self.allowed_animals.keys():
            if allowed.lower() in animal_lower:
                return True
        
        return False
    
    def _get_animal_info(self, english_name):
        """Get animal information from allowed animals"""
        english_lower = english_name.lower()
        
        # Check each allowed animal
        for allowed_name, info in self.allowed_animals.items():
            if allowed_name.lower() in english_lower:
                return info
        
        # Default for unknown but allowed animals
        return {
            "indonesian": english_name,
            "keypoint_type": "mammal",
            "category": "unknown",
            "color": (128, 128, 128),  # Gray
            "display_name": english_name.capitalize(),
            "icon": "🐾"
        }
    
    def get_keypoint_count(self, animal_type):
        """Get keypoint count based on animal type"""
        animal_type_lower = animal_type.lower()
        
        # Map to keypoint type
        if animal_type_lower in ["bird", "burung"]:
            keypoint_type = "bird"
        else:  # cat, rabbit (mammals)
            keypoint_type = "mammal"
        
        return self.keypoint_configs[keypoint_type]["count"]
    
    def detect_animals(self, frame):
        """
        Detect animals in frame using custom models
        EXCLUDES DOGS from detection
        Returns: List of detections
        """
        detections = []
        
        # If no detection model, return empty
        if self.detection_model is None:
            print("✗ Detection model not available")
            return detections
        
        try:
            print("\n" + "=" * 40)
            print("RUNNING DETECTION (DOGS EXCLUDED)")
            print("=" * 40)
            
            # Run detection model
            detection_results = self.detection_model.predict(
                source=frame,
                conf=self.conf_threshold,
                device=self.device,
                verbose=False,
                max_det=20,
                imgsz=640
            )
            
            if not detection_results or detection_results[0].boxes is None:
                print("DEBUG: No detections found")
                return detections
            
            result = detection_results[0]
            boxes = result.boxes
            
            print(f"DEBUG: Found {len(boxes)} raw detections")
            
            dog_count = 0
            allowed_count = 0
            
            for i in range(len(boxes)):
                try:
                    box = boxes[i]
                    
                    # Get bounding box
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    
                    # Get class ID and name
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Get English name from filtered classes
                    english_name = self.filtered_detection_classes.get(class_id, "unknown")
                    
                    # Check if this animal is allowed
                    if not self._is_animal_allowed(english_name):
                        dog_count += 1
                        print(f"  Skipping detection {i}: '{english_name}' (confidence: {confidence:.2f})")
                        continue
                    
                    # Get animal info from allowed animals
                    animal_info = self._get_animal_info(english_name)
                    indonesian_name = animal_info["indonesian"]
                    keypoint_type = animal_info["keypoint_type"]
                    category = animal_info["category"]
                    color = animal_info["color"]
                    
                    allowed_count += 1
                    
                    print(f"\nDEBUG Detection {i} (ALLOWED):")
                    print(f"  BBox: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
                    print(f"  Confidence: {confidence:.2f}")
                    print(f"  English: '{english_name}' -> Indonesian: '{indonesian_name}'")
                    print(f"  Keypoint type: {keypoint_type}")
                    
                    # Get keypoints from keypoint model
                    keypoints = []
                    if self.keypoint_model is not None:
                        print(f"  Running keypoint detection for {english_name}...")
                        keypoints = self._detect_keypoints(
                            frame, 
                            [x1, y1, x2, y2], 
                            keypoint_type
                        )
                    
                    # If no keypoints detected, generate based on bbox
                    if len(keypoints) < 5:
                        print(f"  Generating keypoints (only {len(keypoints)} found)")
                        keypoints = self._generate_keypoints_from_bbox(
                            [x1, y1, x2, y2], 
                            keypoint_type
                        )
                    
                    print(f"  Keypoints: {len(keypoints)} points")
                    
                    # Create detection object
                    detection = {
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': float(confidence),
                        'animal_type': indonesian_name,
                        'english_type': english_name,
                        'category': category,
                        'keypoint_type': keypoint_type,
                        'keypoints': keypoints,
                        'class_id': class_id,
                        'timestamp': datetime.now(),
                        'has_keypoints': len(keypoints) > 5,
                        'color': color,
                        'display_name': animal_info.get('display_name', indonesian_name),
                        'icon': animal_info.get('icon', '🐾')
                    }
                    
                    detections.append(detection)
                    print(f"  ✓ Added detection: {indonesian_name} ({confidence:.2f})")
                    
                except Exception as e:
                    print(f"✗ Error processing detection {i}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            print(f"\n✓ Detection Summary:")
            print(f"  Total raw detections: {len(boxes)}")
            print(f"  Dogs filtered out: {dog_count}")
            print(f"  Allowed animals detected: {allowed_count}")
            print(f"  Final detections: {len(detections)}")
            print("=" * 40 + "\n")
            
        except Exception as e:
            print(f"✗ Detection error: {e}")
            import traceback
            traceback.print_exc()
        
        return detections
    
    def _detect_keypoints(self, frame, bbox, keypoint_type):
        """Detect keypoints using keypoint model"""
        keypoints = []
        
        try:
            # Crop the ROI for keypoint detection
            x1, y1, x2, y2 = map(int, bbox)
            h, w = frame.shape[:2]
            
            # Add padding around bbox
            padding = 20
            x1_pad = max(0, x1 - padding)
            y1_pad = max(0, y1 - padding)
            x2_pad = min(w, x2 + padding)
            y2_pad = min(h, y2 + padding)
            
            # Crop ROI
            roi = frame[y1_pad:y2_pad, x1_pad:x2_pad]
            
            if roi.size == 0:
                print("  WARNING: ROI is empty")
                return keypoints
            
            # Run keypoint model on ROI
            results = self.keypoint_model.predict(
                source=roi,
                conf=0.25,
                device=self.device,
                verbose=False
            )
            
            if results and results[0].keypoints is not None:
                kp_data = results[0].keypoints.data[0].cpu().numpy()
                
                # Adjust keypoints to original image coordinates
                for kp in kp_data:
                    x, y, conf = kp

                    # Skip confidence rendah
                    if conf < self.keypoint_conf_threshold:
                        continue

                    # Skip keypoint kosong dari model
                    if x <= 1 or y <= 1:
                        continue

                    x_adj = x + x1_pad
                    y_adj = y + y1_pad

                    # Skip jika di luar frame
                    if (
                        x_adj <= 5 or y_adj <= 5 or
                        x_adj >= w - 5 or y_adj >= h - 5
                    ):
                        continue

                    keypoints.append([
                        float(x_adj),
                        float(y_adj),
                        float(conf)
                    ])

                    
                    # Adjust for ROI position and padding
                    x_adj = x + x1_pad
                    y_adj = y + y1_pad
                    
                    if conf > self.keypoint_conf_threshold:
                        keypoints.append([float(x_adj), float(y_adj), float(conf)])
                
                print(f"    Keypoints from model: {len(keypoints)}")
            
        except Exception as e:
            print(f"    Keypoint detection error: {e}")
        
        return keypoints
    
    def _generate_keypoints_from_bbox(self, bbox, keypoint_type):
        """Generate keypoints based on bounding box and animal type"""
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        center_x = x1 + width / 2
        center_y = y1 + height / 2
        
        keypoints = []
        
        # Get keypoint configuration
        config = self.keypoint_configs.get(keypoint_type, self.keypoint_configs["mammal"])
        keypoint_count = config["count"]
        keypoint_names = config.get("names", [])
        
        print(f"    Generating {keypoint_count} keypoints for {keypoint_type}")
        
        if keypoint_type == "bird":
            # Bird keypoints (12 points)
            keypoints = self._generate_bird_keypoints(bbox)
        else:
            # Mammal keypoints (20 points)
            keypoints = self._generate_mammal_keypoints(bbox)
        
        return keypoints
    
    def _generate_bird_keypoints(self, bbox):
        """Generate 12 keypoints for birds"""
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        center_x = x1 + width / 2
        center_y = y1 + height / 2
        
        keypoints = []
        
        # Head and beak points (0-3)
        keypoints.append([center_x, y1 + height * 0.2, 0.8])  # 0: head
        keypoints.append([center_x, y1 + height * 0.3, 0.7])  # 1: neck
        keypoints.append([center_x + width * 0.1, y1 + height * 0.15, 0.6])  # 2: upper_beak
        keypoints.append([center_x + width * 0.15, y1 + height * 0.1, 0.5])  # 3: lower_beak
        
        # Right wing (4-6)
        keypoints.append([x1 + width * 0.8, y1 + height * 0.4, 0.7])  # 4: right_shoulder
        keypoints.append([x1 + width * 0.9, y1 + height * 0.3, 0.6])  # 5: right_elbow
        keypoints.append([x2 - 10, y1 + height * 0.2, 0.5])  # 6: right_wingtip
        
        # Left wing (7-9)
        keypoints.append([x1 + width * 0.2, y1 + height * 0.4, 0.7])  # 7: left_shoulder
        keypoints.append([x1 + width * 0.1, y1 + height * 0.3, 0.6])  # 8: left_elbow
        keypoints.append([x1 + 10, y1 + height * 0.2, 0.5])  # 9: left_wingtip
        
        # Tail (10-11)
        keypoints.append([center_x, y2 - height * 0.2, 0.8])  # 10: tail_base
        keypoints.append([center_x, y2 - 10, 0.7])  # 11: tail_tip
        
        return keypoints
    
    def _generate_mammal_keypoints(self, bbox):
        """Generate 20 keypoints for mammals"""
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        center_x = x1 + width / 2
        center_y = y1 + height / 2
        
        keypoints = []
        
        # Head (0-4)
        keypoints.append([center_x, y1 + height * 0.15, 0.9])  # 0: nose
        keypoints.append([x1 + width * 0.4, y1 + height * 0.05, 0.7])  # 1: left_ear
        keypoints.append([x1 + width * 0.6, y1 + height * 0.05, 0.7])  # 2: right_ear
        keypoints.append([x1 + width * 0.45, y1 + height * 0.1, 0.6])  # 3: left_eye
        keypoints.append([x1 + width * 0.55, y1 + height * 0.1, 0.6])  # 4: right_eye
        
        # Front body (5-10)
        keypoints.append([x1 + width * 0.3, y1 + height * 0.4, 0.8])  # 5: left_shoulder
        keypoints.append([x1 + width * 0.7, y1 + height * 0.4, 0.8])  # 6: right_shoulder
        keypoints.append([x1 + width * 0.2, y1 + height * 0.6, 0.7])  # 7: left_elbow
        keypoints.append([x1 + width * 0.8, y1 + height * 0.6, 0.7])  # 8: right_elbow
        keypoints.append([x1 + width * 0.1, y1 + height * 0.8, 0.6])  # 9: left_front_paw
        keypoints.append([x1 + width * 0.9, y1 + height * 0.8, 0.6])  # 10: right_front_paw
        
        # Back body (11-16)
        keypoints.append([x1 + width * 0.4, y1 + height * 0.6, 0.8])  # 11: left_hip
        keypoints.append([x1 + width * 0.6, y1 + height * 0.6, 0.8])  # 12: right_hip
        keypoints.append([x1 + width * 0.35, y1 + height * 0.8, 0.7])  # 13: left_knee
        keypoints.append([x1 + width * 0.65, y1 + height * 0.8, 0.7])  # 14: right_knee
        keypoints.append([x1 + width * 0.3, y2 - height * 0.1, 0.6])  # 15: left_back_paw
        keypoints.append([x1 + width * 0.7, y2 - height * 0.1, 0.6])  # 16: right_back_paw
        
        # Tail (17-19)
        keypoints.append([center_x, y2 - height * 0.3, 0.7])  # 17: tail_base
        keypoints.append([center_x, y2 - height * 0.2, 0.6])  # 18: tail_middle
        keypoints.append([center_x, y2 - 10, 0.5])  # 19: tail_tip
        
        return keypoints
    
    def calculate_activity_score(self, keypoints):
        """Calculate activity score from keypoints"""
        if not keypoints or len(keypoints) < 5:
            return 0.5
        
        # Calculate movement/activity from keypoint variance
        x_coords = [kp[0] for kp in keypoints if kp[2] > 0.3]
        y_coords = [kp[1] for kp in keypoints if kp[2] > 0.3]
        
        if len(x_coords) < 3:
            return 0.5
        
        # Variance indicates movement
        var_x = np.var(x_coords) if len(x_coords) > 1 else 0
        var_y = np.var(y_coords) if len(y_coords) > 1 else 0
        
        # Normalize variance to 0-1 range
        max_variance = 1000  # Arbitrary max
        activity_score = min(1.0, (var_x + var_y) / max_variance)
        
        return float(activity_score)
    
    def visualize_detections(self, frame, detections, show_info=True):
        """Visualize detections on frame"""
        if not detections:
            if show_info:
                h, w = frame.shape[:2]
                cv2.putText(frame, "Tidak ada hewan terdeteksi", 
                           (w//2 - 150, h//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
           
        
        frame_copy = frame.copy()
        h, w = frame_copy.shape[:2]
        
        print(f"\n=== VISUALIZING {len(detections)} DETECTIONS (DOGS EXCLUDED) ===")
        
        for idx, det in enumerate(detections):
            animal_type = det['animal_type']
            english_type = det['english_type']
            confidence = det['confidence']
            bbox = det['bbox']
            keypoints = det['keypoints']
            keypoint_type = det.get('keypoint_type', 'mammal')
            color = det.get('color', (0, 255, 0))
            
            print(f"\n  Detection {idx}: {animal_type} ({english_type}) - {confidence:.2f}")
            
            # Draw bounding box
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            # Draw bbox with thickness based on confidence
            thickness = max(1, int(confidence * 3))
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label
            label = f"{animal_type} {confidence:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            thickness = 2
            
            # Calculate text size
            (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, thickness)
            
            # Position label above bbox
            label_x = max(5, x1)
            label_y = max(text_height + 5, y1 - 5)
            
            # Adjust if label goes beyond right edge
            if label_x + text_width + 5 > w:
                label_x = w - text_width - 5
            
            # Draw label background
            bg_top_left = (label_x - 3, label_y - text_height - 3)
            bg_bottom_right = (label_x + text_width + 3, label_y + 3)
            cv2.rectangle(frame_copy, bg_top_left, bg_bottom_right, color, -1)
            cv2.rectangle(frame_copy, bg_top_left, bg_bottom_right, (0, 0, 0), 1)
            
            # Draw text
            cv2.putText(frame_copy, label, (label_x, label_y - 3), 
                       font, font_scale, (255, 255, 255), thickness)
            
            print(f"    Label: {label} at ({label_x}, {label_y})")
            
            # Draw keypoints
            if keypoints:
                print(f"    Drawing {len(keypoints)} keypoints")
                
                # Draw connections first
                self._draw_keypoint_connections(frame_copy, keypoints, keypoint_type, color)
                
                # Draw keypoints
                for kp_idx, kp in enumerate(keypoints):
                    if len(kp) >= 3:
                        x, y, conf = int(kp[0]), int(kp[1]), kp[2]
                        
                        if 0 <= x < w and 0 <= y < h and conf > 0.1:
                            # Color based on confidence
                            if conf > 0.7:
                                kp_color = (0, 0, 255)    # Red - high confidence
                            elif conf > 0.4:
                                kp_color = (0, 165, 255)  # Orange - medium
                            else:
                                kp_color = (0, 255, 255)  # Yellow - low
                            
                            radius = max(2, int(conf * 6))
                            cv2.circle(frame_copy, (x, y), radius, kp_color, -1)
                            cv2.circle(frame_copy, (x, y), radius + 1, (255, 255, 255), 1)
            
            # Draw category info inside bbox
            category = det.get('category', 'unknown')
            category_text = f"{category}"
            (cat_width, cat_height), _ = cv2.getTextSize(category_text, font, 0.5, 1)
            
            cat_x = x1 + 5
            cat_y = y1 + cat_height + 10
            
            if cat_x + cat_width < x2 and cat_y < y2:
                cv2.putText(frame_copy, category_text, (cat_x, cat_y),
                          font, 0.5, (255, 255, 255), 1)
        
        # Add info overlay
        if show_info:
            self._add_info_overlay(frame_copy, detections)
        
        # Add "Dogs excluded" message
        cv2.putText(frame_copy, "Anjing: TIDAK DIDETEKSI", 
                   (w - 250, h - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        print("=== VISUALIZATION COMPLETE ===\n")
        return frame_copy
    
    def _draw_keypoint_connections(self, frame, keypoints, keypoint_type, color):
        """Draw skeleton connections between keypoints"""
        if len(keypoints) < 2:
            return
        
        # Get connection configuration
        config = self.keypoint_configs.get(keypoint_type, self.keypoint_configs["mammal"])
        connections = config.get("connections", [])
        
        # Define default connections if not specified
        if not connections:
            if keypoint_type == "bird":
                connections = [
                    (0, 1), (1, 2), (2, 3),  # Head to beak
                    (0, 4), (4, 5), (5, 6),  # Right wing
                    (0, 7), (7, 8), (8, 9),  # Left wing
                    (0, 10), (10, 11),       # Tail
                ]
            else:  # mammal
                connections = [
                    (0, 1), (0, 2),  # Head to ears
                    (1, 3), (2, 4),  # Ears to eyes
                    (1, 5), (2, 6),  # Head to shoulders
                    (5, 7), (6, 8),  # Shoulders to elbows
                    (7, 9), (8, 10),  # Elbows to front paws
                    (5, 11), (6, 12),  # Shoulders to hips
                    (11, 13), (12, 14),  # Hips to knees
                    (13, 15), (14, 16),  # Knees to back paws
                    (11, 12), (5, 6),  # Body connections
                    (11, 17), (17, 18), (18, 19)  # Tail
                ]
        
        # Draw connections
        for start_idx, end_idx in connections:
            if (start_idx < len(keypoints) and end_idx < len(keypoints)):
                x1, y1, conf1 = keypoints[start_idx]
                x2, y2, conf2 = keypoints[end_idx]
                
                if conf1 > 0.2 and conf2 > 0.2:
                    cv2.line(frame,
                            (int(x1), int(y1)),
                            (int(x2), int(y2)),
                            color, 2)
    
    def _add_info_overlay(self, frame, detections):
        """Add information overlay to frame"""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 160), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, f"Waktu: {timestamp}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Detection count
        total_detections = len(detections)
        cv2.putText(frame, f"Deteksi: {total_detections}", (20, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Animal list with counts
        if detections:
            animal_counts = {}
            for det in detections:
                animal = det['animal_type']
                animal_counts[animal] = animal_counts.get(animal, 0) + 1
            
            y_pos = 100
            for animal, num in list(animal_counts.items())[:4]:  # Max 4
                cv2.putText(frame, f"{animal}: {num}", (20, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                y_pos += 25
        
        # Add model status
        model_status = []
        if self.models_status["detection"]:
            model_status.append("BBox ✓")
        if self.models_status["keypoint"]:
            model_status.append("Keypoint ✓")
        
        if model_status:
            status_text = "Model: " + ", ".join(model_status)
            cv2.putText(frame, status_text, (20, h - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)