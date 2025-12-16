# test_model_classes.py
from ultralytics import YOLO
import torch

# Load model
model_path = "animal_models/best.pt"
print(f"Loading model from: {model_path}")

try:
    model = YOLO(model_path)
    print("✓ Model loaded")
    
    # Check model structure
    print("\n=== MODEL STRUCTURE ===")
    print(f"Model type: {type(model)}")
    print(f"Model attributes: {dir(model)}")
    
    # Check names
    if hasattr(model, 'names'):
        print(f"\nModel.names type: {type(model.names)}")
        print(f"Model.names content: {model.names}")
        
        if model.names:
            print("\nDetailed class names:")
            for i, name in model.names.items():
                print(f"  Class {i}: '{name}' (type: {type(name)})")
    else:
        print("\nModel doesn't have 'names' attribute!")
    
    # Check model.model
    if hasattr(model, 'model'):
        print(f"\nModel.model type: {type(model.model)}")
        
        # Try to get number of classes
        if hasattr(model.model, 'nc'):
            print(f"Number of classes (nc): {model.model.nc}")
        
        # Check model attributes
        print(f"Model attributes: {dir(model.model)}")
    
    # Try a dummy prediction to see outputs
    print("\n=== TEST PREDICTION ===")
    dummy_img = torch.zeros((1, 3, 640, 640))
    try:
        with torch.no_grad():
            results = model(dummy_img)
            print(f"Prediction results type: {type(results)}")
            
            if hasattr(results[0], 'boxes'):
                boxes = results[0].boxes
                if boxes is not None:
                    print(f"Boxes cls shape: {boxes.cls.shape if hasattr(boxes, 'cls') else 'No cls'}")
                    print(f"Boxes attributes: {dir(boxes)}")
    except Exception as e:
        print(f"Prediction test error: {e}")
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()