# # api_inference.py
# import tensorflow as tf
# import numpy as np
# from PIL import Image
# import os
# from fastapi import FastAPI, File, UploadFile, HTTPException
# from fastapi.responses import JSONResponse
# import uvicorn
# import io
# import logging
# from datetime import datetime
# from typing import List, Dict, Any
# import json

# # Setup logging
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# # Initialize FastAPI app
# app = FastAPI(
#     title="Image Classification API",
#     description="API for classifying corn leaf diseases",
#     version="1.0.0"
# )

# # Global variables for model and class names
# model = None
# class_names = None

# def convert_numpy_types(obj):
#     """Recursively convert numpy types to Python native types for JSON serialization"""
#     if isinstance(obj, np.integer):
#         return int(obj)
#     elif isinstance(obj, np.floating):
#         return float(obj)
#     elif isinstance(obj, np.ndarray):
#         return obj.tolist()
#     elif isinstance(obj, dict):
#         return {key: convert_numpy_types(value) for key, value in obj.items()}
#     elif isinstance(obj, list):
#         return [convert_numpy_types(item) for item in obj]
#     elif hasattr(obj, '__dict__'):
#         return convert_numpy_types(obj.__dict__)
#     else:
#         return obj

# def load_model():
#     """Load the trained model and class names"""
#     global model, class_names
    
#     try:
#         # Load your saved model
#         model_path = 'best_model.keras'
#         if not os.path.exists(model_path):
#             raise FileNotFoundError(f"Model file not found at {model_path}")
        
#         logger.info(f"Loading model from {model_path}")
#         model = tf.keras.models.load_model(model_path)
        
#         # Define your class names (make sure these match your training)
#         class_names = ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy']
        
#         logger.info(f"Model loaded successfully. Classes: {class_names}")
#         return True
#     except Exception as e:
#         logger.error(f"Error loading model: {str(e)}")
#         return False

# @app.on_event("startup")
# async def startup_event():
#     """Load model on startup"""
#     if not load_model():
#         logger.error("Failed to load model. API may not function properly.")

# def predict(model, img, class_names):
#     """Your exact prediction function"""
#     img_array = tf.keras.preprocessing.image.img_to_array(img)
#     img_array = tf.expand_dims(img_array, 0)
#     predictions = model.predict(img_array, verbose=0)
#     predicted_class = class_names[np.argmax(predictions[0])]
#     confidence = round(float(np.max(predictions[0])) * 100, 2)  # Convert to float
#     return predicted_class, confidence, predictions[0]

# def process_uploaded_image(file_content: bytes, target_size=(256, 256)):
#     """Process uploaded image file"""
#     try:
#         # Load image from bytes
#         img = Image.open(io.BytesIO(file_content))
        
#         # Convert to RGB if necessary
#         if img.mode != 'RGB':
#             img = img.convert('RGB')
        
#         # Resize image
#         img = img.resize(target_size)
        
#         # Convert to format expected by your model
#         img = tf.keras.preprocessing.image.img_to_array(img)
#         img = tf.keras.preprocessing.image.array_to_img(img)
        
#         return img
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

# @app.get("/")
# async def root():
#     """Root endpoint with API information"""
#     return {
#         "message": "Image Classification API",
#         "status": "running",
#         "model_loaded": model is not None,
#         "endpoints": {
#             "health": "/health",
#             "predict": "/predict (POST)",
#             "predict_with_details": "/predict/details (POST)"
#         }
#     }

# @app.get("/health")
# async def health_check():
#     """Health check endpoint"""
#     return {
#         "status": "healthy",
#         "model_loaded": model is not None,
#         "timestamp": datetime.now().isoformat()
#     }

# @app.post("/predict")
# async def predict_endpoint(file: UploadFile = File(...)):
#     """
#     Predict the class of an uploaded image file.
    
#     Args:
#         file: Image file (jpg, jpeg, png, etc.)
    
#     Returns:
#         JSON with prediction results
#     """
#     # Check if model is loaded
#     if model is None or class_names is None:
#         raise HTTPException(status_code=503, detail="Model not loaded. Please try again later.")
    
#     # Validate file type
#     allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
#     file_extension = os.path.splitext(file.filename)[1].lower()
    
#     if file_extension not in allowed_extensions:
#         raise HTTPException(
#             status_code=400,
#             detail=f"Invalid file type. Allowed types: {', '.join(allowed_extensions)}"
#         )
    
#     # Read file content
#     try:
#         contents = await file.read()
#         if len(contents) == 0:
#             raise HTTPException(status_code=400, detail="Empty file uploaded")
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}")
    
#     # Process image
#     img = process_uploaded_image(contents)
    
#     # Make prediction
#     try:
#         predicted_class, confidence, _ = predict(model, img, class_names)
        
#         result = {
#             "filename": file.filename,
#             "predicted_class": predicted_class,
#             "confidence": confidence,
#             "status": "success"
#         }
        
#         # Convert numpy types before returning
#         return convert_numpy_types(result)
#     except Exception as e:
#         logger.error(f"Prediction error: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# @app.post("/predict/details")
# async def predict_with_details(file: UploadFile = File(...)):
#     """
#     Predict the class of an uploaded image file with detailed probabilities.
    
#     Args:
#         file: Image file (jpg, jpeg, png, etc.)
    
#     Returns:
#         JSON with prediction results including all class probabilities
#     """
#     # Check if model is loaded
#     if model is None or class_names is None:
#         raise HTTPException(status_code=503, detail="Model not loaded. Please try again later.")
    
#     # Validate file type
#     allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
#     file_extension = os.path.splitext(file.filename)[1].lower()
    
#     if file_extension not in allowed_extensions:
#         raise HTTPException(
#             status_code=400,
#             detail=f"Invalid file type. Allowed types: {', '.join(allowed_extensions)}"
#         )
    
#     # Read file content
#     try:
#         contents = await file.read()
#         if len(contents) == 0:
#             raise HTTPException(status_code=400, detail="Empty file uploaded")
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}")
    
#     # Process image
#     img = process_uploaded_image(contents)
    
#     try:
#         # Get prediction with probabilities
#         predicted_class, confidence, all_predictions = predict(model, img, class_names)
        
#         # Create detailed probabilities dictionary with native Python types
#         all_probabilities = {}
#         for i, prob in enumerate(all_predictions):
#             prob_float = float(prob)  # Convert numpy float32 to Python float
#             all_probabilities[class_names[i]] = {
#                 "probability": prob_float,
#                 "percentage": round(prob_float * 100, 2)
#             }
        
#         result = {
#             "filename": file.filename,
#             "predicted_class": predicted_class,
#             "confidence": confidence,
#             "all_probabilities": all_probabilities,
#             "status": "success"
#         }
        
#         # Convert numpy types before returning
#         return convert_numpy_types(result)
#     except Exception as e:
#         logger.error(f"Detailed prediction error: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# @app.post("/predict/batch")
# async def batch_predict(files: List[UploadFile] = File(...)):
#     """
#     Predict multiple images in a batch.
    
#     Args:
#         files: List of image files
    
#     Returns:
#         JSON with predictions for all files
#     """
#     # Check if model is loaded
#     if model is None or class_names is None:
#         raise HTTPException(status_code=503, detail="Model not loaded. Please try again later.")
    
#     results = []
    
#     for file in files:
#         try:
#             # Validate file type
#             allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
#             file_extension = os.path.splitext(file.filename)[1].lower()
            
#             if file_extension not in allowed_extensions:
#                 results.append({
#                     "filename": file.filename,
#                     "error": f"Invalid file type. Allowed types: {', '.join(allowed_extensions)}",
#                     "status": "failed"
#                 })
#                 continue
            
#             # Read file content
#             contents = await file.read()
            
#             if len(contents) == 0:
#                 results.append({
#                     "filename": file.filename,
#                     "error": "Empty file",
#                     "status": "failed"
#                 })
#                 continue
            
#             # Process image
#             img = process_uploaded_image(contents)
            
#             # Make prediction
#             predicted_class, confidence, _ = predict(model, img, class_names)
            
#             results.append({
#                 "filename": file.filename,
#                 "predicted_class": predicted_class,
#                 "confidence": confidence,
#                 "status": "success"
#             })
#         except Exception as e:
#             results.append({
#                 "filename": file.filename,
#                 "error": str(e),
#                 "status": "failed"
#             })
    
#     result_dict = {
#         "batch_results": results,
#         "total_files": len(files),
#         "successful": len([r for r in results if r["status"] == "success"])
#     }
    
#     # Convert numpy types before returning
#     return convert_numpy_types(result_dict)

# @app.post("/predict/raw")
# async def predict_raw(file: UploadFile = File(...)):
#     """
#     Raw prediction endpoint that mimics the original inference script output.
#     Returns probabilities in the same format as the original inference script.
#     """
#     # Check if model is loaded
#     if model is None or class_names is None:
#         raise HTTPException(status_code=503, detail="Model not loaded. Please try again later.")
    
#     # Read file content
#     try:
#         contents = await file.read()
#         if len(contents) == 0:
#             raise HTTPException(status_code=400, detail="Empty file uploaded")
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}")
    
#     # Process image
#     img = process_uploaded_image(contents)
    
#     try:
#         # Get prediction with probabilities
#         predicted_class, confidence, all_predictions = predict(model, img, class_names)
        
#         # Format probabilities like the original inference script
#         probabilities_list = []
#         for i, prob in enumerate(all_predictions):
#             prob_float = float(prob)
#             probabilities_list.append({
#                 "class": class_names[i],
#                 "probability": prob_float,
#                 "percentage": f"{prob_float:.2%}"
#             })
        
#         # Sort by probability (descending)
#         probabilities_list.sort(key=lambda x: x["probability"], reverse=True)
        
#         result = {
#             "filename": file.filename,
#             "predicted_class": predicted_class,
#             "confidence": f"{confidence}%",
#             "probabilities": probabilities_list,
#             "status": "success",
#             "inference_time": datetime.now().isoformat()
#         }
        
#         # Convert numpy types before returning
#         return convert_numpy_types(result)
#     except Exception as e:
#         logger.error(f"Raw prediction error: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# # Error handlers
# @app.exception_handler(HTTPException)
# async def http_exception_handler(request, exc):
#     return JSONResponse(
#         status_code=exc.status_code,
#         content={"error": exc.detail, "status": "error"}
#     )

# @app.exception_handler(Exception)
# async def general_exception_handler(request, exc):
#     logger.error(f"Unhandled error: {str(exc)}")
#     return JSONResponse(
#         status_code=500,
#         content={"error": "Internal server error", "status": "error"}
#     )

# if __name__ == "__main__":
#     # For local development
#     uvicorn.run(
#         "api_inference:app",
#         host="0.0.0.0",
#         port=8000,
#         reload=True,
#         log_level="info"
#     )

# api_inference_fixed.py
import tensorflow as tf
import numpy as np
from PIL import Image
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import io
import logging
from datetime import datetime
from typing import List, Dict, Any
import json
from fastapi.middleware.cors import CORSMiddleware

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Image Classification API",
    description="API for classifying corn leaf diseases",
    version="1.0.0"
)

# Add CORS middleware to allow requests from browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and class names
model = None
class_names = None

def convert_numpy_types(obj):
    """Recursively convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif hasattr(obj, '__dict__'):
        return convert_numpy_types(obj.__dict__)
    else:
        return obj

def load_model():
    """Load the trained model and class names"""
    global model, class_names
    
    try:
        # Load your saved model
        model_path = 'best_model.keras'
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        
        logger.info(f"Loading model from {model_path}")
        model = tf.keras.models.load_model(model_path)
        
        # Define your class names (make sure these match your training)
        class_names = ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy']
        
        logger.info(f"Model loaded successfully. Classes: {class_names}")
        return True
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    if not load_model():
        logger.error("Failed to load model. API may not function properly.")

def predict(model, img, class_names):
    """Your exact prediction function"""
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    predictions = model.predict(img_array, verbose=0)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(float(np.max(predictions[0])) * 100, 2)  # Convert to float
    return predicted_class, confidence, predictions[0]

def process_uploaded_image(file_content: bytes, target_size=(256, 256)):
    """Process uploaded image file"""
    try:
        # Load image from bytes
        img = Image.open(io.BytesIO(file_content))
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize image
        img = img.resize(target_size)
        
        # Convert to format expected by your model
        img = tf.keras.preprocessing.image.img_to_array(img)
        img = tf.keras.preprocessing.image.array_to_img(img)
        
        return img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Image Classification API",
        "status": "running",
        "model_loaded": model is not None,
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST) - accepts /predict/ as well",
            "predict_with_details": "/predict/details (POST)",
            "raw_prediction": "/predict/raw (POST)"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }

# Helper function to handle predictions
async def _predict_handler(file: UploadFile, detailed: bool = False, raw: bool = False):
    """Shared prediction handler"""
    # Check if model is loaded
    if model is None or class_names is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please try again later.")
    
    # Validate file type
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    file_extension = os.path.splitext(file.filename)[1].lower()
    
    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed types: {', '.join(allowed_extensions)}"
        )
    
    # Read file content
    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}")
    
    # Process image
    img = process_uploaded_image(contents)
    
    # Make prediction
    try:
        predicted_class, confidence, all_predictions = predict(model, img, class_names)
        
        if raw:
            # Format probabilities like the original inference script
            probabilities_list = []
            for i, prob in enumerate(all_predictions):
                prob_float = float(prob)
                probabilities_list.append({
                    "class": class_names[i],
                    "probability": prob_float,
                    "percentage": f"{prob_float:.2%}"
                })
            
            # Sort by probability (descending)
            probabilities_list.sort(key=lambda x: x["probability"], reverse=True)
            
            result = {
                "filename": file.filename,
                "predicted_class": predicted_class,
                "confidence": f"{confidence}%",
                "probabilities": probabilities_list,
                "status": "success",
                "inference_time": datetime.now().isoformat()
            }
            
        elif detailed:
            # Create detailed probabilities dictionary with native Python types
            all_probabilities = {}
            for i, prob in enumerate(all_predictions):
                prob_float = float(prob)  # Convert numpy float32 to Python float
                all_probabilities[class_names[i]] = {
                    "probability": prob_float,
                    "percentage": round(prob_float * 100, 2)
                }
            
            result = {
                "filename": file.filename,
                "predicted_class": predicted_class,
                "confidence": confidence,
                "all_probabilities": all_probabilities,
                "status": "success"
            }
        else:
            # Basic prediction
            result = {
                "filename": file.filename,
                "predicted_class": predicted_class,
                "confidence": confidence,
                "status": "success"
            }
        
        # Convert numpy types before returning
        return convert_numpy_types(result)
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# Define routes with and without trailing slashes
@app.post("/predict")
@app.post("/predict/")  # Add this line to handle trailing slash
async def predict_endpoint(file: UploadFile = File(...)):
    """Handle prediction with or without trailing slash"""
    return await _predict_handler(file, detailed=False)

@app.post("/predict/details")
@app.post("/predict/details/")  # Add trailing slash version
async def predict_with_details(file: UploadFile = File(...)):
    """Handle detailed prediction with or without trailing slash"""
    return await _predict_handler(file, detailed=True)

@app.post("/predict/raw")
@app.post("/predict/raw/")  # Add trailing slash version
async def predict_raw(file: UploadFile = File(...)):
    """Handle raw prediction with or without trailing slash"""
    return await _predict_handler(file, raw=True)

# Batch prediction with trailing slash support
@app.post("/predict/batch")
@app.post("/predict/batch/")
async def batch_predict(files: List[UploadFile] = File(...)):
    """Predict multiple images in a batch."""
    # Check if model is loaded
    if model is None or class_names is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please try again later.")
    
    results = []
    
    for file in files:
        try:
            # Validate file type
            allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
            file_extension = os.path.splitext(file.filename)[1].lower()
            
            if file_extension not in allowed_extensions:
                results.append({
                    "filename": file.filename,
                    "error": f"Invalid file type. Allowed types: {', '.join(allowed_extensions)}",
                    "status": "failed"
                })
                continue
            
            # Read file content
            contents = await file.read()
            
            if len(contents) == 0:
                results.append({
                    "filename": file.filename,
                    "error": "Empty file",
                    "status": "failed"
                })
                continue
            
            # Process image
            img = process_uploaded_image(contents)
            
            # Make prediction
            predicted_class, confidence, _ = predict(model, img, class_names)
            
            results.append({
                "filename": file.filename,
                "predicted_class": predicted_class,
                "confidence": confidence,
                "status": "success"
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e),
                "status": "failed"
            })
    
    result_dict = {
        "batch_results": results,
        "total_files": len(files),
        "successful": len([r for r in results if r["status"] == "success"])
    }
    
    # Convert numpy types before returning
    return convert_numpy_types(result_dict)

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "status": "error"}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled error: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "status": "error"}
    )

if __name__ == "__main__":
    # For local development
    uvicorn.run(
        "api_inference:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )