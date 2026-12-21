import os
import numpy as np
import time
from typing import Optional, Tuple
import logging
from app.core.config import settings

logger = logging.getLogger(__name__)


class ECGModelService:
    """Service for loading and running ECG classification model"""
    
    def __init__(self):
        self.model = None
        self.model_version = settings.MODEL_VERSION
        self.model_path = settings.ECG_MODEL_PATH
        
    def load_model(self):
        """Load the pretrained ECG model"""
        if self.model is not None:
            logger.info("Model already loaded")
            return
            
        if not os.path.exists(self.model_path):
            logger.error(f"Model file not found at: {self.model_path}")
            logger.error("Please place the pretrained_ecg_model.hdf5 file in the models/ directory")
            return
        
        try:
            import tensorflow as tf
            logger.info(f"Loading ECG model from {self.model_path}")
            self.model = tf.keras.models.load_model(self.model_path, compile=False)
            logger.info("ECG model loaded successfully")
            logger.info(f"Model input shape: {self.model.input_shape}")
            logger.info(f"Model output shape: {self.model.output_shape}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            self.model = None
    
    def is_model_loaded(self) -> bool:
        """Check if model is loaded"""
        return self.model is not None
    
    def validate_ecg_input(self, ecg_data: np.ndarray) -> Tuple[bool, str]:
        """
        Validate ECG input data
        Expected shape: (4096, 12)
        """
        if ecg_data is None:
            return False, "ECG data is None"
        
        if not isinstance(ecg_data, np.ndarray):
            return False, "ECG data must be a numpy array"
        
        if ecg_data.shape != (4096, 12):
            return False, f"Invalid ECG shape. Expected (4096, 12), got {ecg_data.shape}"
        
        if not np.isfinite(ecg_data).all():
            return False, "ECG data contains NaN or infinity values"
        
        return True, "Valid"
    
    def predict(self, ecg_data: np.ndarray) -> Tuple[Optional[np.ndarray], float, Optional[str]]:
        """
        Run inference on ECG data
        
        Args:
            ecg_data: numpy array of shape (4096, 12)
        
        Returns:
            tuple: (predictions, inference_time_ms, error_message)
                predictions: array of 5 probabilities [1dAVb, RBBB, LBBB, AF, ST]
                             (SB removed due to low recall ~25%)
                inference_time_ms: time taken for inference in milliseconds
                error_message: None if successful, error string otherwise
        """
        if not self.is_model_loaded():
            return None, 0.0, "Model not loaded. Please check if the model file exists."
        
        # Validate input
        is_valid, message = self.validate_ecg_input(ecg_data)
        if not is_valid:
            return None, 0.0, message
        
        try:
            # Add batch dimension
            ecg_batch = np.expand_dims(ecg_data, axis=0)  # Shape: (1, 4096, 12)
            
            # Run inference
            start_time = time.time()
            predictions = self.model.predict(ecg_batch, verbose=0)
            inference_time_ms = (time.time() - start_time) * 1000
            
            # Extract single prediction
            predictions = predictions[0]  # Shape: (6,)
            
            # Remove SB (index 3) - only return 5 classes: 1dAVb, RBBB, LBBB, AF, ST
            # Original order: [1dAVb, RBBB, LBBB, SB, AF, ST]
            # New order:      [1dAVb, RBBB, LBBB, AF, ST]
            predictions = np.delete(predictions, 3)  # Shape: (5,)
            
            logger.info(f"Inference completed in {inference_time_ms:.2f}ms")
            logger.info(f"Predictions (5 classes, SB removed): {predictions}")
            
            return predictions, inference_time_ms, None
            
        except Exception as e:
            error_msg = f"Error during inference: {str(e)}"
            logger.error(error_msg)
            return None, 0.0, error_msg


# Global model service instance
ecg_model_service = ECGModelService()
