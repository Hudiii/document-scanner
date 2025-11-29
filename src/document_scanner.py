import cv2
import numpy as np
import os
from .image_processor import ImageProcessor

class DocumentScanner:
    def __init__(self, use_clahe=False):
        """
        Initialize Document Scanner
        
        Args:
            use_clahe (bool): Whether to use CLAHE pre-processing (Modified System)
        """
        self.use_clahe = use_clahe
        self.processor = ImageProcessor()
        self.processing_steps = {}
        
    def scan_document(self, image_path):
        """
        Main pipeline for document scanning
        
        Args:
            image_path (str): Path to input image
            
        Returns:
            dict: Dictionary containing all processing steps and results
        """
        try:
            # [INPUT CITRA ASLI]
            print("📁 Loading original image...")
            original_image = cv2.imread(image_path)
            if original_image is None:
                raise ValueError(f"❌ Could not load image from {image_path}")
            
            self.processing_steps['original'] = original_image.copy()
            print("✅ Original image loaded")
            
            # [PRE-PROCESSING CLAHE] ← (Hanya untuk Sistem Modified)
            if self.use_clahe:
                print("🔧 Applying CLAHE pre-processing...")
                preprocessed = self.processor.apply_clahe(original_image)
            else:
                preprocessed = original_image.copy()
                
            self.processing_steps['preprocessed'] = preprocessed.copy()
            print("✅ Pre-processing completed")
            
            # [EDGE DETECTION - CANNY]
            print("🔍 Performing edge detection...")
            edges = self.processor.detect_edges(preprocessed)
            self.processing_steps['edges'] = edges.copy()
            print("✅ Edge detection completed")
            
            # [FIND CONTOURS]
            print("📐 Finding contours...")
            document_contours, contour_image = self.processor.find_document_contours(edges, original_image)
            self.processing_steps['contours'] = document_contours
            self.processing_steps['contour_image'] = contour_image.copy()
            print(f"✅ Found {len(document_contours)} document contours")
            
            # [PERSPECTIVE TRANSFORM]
            if len(document_contours) > 0:
                print("🔄 Applying perspective transform...")
                warped = self.processor.perspective_transform(original_image, document_contours[0])
                self.processing_steps['warped'] = warped.copy()
                print("✅ Perspective transform completed")
            else:
                self.processing_steps['warped'] = None
                print("⚠️ No document contour found, skipping perspective transform")
                
            # [OUTPUT DOCUMENT SCAN]
            print("🎯 Document scanning pipeline completed!")
            
            return True, self.processing_steps
            
        except Exception as e:
            print(f"❌ Error in scan_document: {str(e)}")
            return False, {}
    
    def save_processing_steps(self, output_dir="results"):
        """
        Save all processing steps as images for debugging
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        for step_name, image in self.processing_steps.items():
            if image is not None:
                output_path = os.path.join(output_dir, f"{step_name}.jpg")
                # Convert binary images to 3-channel for saving
                if len(image.shape) == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                cv2.imwrite(output_path, image)
                print(f"💾 Saved {step_name} to {output_path}")
    
    def get_processing_summary(self):
        """
        Get summary of processing steps
        """
        summary = {}
        for step_name, image in self.processing_steps.items():
            if image is not None:
                summary[step_name] = {
                    'shape': image.shape,
                    'dtype': str(image.dtype)
                }
            else:
                summary[step_name] = 'None'
        return summary