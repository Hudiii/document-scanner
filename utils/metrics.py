import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

class EvaluationMetrics:
    @staticmethod
    def calculate_ssim(image1, image2):
        """
        Calculate Structural Similarity Index (SSIM)
        """
        try:
            # Convert to grayscale if needed
            if len(image1.shape) == 3:
                image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
            if len(image2.shape) == 3:
                image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
                
            # Resize images to same dimensions
            if image1.shape != image2.shape:
                image2 = cv2.resize(image2, (image1.shape[1], image1.shape[0]))
                
            score = ssim(image1, image2)
            return round(score, 4)
            
        except Exception as e:
            print(f"❌ Error calculating SSIM: {e}")
            return 0.0
    
    @staticmethod
    def calculate_psnr(image1, image2):
        """
        Calculate Peak Signal-to-Noise Ratio (PSNR)
        """
        try:
            # Resize images to same dimensions
            if image1.shape != image2.shape:
                image2 = cv2.resize(image2, (image1.shape[1], image1.shape[0]))
                
            score = psnr(image1, image2)
            return round(score, 2)
            
        except Exception as e:
            print(f"❌ Error calculating PSNR: {e}")
            return 0.0
    
    @staticmethod
    def evaluate_scanning_results(original_image, scanned_image):
        """
        [EVALUATION METRICS] - Comprehensive evaluation of scanning results
        """
        metrics = {}
        
        try:
            if scanned_image is not None:
                # Basic image metrics
                metrics['ssim'] = EvaluationMetrics.calculate_ssim(original_image, scanned_image)
                metrics['psnr'] = EvaluationMetrics.calculate_psnr(original_image, scanned_image)
                metrics['resolution'] = f"{scanned_image.shape[1]}x{scanned_image.shape[0]}"
            
            return metrics
            
        except Exception as e:
            print(f"❌ Error in evaluation: {e}")
            return {}