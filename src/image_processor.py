import cv2
import numpy as np

class ImageProcessor:
    def __init__(self):
        self.min_area = 5000
        
    def apply_clahe(self, image, clip_limit=2.0, grid_size=(8,8)):
        """
        [PRE-PROCESSING CLAHE] - Hanya untuk Sistem Modified
        """
        try:
            # Convert to LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
            l_clahe = clahe.apply(l)
            
            # Merge channels back
            lab_clahe = cv2.merge([l_clahe, a, b])
            result = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
            
            return result
            
        except Exception as e:
            print(f"❌ Error in CLAHE: {e}")
            return image
    
    def detect_edges(self, image, low_threshold=50, high_threshold=150):
        """
        [EDGE DETECTION - CANNY]
        """
        try:
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Apply Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Apply Canny edge detection
            edges = cv2.Canny(blurred, low_threshold, high_threshold)
            
            return edges
            
        except Exception as e:
            print(f"❌ Error in edge detection: {e}")
            return None
    
    def find_document_contours(self, edges, original_image, min_area_ratio=0.05):
        """
        [FIND CONTOURS]
        """
        try:
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return [], original_image.copy()
            
            # Calculate minimum area threshold
            image_area = original_image.shape[0] * original_image.shape[1]
            min_area = image_area * min_area_ratio
            
            # Sort contours by area and get the largest ones
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            
            # Find document contour (approximated as quadrilateral)
            document_contours = []
            contour_image = original_image.copy()
            
            for contour in contours:
                # Filter by area
                if cv2.contourArea(contour) < min_area:
                    continue
                    
                # Approximate contour
                peri = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
                
                # If contour has 4 points, it's likely a document
                if len(approx) == 4:
                    document_contours.append(approx)
                    # Draw contour on image
                    cv2.drawContours(contour_image, [approx], -1, (0, 255, 0), 3)
                    
                    # Add corner points
                    for point in approx:
                        x, y = point[0]
                        cv2.circle(contour_image, (x, y), 5, (255, 0, 0), -1)
            
            return document_contours, contour_image
            
        except Exception as e:
            print(f"❌ Error in contour detection: {e}")
            return [], original_image.copy()
    
    def order_points(self, pts):
        """
        Order points in clockwise order
        """
        rect = np.zeros((4, 2), dtype="float32")
        
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        
        return rect
    
    def perspective_transform(self, image, contour):
        """
        [PERSPECTIVE TRANSFORM]
        """
        try:
            # Get contour points and order them
            pts = contour.reshape(4, 2)
            rect = self.order_points(pts)
            
            (tl, tr, br, bl) = rect
            
            # Compute width and height of new image
            width_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
            width_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
            max_width = max(int(width_a), int(width_b))
            
            height_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
            height_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
            max_height = max(int(height_a), int(height_b))
            
            # Destination points for transform
            dst = np.array([
                [0, 0],
                [max_width - 1, 0],
                [max_width - 1, max_height - 1],
                [0, max_height - 1]
            ], dtype="float32")
            
            # Apply perspective transform
            matrix = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
            
            return warped
            
        except Exception as e:
            print(f"❌ Error in perspective transform: {e}")
            return None