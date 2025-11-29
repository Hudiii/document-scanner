import cv2
import argparse
import os
import sys

# Add src to path so we can import our modules
sys.path.append('src')
sys.path.append('utils')

from src.document_scanner import DocumentScanner
from utils.metrics import EvaluationMetrics

def main():
    parser = argparse.ArgumentParser(description='Document Scanner - Algorithm Processing Part')
    parser.add_argument('--input', '-i', required=True, help='Input image path')
    parser.add_argument('--output', '-o', help='Output scanned document path')
    parser.add_argument('--clahe', action='store_true', help='Use CLAHE pre-processing (Modified System)')
    parser.add_argument('--show', action='store_true', help='Show processing steps')
    parser.add_argument('--save-steps', action='store_true', help='Save all processing steps')
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.input):
        print(f"❌ Error: Input file '{args.input}' not found!")
        return
    
    print("=" * 50)
    print("📄 DOCUMENT SCANNER - ALGORITHM PROCESSING")
    print("=" * 50)
    print(f"Input: {args.input}")
    print(f"CLAHE: {'Enabled' if args.clahe else 'Disabled'}")
    print("-" * 50)
    
    # Initialize scanner
    scanner = DocumentScanner(use_clahe=args.clahe)
    
    # Process image
    success, results = scanner.scan_document(args.input)
    
    if success:
        print("\n✅ Document scanning completed successfully!")
        
        # Save output if specified
        if args.output and 'warped' in results and results['warped'] is not None:
            cv2.imwrite(args.output, results['warped'])
            print(f"💾 Scanned document saved to: {args.output}")
        
        # Save processing steps if requested
        if args.save_steps:
            scanner.save_processing_steps()
            print("📁 All processing steps saved to 'results/' folder")
        
        # Display processing summary
        summary = scanner.get_processing_summary()
        print("\n📊 PROCESSING SUMMARY:")
        for step, info in summary.items():
            print(f"  {step:15}: {info}")
        
        # Calculate and display metrics
        if 'warped' in results and results['warped'] is not None:
            metrics = EvaluationMetrics.evaluate_scanning_results(
                results['original'], results['warped']
            )
            print("\n📈 EVALUATION METRICS:")
            for metric, value in metrics.items():
                print(f"  {metric:20}: {value}")
        
        # Display images if requested
        if args.show:
            display_processing_steps(results)
            
    else:
        print("❌ Document scanning failed!")

def display_processing_steps(results):
    """
    Display all processing steps
    """
    print("\n🖼️ Displaying processing steps...")
    print("Press any key to move to next image, 'q' to quit")
    
    steps = [
        ('Original Image', 'original'),
        ('Preprocessed Image', 'preprocessed'),
        ('Edge Detection', 'edges'),
        ('Contours Detection', 'contour_image'),
        ('Scanned Document', 'warped')
    ]
    
    for title, key in steps:
        if key in results and results[key] is not None:
            # Resize large images for display
            display_img = results[key]
            h, w = display_img.shape[:2]
            if w > 1000:
                scale = 1000 / w
                display_img = cv2.resize(display_img, (int(w*scale), int(h*scale)))
            
            cv2.imshow(title, display_img)
            key = cv2.waitKey(0)
            if key == ord('q'):
                break
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()