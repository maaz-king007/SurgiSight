"""
Surgical Video Frame Extraction Tool
Extracts frames from surgical videos with quality filtering and intelligent selection
"""

import cv2
import numpy as np
import argparse
import json
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

class FrameExtractor:
    def __init__(self, video_path, output_dir):
        self.video_path = video_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Open video and get properties
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"\n{'='*70}")
        print(f"VIDEO INFORMATION")
        print(f"{'='*70}")
        print(f"File: {Path(video_path).name}")
        print(f"Resolution: {self.width}x{self.height}")
        print(f"FPS: {self.fps:.2f}")
        print(f"Total frames: {self.total_frames:,}")
        print(f"Duration: {self.duration:.2f}s ({self.duration/60:.2f} minutes)")
        print(f"{'='*70}\n")
    
    def calculate_blur_score(self, frame):
        """Calculate sharpness using Laplacian variance"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var()
    
    def calculate_brightness(self, frame):
        """Calculate average brightness"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        return np.mean(hsv[:, :, 2])
    
    def calculate_frame_difference(self, frame1, frame2):
        """Calculate difference between frames"""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray1, gray2)
        return np.mean(diff)
    
    def extract_uniform(self, interval=5, quality_filter=True, 
                       blur_threshold=80.0, brightness_range=(30, 230)):
        """
        Extract frames at uniform intervals with optional quality filtering
        """
        print(f"Extraction Mode: Uniform (every {interval} frames)")
        if quality_filter:
            print(f"Quality filtering: ON")
            print(f"  - Blur threshold: {blur_threshold}")
            print(f"  - Brightness range: {brightness_range}")
        else:
            print(f"Quality filtering: OFF")
        print()
        
        saved_count = 0
        rejected_blur = 0
        rejected_brightness = 0
        quality_stats = []
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        with tqdm(total=self.total_frames, desc="Processing") as pbar:
            frame_count = 0
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                if frame_count % interval == 0:
                    save_frame = True
                    
                    if quality_filter:
                        blur_score = self.calculate_blur_score(frame)
                        brightness = self.calculate_brightness(frame)
                        
                        if blur_score < blur_threshold:
                            save_frame = False
                            rejected_blur += 1
                        elif brightness < brightness_range[0] or brightness > brightness_range[1]:
                            save_frame = False
                            rejected_brightness += 1
                    else:
                        blur_score = brightness = None
                    
                    if save_frame:
                        timestamp = frame_count / self.fps
                        filename = f"frame_{saved_count:06d}.jpg"
                        output_path = self.output_dir / filename
                        cv2.imwrite(str(output_path), frame, 
                                  [cv2.IMWRITE_JPEG_QUALITY, 95])
                        
                        quality_stats.append({
                            'frame_id': saved_count,
                            'original_frame': frame_count,
                            'timestamp': f"{timestamp:.2f}s",
                            'blur_score': f"{blur_score:.2f}" if blur_score else "N/A",
                            'brightness': f"{brightness:.2f}" if brightness else "N/A"
                        })
                        
                        saved_count += 1
                
                frame_count += 1
                pbar.update(1)
        
        self._print_summary(saved_count, rejected_blur, rejected_brightness, quality_stats)
        return saved_count, quality_stats
    
    def extract_smart(self, min_interval=30, diff_threshold=15.0, 
                     max_frames=5000, quality_filter=True,
                     blur_threshold=80.0, brightness_range=(30, 230)):
        """
        Extract frames based on scene changes with quality filtering
        """
        print(f"Extraction Mode: Smart (scene detection)")
        print(f"  - Minimum interval: {min_interval} frames ({min_interval/self.fps:.2f}s)")
        print(f"  - Difference threshold: {diff_threshold}")
        print(f"  - Max frames: {max_frames}")
        if quality_filter:
            print(f"  - Quality filtering: ON")
            print(f"  - Blur threshold: {blur_threshold}")
            print(f"  - Brightness range: {brightness_range}")
        print()
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        ret, prev_frame = self.cap.read()
        if not ret:
            return 0, []
        
        # Save first frame if it passes quality check
        saved_count = 0
        quality_stats = []
        rejected_blur = 0
        rejected_brightness = 0
        
        if not quality_filter or (self.calculate_blur_score(prev_frame) > blur_threshold):
            cv2.imwrite(str(self.output_dir / "frame_000000.jpg"), prev_frame,
                       [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved_count = 1
        
        frame_count = 1
        frames_since_last_save = 0
        
        with tqdm(total=self.total_frames, desc="Processing") as pbar:
            while saved_count < max_frames:
                ret, curr_frame = self.cap.read()
                if not ret:
                    break
                
                frames_since_last_save += 1
                
                if frames_since_last_save >= min_interval:
                    diff = self.calculate_frame_difference(prev_frame, curr_frame)
                    
                    if diff > diff_threshold:
                        save_frame = True
                        
                        if quality_filter:
                            blur_score = self.calculate_blur_score(curr_frame)
                            brightness = self.calculate_brightness(curr_frame)
                            
                            if blur_score < blur_threshold:
                                save_frame = False
                                rejected_blur += 1
                            elif brightness < brightness_range[0] or brightness > brightness_range[1]:
                                save_frame = False
                                rejected_brightness += 1
                        else:
                            blur_score = brightness = None
                        
                        if save_frame:
                            timestamp = frame_count / self.fps
                            filename = f"frame_{saved_count:06d}.jpg"
                            cv2.imwrite(str(self.output_dir / filename), curr_frame,
                                      [cv2.IMWRITE_JPEG_QUALITY, 95])
                            
                            quality_stats.append({
                                'frame_id': saved_count,
                                'original_frame': frame_count,
                                'timestamp': f"{timestamp:.2f}s",
                                'scene_diff': f"{diff:.2f}",
                                'blur_score': f"{blur_score:.2f}" if blur_score else "N/A",
                                'brightness': f"{brightness:.2f}" if brightness else "N/A"
                            })
                            
                            prev_frame = curr_frame.copy()
                            saved_count += 1
                            frames_since_last_save = 0
                
                frame_count += 1
                pbar.update(1)
        
        self._print_summary(saved_count, rejected_blur, rejected_brightness, quality_stats)
        return saved_count, quality_stats
    
    def _print_summary(self, saved_count, rejected_blur, rejected_brightness, quality_stats):
        """Print extraction summary"""
        print(f"\n{'='*70}")
        print(f"EXTRACTION SUMMARY")
        print(f"{'='*70}")
        print(f"Total frames processed: {self.total_frames:,}")
        print(f"Frames extracted: {saved_count:,}")
        print(f"Rejected (blur): {rejected_blur:,}")
        print(f"Rejected (brightness): {rejected_brightness:,}")
        
        if saved_count > 0:
            print(f"\nEstimated dataset size:")
            print(f"  - Training (70%): ~{int(saved_count * 0.7)} frames")
            print(f"  - Validation (15%): ~{int(saved_count * 0.15)} frames")
            print(f"  - Test (15%): ~{int(saved_count * 0.15)} frames")
        
        # Save stats
        stats_file = self.output_dir / "extraction_stats.json"
        with open(stats_file, 'w') as f:
            json.dump({
                'extraction_date': datetime.now().isoformat(),
                'video_info': {
                    'fps': self.fps,
                    'total_frames': self.total_frames,
                    'duration': self.duration,
                    'resolution': f"{self.width}x{self.height}"
                },
                'extraction_summary': {
                    'frames_extracted': saved_count,
                    'rejected_blur': rejected_blur,
                    'rejected_brightness': rejected_brightness
                },
                'frames': quality_stats
            }, f, indent=2)
        
        print(f"\nStats saved to: {stats_file}")
        print(f"Frames saved to: {self.output_dir}")
        print(f"{'='*70}\n")
    
    def __del__(self):
        if hasattr(self, 'cap'):
            self.cap.release()

def main():
    parser = argparse.ArgumentParser(
        description='Extract frames from surgical videos',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract every 5th frame with quality filtering
  python script.py video.mp4 --mode uniform --interval 5 --quality-filter
  
  # Smart extraction with scene detection
  python script.py video.mp4 --mode smart --min-interval 30 --diff-threshold 20
  
  # Extract without quality filtering (get all frames)
  python script.py video.mp4 --mode uniform --interval 10 --no-quality-filter
        """
    )
    
    parser.add_argument('video', help='Path to video file')
    parser.add_argument('--output', '-o', default='extracted_frames',
                       help='Output directory (default: extracted_frames)')
    parser.add_argument('--mode', choices=['uniform', 'smart'], default='uniform',
                       help='Extraction mode (default: uniform)')
    
    # Uniform mode options
    parser.add_argument('--interval', type=int, default=5,
                       help='Frame interval for uniform mode (default: 5)')
    
    # Smart mode options
    parser.add_argument('--min-interval', type=int, default=30,
                       help='Minimum frames between extractions in smart mode (default: 30)')
    parser.add_argument('--diff-threshold', type=float, default=15.0,
                       help='Scene change threshold in smart mode (default: 15.0)')
    parser.add_argument('--max-frames', type=int, default=5000,
                       help='Maximum frames to extract in smart mode (default: 5000)')
    
    # Quality filtering options
    parser.add_argument('--quality-filter', dest='quality_filter', 
                       action='store_true', default=True,
                       help='Enable quality filtering (default)')
    parser.add_argument('--no-quality-filter', dest='quality_filter', 
                       action='store_false',
                       help='Disable quality filtering')
    parser.add_argument('--blur-threshold', type=float, default=80.0,
                       help='Minimum blur score (higher=sharper) (default: 80.0)')
    parser.add_argument('--brightness-min', type=int, default=30,
                       help='Minimum brightness (default: 30)')
    parser.add_argument('--brightness-max', type=int, default=230,
                       help='Maximum brightness (default: 230)')
    
    args = parser.parse_args()
    
    # Create extractor
    extractor = FrameExtractor(args.video, args.output)
    
    # Extract frames based on mode
    if args.mode == 'uniform':
        extractor.extract_uniform(
            interval=args.interval,
            quality_filter=args.quality_filter,
            blur_threshold=args.blur_threshold,
            brightness_range=(args.brightness_min, args.brightness_max)
        )
    else:  # smart
        extractor.extract_smart(
            min_interval=args.min_interval,
            diff_threshold=args.diff_threshold,
            max_frames=args.max_frames,
            quality_filter=args.quality_filter,
            blur_threshold=args.blur_threshold,
            brightness_range=(args.brightness_min, args.brightness_max)
        )

if __name__ == '__main__':
    main()