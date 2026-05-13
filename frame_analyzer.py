import cv2
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import random
import argparse

class FrameAnalyzer:
    def __init__(self, frames_dir):
        self.frames_dir = Path(frames_dir)
        
        # FIX 1: Sort numerically, not alphabetically
        # "frame_10.jpg" comes AFTER "frame_2.jpg"
        try:
            self.frames = sorted(
                list(self.frames_dir.glob("frame_*.jpg")),
                key=lambda x: int(x.stem.split('_')[-1]) 
            )
        except Exception as e:
            print(f"Warning: Could not sort frames numerically. Fallback to string sort. Error: {e}")
            self.frames = sorted(list(self.frames_dir.glob("frame_*.jpg")))

        if not self.frames:
            raise ValueError(f"No frames found in {frames_dir}")
        
        print(f"Found {len(self.frames)} frames")
    
    def analyze_quality_distribution(self):
        """Analyze quality metrics across all frames"""
        print("\nAnalyzing frame quality...")
        
        sharpness_scores = [] 
        brightness_scores = []
        
        # Sample first 500 frames for speed
        sample_frames = self.frames[:500]
        
        for frame_path in tqdm(sample_frames): 
            img = cv2.imread(str(frame_path))
            if img is None:
                continue

            # Sharpness score (Variance of Laplacian)
            # HIGHER value = SHARPER image
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            sharpness_scores.append(sharpness)
            
            # Brightness
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            brightness = np.mean(hsv[:, :, 2])
            brightness_scores.append(brightness)
        
        if not sharpness_scores:
            print("Error: Could not analyze any frames.")
            return [], []

        print(f"\nQuality Statistics (sampled {len(sharpness_scores)} frames):")
        print(f"  Sharpness (Laplacian Var): min={min(sharpness_scores):.1f}, "
              f"mean={np.mean(sharpness_scores):.1f}, max={max(sharpness_scores):.1f}")
        print(f"  Brightness: min={min(brightness_scores):.1f}, "
              f"mean={np.mean(brightness_scores):.1f}, max={max(brightness_scores):.1f}")
        
        return sharpness_scores, brightness_scores
    
    def create_temporal_splits(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        Create train/val/test splits ensuring temporal separation
        (no consecutive frames in different sets)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01
        
        total = len(self.frames)
        
        # Calculate split sizes
        train_size = int(total * train_ratio)
        val_size = int(total * val_ratio)
        
        # Create temporal splits (divide timeline into segments)
        train_frames = self.frames[:train_size]
        val_frames = self.frames[train_size:train_size + val_size]
        test_frames = self.frames[train_size + val_size:]
        
        splits = {
            'train': [f.name for f in train_frames],
            'val': [f.name for f in val_frames],
            'test': [f.name for f in test_frames]
        }
        
        # Save splits
        splits_file = self.frames_dir / 'dataset_splits.json'
        with open(splits_file, 'w') as f:
            json.dump(splits, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"Dataset Splits Created (Temporal Separation)")
        print(f"{'='*60}")
        print(f"Train: {len(train_frames)} frames (First {train_ratio*100:.0f}%)")
        print(f"Val:   {len(val_frames)} frames (Middle {val_ratio*100:.0f}%)")
        print(f"Test:  {len(test_frames)} frames (Last {test_ratio*100:.0f}%)")
        print(f"\nSaved to: {splits_file}")
        
        return splits
    
    def suggest_annotation_strategy(self):
        """Suggest which frames to annotate first"""
        total = len(self.frames)
        
        print(f"\n{'='*60}")
        print(f"ANNOTATION STRATEGY RECOMMENDATION")
        print(f"{'='*60}")
        print(f"Total frames: {total}")
        
        # Suggest keyframes for initial annotation
        if total > 0:
            # Pick a frame roughly every 3-5 seconds (assuming 30fps source, extracted at 1fps)
            # If total is small, take more frequent samples
            keyframe_interval = max(1, total // 50) # Aim for ~50 keyframes initially
            keyframes = self.frames[::keyframe_interval]
            
            keyframes_file = self.frames_dir / 'keyframes_to_annotate.txt'
            with open(keyframes_file, 'w') as f:
                for frame in keyframes:
                    f.write(f"{frame.name}\n")
            
            print(f"\nKEYFRAME STRATEGY:")
            print(f"  Start by annotating {len(keyframes)} keyframes")
            print(f"  (Sampling every {keyframe_interval}th frame)")
            print(f"  List saved to: {keyframes_file}")
            print(f"  Tip: Annotate these first to train a prototype model.")

    def create_annotation_preview(self, output_file='annotation_preview.html', sample_size=20):
        """Create HTML preview of frames to annotate"""
        
        # Sample randomly for preview to show diversity
        sample_frames = random.sample(self.frames, min(sample_size, len(self.frames)))
        # Sort samples numerically for nicer display
        sample_frames.sort(key=lambda x: int(x.stem.split('_')[-1]))
        
        # FIX 2: Using f-string allows us to put variables directly in string.
        # CRITICAL: CSS curly braces { } must be doubled {{ }} to avoid confusing Python.
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Annotation Preview</title>
            <style>
                body {{ font-family: Arial; margin: 20px; }}
                .frame {{ 
                    display: inline-block; 
                    margin: 10px; 
                    border: 2px solid #ddd;
                    padding: 10px;
                    text-align: center;
                }}
                img {{ max-width: 300px; max-height: 200px; }}
                .info {{ font-size: 12px; color: #666; margin-top: 5px; }}
            </style>
        </head>
        <body>
            <h1>Frame Annotation Preview</h1>
            <p>Total frames: {len(self.frames)}</p>
            <p>Random sample of {len(sample_frames)} frames shown below:</p>
        """
        
        for frame in sample_frames:
            # We assume the HTML is opened in the same dir so relative paths work
            rel_path = frame.name 
            html += f"""
            <div class="frame">
                <img src="{rel_path}">
                <div class="info">{frame.name}</div>
            </div>
            """
        
        html += """
        </body>
        </html>
        """
        
        preview_file = self.frames_dir / output_file
        with open(preview_file, 'w') as f:
            f.write(html)
        
        print(f"\nPreview created: {preview_file}")
        print(f"Open this file in your browser to check frame quality.")

def main():
    parser = argparse.ArgumentParser(description='Analyze extracted frames')
    parser.add_argument('frames_dir', help='Directory containing extracted frames')
    parser.add_argument('--create-splits', action='store_true',
                        help='Create train/val/test splits')
    parser.add_argument('--analyze-quality', action='store_true',
                        help='Analyze frame quality distribution')
    parser.add_argument('--preview', action='store_true',
                        help='Create HTML preview of frames')
    
    args = parser.parse_args()
    
    if not Path(args.frames_dir).exists():
        print(f"Error: Directory '{args.frames_dir}' not found.")
        return

    analyzer = FrameAnalyzer(args.frames_dir)
    
    if args.analyze_quality:
        analyzer.analyze_quality_distribution()
    
    if args.create_splits:
        analyzer.create_temporal_splits()
    
    # Always run suggestion
    analyzer.suggest_annotation_strategy()
    
    if args.preview:
        analyzer.create_annotation_preview()

if __name__ == '__main__':
    main()