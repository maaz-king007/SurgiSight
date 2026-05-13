from ultralytics import YOLO

def main():
    # Load a pre-trained YOLOv8 Segmentation model
    model = YOLO('yolov8n-seg.pt')  # 'n' for Nano (Fastest), 's' for Small (Better)

    # Train
    model.train(
        data='data.yaml',
        epochs=50,          # YOLO learns fast, but 50-100 is good for small data
        imgsz=640,          # Standard YOLO size
        batch=4,
        name='medhack_yolo', # Name of the run folder
        device=0            # Use 0 for GPU, 'cpu' for CPU
    )

if __name__ == '__main__':
    main()