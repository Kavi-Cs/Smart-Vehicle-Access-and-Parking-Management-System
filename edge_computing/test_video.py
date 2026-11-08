from ultralytics import YOLO

def main():
    # 1. Load your newly fine-tuned YOLO11n model (Update the folder name if different)
    model = YOLO(r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect\finetune_steep_angle_final\weights\best.pt")

    # 2. Run the model on the selected morning video
    results = model.predict(
        source=r"C:\Users\kavee\Downloads\numberplate_video_1\2026_11_02_16_34_IMG_0139.MOV",
        show=True,       # Opens a popup window showing the video
        save=True,       # Saves the processed video to runs/detect/predict
        conf=0.25        # Optimal confidence threshold based on your new F1-Confidence curve
    )

if __name__ == '__main__':
    main()