import cv2
import os
import glob

# Your specific paths based on the image
INPUT_DIR = r"C:\Users\kavee\Downloads\numberplate_video_1"
OUTPUT_DIR = r"C:\Users\kavee\EdgeAI_Project\datasets\raw_video_frames"

def extract_frames_from_folder(input_folder, output_folder, extract_every_n_seconds=1):
    # Create the output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Find all .MOV files in the folder
    video_files = glob.glob(os.path.join(input_folder, "*.MOV"))
    print(f"Found {len(video_files)} video files in {input_folder}")

    saved_count = 0

    # Loop through each video file
    for video_path in video_files:
        filename = os.path.basename(video_path)
        print(f"Processing: {filename}...")
        
        cap = cv2.VideoCapture(video_path)
        
        # Get Frames Per Second (FPS) to calculate the interval
        fps = round(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0: 
            fps = 30 # Fallback just in case OpenCV cannot read the metadata
            
        frame_interval = fps * extract_every_n_seconds
        count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break # Video is finished

            # Save 1 frame every N seconds
            if count % frame_interval == 0:
                frame_name = os.path.join(output_folder, f"bridge_cam_{saved_count:04d}.jpg")
                cv2.imwrite(frame_name, frame)
                saved_count += 1

            count += 1

        cap.release()

    print(f"Extraction complete! Saved a total of {saved_count} images to {output_folder}")

if __name__ == '__main__':
    extract_frames_from_folder(INPUT_DIR, OUTPUT_DIR)