from ultralytics import YOLO

def main():
    # Load the weights from your 1st Fine-Tuning run
    model = YOLO(r"C:\Users\kavee\EdgeAI_Project\edge_computing\runs\detect\finetune_steep_angle\weights\best.pt")

    # Execute final fine-tuning on the fully merged dataset (1012 new frames + original data)
    results = model.train(
        data=r"C:\Users\kavee\EdgeAI_Project\datasets\smartvehicle_dataset\data.yaml",
        
        # --- Core Training Parameters ---
        epochs=30,           
        imgsz=640,           
        device="0",          
        plots=True,          
        workers=2,           
        
        # --- Domain Adaptation Hyperparameters ---
        lr0=0.001,           
        freeze=0,            
        perspective=0.001,   
        shear=2.0,           
        
        
        name="finetune_steep_angle_final" 
    )

if __name__ == '__main__':
    main()