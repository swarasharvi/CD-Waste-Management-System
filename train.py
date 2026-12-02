
import os
import shutil
import torch
from ultralytics import YOLO

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

DATA_YAML = "dataset/data.yaml"

OLD_MODEL = "models/best.pt"

OUTPUT_FOLDER = "models"

RUN_NAME = "cd_waste_individual_training"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

if not os.path.exists(DATA_YAML):

    raise FileNotFoundError(
        "ERROR: dataset/data.yaml not found!"
    )

if not os.path.exists(OLD_MODEL):

    raise FileNotFoundError(
        "ERROR: models/best.pt not found!"
    )

# ==========================================
# 3. GPU / CPU CHECK
# ==========================================

GPU_AVAILABLE = torch.cuda.is_available()

if GPU_AVAILABLE:

    DEVICE = 0
    BATCH_SIZE = 8
    IMAGE_SIZE = 640
    WORKERS = 2

    print("GPU AVAILABLE")
    print("GPU:", torch.cuda.get_device_name(0))

else:

    DEVICE = "cpu"
    BATCH_SIZE = 2
    IMAGE_SIZE = 640
    WORKERS = 0

    print("GPU NOT AVAILABLE")
    print("Using CPU training")

# ==========================================
# 4. LOAD EXISTING MODEL
# ==========================================

print("\nLoading existing YOLO model...")

model = YOLO(OLD_MODEL)

print("Model loaded successfully!")

print("Existing classes:", model.names)

# ==========================================
# 5. VERIFY DATASET CONFIGURATION
# ==========================================

print("\nChecking dataset...")

# ==========================================
# 6. TRAINING SETTINGS
# ==========================================

if GPU_AVAILABLE:

    EPOCHS = 50

else:

    EPOCHS = 20

print("\n========== TRAINING SETTINGS ==========")

print("Dataset:", DATA_YAML)
print("Device:", DEVICE)
print("Epochs:", EPOCHS)
print("Image Size:", IMAGE_SIZE)
print("Batch Size:", BATCH_SIZE)

print("=======================================\n")

# ==========================================
# 7. START TRAINING
# ==========================================

print("Starting C&D Waste YOLO Training...")

results = model.train(

    # Dataset
    data=DATA_YAML,

    # Training duration
    epochs=EPOCHS,

    # Image settings
    imgsz=IMAGE_SIZE,

    # Hardware settings
    batch=BATCH_SIZE,
    workers=WORKERS,
    device=DEVICE,

    # Optimization
    optimizer="AdamW",
    lr0=0.001,
    cos_lr=True,
    patience=15,

    # Data augmentation
    degrees=5,
    translate=0.1,
    scale=0.3,
    fliplr=0.5,
    mosaic=0.5,
    close_mosaic=10,

    # Memory
    cache=False,
    amp=GPU_AVAILABLE,

    # Output
    project="runs/detect",
    name=RUN_NAME,
    exist_ok=True,

    # Save checkpoints
    save=True,
    save_period=-1,

    # Training display
    plots=True,
    verbose=True,

    # Reproducibility
    seed=42,
    deterministic=True

)

# ==========================================
# 8. FIND TRAINED MODEL
# ==========================================

print("\nTraining completed!")

# Get the actual training output directory

save_directory = str(model.trainer.save_dir)

best_model_path = os.path.join(
    save_directory,
    "weights",
    "best.pt"
)

print("Training output:", save_directory)

# ==========================================
# 9. BACKUP OLD MODEL
# ==========================================

if os.path.exists(best_model_path):

    backup_path = os.path.join(
        OUTPUT_FOLDER,
        "best_previous.pt"
    )

    shutil.copy2(
        OLD_MODEL,
        backup_path
    )

    print("Previous model backup created.")

    # ======================================
    # 10. SAVE NEW MODEL
    # ======================================

    shutil.copy2(
        best_model_path,
        OLD_MODEL
    )

    print("\nNEW MODEL SAVED SUCCESSFULLY!")

    print("Updated model:", OLD_MODEL)

    print("Backup model:", backup_path)

else:

    print("\nERROR: New best.pt was not found.")

    print("Original model was not changed.")

# ==========================================
# 11. FINAL STATUS
# ==========================================

print("\n====================================")

print(" C&D WASTE TRAINING FINISHED")

print("====================================")

print("Device:", DEVICE)

print("Training epochs:", EPOCHS)

print("Model location:", OLD_MODEL)

print("====================================")
