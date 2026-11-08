import os
import glob
import shutil

# ============== CONFIG ==============
DATASET_SPLITS = [
    r"C:\Users\kavee\EdgeAI_Project\datasets\raw_video_frames_labels",
]
MAX_WIDTH_RATIO = 0.15    # any box wider than 15% of frame width = contaminated (roof/screen)
MAX_HEIGHT_RATIO = 0.10   # any box taller than 10% of frame height = contaminated
BACKUP_SUFFIX = ".bak"    # safety backup before overwrite
# =====================================

def clean_label_file(label_path):
    with open(label_path, "r") as f:
        lines = f.readlines()

    kept_lines = []
    removed_count = 0

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue  # malformed line, skip

        cls, xc, yc, w, h = parts
        w, h = float(w), float(h)

        # YOLO format is already normalized (0-1), so w/h ARE the frame ratios directly
        if w > MAX_WIDTH_RATIO or h > MAX_HEIGHT_RATIO:
            removed_count += 1
            continue  # drop this box — it's a vehicle roof / bus screen, not a plate

        kept_lines.append(line)

    if removed_count > 0:
        # Backup original before overwrite
        shutil.copy2(label_path, label_path + BACKUP_SUFFIX)
        with open(label_path, "w") as f:
            f.writelines(kept_lines)

    return removed_count

def main():
    total_removed = 0
    total_files_affected = 0

    for labels_dir in DATASET_SPLITS:
        label_files = glob.glob(os.path.join(labels_dir, "*.txt"))
        print(f"\nScanning {labels_dir} ({len(label_files)} files)...")

        for label_path in label_files:
            removed = clean_label_file(label_path)
            if removed > 0:
                total_files_affected += 1
                total_removed += removed
                print(f"  {os.path.basename(label_path)}: removed {removed} oversized box(es)")

    print(f"\n=== CLEANING COMPLETE ===")
    print(f"Files modified: {total_files_affected}")
    print(f"Total contaminated boxes removed: {total_removed}")
    print(f"Backups saved as *.txt{BACKUP_SUFFIX} — verify before deleting backups")

if __name__ == '__main__':
    main()