import os
from pathlib import Path
import re

def cleanup_checkpoints():
    checkpoint_dir = Path('checkpoints')
    if not checkpoint_dir.exists():
        print("Checkpoint directory not found.")
        return

    # Pattern to match checkpoint files: checkpoint_fold_X_epoch_Y.pth
    pattern = re.compile(r'checkpoint_fold_(\d+)_epoch_(\d+)\.pth')
    
    deleted_count = 0
    kept_count = 0
    
    print(f"Cleaning up checkpoints in {checkpoint_dir}...")
    
    for file_path in checkpoint_dir.glob('*.pth'):
        filename = file_path.name
        
        # Skip best models
        if filename.startswith('best_model'):
            kept_count += 1
            continue
            
        match = pattern.match(filename)
        if match:
            fold = int(match.group(1))
            epoch = int(match.group(2))
            
            # Keep only epoch 100 and 150
            if epoch in [100, 150]:
                kept_count += 1
                # print(f"Keeping: {filename}")
            else:
                # Delete others
                # print(f"Deleting: {filename}")
                file_path.unlink()
                deleted_count += 1
        else:
            # Keep unknown files just in case
            kept_count += 1
            print(f"Skipping unknown file: {filename}")

    print(f"\nCleanup complete.")
    print(f"Deleted {deleted_count} files.")
    print(f"Kept {kept_count} files.")

if __name__ == "__main__":
    cleanup_checkpoints()
