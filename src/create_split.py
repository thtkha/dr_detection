import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import argparse
from dataset import filter_existing_images

def create_split():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, default='dataset_3500')
    parser.add_argument('--labels-file', type=str, default='trainLabels.csv')
    parser.add_argument('--output-file', type=str, default='outputs/test_split_3500.csv')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print(f"Scanning {args.data_dir}...")
    
    # Load all labels
    df = pd.read_csv(args.labels_file)
    print(f"Total labels in CSV: {len(df)}")
    
    # Filter to only images that exist in the directory
    df = filter_existing_images(df, args.data_dir)
    print(f"Images found in {args.data_dir}: {len(df)}")
    
    # Create stratified split
    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df['level']
    )
    
    print(f"\nCreated test split with {len(test_df)} images ({args.test_size*100}%)")
    print("Test set class distribution:")
    print(test_df['level'].value_counts().sort_index())
    
    # Save
    output_path = Path(args.output_file)
    output_path.parent.mkdir(exist_ok=True)
    test_df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")

if __name__ == "__main__":
    create_split()
