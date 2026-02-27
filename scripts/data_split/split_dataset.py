import shutil
import random
from pathlib import Path

def create_split_structure(base_dir: Path):
    splits = ['train', 'val', 'test']
    subdirs = ['images', 'labels_singular', 'labels_diverse']
    for split in splits:
        for sub in subdirs:
            (base_dir / split / sub).mkdir(parents=True, exist_ok=True)

def split_data(data_dir: str, train_ratio=0.7, val_ratio=0.1, seed=42):
    base_dir = Path(data_dir)
    image_dir = base_dir / 'filtered_images'
    file_stems = [f.stem for f in image_dir.glob('*.jpg')]
    random.seed(seed)
    random.shuffle(file_stems)
    total_files = len(file_stems)
    train_end = int(total_files * train_ratio)
    val_end = train_end + int(total_files * val_ratio)
    splits = {'train': file_stems[:train_end], 'val': file_stems[train_end:val_end], 'test': file_stems[val_end:]}
    create_split_structure(base_dir)
    for split_name, stems in splits.items():
        for stem in stems:
            shutil.move(base_dir / 'filtered_images' / f"{stem}.jpg", base_dir / split_name / 'images' / f"{stem}.jpg")
            shutil.move(base_dir / 'filtered_labels_singular' / f"{stem}.txt", base_dir / split_name / 'labels_singular' / f"{stem}.txt")
            shutil.move(base_dir / 'filtered_labels_diverse' / f"{stem}.txt", base_dir / split_name / 'labels_diverse' / f"{stem}.txt")
    print(f"Split complete: {len(splits['train'])} train, {len(splits['val'])} val, {len(splits['test'])} test.")

if __name__ == "__main__":
    split_data("drive/My Drive/Road Pavement Anomaly Detection/Data")