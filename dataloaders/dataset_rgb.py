from pathlib import Path

import torch
from torch.utils.data import Dataset

from utils import load_img


IMAGE_EXTENSIONS = {'.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff', '.webp'}


def image_paths(path, result_dir):
    path = Path(path).resolve()
    if path.is_file():
        root, files = path.parent, [path]
    elif path.is_dir():
        root, files = path, path.rglob('*')
    else:
        raise FileNotFoundError("Image path does not exist: {}".format(path))

    # A previous run may have written its results below the input folder.
    exclude_results = result_dir is not None and root in result_dir.parents
    files = sorted(p for p in files if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                   and not (exclude_results and result_dir in p.parents))
    if not files:
        raise ValueError("No images found in {}".format(path))
    return root, files


def read_tensor(path):
    return torch.from_numpy(load_img(str(path))).permute(2, 0, 1)


class RGBImages(Dataset):
    """RGB inputs with optional paired references, in the repository's sorted order."""
    def __init__(self, input_dir, target_dir=None, result_dir=None):
        result_dir = Path(result_dir).resolve() if result_dir is not None else None
        input_root, self.noisy_filenames = image_paths(input_dir, result_dir)
        self.clean_filenames = []
        name_root, name_paths = input_root, self.noisy_filenames
        if target_dir is not None:
            name_root, self.clean_filenames = image_paths(target_dir, result_dir)
            if len(self.clean_filenames) != len(self.noisy_filenames):
                raise ValueError("Input and groundtruth folders must contain the same number of images")
            name_paths = self.clean_filenames

        self.names = [p.relative_to(name_root) for p in name_paths]
        if result_dir is not None:
            outputs = {(result_dir / name).with_suffix('.png').resolve() for name in self.names}
            sources = {p.resolve() for p in self.noisy_filenames + self.clean_filenames}
            if len(outputs) != len(self.names) or outputs & sources:
                raise ValueError("Output PNG filenames overlap each other or the source images")

    def __len__(self):
        return len(self.noisy_filenames)

    def __getitem__(self, index):
        image = read_tensor(self.noisy_filenames[index])
        sample = {'input': image, 'name': str(self.names[index])}
        if self.clean_filenames:
            target = read_tensor(self.clean_filenames[index])
            if image.shape != target.shape:
                raise ValueError("Input and groundtruth sizes differ for {}".format(self.names[index]))
            sample['target'] = target
        return sample


class DataLoaderVal_real(RGBImages):
    def __init__(self, rgb_dir, target_transform=None):
        super().__init__(Path(rgb_dir) / 'input', Path(rgb_dir) / 'groundtruth')
        self.target_transform = target_transform

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        return sample['target'], sample['input'], sample['name'], self.noisy_filenames[index].name
