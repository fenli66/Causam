""""""

import os
import cv2
import numpy as np
from torch.utils.data import Dataset

DOMAIN_FOLDER_MAP = {
    'CHASE':    'CHASE_DB1',
    'DRIVE':    'DRIVE',
    'STARE':    'STARE',
    'RECOVERY': 'RECOVERY-FA19',
}

DOMAIN_ID_MAP = {'CHASE': 0, 'DRIVE': 1, 'RECOVERY': 2, 'STARE': 3}

def _resolve_paths(sample_name, data_root):
    """"""
    for domain_str, folder in DOMAIN_FOLDER_MAP.items():
        if domain_str in sample_name:
            img = os.path.join(data_root, folder, 'images', f'{sample_name}.png')
            msk = os.path.join(data_root, folder, 'masks', f'{sample_name}.png')
            return img, msk
    raise ValueError(f': {sample_name}')

def _get_domain_id(sample_name):
    """"""
    for domain_str, domain_id in DOMAIN_ID_MAP.items():
        if domain_str in sample_name:
            return domain_id
    return 0

def _build_domain_lookup(domain_list):
    """"""
    lookup = {}
    for domain_id, samples in domain_list.items():
        for name in samples:
            lookup[name] = int(domain_id)
    return lookup

def _validate_files(sample_names, data_root, loader_name):
    """"""
    missing = []
    for name in sample_names:
        try:
            img_path, msk_path = _resolve_paths(name, data_root)
        except ValueError:
            missing.append(f'  [UNKNOWN_DOMAIN] {name}')
            continue
        if not os.path.exists(img_path):
            missing.append(f'  [IMG] {img_path}')
        if not os.path.exists(msk_path):
            missing.append(f'  [MSK] {msk_path}')
    if missing:
        print(f'⚠️  {loader_name}: {len(missing)} :')
        for m in missing[:10]:
            print(m)
        if len(missing) > 10:
            print(f'  ...  {len(missing) - 10} ')
    return len(missing) == 0

class BinaryLoader(Dataset):
    """"""

    def __init__(self, data_root, file_list, transform, domain_list=None):
        self.data_root = data_root
        self.file_list = file_list
        self.transform = transform

        self.domain_lookup = (_build_domain_lookup(domain_list)
                              if domain_list is not None else {})

        _validate_files(file_list, data_root, 'BinaryLoader')

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        sample_name = self.file_list[idx]

        img_path, msk_path = _resolve_paths(sample_name, self.data_root)

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f': {img_path}')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        msk = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
        if msk is None:
            raise FileNotFoundError(f': {msk_path}')
        msk = (msk > 127).astype(np.uint8)

        transformed = self.transform(image=img, mask2=msk)
        img_tensor = transformed['image']   # [C, H, W]
        msk_tensor = transformed['mask2']   # [H, W]
        msk_tensor = msk_tensor.unsqueeze(0).float()  # [1, H, W]

        domain_id = self.domain_lookup.get(sample_name,
                                           _get_domain_id(sample_name))

        return idx, img_tensor, msk_tensor, sample_name, domain_id

class TestLoader(Dataset):
    """"""

    def __init__(self, data_root, file_list, transform):
        self.data_root = data_root
        self.file_list = file_list
        self.transform = transform

        _validate_files(file_list, data_root, 'TestLoader')

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        sample_name = self.file_list[idx]

        img_path, msk_path = _resolve_paths(sample_name, self.data_root)

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f': {img_path}')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        msk = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
        if msk is None:
            raise FileNotFoundError(f': {msk_path}')
        msk = (msk > 127).astype(np.uint8)

        transformed = self.transform(image=img, mask2=msk)
        img_tensor = transformed['image']
        msk_tensor = transformed['mask2']
        msk_tensor = msk_tensor.unsqueeze(0).float()

        return idx, img_tensor, msk_tensor, sample_name
