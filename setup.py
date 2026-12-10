'''
Descripttion: 
version: 
Author: Yang Zhong
Date: 2024-10-29 21:19:36
LastEditors: Yang Zhong
LastEditTime: 2025-09-24 00:15:49
'''

import os.path
import codecs
from setuptools import setup, find_packages


setup(
    name="HamGNN",
    version='2.1.0',
    description="Hamiltonian prediction via Graph Neural Network",
    url="https://github.com/19227sh/HamGNNGW",
    author="Yang Zhong",
    python_requires=">=3.9",
    packages=find_packages(),
    package_dir={},
    package_data={'': ['*.npz', '*.json'],},
    entry_points={
        "console_scripts": [
            "HamGNN2.0 = HamGNN_v_2_1.main:HamGNN",
            "band_cal = utils_openmx.band_cal:main",
            "graph_data_gen = utils_openmx.graph_data_gen:main",
            "poscar2openmx = utils_openmx.poscar2openmx:main"
        ]
    },
    install_requires=['numpy<2', 'torch>=2.1,<2.6', 'torch-geometric>=2.3,<3', 'torch-scatter>=2.1', 'torch-sparse>=0.6', 'e3nn>=0.5,<0.6', 'pymatgen', 'tqdm', 'tensorboard', 'natsort', 'numba', 'pytorch-lightning==1.5.10', 'torchmetrics', 'easydict', 'PyYAML', 'scipy', 'pandas', 'matplotlib', 'ase', 'lmdb', 'opt-einsum', 'sympy', 'h5py'],
    license="GPLv3 text included; upstream grant scope pending confirmation (see LICENSES_AND_ATTRIBUTION.md)",
    license_files=["LICENSE", "THIRD_PARTY_NOTICES.md", "LICENSES_AND_ATTRIBUTION.md", "third_party/licenses/*"],
    zip_safe=False,
)
