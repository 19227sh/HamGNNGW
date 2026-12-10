#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Descripttion: 从FHI-AIMS输出生成HamGNN图数据
version: 2.0
Author: Your Name
Date: 2024-01-01
"""
from utilsaims import *
from utils import *
import json
import numpy as np
import os
import sys
from torch_geometric.data import Data
import torch
import glob
import natsort
from tqdm import tqdm
import re
from pymatgen.core.periodic_table import Element
from utils_openmx.utils import *
import argparse
import yaml
import ase.io
from ase import Atoms
from ase.io import read
import pathlib
import datetime as dt
from scipy.sparse import csr_matrix, find
import scipy.sparse as sp
import tarfile
import io
import math
from typing import Dict, List, Tuple, Optional, Any


# 常量定义
pi = np.pi
au2ang = 0.52917721067  # 玻尔到埃的转换因子
ang2au = 1.889726124625770
Hartree2eV = 27.2113845


def aims_get_data(ase_object, aims_output_dir="asi.temp", asi_std_out_f="asi.log", 
                  ham=None, S=None, self_energy=None, 
                 omega_imag=None, eigenvectors=None, num_str=None,mol=False):
    # lat.dat, site_positions.dat, orbital_types.dat
    if not ase_object.pbc.any():
        # 分子体系，使用大真空层
        # np.savetxt(os.path.join(output_dir, "lat.dat"), 
        #           np.array([[5.2917721e8, 0, 0], [0, 5.2917721e8, 0], [0, 0, 5.2917721e8]]))
        atoms = Atoms(symbols=ase_object.get_chemical_symbols(),
                      positions=ase_object.get_positions(), pbc=False)
    elif ase_object.pbc.any() and not mol :
        # 周期性体系
        # np.savetxt(os.path.join(output_dir, "lat.dat"), np.transpose(ase_object.cell))
        latvol = np.dot(ase_object.cell[0, :], np.cross(ase_object.cell[1, :], ase_object.cell[2, :]))
        rlat = np.array([2 * np.pi * np.cross(ase_object.cell[1, :], ase_object.cell[2, :]) / latvol,
                        2 * np.pi * np.cross(ase_object.cell[2, :], ase_object.cell[0, :]) / latvol,
                        2 * np.pi * np.cross(ase_object.cell[0, :], ase_object.cell[1, :]) / latvol])
        # np.savetxt(os.path.join(output_dir, "rlat.dat"), np.transpose(rlat))
        
        # 转换到Wigner-Seitz原胞
        cell = ase_object.get_cell()
        scaled_positions = ase_object.get_scaled_positions()
        for ia in range(len(scaled_positions)):
            for ix in range(3):
                if scaled_positions[ia, ix] - 1e-8 > 0.5:
                    scaled_positions[ia, ix] -= 1
        atoms = Atoms(symbols=ase_object.get_chemical_symbols(),
                      scaled_positions=scaled_positions, cell=cell, pbc=True)
    elif ase_object.pbc.any() and mol:
         atoms = Atoms(symbols=ase_object.get_chemical_symbols(),
                      positions=ase_object.get_positions(), pbc=mol)
    
    # np.savetxt(os.path.join(output_dir, "site_positions.dat"), np.transpose(atoms.get_positions()))
    # np.savetxt(os.path.join(output_dir, "element.dat"), atoms.get_atomic_numbers(), fmt="%d")
    
    # 读取basis-indices.out文件
    basis_indices_path = os.path.join(aims_output_dir, "basis-indices.out")
    basis_indices = np.genfromtxt(basis_indices_path)[1:]  # 跳过表头行
    
    # 解析轨道类型
    orbital_types = {}
    for io in range(len(basis_indices)):
        if basis_indices[io, 5] == 0:  # 只处理m=0的轨道
            ia = int(basis_indices[io, 2])  # 原子索引（1-based）
            if ia not in orbital_types.keys():
                orbital_types[ia] = []
            orbital_types[ia].append(int(basis_indices[io, 4]))  # l量子数
    
    # 建立每个原子的排序/相位表
    site_norbits = []
    
    for ia in range(1, len(atoms.get_atomic_numbers()) + 1):  # +1 因为原子索引是1-based
        if ia in orbital_types:
            # 计算每个原子的轨道数
            n_orbitals = sum(orbital_types[ia]) * 2 + len(orbital_types[ia])
            site_norbits.append(n_orbitals)
        else:
            site_norbits.append(0)
    
    site_norbits_cumsum = np.cumsum(site_norbits)
    
    # 从control.in读取k点网格
    control_dir = os.path.join(aims_output_dir, 'control.in')
    n_kpts = 1
    if os.path.exists(control_dir):
        with open(control_dir, 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip().split()
                if line and line[0] == 'k_grid':
                    n_kpts = int(line[1]) * int(line[2]) * int(line[3])
    
    # 从asi.log读取k点和截断半径
    k_list = np.zeros((n_kpts, 4))  # 前3列是分数坐标，第4列是权重
    species_list = set(atoms.get_chemical_symbols())
    
    # 读取化学势
    chemical_potential = 0.0
    rc_list = []
    element_label = None
    found_table = False
    rc = []
    with open(os.path.join(aims_output_dir, asi_std_out_f), 'r') as f_log:
        for line in f_log:
            if "| Chemical potential (Fermi level):" in line:
                chemical_potential = float(line.strip().split()[-2])
            if "| k-point:" in line:
                k_list[int(line.strip().split()[2])-1,:] = np.array([line.strip().split()[i] for i in [4,5,6,9] ],dtype=np.float64)
            stripped_line = line.strip()
            for label in species_list:
                if label in stripped_line:
                    element_label = label
            if "outer radius [A]" in stripped_line:
                found_table = True 
                rc = []  
                continue
            if found_table:
                if stripped_line == "": 
                    rc_list.append({"element_label": element_label, "rc": rc})
                    found_table = False 
                    continue
                rc.append(float(stripped_line.split()[-1]))

   # Determine the cutoff radius of each species
    print(f'rc={rc}')
    species_max_rc = {}
    for rc in rc_list:
        if rc['element_label'] not in species_max_rc.keys():
            species_max_rc[rc['element_label']] = max(rc['rc'])
        else:
            species_max_rc[rc['element_label']] = max(max(rc['rc']),species_max_rc[rc['element_label']])
    max_rc = 0.0
    for element in species_max_rc.keys():
        print("Cutoff radius of {} is set to {} Angstrom".format(element,species_max_rc[element]))
        max_rc = max(species_max_rc[element], max_rc)
    
    # 如果非周期性，只有一个k点
    if not atoms.pbc.any() or n_kpts==1:
        k_list = np.array([[0.0, 0.0, 0.0, 1.0]])

    # print(f'klist={k_list}')
    
    # 加载H和S矩阵
    if ham is not None and S is not None:
        n_k = len(k_list)
        total_orbitals = site_norbits_cumsum[-1] if site_norbits_cumsum.size > 0 else 0
        
        H_k = np.zeros((n_k, total_orbitals, total_orbitals), dtype=np.complex128)
        S_k = np.zeros((n_k, total_orbitals, total_orbitals), dtype=np.complex128)
        
        for ik in range(n_k):
            if ik < len(ham):
                H_k[ik] = ham[ik]
            if ik < len(S):
                S_k[ik] = S[ik]
    
    # 根据截断半径和晶格矢量确定原子对
    R_list = []
    atom_pair_list = []
    
    if not atoms.pbc.any() or len(k_list) == 1:
        nRmax = [0, 0, 0]
    else:
        # 计算倒格子
        latvol = np.dot(atoms.cell[0, :], np.cross(atoms.cell[1, :], atoms.cell[2, :]))
        rlat = np.array([2 * np.pi * np.cross(atoms.cell[1, :], atoms.cell[2, :]) / latvol,
                        2 * np.pi * np.cross(atoms.cell[2, :], atoms.cell[0, :]) / latvol,
                        2 * np.pi * np.cross(atoms.cell[0, :], atoms.cell[1, :]) / latvol])
        nRmax = [int(np.ceil(max_rc / 2 / np.pi * np.linalg.norm(rlat[iR, :]))) for iR in range(3)]

    print(f'nRmax={nRmax}')
    
    for Rx in range(-nRmax[0], nRmax[0] + 1):
        for Ry in range(-nRmax[1], nRmax[1] + 1):
            for Rz in range(-nRmax[2], nRmax[2] + 1):
                for iatom in range(len(orbital_types)):
                    for jatom in range(len(orbital_types)):

                        # print(f'pos_i={atoms.get_positions()[iatom]}')
                        # print(f'pos_j={atoms.get_positions()[jatom]}')
                        # print(f'shift={np.array([Rx, Ry, Rz]) @ atoms.cell}')

                        distance = np.linalg.norm(
                            atoms.get_positions()[jatom] - atoms.get_positions()[iatom] + 
                            np.array([Rx, Ry, Rz]) @ atoms.cell
                        )
                        # print(f'distance={distance}')
                        # print(f'rc={(species_max_rc.get(atoms.get_chemical_symbols()[iatom], 0) + species_max_rc.get(atoms.get_chemical_symbols()[jatom], 0))}')
                        if distance < (species_max_rc.get(atoms.get_chemical_symbols()[iatom], 0) + 
                                     species_max_rc.get(atoms.get_chemical_symbols()[jatom], 0)):
                            # atom_pair_list.append(f"({Rx}, {Ry}, {Rz}, {iatom + 1}, {jatom + 1})")
                            atom_pair_list.append((Rx, Ry, Rz, iatom, jatom))
                        
                            R_str = "[{}, {}, {}]".format(Rx, Ry, Rz)
                            if R_str not in R_list:
                                R_list.append(R_str)
    
    # print(f'R_list={R_list}')
    
    # 执行傅里叶变换
     # 逆傅里叶变换
    def A_k_to_A_R(A_k_list, k_list, R_list):
        """从k空间到实空间的逆傅里叶变换"""
        A_R = {}
        for R in R_list:
            A_R[R] = np.zeros_like(A_k_list[0], dtype=np.complex128)
            for ik in range(len(k_list)):
                A_R[R] += A_k_list[ik] * np.exp(-1j * 2 * pi * np.dot(np.array(eval(R)), k_list[ik][:3])) * k_list[ik][3]             
        return A_R
    
    # 执行傅里叶变换
    if 'H_k' in locals() and 'S_k' in locals():
        H_R = A_k_to_A_R(H_k, k_list, R_list)
        S_R = A_k_to_A_R(S_k, k_list, R_list)
        
    h_R=H_R[R_list[0]]
    print(f'H_R_shape={h_R.shape}')

    self_energy_R_tot=[]
    nfreq_imag=len(omega_imag)
    for freq in range(nfreq_imag):
        self_energy_k=np.zeros((len(k_list),site_norbits_cumsum[-1],site_norbits_cumsum[-1]), dtype=np.complex128)
        for ik in range(len(k_list)):
            self_energy_k[ik]=self_energy[ik][freq]
        self_energy_R=A_k_to_A_R(self_energy_k, k_list, R_list)
        self_energy_R_tot.append(self_energy_R)
    
    se=self_energy_R[R_list[0]]
    print(f'se_shape={se.shape}')

    result = {
        'atoms': atoms,
        'orbital_types': orbital_types,
        'species_max_rc': species_max_rc,
        'max_rc': max_rc,
        'R_list': R_list,
        'atom_pair_list': atom_pair_list,
        'H_R': H_R,
        'S_R': S_R,
        'self_energy':self_energy_R_tot,
        'ks_eigenvectors': eigenvectors,
        'chemical_potential': chemical_potential,
        'site_norbits_cumsum': site_norbits_cumsum
    }
    
    return result

def read_single(wkd):
    """
    读取单个FHI-AIMS计算目录
    
    这是您提供的函数，我进行了适当的修改和注释
    """
    # wkd = pathlib.Path(os.path.join(wkd,'gw_k666_f16'))
    wkd = pathlib.Path(wkd)
    ispin = 0
    
    # 读取GW态范围
    lb, ub = read_aims_state_limits(wkd / "aims.out")
    nstates_gw = ub - lb
    
    # 读取虚频率
    omega_imag = read_self_energy_binary(wkd / "self_energy_grid.dat")
    nfreq_imag = len(omega_imag)
    
    # 获取k点信息
    kgrids, kpts = get_k_points(wkd / "aims.out")
    nkpts = len(kpts)
    
    if nkpts == 0:
        nkpts = 1
    
    # 获取原子位置和晶格信息
    latt, posi, atom = get_geometry(wkd / "aims.out")
    
    # 获取化学势
    chemical_potential = get_chemical_potential(wkd / "aims.out", unit="Ha")
    
    # 从归档文件中读取矩阵数据
    fns = []
    for tag in ["C", "S", "H"]:  # 特征向量，重叠矩阵，哈密顿量
        fns += list(map(lambda ikpt: get_filename(tag, ispin, ikpt), range(nkpts)))
    
    # 自能矩阵
    for ikpt in range(nkpts):
        fns += list(map(lambda ifreq: get_filename("sigc", ispin, ikpt, ifreq), range(nfreq_imag)))
    
    # 读取所有文件
    print(f"从 {wkd}/matrix_data.tar.gz 读取 {len(fns)} 个文件")
    mats = read_elsi_to_csc_multiple_fn(*fns, fn_targz=wkd / "matrix_data", 
                                        verbose=True, concurrent=True)
    
    # 切片
    eigenvecs = mats[:nkpts]
    overlaps = mats[nkpts:2 * nkpts]
    hs = mats[2 * nkpts:3 * nkpts]
    
    # 自能矩阵
    sigcmats = np.array(mats[-nkpts * nfreq_imag:]).reshape((nkpts, nfreq_imag, nstates_gw, nstates_gw))
    
    # 将自能矩阵转换到NAO基
    for kpt in range(nkpts):
        for freq in range(nfreq_imag):
            sigcmats[kpt, freq] = get_nao_matrix(overlaps[kpt], eigenvecs[kpt], sigcmats[kpt, freq])
    
    # 转换为numpy数组
    S = np.array(overlaps)
    ham = np.array(hs)
    
    # 读取原子结构
    atoms = read(wkd / 'geometry.in')

    
    # 使用aims_get_data处理数据
    result = aims_get_data(
        atoms,
        str(wkd),
        "aims.out",
        ham,
        S,
        sigcmats,
        omega_imag,
        eigenvectors=eigenvecs,
        mol=True,
    )
    
    return {
        'atoms': atoms,
        'hamiltonian': ham,
        'overlap': S,
        'self_energy': sigcmats,
        'ks_eigenvectors': np.array(eigenvecs),
        'omega_imag': omega_imag,
        'n_kpoints': nkpts,
        'chemical_potential': chemical_potential,
        'aims_get_data_result': result
    }


def process_aims_directory_for_hamgnn(calc_dir, config):
    """
    处理FHI-AIMS目录，生成HamGNN图数据
    
    Args:
        calc_dir: 计算目录
        config: 配置字典
    
    Returns:
        Data: PyG Data对象
    """
    # 使用read_single函数读取数据
    data = read_single(calc_dir)
    
    if data is None:
        return None
    
    # 提取aims_get_data的结果
    aims_get_data_result = data.get('aims_get_data_result', {})
    omega_imag=np.array(data.get('omega_imag',{}))
    # print(f'omega_imag={omega_imag}')
    if not aims_get_data_result:
        return None
    
    # 直接从aims_get_data_result提取数据
    atoms = aims_get_data_result.get('atoms')
    orbital_types = aims_get_data_result.get('orbital_types', {})
    species_max_rc = aims_get_data_result.get('species_max_rc', {})
    R_list = aims_get_data_result.get('R_list', [])
    atom_pair_list = aims_get_data_result.get('atom_pair_list', [])
    H_R = aims_get_data_result.get('H_R', {})
    S_R = aims_get_data_result.get('S_R', {})
    self_energy_R = aims_get_data_result.get('self_energy', {})
    ks_eigenvectors = aims_get_data_result.get('ks_eigenvectors', None)
    
    if not atoms or not H_R or not S_R:
        return None
    
    # 获取原子序数和位置
    atomic_numbers = atoms.get_atomic_numbers()
    positions = atoms.get_positions()
    lattice = atoms.get_cell()
    
    # 读取收敛信息
    aims_out_path = os.path.join(calc_dir, "aims.out")
    total_energy, scf_steps, converged = read_aims_output(aims_out_path)
    
    if not converged and config.get('max_SCF_skip', 100) < scf_steps:
        print(f"计算未收敛，跳过: {calc_dir}")
        return None
    
    # 构建轨道到原子的映射
    basis_indices_path = os.path.join(calc_dir, "basis-indices.out")
    # print(f'basis_indices_path={basis_indices_path}')
    orbital_to_atom = []
    if os.path.exists(basis_indices_path):
        with open(basis_indices_path, 'r') as f:
            for line in f:
                if line.strip().startswith('fn.'):
                    continue
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) >= 5:
                    atom_idx = int(parts[2]) - 1  # 转为0-based索引
                    orbital_to_atom.append(atom_idx)
    
    # print(f'orbital_to_atom={orbital_to_atom}')
    n_atoms = len(atomic_numbers)
    atom_orbital_ranges = {}
    for atom_idx in range(n_atoms):
        # 找到属于该原子的所有轨道索引
        orbital_indices = [i for i, atom in enumerate(orbital_to_atom) if atom == atom_idx]
        if orbital_indices:
            start_idx = min(orbital_indices)
            end_idx = max(orbital_indices)
            atom_orbital_ranges[atom_idx] = (start_idx, end_idx)
        else:
            atom_orbital_ranges[atom_idx] = (0, 0)  # 无轨道
    # print(f'atom_orbital_ranges={atom_orbital_ranges}')
    

    # 构建图边
    edge_data = build_edges_from_matrices(
        H_R, S_R, self_energy_R,atom_orbital_ranges, atoms,
        atom_pair_list, R_list, 
        threshold=config.get('matrix_threshold', 1e-8),
        soc_switch=config.get('soc_switch', False)
    )
    
    # 创建图数据
    nao_max = config.get('nao_max')
    doping_charge = config.get('doping_charge', 0.0)
    
    graph_data = create_graph_data(
        atomic_numbers, positions, lattice, total_energy,
        edge_data, atom_orbital_ranges, nao_max,
        omega_imag,doping_charge,config.get('soc_switch', False),
        ks_eigenvectors=ks_eigenvectors
    )
    
    return graph_data

def read_aims_output(aims_out_path):
    """
    读取aims.out文件，提取能量、收敛信息和SCF步数
    """
    total_energy = 0.0
    scf_steps = 0
    converged = False
    
    if not os.path.exists(aims_out_path):
        return total_energy, scf_steps, converged
    
    with open(aims_out_path, 'r') as f:
        content = f.read()
    
    # 查找总能量
    energy_patterns = [
        r'Total energy corrected\s*:\s*([-+]?\d*\.\d+(?:[Ee][-+]?\d+)?)\s*eV',
        r'Total energy uncorrected\s*:\s*([-+]?\d*\.\d+(?:[Ee][-+]?\d+)?)\s*eV',
        r'Total energy\s*:\s*([-+]?\d*\.\d+(?:[Ee][-+]?\d+)?)\s*eV'
    ]
    
    for pattern in energy_patterns:
        match = re.search(pattern, content)
        if match:
            try:
                total_energy = float(match.group(1))
                break
            except:
                continue
    
    # 检查收敛
    if 'Self-consistency cycle converged' in content:
        converged = True
    
    # 提取SCF步数
    scf_pattern = r'Number of self-consistency cycles\s*:\s*(\d+)'
    match = re.search(scf_pattern, content)
    if match:
        scf_steps = int(match.group(1))
    
    return total_energy, scf_steps, converged

def build_edges_from_matrices(H_R, S_R, self_energy_R,atom_orbital_ranges, atoms, 
                             atom_pair_list, R_list, threshold=1e-8, soc_switch=False,nao_max=None):
    """
    从实空间矩阵构建边
    """
    edge_index = []
    edge_attr_H = []
    edge_attr_S = []
    edge_attr_self_energy=[]
    node_attr_H = []
    node_attr_S = []
    node_attr_self_energy=[]
    inv_edge_idx = []
    nbr_shift_list = []
    cell_shift_list = []
    
    n_atoms = len(atoms)
    positions = atoms.get_positions()
    cell = atoms.get_cell()
    
    # 创建反向边索引的映射
    reverse_index_map = {}
    
    # 计算目标矩阵大小
    if soc_switch:
        target_size = 2 * nao_max
    else:
        target_size = nao_max

    # 先处理所有原子对
    for idx, (Rx, Ry, Rz, iatom, jatom) in enumerate(atom_pair_list):       
        # 获取轨道范围
        if iatom not in atom_orbital_ranges or jatom not in atom_orbital_ranges:
            continue
        
        H_matrix=H_R["[{}, {}, {}]".format(Rx,Ry,Rz)]
        S_matrix=S_R["[{}, {}, {}]".format(Rx,Ry,Rz)]

        start_i, end_i = atom_orbital_ranges[iatom]
        start_j, end_j = atom_orbital_ranges[jatom]
        
        n_orbitals_i = end_i - start_i + 1
        n_orbitals_j = end_j - start_j + 1
        
        # print(f'start_i={start_i},end_i={end_i}')
        # print(f'start_j={start_j},end_j={end_j}')

        if n_orbitals_i <= 0 or n_orbitals_j <= 0:
            continue

        # 提取矩阵块，并确保是数值类型
        H_block = H_matrix[start_i:end_i+1, start_j:end_j+1]
        S_block = S_matrix[start_i:end_i+1, start_j:end_j+1]

        # 提取自能矩阵块
        self_energy_R_block_tot=[]
        for freq in range(len(self_energy_R)):
            self_energy_R_matrix=self_energy_R[freq]["[{}, {}, {}]".format(Rx,Ry,Rz)]
            self_energy_block = self_energy_R_matrix[start_i:end_i+1, start_j:end_j+1]
            self_energy_R_block_tot.append(self_energy_block)
        self_energy_R_block_tot=np.array(self_energy_R_block_tot,dtype=np.complex128)
        # print(f'self_energy_R_block_tot_shape={self_energy_R_block_tot.shape}')

        # 确保数据类型是浮点数
        H_block = np.asarray(H_block, dtype=np.float64)
        S_block = np.asarray(S_block, dtype=np.float64)

   
        # 计算范数
        norm_H = np.linalg.norm(H_block)
        norm_S = np.linalg.norm(S_block)

        # print(f'H_block_shape={H_block.shape}')
        # print(f'norm_H={norm_H}')
        
        # 确保threshold是浮点数
        threshold_float = float(threshold)

        if norm_H > threshold_float or norm_S > threshold_float:
            if iatom==jatom and Rx == 0 and Ry == 0 and Rz == 0:
                node_attr_H.append(H_block)
                node_attr_S.append(S_block)
                node_attr_self_energy.append(self_energy_R_block_tot)
            else:      
            # 添加i->j边
                edge_index.append([iatom, jatom])
                edge_attr_H.append(H_block)
                edge_attr_S.append(S_block)
                edge_attr_self_energy.append(self_energy_R_block_tot)           
                # 计算相对位置
                # shift = positions[jatom] - positions[iatom] + np.array([Rx, Ry, Rz]) @ cell
                shift = np.array([Rx, Ry, Rz]) @ cell
                nbr_shift_list.append(shift.tolist())
                cell_shift_list.append([Rx, Ry, Rz])
                
                # 存储这个原子对的信息，用于查找反向边
                reverse_index_map[(iatom, jatom, Rx, Ry, Rz)] = len(edge_index) - 1

    
    # 设置反向边索引
    for edge_idx, (iatom, jatom, Rx, Ry, Rz) in enumerate(reverse_index_map.keys()):
        reverse_key = (jatom, iatom, -Rx, -Ry, -Rz)
        if reverse_key in reverse_index_map:
            inv_edge_idx.append(reverse_index_map[reverse_key])
        else:
            inv_edge_idx.append(edge_idx)  # 默认指向自身
    
    return {
        'edge_index': np.array(edge_index).T if edge_index else np.array([]).reshape(2, 0),
        'Hon':node_attr_H,
        'Son':node_attr_S,
        'Hoff': edge_attr_H,
        'Soff': edge_attr_S,
        'SEon':node_attr_self_energy,
        'SEoff':edge_attr_self_energy,
        'inv_edge_idx': np.array(inv_edge_idx) if inv_edge_idx else np.array([]),
        'nbr_shift': np.array(nbr_shift_list) if nbr_shift_list else np.array([]).reshape(0, 3),
        'cell_shift': np.array(cell_shift_list) if cell_shift_list else np.array([]).reshape(0, 3)
    }

def create_graph_data(atomic_numbers, positions, lattice, total_energy,
                     edge_data, atom_orbital_ranges, nao_max, 
                     omega_imag,doping_charge, soc_switch,
                     ks_eigenvectors=None):
    """
    创建PyG Data对象
    """
    if nao_max == 14:
        basis_def = basis_def_14_aims
    elif nao_max == 19:
        basis_def = basis_def_19_aims
    elif nao_max == 26:
        basis_def = basis_def_26_aims
    else:
        raise NotImplementedError
    
    n_atoms = len(atomic_numbers)
    z=atomic_numbers

    # 提取边数据
    edge_index = edge_data['edge_index']
    Hon=edge_data['Hon']
    Son=edge_data['Son']
    Hoff = edge_data['Hoff']
    Soff = edge_data['Soff']
    inv_edge_idx = edge_data['inv_edge_idx']
    nbr_shift = edge_data['nbr_shift']
    cell_shift = edge_data['cell_shift']
    SEon=edge_data['SEon']
    SEoff=edge_data['SEoff']

    nfreq_imag=len(SEon[0])
    # print(f'nfreq_imag={nfreq_imag}')
    # print(f'edge_index={edge_index}')
    # print(f'inv_edge_index={inv_edge_idx}')

    if len(inv_edge_idx) != len(edge_index[0]):
        print('Wrong info: len(inv_edge_idx) != len(edge_index[0]) !')
        quit()
    
    
    if soc_switch:
        print(f'no_soc')
    else:
        # 非SOC情况
        num_sub_matrix = positions.shape[0] + edge_index.shape[1]
        H = np.zeros((num_sub_matrix, nao_max**2))
        S = np.zeros((num_sub_matrix, nao_max**2))
        
        for i, (sub_maxtrix_H, sub_maxtrix_S) in enumerate(zip(Hon, Son)):
            mask = np.zeros((nao_max, nao_max), dtype=int)
            # print(f'sub_maxtrix_H_shape={sub_maxtrix_H.shape}')
            # print(f'mask_shape={mask.shape}')
            src = z[i]
            mask[basis_def[src][:,None], basis_def[src][None,:]] = 1
            # print(f'mask={mask}')
            # print(f'mask_shape={mask.shape}')
            
            mask = (mask > 0).reshape(-1)
            H[i][mask] = np.array(sub_maxtrix_H).reshape(-1)
            S[i][mask] = np.array(sub_maxtrix_S).reshape(-1)


        num=0
        for i, (sub_maxtrix_H, sub_maxtrix_S) in enumerate(zip(Hoff, Soff)):
            mask = np.zeros((nao_max, nao_max), dtype=int)
            src, tar = z[edge_index[0,num]], z[edge_index[1,num]]
            # print(f'src={src},tar={tar}')
            mask[basis_def[src][:,None], basis_def[tar][None,:]] = 1
            mask = (mask > 0).reshape(-1)
            # print(f'mask={mask}')
            H[num + len(z)][mask] = np.array(sub_maxtrix_H).reshape(-1)
            S[num + len(z)][mask] = np.array(sub_maxtrix_S).reshape(-1)
            # H[num + len(z)][mask].reshape(-1)
            # S[num + len(z)][mask].reshape(-1)
            num = num + 1
        
        # print(f'H={H}')

        # print(f'edge_index={edge_index}')
        # print(f'Hon_shape={H[:positions.shape[0],:].shape}')
        # print(f'Hoff_shape={H[positions.shape[0]:,:].shape}')

        # 读取自能
        SE=np.zeros((nfreq_imag,num_sub_matrix, nao_max**2),dtype=np.complex128)

        for i, sub_maxtrix_SE in enumerate(SEon):
            for freq in range(nfreq_imag):
                mask = np.zeros((nao_max, nao_max), dtype=int)
                src = z[i]
                mask[basis_def[src][:,None], basis_def[src][None,:]] = 1               
                mask = (mask > 0).reshape(-1)
                SE[freq][i][mask] = np.array(sub_maxtrix_SE[freq],dtype=np.complex128).reshape(-1)

        num=0
        for i, sub_maxtrix_SE in enumerate(SEoff):
            for freq in range(nfreq_imag):
                mask = np.zeros((nao_max, nao_max), dtype=int)
                src, tar = z[edge_index[0,num]], z[edge_index[1,num]]
                mask[basis_def[src][:,None], basis_def[tar][None,:]] = 1
                mask = (mask > 0).reshape(-1)
                SE[freq][num + len(z)][mask] = np.array(sub_maxtrix_SE[freq],dtype=np.complex128).reshape(-1)
            num = num + 1

        # 将位置和对应的晶格矢量转化为原子单位
        positions = positions*ang2au
        lattice = lattice*ang2au
        nbr_shift = nbr_shift*ang2au
        cell_shift = cell_shift


        # 创建Data对象
        graph_data = Data(
            z=torch.LongTensor(atomic_numbers),
            cell=torch.Tensor(lattice[None, :, :]),
            total_energy=torch.FloatTensor([total_energy]),
            pos=torch.FloatTensor(positions),
            node_counts=torch.LongTensor([n_atoms]),
            edge_index=torch.LongTensor(edge_index),
            inv_edge_idx=torch.LongTensor(inv_edge_idx),
            nbr_shift=torch.FloatTensor(nbr_shift),
            cell_shift=torch.LongTensor(cell_shift),
            hamiltonian=torch.FloatTensor(H),
            overlap=torch.FloatTensor(S),
            Hon = torch.FloatTensor(H[:positions.shape[0],:]),
            Hoff = torch.FloatTensor(H[positions.shape[0]:,:]),
            Son = torch.FloatTensor(S[:positions.shape[0],:]),
            Soff = torch.FloatTensor(S[positions.shape[0]:,:]),
            self_energy=torch.tensor(SE, dtype=torch.cfloat),
            SEon = torch.tensor(SE[:,:positions.shape[0],:], dtype=torch.cfloat),
            SEoff = torch.tensor(SE[:,positions.shape[0]:,:], dtype=torch.cfloat),
            doping_charge=torch.FloatTensor([doping_charge]),
            omega_imag=torch.FloatTensor(omega_imag)
        )

        if ks_eigenvectors is not None:
            graph_data.ks_eigenvectors = torch.tensor(
                np.asarray(ks_eigenvectors),
                dtype=torch.cfloat,
            )
    
    return graph_data

def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='从FHI-AIMS生成HamGNN图数据')
    parser.add_argument('--config', default='graph_data_gen_fhi_aims.yaml', type=str, 
                       metavar='N', help='配置文件路径')
    parser.add_argument('--calc_dir', type=str, help='单个计算目录路径（可选）')
    args = parser.parse_args()
    
    # 读取配置文件
    with open(args.config, encoding='utf-8') as rstream:
        config = yaml.load(rstream, yaml.SafeLoader)
    
    # 获取参数
    nao_max = config.get('nao_max')
    graph_data_path = config.get('graph_data_save_path')
    fhi_aims_out_path = config.get('fhi_aims_out_path', '')
    aims_out_name = config.get('aims_out_name', 'aims.out')
    geometry_in_name = config.get('geometry_in_name', 'geometry.in')
    basis_indices_name = config.get('basis_indices_name', 'basis-indices.out')
    H_file_pattern = config.get('H_file_pattern', 'H_*')
    S_file_pattern = config.get('S_file_pattern', 'S_*')
    soc_switch = config.get('soc_switch', False)
    max_SCF_skip = config.get('max_SCF_skip', 100)
    doping_charge = config.get('doping_charge', 0.0)
    
    # 创建输出目录
    if not os.path.exists(graph_data_path):
        os.makedirs(graph_data_path)
    
    # 确定要处理的目录
    if args.calc_dir:
        # 处理单个目录
        calc_dirs = [args.calc_dir]
    else:
        # 批量处理目录
        calc_dirs = glob.glob(fhi_aims_out_path)
        calc_dirs = [d for d in calc_dirs if os.path.isdir(d)]
        calc_dirs = natsort.natsorted(calc_dirs)
    
    print(f"找到 {len(calc_dirs)} 个计算目录")
    
    # 处理每个目录
    graphs = {}
    successful = 0
    
    for idx, calc_dir in enumerate(tqdm(calc_dirs, desc="处理FHI-AIMS计算")):
        print(f"\n处理目录 {idx+1}/{len(calc_dirs)}: {calc_dir}")
        
        try:
            
            # 处理目录
            graph_data = process_aims_directory_for_hamgnn(
                calc_dir, config
            )
            
            if graph_data is not None:
                graphs[idx] = graph_data
                successful += 1
                print(f"  成功处理")
            else:
                print(f"  处理失败")
            
                
        except Exception as e:
            print(f"  处理目录时出错: {e}")
            import traceback
            traceback.print_exc()
    
    # 保存数据
    if len(graphs) == 0:
        print('未找到有效数据！请检查输入路径或DFT计算是否收敛。')
    else:
        print(f'\n成功处理 {successful} 个系统。')
        graph_data_path_full = os.path.join(graph_data_path, 'graph_data.npz')
        np.savez(graph_data_path_full, graph=graphs)
        print(f'图数据已保存到: {graph_data_path_full}')

if __name__ == '__main__':
    main()
