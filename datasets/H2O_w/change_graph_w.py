import copy
import numpy as np
import torch
from torch_geometric.data import Data

def generate_frequency_data(original_data, data_type='real',remove=True):
    """
    为每个频率点生成新的Data对象
    
    Args:
        original_data: 原始图数据
        data_type: 数据类型标识 - 'real'表示实部，'imag'表示虚部
    """
    # 检查必要的属性是否存在
    required_attrs = ['self_energy', 'SEon', 'SEoff', 'omega_imag']
    for attr in required_attrs:
        if not hasattr(original_data, attr):
            raise ValueError(f"原始数据缺少必要属性: {attr}")
    if hasattr(original_data, 'ks_eigenvectors'):
        print(
            "检测到 ks_eigenvectors，将随每个频率点图一起保留，"
            f"shape={tuple(original_data.ks_eigenvectors.shape)}"
        )
    
    # 验证data_type参数
    if data_type not in ['real', 'imag']:
        raise ValueError("data_type必须是 'real' 或 'imag'")
    
    num_freq = original_data.omega_imag.shape[0]
    print(f"检测到 {num_freq} 个频率点，提取自能{data_type}部")
    
    frequency_data_list = []
    
    for w_num in range(num_freq):
        new_data = copy.deepcopy(original_data)
        for attr in ('Hon0', 'Hoff0'):
            if hasattr(new_data, attr):
                delattr(new_data, attr)
        
        if data_type == 'real':
            new_data.self_energy = original_data.self_energy[w_num].real.clone()
            new_data.SEon = original_data.SEon[w_num].real.clone()
            new_data.SEoff = original_data.SEoff[w_num].real.clone()
        else:
            new_data.self_energy = original_data.self_energy[w_num].imag.clone()
            new_data.SEon = original_data.SEon[w_num].imag.clone()
            new_data.SEoff = original_data.SEoff[w_num].imag.clone()

        new_data.hamiltonian = torch.cat([new_data.Hon, new_data.Hoff], dim=0)
        # 添加频率值和数据类型标识
        new_data.w = torch.FloatTensor([original_data.omega_imag[w_num].item()])
        new_data.data_type = data_type  # 添加数据类型标识
        new_data.freq_index = w_num     # 添加频率索引

        if remove:
                # 移除self_energy相关属性
                se_related_attrs = ['omega_imag']
                removed_attrs = []
                
                for attr in se_related_attrs:
                    if hasattr(new_data, attr):
                        delattr(new_data, attr)
                        removed_attrs.append(attr)
                
                print(f"  已移除属性: {removed_attrs}")
        else:
            print("  保留所有self_energy相关属性")
        
        frequency_data_list.append(new_data)
        
        if w_num % 10 == 0:
            print(f"已生成频率点 {w_num}/{num_freq} 的数据（{data_type}部）")
    
    print(f"成功生成 {len(frequency_data_list)} 个频率点对应的Data对象（{data_type}部）")
    return frequency_data_list

def process_graph_data(input_file, output_file, data_type='real'):
    """
    处理图数据文件，为每个频率点生成新的Data对象并保存
    """
    # 加载原始数据
    data = np.load(input_file, allow_pickle=True)
    graphs_dict = data['graph'].item()
    
    print(f"找到 {len(graphs_dict)} 个原始图数据，将提取自能{data_type}部")
    
    new_graphs_dict = {}
    
    for graph_id, graph_data in graphs_dict.items():
        print(f"\n处理图 {graph_id}:")
        
        try:
            # 为每个频率点生成新的Data对象
            freq_data_list = generate_frequency_data(graph_data, data_type)
            
            # 将每个频率点的数据存储到新字典中
            for w_num, freq_data in enumerate(freq_data_list):
                new_graph_id = f"{graph_id}_freq_{w_num}"
                new_graphs_dict[new_graph_id] = freq_data
            
            print(f"图 {graph_id} 成功生成 {len(freq_data_list)} 个频率点数据")
            
        except Exception as e:
            print(f"处理图 {graph_id} 时出错: {e}")
    
    # 保存新数据
    if new_graphs_dict:
        np.savez(output_file, graph=new_graphs_dict)
        print(f"\n处理完成! 新数据已保存到: {output_file}")
        print(f"新文件包含 {len(new_graphs_dict)} 个图数据")
        
        # 批量检测数据类型
        print("\n数据类型检测结果:")
        test_keys = list(new_graphs_dict.keys())[:3]  # 测试前3个
        for key in test_keys:
            data_type_detected = detect_data_type(new_graphs_dict[key])
            print(f"  {key}: {data_type_detected}")
            if hasattr(new_graphs_dict[key], 'ks_eigenvectors'):
                print(
                    "    ks_eigenvectors shape: "
                    f"{tuple(new_graphs_dict[key].ks_eigenvectors.shape)}"
                )
    else:
        print("未成功生成任何数据")

def detect_data_type(data_object):
    """
    检测Data对象包含的是自能实部还是虚部
    
    Args:
        data_object: 要检测的Data对象
        
    Returns:
        str: 'real' - 实部, 'imag' - 虚部, 'unknown' - 未知
    """
    # 方法1: 检查数据类型标识属性
    if hasattr(data_object, 'data_type'):
        if data_object.data_type in ['real', 'imag']:
            return data_object.data_type
    
    # 方法2: 通过数值特征判断（实部通常有正负，虚部可能更接近零）
    if hasattr(data_object, 'hamiltonian'):
        hamiltonian = data_object.hamiltonian
        if hamiltonian.is_complex():
            # 如果还是复数，说明没有正确提取
            return 'complex'
        else:
            # 通过统计特征判断
            real_part = data_object.self_energy.real if hasattr(data_object, 'self_energy') else None
            imag_part = data_object.self_energy.imag if hasattr(data_object, 'self_energy') else None
            
            if real_part is not None and imag_part is not None:
                # 比较当前hamiltonian与原始实部/虚部的相似度
                current_data = hamiltonian
                real_similarity = torch.mean(torch.abs(current_data - real_part))
                imag_similarity = torch.mean(torch.abs(current_data - imag_part))
                
                if real_similarity < imag_similarity:
                    return 'real'
                else:
                    return 'imag'
    
    return 'unknown'

def verify_data_type(original_file, new_file, graph_id=0, freq_index=0):
    """
    验证生成的数据类型是否正确
    """
    orig_data = np.load(original_file, allow_pickle=True)
    new_data = np.load(new_file, allow_pickle=True)
    
    orig_graph = orig_data['graph'].item()[graph_id]
    new_graph_key = f"{graph_id}_freq_{freq_index}"
    new_graph = new_data['graph'].item()[new_graph_key]
    
    detected_type = detect_data_type(new_graph)
    
    print(f"验证图 {new_graph_key}:")
    print(f"  检测到的数据类型: {detected_type}")
    
    if hasattr(new_graph, 'data_type'):
        print(f"  存储的数据类型标识: {new_graph.data_type}")
        print(f"  标识一致性: {detected_type == new_graph.data_type}")
    
    # 验证数值一致性
    if detected_type == 'real':
        should_be_real = torch.allclose(new_graph.self_energy, orig_graph.self_energy[freq_index].real)
        print(f"  实部数据一致性: {should_be_real}")
    elif detected_type == 'imag':
        should_be_imag = torch.allclose(new_graph.self_energy, orig_graph.self_energy[freq_index].imag)
        print(f"  虚部数据一致性: {should_be_imag}")
    
    return detected_type

# 使用示例
if __name__ == "__main__":
    input_file = "./graph_data.npz"
    output_file_real = "./graph_data_se_w_real.npz"
    output_file_imag = "./graph_data_se_w_imag.npz"
    
    # 处理实部数据
    process_graph_data(input_file, output_file_real, data_type='real')
    verify_data_type(input_file, output_file_real)
    
    # 处理虚部数据
    process_graph_data(input_file, output_file_imag, data_type='imag')
    verify_data_type(input_file, output_file_imag)
