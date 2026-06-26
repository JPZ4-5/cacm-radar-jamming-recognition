import os
import pandas as pd
import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import Dataset, TensorDataset

class MultipleDomainDataset(Dataset):
    """Minimal multi-domain dataset base used by this repository."""

    def __getitem__(self, index):
        return self.datasets[index]

    def __len__(self):
        return len(self.datasets)


class MulLabelsDataset(MultipleDomainDataset):
    """
    雷达干扰数据集加载器 (版本三: 从顶级列中按名称加载指定的伪属性)

    从Parquet中加载数据。可以通过名称来加载指定的属性与顺序。
    """
    N_STEPS = 5001
    CHECKPOINT_FREQ = 500
    ENVIRONMENTS = ["Train1", "Train2", "Val", "Test"] # 逻辑环境名称
    N_WORKERS = 8
    DEFAULT_SHAPE = (256, 256)  # 默认WVD尺寸
    INPUT_SHAPE = (1, 50, 100)

    def __init__(self, data_dir, domain_names=('train1', 'train2', 'val', 'test'),
                 attributes_to_load=None, load_n=None, load_percentage=0.2,
                 target_shape=None, norm_type='linear'):
        """
        初始化数据集。

        :param data_dir: 数据集根目录。
        :param domain_names: tuple 要加载的域/文件名称的元组。
        :param attributes_to_load: 字符串列表，指定要加载的属性列以及顺序
        :param load_n: 训练集中一个域加载量
        :param load_percentage: 测试集/验证集加载量占一个域的百分之多少
        :param target_shape: (H, W)，如果提供，数据将被强制Resize至此尺寸。如果为None，不Resize。默认为None
        :param norm_type: 'linear': 最大值归一化。'log': 对数归一化
        """
        super().__init__()
        self.attributes_to_load = attributes_to_load if attributes_to_load is not None else []
        self.data_dir = data_dir
        self.domain_names = domain_names
        self.datasets = []
        self.num_classes = 14  # 干扰类型数量
        self.load_n = load_n
        self.load_percentage = load_percentage
        self.norm_type = norm_type
        self.log_range = None
        if self.norm_type == 'log':
            self.log_range = 60.0

        self.raw_wvd_shape = self._get_input_shape()
        self.target_shape = target_shape

        self.resize_transform = None
        if self.target_shape is not None:
            self.resize_transform = T.Resize(self.target_shape)
            self.input_shape = (1, *self.target_shape)
        else:
            self.input_shape = (1, *self.raw_wvd_shape)

        for set_name in domain_names:
            self.datasets.append(self._load_domain(set_name))

    def _get_input_shape(self):
        """从元数据文件获取输入形状"""
        axis_file = os.path.join(self.data_dir, 'wvd_axes.parquet')

        if os.path.exists(axis_file):
            try:
                axis_table = pd.read_parquet(axis_file)
                wvd_shape = axis_table.iloc[0]['wvd_shape']
                wvd_shape_int = wvd_shape.astype(int)
                if not np.array_equal(wvd_shape, wvd_shape_int):
                    raise ValueError(f"wvd_shape包含非整数，错误：{wvd_shape}")
                return wvd_shape_int
            except Exception as e:
                print(f"无法读取WVD形状: {e}. 使用默认形状 {self.DEFAULT_SHAPE}")
        return self.DEFAULT_SHAPE

    def _load_domain(self, set_name):
        """加载指定域的数据"""
        file_path = os.path.join(self.data_dir, f'{set_name}.parquet')

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"数据集文件不存在: {file_path}")

        df = pd.read_parquet(file_path)

        num_to_load = 0
        if self.load_n is not None:
            if 'train' in set_name:
                num_to_load = self.load_n
            elif 'val' in set_name:
                num_to_load = int(self.load_n * self.load_percentage)
            elif 'test' in set_name:
                num_to_load = 1400

        if num_to_load <= 0:  # 确保至少加载一个样本
            print(f"Warning: '{set_name}' is requiring an invalid number of samples to load: {num_to_load}。跳过加载。")
            return TensorDataset(torch.Tensor(), torch.Tensor(), torch.Tensor())  # 返回空数据集

        if num_to_load > len(df):
            raise ValueError(
                f"Trying to load {num_to_load} samples，However, '{file_path}' "
                f"has only {len(df)} samples。"
            )
        df = df.head(num_to_load)
        print(f"Successfully load {len(df)} samples from '{set_name}'")

        # 处理WVD图像
        data = df['wvd_amplitude'].values  # 原始数据（对象类型的ndarray）

        # 检查输入形状的乘积是否与每个数组的长度一致
        h, w = self.raw_wvd_shape  # 目标二维形状
        expected_length = h * w  # 每个数组应有的长度

        # 验证所有数组长度一致
        if not all(len(arr) == expected_length for arr in data):
            raise ValueError(f"所有数组长度必须为 {expected_length} (对应形状 {self.raw_wvd_shape})")

        # 高效转换为张量
        try:
            # 将对象数组堆叠为二维数组 (XX, h*w)
            stacked_2d = np.stack(data)  # 自动处理同长度数组

            # 重塑为三维数组 (XX, h, w)
            reshaped_3d = stacked_2d.reshape(-1, h, w, order='F')

            # 转换为PyTorch张量（保留float32类型）
            tensor_result = torch.from_numpy(reshaped_3d.astype(np.float32))

        except ValueError as e:
            raise RuntimeError(f"数组转换失败: {e}")

        tensor_result = tensor_result.to(torch.float32)

        if self.norm_type == 'linear':
            max_vals = tensor_result.amax(dim=(1,2), keepdim=True)
            max_vals = torch.where(max_vals == 0, torch.ones_like(max_vals), max_vals)
            normalized_tensor = tensor_result / max_vals
        elif self.norm_type == 'log':
            tensor_log = 10 * torch.log10(tensor_result)
            max_vals_log = tensor_log.amax(dim=(1,2), keepdim=True)
            min_threshold = max_vals_log - self.log_range
            tensor_log_clipped = torch.max(tensor_log, min_threshold)
            normalized_tensor = (tensor_log_clipped - min_threshold) / self.log_range
        else:
            raise ValueError(f"Unsupported norm_type: {self.norm_type}")

        images = normalized_tensor.unsqueeze(1)  # 增加通道维度

        if self.resize_transform is not None:
            if images.shape[-2:] != self.target_shape:
                images = self.resize_transform(images)

        # 处理标签 (多标签分类)
        if 'jamming_flags' not in df.columns:
            raise KeyError("标签列 'jamming_flags' 在Parquet文件中不存在。")

        # .values 会得到一个 ndarray of arrays/lists
        # np.stack 会将它们高效地转换为一个 2D NumPy 数组
        labels_np = np.stack(df['jamming_flags'].values)

        # 验证标签形状
        if labels_np.shape[1] != self.num_classes:
            raise ValueError(f"标签维度 ({labels_np.shape[1]}) 与期望的 num_classes ({self.num_classes}) 不符。")

        labels = torch.tensor(labels_np, dtype=torch.float32)

        # --- 4. 处理伪属性 (A) ---
        # 检查所有请求的属性是否存在于DataFrame的列中
        available_attrs = df.columns
        for attr_name in self.attributes_to_load:
            if attr_name not in available_attrs:
                raise KeyError(f"请求的属性 '{attr_name}' 在Parquet文件中不存在。可用列: {list(available_attrs)}")

        # 【修改点】直接从df中选择列，而不是从df['attributes']中选择
        # .values 会返回一个 NumPy 数组，其列顺序与我们提供的列表顺序完全一致
        attributes_matrix = df[self.attributes_to_load].values

        # 将 NumPy 数组转换为 PyTorch 张量
        # 其形状为 (N, len(self.attributes_to_load))
        attributes_tensor = torch.tensor(attributes_matrix, dtype=torch.float32)

        return TensorDataset(images, labels, attributes_tensor)

    @property
    def input_channels(self):
        """返回输入通道数"""
        return self.raw_wvd_shape[0]
