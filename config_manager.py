# config_manager.py
import itertools
import copy


def make_config_hashable(config):
    """
    将配置字典转换为一个完全可哈希的元组，以便于去重。
    它通过将内部的列表转换为元组来实现。
    """
    sorted_items = sorted(config.items(), key=lambda item: item[0])
    hashable_items = []
    for key, value in sorted_items:
        if isinstance(value, list):
            # 列表转换为元组
            hashable_items.append((key, tuple(value)))
        else:
            hashable_items.append((key, value))
    return tuple(hashable_items)


def get_cacm_configs(grid=True, explicit=False):
    """
    生成、合并并去重CACM实验的配置。
    """
    # --- 主要修改点 ---
    # 1. 将参数分为两组：网格参数和配对参数

    # 这些参数会进行全组合（笛卡尔积）
    grid_params = {
        'lambda_cau':[1e-5],
        'lambda_ind': [1e-3, 0.01],
        'use_eeq': [True],
        'use_econd': [False],
        'gamma': [5e-4],
        'lr': [1e-4],
        'dropout': [0.2],
        "weight_decay": [1e-2],
        "backbone_type": ['convnextv2_pico.fcmae_ft_in1k'],
        # 共享的环境配置
        'domain_names': [('train1', 'train2', 'val', 'test')],
        'train_envs': [[0, 1]],
        'val_envs': [[2]],
        'test_envs': [[3]],
        # 'e_eq_a_param': [[]],
    }

    # 这是一个列表，列表中的每个字典是一组绑定的参数。
    # 它们之间不会交叉组合，只会与上面的 grid_params 组合。
    paired_params = [
        {
            'attr_types': ['causal', 'ind'],
            'attributes_to_load': ['JNR_causal_dB', 'A_width'],
            'e_eq_a_param': [1]
        },
        # {
        #     'attr_types': ['causal'],
        #     'attributes_to_load': ['JNR_causal_dB'],
        #     'e_eq_a_param': []
        # },
        # {
        #     'attr_types': ['ind'],
        #     'attributes_to_load': ['A_width'],
        #     'e_eq_a_param': [0]
        # },
        # 未来可以轻松扩展新的绑定组合
        # {
        #     'attr_types': ['sel'],
        #     'attributes_to_load': ['SNR'],
        # },
    ]

    # 方式2：直接定义一组完整的、你希望显式运行的配置 (此部分逻辑不变)
    explicit_configs = [
        {
            'attr_types': ['causal', 'ind'], 'lambda_cau': 100.0, 'lambda_ind': 100.0, 'use_eeq': True, 'use_econd': True,
            'lr': 1e-3, 'gamma': 1e-4,
            'domain_names': ('train1', 'train2', 'val', 'test'),
            'attributes_to_load': ['A_spur', 'JNR_dB'],
            'train_envs': [0, 1], 'val_envs': [2], 'test_envs': [3],
            'e_eq_a_param': [0],
        },
    ]

    # --- 修改点 2: 新的配置生成逻辑 ---
    grid_configs = []
    if grid:
        # 2a. 先从 grid_params 生成基础组合
        keys, values = zip(*grid_params.items())
        base_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

        # 2b. 将每个基础组合与每一组配对参数合并
        for base_combo in base_combinations:
            for pair_set in paired_params:
                # 合并两个字典来创建最终配置
                final_config = {**base_combo, **pair_set}
                grid_configs.append(final_config)

    # --- 后续的合并、去重逻辑完全保持不变 ---

    # --- 步骤1: 初步合并和去重 ---
    if grid and explicit:
        all_configs = grid_configs + explicit_configs
    elif grid:
        all_configs = grid_configs
    elif explicit:
        all_configs = explicit_configs
    else:
        raise ValueError("Either grid or explicit must be True")

    seen_configs_hashes = set()
    unique_configs = []
    for config in all_configs:
        config_hash = make_config_hashable(config)
        if config_hash not in seen_configs_hashes:
            seen_configs_hashes.add(config_hash)
            unique_configs.append(config)

    # --- 步骤2: 处理特殊逻辑并最终去重 ---
    final_configs = []
    final_seen_hashes = set()
    for config in unique_configs:
        temp_config_for_hash = copy.deepcopy(config)
        if not temp_config_for_hash.get('use_eeq', True): # 使用 .get 避免 Key_Error
            temp_config_for_hash['e_eq_a_param'] = []

        config_hash = make_config_hashable(temp_config_for_hash)

        if config_hash not in final_seen_hashes:
            final_seen_hashes.add(config_hash)
            if not config.get('use_eeq', True):
                final_version = copy.deepcopy(config)
                final_version['e_eq_a_param'] = []
                final_configs.append(final_version)
            else:
                final_configs.append(config)

    return final_configs


def get_erm_configs():
    """
    为 ERM 生成配置，并枚举 dropout 和 weight_decay 的所有组合。
    """
    # 1. 定义基础配置：这些参数在所有 ERM 实验中保持不变
    erm_base_config = {
        'domain_names': ('train1', 'train2', 'val', 'test'),
        'train_envs': [0, 1],
        'val_envs': [2],
        'test_envs': [3],
    }

    # 2. 定义网格参数：这些参数将进行全组合（笛卡尔积）
    #    你可以像在 get_cacm_configs 中一样轻松地增删参数和值
    grid_params = {
        'dropout': [0.2],
        "weight_decay": [1e-2],
        'lr': [5e-5],
        "backbone_type": ['convnextv2_pico.fcmae_ft_in1k'],
    }

    # 3. 生成配置的逻辑（与 get_cacm_configs 中的逻辑完全相同）
    final_configs = []
    keys, values = zip(*grid_params.items())

    # 遍历 grid_params 的所有值组合
    for value_combination in itertools.product(*values):
        # 为当前组合创建一个字典
        grid_combo = dict(zip(keys, value_combination))

        # 将基础配置与当前参数组合并
        final_config = {**erm_base_config, **grid_combo}
        final_configs.append(final_config)

    # 如果 grid_params 为空，它将正确地只返回一个包含 base_config 的列表
    if not final_configs:
        return [erm_base_config]

    return final_configs