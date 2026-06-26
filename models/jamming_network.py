import torch.nn as nn
import torchvision.models as models
import timm


class RadarResNet(nn.Module):
    """适配雷达WVD图像的ResNet变体"""

    def __init__(self, input_shape=(1, 64, 64), resnet_type='resnet18', dropout=0.2):
        """
        初始化雷达专用ResNet

        :param input_shape: 输入图像形状 (channels, height, width)
        :param resnet_type: ResNet类型 ('resnet18'或'resnet50')
        :param dropout: Dropout概率
        """
        super().__init__()

        # 选择基础模型
        if resnet_type == 'resnet18':
            self.base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.n_outputs = 512
        elif resnet_type == 'resnet34':
            self.base_model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
            self.n_outputs = 512
        elif resnet_type == 'resnet50':
            self.base_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self.n_outputs = 2048
        else:
            raise ValueError(f"不支持的ResNet类型: {resnet_type}")

        # 适配输入通道数
        self._adapt_input_channels(input_shape[0])

        # 移除原始分类层
        self.base_model.fc = nn.Identity()

        # 添加Dropout
        self.dropout = nn.Dropout(dropout)

    def _adapt_input_channels(self, in_channels):
        """修改第一层卷积以适应输入通道数"""
        if in_channels == 3:  # 无需修改
            return

        original_conv1 = self.base_model.conv1
        original_weights = original_conv1.weight.data.clone()

        # 创建新的卷积层
        self.base_model.conv1 = nn.Conv2d(
            in_channels,
            original_conv1.out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=False
        )

        # 复制权重
        for i in range(in_channels):
            # 通过模运算 (%) 循环使用原始的RGB三个通道的权重
            self.base_model.conv1.weight.data[:, i, :, :] = original_weights[:, i % 3, :, :]

    def forward(self, x):
        """前向传播"""
        features = self.base_model(x)
        return self.dropout(features)

    def freeze_bn(self):
        """冻结批归一化层"""
        for m in self.base_model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def train(self, mode=True):
        """重写train方法以冻结BN层"""
        super().train(mode)
        if mode:
            self.freeze_bn()


class RadarEfficientNet(nn.Module):
    """适配雷达WVD图像的EfficientNet变体"""

    def __init__(self, input_shape=(1, 64, 64), efficientnet_type='efficientnet_b0', dropout=0.2):
        """
        初始化雷达专用EfficientNet

        :param input_shape: 输入图像形状 (channels, height, width)
        :param efficientnet_type: EfficientNet类型 ('efficientnet_b0', 'efficientnet_b1', etc.)
        :param dropout: Dropout概率 (在EfficientNet中，dropout已集成在classifier中，这里保留参数以备用)
        """
        super().__init__()
        self.efficientnet_type = efficientnet_type

        # --- 1. 选择基础模型并加载预训练权重 ---
        if efficientnet_type == 'efficientnet_b0':
            self.base_model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            # EfficientNet-B0 最后的全连接层输入维度是 1280
            self.n_outputs = 1280
        elif efficientnet_type == 'efficientnet_b1':
            self.base_model = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)
            # EfficientNet-B1 最后的全连接层输入维度是 1280
            self.n_outputs = 1280
        elif efficientnet_type == 'efficientnet_b2':
            self.base_model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
            # EfficientNet-B2 最后的全连接层输入维度是 1408
            self.n_outputs = 1408
        elif efficientnet_type == 'efficientnet_v2_s':
            self.base_model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
            self.n_outputs = 1280
        elif efficientnet_type == 'efficientnet_v2_m':
            self.base_model = models.efficientnet_v2_m(weights=models.EfficientNet_V2_M_Weights.DEFAULT)
            self.n_outputs = 1280

        # 您可以根据需要添加更多版本，如 b3, b4...
        else:
            raise ValueError(f"不支持的EfficientNet类型: {efficientnet_type}")

        # --- 2. 适配输入通道数 ---
        # EfficientNet的第一层卷积在 `features[0][0]`
        self._adapt_input_channels(input_shape[0])

        # --- 3. 移除原始分类层 ---
        # EfficientNet的分类器是一个Sequential模块，包含一个Dropout和一个Linear层。
        # 我们用nn.Identity()替换它，这样模型的输出就是卷积部分的展平特征。
        self.base_model.classifier = nn.Identity()

        # --- 4. 添加您自定义的Dropout (可选) ---
        # EfficientNet的原始分类头自带dropout，但既然我们移除了它，可以加一个自己的
        # 以保持与您ResNet版本的一致性。
        self.dropout = nn.Dropout(p=dropout, inplace=True)

    def _adapt_input_channels(self, in_channels):
        """修改第一层卷积以适应输入通道数"""
        if in_channels == 3:  # 无需修改
            return

        # 定位到第一层卷积
        original_conv1 = self.base_model.features[0][0]
        original_weights = original_conv1.weight.data.clone()

        # 创建新的卷积层
        new_conv1 = nn.Conv2d(
            in_channels,
            original_conv1.out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=original_conv1.bias is not None  # 保持bias设置一致
        )

        # 复制权重 (与您在ResNet中的逻辑相同)
        for i in range(in_channels):
            new_conv1.weight.data[:, i, :, :] = original_weights[:, i % 3, :, :]

        # 替换原始卷积层
        self.base_model.features[0][0] = new_conv1

    def forward(self, x):
        """前向传播"""
        # 1. 通过卷积特征提取器
        features = self.base_model(x)
        # 2. 应用您自定义的dropout
        return self.dropout(features)

    def freeze_bn(self):
        """冻结批归一化层"""
        for m in self.base_model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def train(self, mode=True):
        """重写train方法以冻结BN层"""
        super().train(mode)
        if mode:
            self.freeze_bn()


class RadarSwinT(nn.Module):
    """
    适配雷达WVD图像的Swin Transformer V2变体。
    内置了图像缩放层，以确保输入尺寸的正确性。
    """

    def __init__(self, input_shape=(1, 64, 128), swin_v2_type='swin_v2_t', dropout=0.2):
        """
        初始化雷达专用Swin Transformer V2

        :param input_shape: 原始输入图像形状 (channels, height, width)。
        :param swin_v2_type: Swin Transformer V2类型 ('swin_v2_t', 'swin_v2_s', 'swin_v2_b')
        :param dropout: Dropout概率
        """
        super().__init__()

        # self.target_size = (256, 256)  # SwinV2 预训练的标准尺寸
        #
        # # 1. 添加一个可训练的缩放层
        # # 将其作为 nn.Module，以便模型移动到 GPU 时它也一起移动
        # self.resizer = T.Resize(self.target_size, interpolation=T.InterpolationMode.BICUBIC, antialias=True)

        # 2. 加载和配置Swin V2模型 (与您之前的代码相同)
        if swin_v2_type == 'swin_v2_t':
            self.base_model = models.swin_v2_t(weights=models.Swin_V2_T_Weights.DEFAULT)
            self.n_outputs = 768
        elif swin_v2_type == 'swin_v2_s':
            self.base_model = models.swin_v2_s(weights=models.Swin_V2_S_Weights.DEFAULT)
            self.n_outputs = 768
        elif swin_v2_type == 'swin_v2_b':
            self.base_model = models.swin_v2_b(weights=models.Swin_V2_B_Weights.DEFAULT)
            self.n_outputs = 1024
        else:
            raise ValueError(f"不支持的Swin Transformer V2类型: {swin_v2_type}")

        # 适配输入通道数
        self._adapt_input_channels(input_shape[0])

        # 移除原始分类层
        self.base_model.head = nn.Identity()

        # 添加Dropout
        self.dropout = nn.Dropout(dropout)

    def _adapt_input_channels(self, in_channels):
        """修改第一个Patch Embedding层以适应输入通道数"""
        if in_channels == 3:
            return
        original_patch_embed = self.base_model.features[0][0]
        original_weights = original_patch_embed.weight.data.clone()
        new_patch_embed = nn.Conv2d(
            in_channels,
            original_patch_embed.out_channels,
            kernel_size=original_patch_embed.kernel_size,
            stride=original_patch_embed.stride,
            padding=original_patch_embed.padding,
            bias=(original_patch_embed.bias is not None)
        )
        for i in range(in_channels):
            new_patch_embed.weight.data[:, i, :, :] = original_weights[:, i % 3, :, :]
        if new_patch_embed.bias is not None:
            new_patch_embed.bias.data = original_patch_embed.bias.data.clone()
        self.base_model.features[0][0] = new_patch_embed

    def forward(self, x):
        """前向传播"""

        features = self.base_model(x)
        return self.dropout(features)

    def freeze_ln(self):
        """冻结模型中所有的层归一化（Layer Normalization）层"""
        for m in self.base_model.modules():
            if isinstance(m, nn.LayerNorm):
                m.eval()

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.freeze_ln()


class RadarClassifier(nn.Module):
    """雷达干扰分类器"""

    def __init__(self, in_features, out_features=5, hidden_layers=[256, 128]):
        """
        初始化分类器

        :param in_features: 输入特征维度
        :param out_features: 输出类别数
        :param hidden_layers: 隐藏层维度列表
        """
        super().__init__()

        layers = []
        prev_dim = in_features

        # 添加隐藏层
        for dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.ReLU(inplace=True))
            prev_dim = dim

        # 输出层
        layers.append(nn.Linear(prev_dim, out_features))

        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        """前向传播"""
        return self.classifier(x)


class RadarTimmModel(nn.Module):
    """
    通用的雷达特征提取器 (Featurizer)，基于 timm。支持 ResNet, Swin, EfficientNet 等所有 timm 模型。
    """

    def __init__(self,
                 model_name,
                 input_shape,
                 pretrained=True,
                 drop_path_rate=0.0):
        """
        :param model_name: timm 模型名称 (e.g., 'resnet18', 'swin_v2_t_window8_256')
        :param input_shape: (channels, height, width)
        :param pretrained: 是否加载 ImageNet 预训练权重 (强烈建议 True)
        :param drop_path_rate: 随机深度比率 (ResNet通常为0, Swin建议0.1~0.2)
        """
        super().__init__()

        self.input_shape = input_shape

        # --- 检查 Swin 的分辨率限制 ---
        if 'swin' in model_name or 'vit' in model_name:
            if input_shape[1] != 256 or input_shape[2] != 256:
                print(f"[Warning] Model {model_name} usually expects 256x256 input shape, "
                      f"Current shape -{input_shape}。Double check!")

        # --- 创建 Backbone ---
        # num_classes=0: 移除分类头，只保留特征
        # global_pool='avg': 确保输出是 (Batch, Num_Features) 的 1D 向量
        # in_chans: 自动处理非 3 通道输入
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=input_shape[0],
            num_classes=0,
            global_pool='avg',
            drop_path_rate=drop_path_rate
        )

        # 获取输出特征维度 (timm 统一属性)
        self.n_outputs = self.backbone.num_features

    def forward(self, x):
        # 输出特征: (Batch_Size, n_outputs)
        return self.backbone(x)

    def train(self, mode=True):
        """
        重写 train 方法以实现 Domain Generalization 的最佳实践：
        在训练期间冻结所有归一化层 (BN, LN)。
        这有助于防止小 Batch 或不同 Domain 统计数据带来的抖动。
        """
        super().train(mode)
        if mode:
            for m in self.modules():
                # 冻结 BN (ResNet/EfficientNet) 和 LN (Swin/ViT)
                if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                    m.eval()


class RadarClassifierNew(nn.Module):
    def __init__(self, in_features, num_classes, dropout=0.0):
        super().__init__()

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.head(x)