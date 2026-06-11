import os
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor
import numpy as np
from tqdm import tqdm
import yaml

# 设置文件路径
config_file = r".\ct.yaml"
OriginPath = os.getenv("PYR_ORIGIN_PATH", r".\imagesTr")
LabelPath = os.getenv("PYR_LABEL_PATH", r".\train_nnunet_labels")
csv_file_path = os.getenv("PYR_CSV_PATH", r".\nsmu_fea_nnunet.csv")

# 1. 修正加载配置文件的编码和方法错误
try:
    # 关键修正 1：使用 utf-8 编码加载 YAML 文件内容，解决 'gbk' 错误
    with open(config_file, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    settings = config.get('settings', {})
    image_types = config.get('imageType', {})
    feature_classes = config.get('featureClass', {})
    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.settings.update(settings)

    # 启用图像类型
    for image_type in image_types:
        # 提取 imageType 中定义的参数 (如 LoG 的 sigma)
        params = image_types.get(image_type, {})
        # enableImageTypeByName 会应用 customArgs
        extractor.enableImageTypeByName(image_type, customArgs=params)

    # 启用特征类别
    for feature_class, features in feature_classes.items():
        if features is None or isinstance(features, dict):
            # 关键修正 3：使用 enableFeatureClassByName 启用整个类别下的所有特征
            # 解决了 "enableAllFeatures() takes 1 positional argument but 2 were given" 的错误
            extractor.enableFeatureClassByName(feature_class)
        elif isinstance(features, list):
            # 如果指定了列表，则启用列表中的特定特征
            extractor.enableFeaturesByName({feature_class: features})

    print(f"✅ 成功加载 pyradiomics 配置: {config_file}")

except Exception as e:
    # 打印错误，并包含关键信息方便定位
    print(f"❌ 错误: 无法初始化特征提取器或加载配置文件. 错误: {e}")
    exit()


# 处理路径函数
def get_nii_files(path):
    return [os.path.join(root, file) for root, _, files in os.walk(path) for file in files if file.endswith('.nii.gz')]


# 提取case ID的函数 - 针对 case_xxx_0000.nii.gz 格式
def extract_case_id(filename):
    base_name = os.path.basename(filename)
    name_without_ext = base_name.replace('.nii.gz', '')

    if name_without_ext.endswith('.nii'):
        name_without_ext = name_without_ext[:-4]

    parts = name_without_ext.split('_')
    if len(parts) >= 3 and parts[0] == 'case' and parts[2] == '0000':
        return parts[1]
    return name_without_ext


origin_files = get_nii_files(OriginPath)
label_files = get_nii_files(LabelPath)
assert len(origin_files) == len(label_files), "原始图像和标签图像的数量不匹配"

# 在开始处理前，删除旧的 CSV 文件
if os.path.exists(csv_file_path):
    os.remove(csv_file_path)

# 处理每个图像和标签对
for origin_path, label_path in tqdm(zip(origin_files, label_files), total=len(origin_files), desc="Processing images"):
    case_id = extract_case_id(origin_path)
    try:
        origin_nii = sitk.ReadImage(origin_path)
        label_nii = sitk.ReadImage(label_path)

        feature = extractor.execute(origin_nii, label_nii)

        result = pd.DataFrame([feature])
        result.insert(0, 'Name', case_id)

        # 确保只有第一次写入时包含 header
        file_exists = os.path.exists(csv_file_path)
        result.to_csv(csv_file_path, mode='a', index=False, header=not file_exists)

    except Exception as e:
        print(f"\n❌ 提取错误: {case_id} ({origin_path} | {label_path}). 错误信息: {e}")
        print(
            "💡 提示: 检查掩膜文件中肿瘤的标签值是否为 pyradiomics 默认的 1. 如果不是，请在 ct.yaml 的 settings 中设置 label: <您的标签值>。")
        continue  # 跳过当前文件，继续处理下一个

print("\n特征提取完成，结果已追加到 CSV 文件。")