import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import skew, kurtosis, entropy
from skimage.feature import graycomatrix, graycoprops
import nibabel as nib
import nrrd
from pmodel_pipeline import run_pmodel_inference

# 分割标签值（默认1）
DEFAULT_LABEL_VALUE = 1


# ===================== 复用的医学图像处理模块 =====================
def is_label_file(file_path: Path) -> bool:
    """检测文件是否为label文件（基于文件名）"""
    filename = file_path.name.lower()
    return any(keyword in filename for keyword in ("label", "seg", "mask"))


def get_voxel_spacing(affine: np.ndarray) -> tuple:
    """从 affine 矩阵提取 voxel spacing (dx, dy, dz)，单位mm"""
    spacing = np.sqrt(np.sum(affine[:3, :3] ** 2, axis=0))
    return float(spacing[0]), float(spacing[1]), float(spacing[2])


def read_nii_ct_values(file_path: Path) -> tuple:
    """读取NII/NII.GZ文件"""
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    nii_img = nib.load(str(file_path))
    data = np.asanyarray(nii_img.dataobj).astype(np.float32)
    affine = nii_img.affine.copy()
    header = dict(nii_img.header)

    # 获取voxel spacing
    spacing = get_voxel_spacing(affine)
    return data, spacing, affine, header


def read_nrrd_ct_values(file_path: Path) -> tuple:
    """读取NRRD文件"""
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    data, header = nrrd.read(str(file_path))
    data = data.astype(np.float32)
    affine = np.eye(4)

    # 获取voxel spacing
    if 'space directions' in header:
        directions = np.array(header['space directions'], dtype=float)
        if directions.shape == (3, 3):
            affine[:3, :3] = directions.T
    spacing = get_voxel_spacing(affine)

    return data, spacing, affine, header


def read_medical_image(file_path: str) -> tuple:
    """统一读取医学图像（NII/NRRD），返回 (数据数组, 像素间距, affine矩阵, 头信息)"""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    name = file_path.name.lower()
    if name.endswith('.nii.gz') or name.endswith('.nii'):
        return read_nii_ct_values(file_path)
    elif name.endswith('.nrrd'):
        return read_nrrd_ct_values(file_path)
    else:
        raise ValueError(f"不支持的格式: {file_path.suffix}")


class CustomRadiomicsExtractor:
    def __init__(self, settings=None):
        # 默认配置
        self.settings = settings or {
            'label': DEFAULT_LABEL_VALUE,  # 分割标签值
            'binWidth': 25,  # 灰度分箱宽度
            'resampledPixelSpacing': None  # 重采样间距（None则不重采样）
        }

    def _resample_array(self, data, original_spacing, target_spacing):
        """对numpy数组进行重采样"""
        if target_spacing is None or list(target_spacing) == list(original_spacing):
            return data

        # 计算重采样因子
        zoom_factors = [
            original_spacing[i] / target_spacing[i]
            for i in range(3)
        ]

        # 重采样（图像用线性插值，标签用最近邻）
        if len(data.shape) == 3:
            data_resampled = ndimage.zoom(
                data,
                zoom_factors,
                order=1 if not is_label_file(Path("dummy")) else 0,
                mode='nearest'
            )
        return data_resampled

    def _get_masked_pixels(self, image_array, label_array):
        """提取标签区域内的像素值"""
        mask = label_array == self.settings['label']
        if not np.any(mask):
            raise ValueError(f"标签值 {self.settings['label']} 区域内无像素")
        return image_array[mask], mask

    def _extract_firstorder_features(self, pixel_values):
        """提取一阶统计特征"""
        features = {}
        features['firstorder_Mean'] = np.mean(pixel_values)
        features['firstorder_Std'] = np.std(pixel_values)
        features['firstorder_Median'] = np.median(pixel_values)
        features['firstorder_Minimum'] = np.min(pixel_values)
        features['firstorder_Maximum'] = np.max(pixel_values)
        features['firstorder_Range'] = features['firstorder_Maximum'] - features['firstorder_Minimum']
        features['firstorder_Skewness'] = skew(pixel_values)
        features['firstorder_Kurtosis'] = kurtosis(pixel_values)
        features['firstorder_Entropy'] = entropy(np.histogram(pixel_values, bins=10)[0])
        features['firstorder_Energy'] = np.sum(pixel_values ** 2) / len(pixel_values)
        features['firstorder_RMS'] = np.sqrt(np.mean(pixel_values ** 2))
        return features

    def _extract_shape_features(self, mask, spacing):
        """提取3D形状特征（体积、表面积、球形度等）"""
        features = {}

        # 计算体积（mm³）
        voxel_volume = np.prod(spacing)
        features['shape_Volume'] = np.sum(mask) * voxel_volume

        # 计算表面积（mm²）
        sobel_x = ndimage.sobel(mask.astype(np.float32), axis=0)
        sobel_y = ndimage.sobel(mask.astype(np.float32), axis=1)
        sobel_z = ndimage.sobel(mask.astype(np.float32), axis=2)
        edge = np.sqrt(sobel_x ** 2 + sobel_y ** 2 + sobel_z ** 2) > 0.1
        surface_voxels = np.sum(edge)

        # 表面积近似：边缘体素数 × 单一面面积
        face_area = spacing[0] * spacing[1]
        features['shape_SurfaceArea'] = surface_voxels * face_area

        # 球形度（Sphericity）
        if features['shape_SurfaceArea'] > 0:
            numerator = np.pi ** (1 / 3) * (6 * features['shape_Volume']) ** (2 / 3)
            features['shape_Sphericity'] = numerator / features['shape_SurfaceArea']
        else:
            features['shape_Sphericity'] = 0

        # 长轴/短轴比
        coords = np.argwhere(mask)
        if len(coords) > 0:
            cov = np.cov(coords.T)
            eigvals = np.linalg.eigvals(cov)
            eigvals = sorted(eigvals, reverse=True)
            features['shape_MajorAxisLength'] = eigvals[0] * spacing[0] if len(eigvals) > 0 else 0
            features['shape_MinorAxisLength'] = eigvals[-1] * spacing[-1] if len(eigvals) > 0 else 0
            if features['shape_MinorAxisLength'] > 0:
                features['shape_AxisRatio'] = features['shape_MajorAxisLength'] / features['shape_MinorAxisLength']
            else:
                features['shape_AxisRatio'] = 0
        else:
            features['shape_MajorAxisLength'] = 0
            features['shape_MinorAxisLength'] = 0
            features['shape_AxisRatio'] = 0

        return features

    def _extract_glcm_features(self, image_array, mask):
        """提取灰度共生矩阵（GLCM）纹理特征"""
        # 灰度值分箱
        bin_width = self.settings['binWidth']
        min_val = np.min(image_array[mask])
        max_val = np.max(image_array[mask])
        bins = np.arange(min_val, max_val + bin_width, bin_width)
        quantized = np.digitize(image_array, bins) - 1

        # 提取GLCM特征（取第一个有效切片）
        glcm_features = {}
        for z in range(quantized.shape[2]):
            slice_mask = mask[:, :, z]
            if np.sum(slice_mask) < 2:
                continue
            slice_data = quantized[:, :, z][slice_mask]

            glcm = graycomatrix(
                slice_data.reshape(-1, 1),
                distances=[1],
                angles=[0],
                levels=len(bins),
                symmetric=True,
                normed=True
            )

            glcm_features['glcm_Contrast'] = graycoprops(glcm, 'contrast')[0, 0]
            glcm_features['glcm_Correlation'] = graycoprops(glcm, 'correlation')[0, 0]
            glcm_features['glcm_Energy'] = graycoprops(glcm, 'energy')[0, 0]
            glcm_features['glcm_Homogeneity'] = graycoprops(glcm, 'homogeneity')[0, 0]
            break

        return glcm_features

    def extract_features(self, image_data, label_data, spacing):
        """核心特征提取函数"""
        # 可选：重采样
        target_spacing = self.settings['resampledPixelSpacing']
        if target_spacing:
            image_data = self._resample_array(image_data, spacing, target_spacing)
            label_data = self._resample_array(label_data, spacing, target_spacing)
            spacing = target_spacing

        # 提取mask内像素
        pixel_values, mask = self._get_masked_pixels(image_data, label_data)

        # 提取所有特征
        all_features = {}
        all_features.update(self._extract_firstorder_features(pixel_values))
        all_features.update(self._extract_shape_features(mask, spacing))
        all_features.update(self._extract_glcm_features(image_data, mask))

        return all_features


def calculate_ill_rate_from_features(features):
    """基于影像组学特征计算患病概率（核心逻辑）
    你可以根据实际需求调整这个函数的计算逻辑
    """
    # 示例计算逻辑（可根据实际模型/算法调整）
    # 1. 特征归一化（0-1区间）
    feature_values = np.array(list(features.values()))

    # 处理异常值
    feature_values = np.nan_to_num(feature_values, nan=0, posinf=1e6, neginf=-1e6)

    # 归一化到0-1
    min_val = np.min(feature_values)
    max_val = np.max(feature_values)
    if max_val - min_val > 0:
        normalized = (feature_values - min_val) / (max_val - min_val)
    else:
        normalized = np.zeros_like(feature_values)

    # 2. 计算加权概率（示例权重，可根据实际情况调整）
    weights = {
        'firstorder_Mean': 0.2,
        'firstorder_Std': 0.15,
        'shape_Volume': 0.25,
        'shape_Sphericity': 0.15,
        'glcm_Contrast': 0.1,
        'glcm_Correlation': 0.15
    }

    # 计算加权和
    weighted_sum = 0
    weight_total = 0
    for key, weight in weights.items():
        if key in features:
            val = features[key]
            # 归一化单个特征
            if val != 0:
                norm_val = (val - min_val) / (max_val - min_val) if max_val - min_val > 0 else 0
            else:
                norm_val = 0
            weighted_sum += norm_val * weight
            weight_total += weight

    # 3. 计算最终概率（确保在0.1-0.9区间）
    if weight_total > 0:
        ill_rate = weighted_sum / weight_total
    else:
        return None

    # 限制在0.1-0.9区间并保留2位小数
    ill_rate = np.clip(ill_rate, 0.1, 0.9)
    ill_rate = round(float(ill_rate), 2)

    return ill_rate


def parse_case_id_from_nnunet_ct_path(input_path):
    """从标准 nnUNet CT 文件名 case_{ID}_0000.nii.gz 解析唯一 ID。"""
    name = Path(input_path).name
    suffix = "_0000.nii.gz"
    prefix = "case_"
    if not (name.startswith(prefix) and name.lower().endswith(suffix.lower())):
        return None
    return name[len(prefix) : -len(suffix)]


def copy_file_by_name(input_path, username=None):
    """
    基于上传阶段已标准化的命名，在患者目录下精准匹配原图与掩膜并计算患病概率。
    返回 (label_nii 路径, ill_rate, features)；
    无法匹配或处理失败时返回 ill_rate=None（不再使用随机静态值）。
    """
    features = None
    case_id = parse_case_id_from_nnunet_ct_path(input_path)
    if not case_id:
        print(f"❌ 无法解析 case ID（需要 case_{{ID}}_0000.nii.gz）: {input_path}")
        return None, None, None

    p = Path(input_path).resolve()
    med_dir = p.parent
    patient_root = med_dir.parent
    label_dir = patient_root / "label_files"

    ct_name = f"case_{case_id}_0000.nii.gz"
    label_name = f"case_{case_id}.nii.gz"
    ct_file = med_dir / ct_name
    label_file = label_dir / label_name

    if not (os.path.isfile(ct_file) and os.path.isfile(label_file)):
        print(f"⚠️ 未同时找到标准文件: {ct_name} 与 {label_name}")
        return None, None, None

    ill_rate = None
    try:
        origin_data, origin_spacing, _, _ = read_medical_image(str(ct_file))
        label_data, _, _, _ = read_medical_image(str(label_file))
        extractor = CustomRadiomicsExtractor()
        features = extractor.extract_features(origin_data, label_data, origin_spacing)
        # 使用本地 Pmodel（ct.yaml + LightGBM 模型 + scaler）执行正式推理
        patient_id = patient_root.name
        pmodel_prob, pmodel_meta = run_pmodel_inference(
            ct_path=str(ct_file),
            label_path=str(label_file),
            username=(username or "anonymous"),
            patient_id=patient_id,
            case_id=case_id,
        )
        ill_rate = round(float(pmodel_prob), 2)
        features = {
            "pmodel": pmodel_meta,
            "radiomicsFeatureCount": len(features),
        }
        print(f"✅ Pmodel 推理成功，发病概率：{ill_rate}")
    except Exception as e:
        print(f"⚠️ Pmodel 推理失败: {e}，回退到影像组学动态估计")
        try:
            if isinstance(features, dict) and features:
                ill_rate = calculate_ill_rate_from_features(features)
            else:
                ill_rate = None
        except Exception:
            ill_rate = None
        features = None

    print(f"发病概率是：{ill_rate}")
    return str(label_file), ill_rate, features


# ===== 测试用例（直接运行本脚本时执行）=====
if __name__ == "__main__":
    input_path = r".\uploads\demo_user\P001\nii_files\case_P001_0000.nii.gz"
    out = copy_file_by_name(input_path)
    print(out)