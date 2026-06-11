import numpy as np
import nibabel as nib
import nrrd
from pathlib import Path
import os
import time
import traceback
from typing import Dict, List, Union, Tuple
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from scipy.ndimage import zoom

# --------------------------
# 全局配置
# --------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing as mp

CPU_CORES = max(1, mp.cpu_count() - 2)
print(f"使用 {CPU_CORES} 个CPU核心进行并行处理")

# 维度映射：0=X(Sagittal), 1=Y(Coronal), 2=Z(Axial)
DIMENSION_MAPPING = {
    0: {"name": "X", "medical_name": "Sagittal", "description": "矢状位（X轴切片）"},
    1: {"name": "Y", "medical_name": "Coronal", "description": "冠状位（Y轴切片）"},
    2: {"name": "Z", "medical_name": "Axial", "description": "轴位（Z轴切片）"}
}

# Label颜色映射（最多7种颜色）
LABEL_COLORS = {
    0: (0, 0, 0, 0),  # 背景 - 透明
    1: (255, 0, 0, 255),  # 标签1 - 红色
    2: (0, 255, 0, 255),  # 标签2 - 绿色
    3: (0, 0, 255, 255),  # 标签3 - 蓝色
    4: (255, 255, 0, 255),  # 标签4 - 黄色
    5: (255, 0, 255, 255),  # 标签5 - 品红色
    6: (0, 255, 255, 255),  # 标签6 - 青色
    7: (128, 0, 128, 255)  # 标签7 - 紫色
}

# 用于检测是否为label文件的关键词
LABEL_KEYWORDS = ['label', 'seg', 'mask', 'gt', 'groundtruth', 'segmentation']


def is_label_file(file_path: Path) -> bool:
    """检测文件是否为label文件（基于文件名）"""
    filename = file_path.name.lower()
    return any(keyword in filename for keyword in LABEL_KEYWORDS)


def get_unique_labels(label_data: np.ndarray) -> List[int]:
    """获取label中所有唯一的标签值"""
    unique_labels = np.unique(label_data)
    return [int(label) for label in unique_labels if label in LABEL_COLORS]


def label_to_colormap(label_slice: np.ndarray) -> np.ndarray:
    """将label切片转换为彩色图像（RGBA）"""
    height, width = label_slice.shape
    colormap = np.zeros((height, width, 4), dtype=np.uint8)

    unique_labels = np.unique(label_slice)

    for label in unique_labels:
        if label in LABEL_COLORS:
            mask = label_slice == label
            colormap[mask] = LABEL_COLORS[label]

    return colormap


def get_voxel_spacing(affine: np.ndarray) -> Tuple[float, float, float]:
    """从 affine 矩阵提取 voxel spacing (dx, dy, dz)，单位通常是 mm"""
    spacing = np.sqrt(np.sum(affine[:3, :3] ** 2, axis=0))
    return float(spacing[0]), float(spacing[1]), float(spacing[2])


def read_nii_ct_values(file_path: Path) -> Tuple[np.ndarray, np.ndarray, dict]:
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    nii_img = nib.load(str(file_path))
    data = np.asanyarray(nii_img.dataobj).astype(np.float32)
    affine = nii_img.affine.copy()
    header = dict(nii_img.header)

    print(f"NII数据形状 (X,Y,Z): {data.shape}")
    print(f"数据类型: {data.dtype}")
    if is_label_file(file_path):
        unique_labels = get_unique_labels(data)
        print(f"Label值: {unique_labels}")
    else:
        print(f"数据范围: [{np.min(data):.2f}, {np.max(data):.2f}]")
    return data, affine, header


def read_nrrd_ct_values(file_path: Path) -> Tuple[np.ndarray, np.ndarray, dict]:
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    data, header = nrrd.read(str(file_path))
    data = data.astype(np.float32)
    affine = np.eye(4)
    if 'space directions' in header:
        directions = np.array(header['space directions'], dtype=float)
        if directions.shape == (3, 3):
            affine[:3, :3] = directions.T

    print(f"NRRD数据形状 (X,Y,Z): {data.shape}")
    print(f"数据类型: {data.dtype}")
    if is_label_file(file_path):
        unique_labels = get_unique_labels(data)
        print(f"Label值: {unique_labels}")
    else:
        print(f"数据范围: [{np.min(data):.2f}, {np.max(data):.2f}]")
    return data, affine, header


def read_medical_image(file_path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray, dict]:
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


def normalize_to_uint8(data: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    data_clipped = np.clip(data, vmin, vmax)
    data_norm = (data_clipped - vmin) / (vmax - vmin + 1e-8)
    return (data_norm * 255).astype(np.uint8)


def save_single_slice_pil(args: tuple, shared_ct_data: np.ndarray,
                          global_vmin: float, global_vmax: float,
                          global_spacing: Tuple[float, float, float],
                          is_label: bool = False):
    """保存单个切片（CT或Label）"""
    try:
        frame, save_dir, dims, dimension_idx = args
        dx, dy, dz = global_spacing
        dim_info = DIMENSION_MAPPING[dimension_idx]
        dim_name = dim_info["name"]
        medical_name = dim_info["medical_name"]

        slice_idx = min(frame, dims[dimension_idx] - 1)

        if dimension_idx == 0:
            # Sagittal: (Y, Z) → 转置为 (Z, Y)
            slice_data = shared_ct_data[slice_idx, :, :]
            if dz > 1e-6 and dy > 1e-6:
                zoom_factor = (1.0, dz / dy)
                slice_data = zoom(slice_data, zoom_factor, order=1, mode='nearest')
            slice_data = slice_data.transpose()

        elif dimension_idx == 1:
            # Coronal: (X, Z) → 转置为 (Z, X)
            slice_data = shared_ct_data[:, slice_idx, :]
            if dz > 1e-6 and dx > 1e-6:
                zoom_factor = (1.0, dz / dx)
                slice_data = zoom(slice_data, zoom_factor, order=1, mode='nearest')
            slice_data = slice_data.transpose()

        else:
            # Axial: (X, Y) → 转置为 (Y, X)
            slice_data = shared_ct_data[:, :, slice_idx].transpose()

        dimension_subdir = Path(save_dir) / medical_name
        dimension_subdir.mkdir(parents=True, exist_ok=True)

        if is_label:
            # 处理label：转换为彩色RGBA图像
            img_array = label_to_colormap(slice_data)
            img = Image.fromarray(img_array, mode='RGBA')
            img_filename = f"label_{dim_name.lower()}_slice_{slice_idx:04d}.png"
        else:
            # 处理CT：转换为灰度图像
            img_array = normalize_to_uint8(slice_data, global_vmin, global_vmax)
            img = Image.fromarray(img_array, mode='L')
            img_filename = f"ct_{dim_name.lower()}_slice_{slice_idx:04d}.png"

        img_path = dimension_subdir / img_filename
        img.save(img_path, optimize=True, compress_level=1)

        return {
            "status": "success",
            "path": str(img_path),
            "dimension": dim_name,
            "medical_dimension": medical_name,
            "frame": frame,
            "slice_idx": slice_idx,
            "total_slices": dims[dimension_idx],
            "is_label": is_label
        }
    except Exception as e:
        dim_info = DIMENSION_MAPPING.get(dimension_idx, {"name": "unknown", "medical_name": "unknown"})
        return {
            "status": "failed",
            "dimension": dim_info["name"],
            "medical_dimension": dim_info["medical_name"],
            "frame": frame,
            "error": str(e),
            "traceback": traceback.format_exc(),
            "is_label": is_label
        }


def save_ct_slices_xyz_parallel(ct_data: np.ndarray, save_base_dir: str,
                                nii_file_name: str, affine: np.ndarray,
                                dpi: int = 150, is_label: bool = False):
    """保存XYZ三个维度的切片"""
    nii_image_dir = Path(save_base_dir) / nii_file_name
    nii_image_dir.mkdir(parents=True, exist_ok=True)

    dims = ct_data.shape
    data_type = "Label" if is_label else "CT"
    print(f"开始生成{data_type}的XYZ三个维度切片，数据维度: X={dims[0]}, Y={dims[1]}, Z={dims[2]}")

    global_spacing = get_voxel_spacing(affine)
    dx, dy, dz = global_spacing
    print(f"体素间距 (mm): X={dx:.3f}, Y={dy:.3f}, Z={dz:.3f}")

    if is_label:
        # 对于label，使用全局的0-1范围
        global_vmin = 0
        global_vmax = 1
        unique_labels = get_unique_labels(ct_data)
        print(f"检测到的标签值: {unique_labels}")
    else:
        # 对于CT，使用百分位数计算窗宽窗位
        global_vmin = np.percentile(ct_data, 1)
        global_vmax = np.percentile(ct_data, 99)
        print(f"全局窗宽窗位: [{global_vmin:.2f}, {global_vmax:.2f}]")

    tasks = []
    for dimension_idx in [0, 1, 2]:
        for frame in range(dims[dimension_idx]):
            tasks.append((frame, str(nii_image_dir), dims, dimension_idx))

    start_time = time.time()
    results = []

    max_workers = min(CPU_CORES, len(tasks))
    print(f"使用 {max_workers} 个线程并行处理 {len(tasks)} 个切片任务")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(save_single_slice_pil, task, ct_data,
                            global_vmin, global_vmax, global_spacing, is_label)
            for task in tasks
        ]

        total_tasks = len(tasks)
        for i, future in enumerate(futures):
            try:
                result = future.result(timeout=300)
                results.append(result)
                if (i + 1) % 50 == 0:
                    print(f"\r已完成: {i + 1}/{total_tasks}", end="", flush=True)
            except Exception as e:
                task = tasks[i]
                dimension_idx = task[3]
                dim_info = DIMENSION_MAPPING.get(dimension_idx, {"name": "unknown"})
                results.append({
                    "status": "failed",
                    "dimension": dim_info["name"],
                    "medical_dimension": dim_info.get("medical_name", "unknown"),
                    "frame": task[0],
                    "error": f"任务超时/异常: {str(e)}",
                    "is_label": is_label
                })

    print(f"\n切片生成完成！总耗时: {time.time() - start_time:.2f}秒")

    image_info = {
        "nii_file_name": nii_file_name,
        "save_dir": str(nii_image_dir),
        "dimensions": {
            "X": {"name": "X轴", "medical_name": "Sagittal", "slices": [], "total": dims[0]},
            "Y": {"name": "Y轴", "medical_name": "Coronal", "slices": [], "total": dims[1]},
            "Z": {"name": "Z轴", "medical_name": "Axial", "slices": [], "total": dims[2]}
        },
        "failed": [],
        "success_count": 0,
        "fail_count": 0,
        "total_tasks": len(tasks),
        "execution_time": time.time() - start_time,
        "voxel_spacing_mm": global_spacing,
        "is_label": is_label
    }

    if is_label:
        unique_labels = get_unique_labels(ct_data)
        image_info["label_info"] = {
            "unique_labels": unique_labels,
            "label_count": len(unique_labels)
        }

    for res in results:
        if res["status"] == "success":
            image_info["success_count"] += 1
            dim = res["dimension"]
            image_info["dimensions"][dim]["slices"].append({
                "path": res["path"],
                "slice_idx": res["slice_idx"],
                "frame": res["frame"],
                "is_label": res.get("is_label", False)
            })
        else:
            image_info["fail_count"] += 1
            image_info["failed"].append({
                "dimension": res["dimension"],
                "medical_dimension": res["medical_dimension"],
                "frame": res["frame"],
                "error": res["error"],
                "is_label": res.get("is_label", False)
            })

    for dim in ["X", "Y", "Z"]:
        image_info["dimensions"][dim]["slices"].sort(key=lambda x: x["slice_idx"])

    data_type = "Label" if is_label else "CT"
    print(f"{data_type}最终统计：成功{image_info['success_count']}个，失败{image_info['fail_count']}个")
    print(f"X轴(Sagittal)切片: {len(image_info['dimensions']['X']['slices'])}/{dims[0]}")
    print(f"Y轴(Coronal)切片: {len(image_info['dimensions']['Y']['slices'])}/{dims[1]}")
    print(f"Z轴(Axial)切片: {len(image_info['dimensions']['Z']['slices'])}/{dims[2]}")

    if is_label and 'label_info' in image_info:
        print(f"标签信息: {image_info['label_info']}")

    return image_info


# --------------------------
# 对外接口
# --------------------------
def generate_medical_images(med_file_path: str, patient_id: str, user_upload_root: Path, dpi: int = 100):
    """
    【修复版】Flask 调用入口：生成医学图像（CT或Label）
    强制使用账号隔离目录，不再自己拼接路径
    """
    try:
        file_path_obj = Path(med_file_path)
        is_label = is_label_file(file_path_obj)

        ct_data, affine, _ = read_medical_image(med_file_path)
        nii_file_name = file_path_obj.stem
        if nii_file_name.endswith('.nii'):
            nii_file_name = Path(nii_file_name).stem

        # ==============================================
        # 【核心修复】直接使用 Flask 传入的用户根目录，不再自己构建
        # ==============================================
        save_base_dir = user_upload_root / patient_id / 'images'

        image_info = save_ct_slices_xyz_parallel(
            ct_data,
            str(save_base_dir),
            nii_file_name,
            affine,
            dpi,
            is_label
        )
        return image_info
    except Exception as e:
        print(f"生成医学影像图片失败: {e}\n{traceback.format_exc()}")
        return None


def process_single_nii_file(file_path: str, return_image_dir: Union[str, Path, None] = None, dpi: int = 150):
    """处理单个 NIfTI/NRRD 文件（CT或Label）"""
    try:
        file_path_obj = Path(file_path)
        is_label = is_label_file(file_path_obj)

        ct_data, affine, _ = read_medical_image(file_path)

        if return_image_dir is None:
            return_image_dir = file_path_obj.parent.parent.parent / "return_image"
        return_image_dir = Path(return_image_dir)
        return_image_dir.mkdir(parents=True, exist_ok=True)

        patient_name = file_path_obj.parent.parent.name
        nii_file_name = file_path_obj.stem
        if file_path_obj.suffix == '.gz' and nii_file_name.endswith('.nii'):
            nii_file_name = nii_file_name[:-4]

        patient_image_dir = return_image_dir / f"{patient_name}_image"
        image_info = save_ct_slices_xyz_parallel(ct_data, str(patient_image_dir),
                                                 nii_file_name, affine, dpi, is_label)

        image_info.update({
            "patient_name": patient_name,
            "original_file": str(file_path),
            "is_label": is_label
        })

        data_type = "Label" if is_label else "CT"
        print(f"\n{nii_file_name} {data_type} XYZ三个维度图片已保存完成！")
        print(f"保存根目录: {patient_image_dir}")
        print(f"文件专属目录: {image_info['save_dir']}")
        return image_info
    except Exception as e:
        print(f"处理文件失败: {e}\n{traceback.format_exc()}")
        raise


def batch_process_patient_nii_files(patient_nii_dir: str, return_image_dir: Union[str, Path, None] = None,
                                    dpi: int = 150):
    """批量处理患者目录下的所有 NIfTI/NRRD 文件（CT和Label）"""
    patient_nii_dir = Path(patient_nii_dir)
    if not patient_nii_dir.is_dir():
        raise ValueError(f"目录不存在: {patient_nii_dir}")

    supported_files = []
    for ext in ['.nii', '.nii.gz', '.nrrd']:
        supported_files.extend(list(patient_nii_dir.glob(f"*{ext}")))

    if not supported_files:
        raise ValueError(f"在 {patient_nii_dir} 中未找到支持的文件")

    print(f"找到 {len(supported_files)} 个待处理文件:")
    for f in supported_files:
        file_type = "Label" if is_label_file(f) else "CT"
        print(f"  - {f.name} ({file_type})")

    batch_result = {
        "patient_name": patient_nii_dir.parent.name,
        "nii_dir": str(patient_nii_dir),
        "total_files": len(supported_files),
        "files": [],
        "failed_files": []
    }

    for file_path in supported_files:
        try:
            file_info = process_single_nii_file(str(file_path), return_image_dir, dpi)
            batch_result["files"].append(file_info)
        except Exception as e:
            print(f"处理文件 {file_path.name} 失败: {e}")
            batch_result["failed_files"].append({
                "file": str(file_path),
                "error": str(e),
                "traceback": traceback.format_exc()
            })

    return batch_result


# 兼容旧接口
process_medical_image_fast = process_single_nii_file
process_medical_image = process_single_nii_file

# --------------------------
# 测试代码
# --------------------------
if __name__ == "__main__":
    start_total = time.time()

    # 测试CT文件
    test_file_ct = r"G:\深度学习训练数据\解压后数据\BTCV 数据集（多器官分割）\abdomen\imagesTr\img0001.nii"

    # 测试Label文件（假设存在）
    test_file_label = r"G:\深度学习训练数据\解压后数据\BTCV 数据集（多器官分割）\abdomen\labelsTr\label0001.nii"

    # 测试CT文件
    if Path(test_file_ct).exists():
        print("处理CT文件...")
        single_result = process_single_nii_file(test_file_ct, dpi=100)
        print(f"\nCT文件处理总耗时: {time.time() - start_total:.2f}秒")
        for dim in ["X", "Y", "Z"]:
            print(f"\n{dim}轴切片示例（前3张）:")
            for img in single_result["dimensions"][dim]["slices"][:3]:
                print(f"  - {img['path']}")
    else:
        print(f"CT测试文件不存在: {test_file_ct}")

    # 测试Label文件
    if Path(test_file_label).exists():
        print("\n" + "=" * 50)
        print("处理Label文件...")
        label_start = time.time()
        label_result = process_single_nii_file(test_file_label, dpi=100)
        print(f"\nLabel文件处理总耗时: {time.time() - label_start:.2f}秒")
        print(f"是否为Label: {label_result.get('is_label', False)}")
        if 'label_info' in label_result:
            print(f"标签信息: {label_result['label_info']}")
    else:
        print(f"\nLabel测试文件不存在: {test_file_label}")