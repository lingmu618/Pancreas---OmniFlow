from flask import Flask, request, render_template, jsonify, send_from_directory, send_file
import os
import json
import re
from datetime import datetime
from werkzeug.utils import secure_filename
from pathlib import Path
import traceback
from functools import wraps
import matplotlib.pyplot as plt
import socket
from dotenv import load_dotenv
from PIL import Image
import io
import numpy as np

# 导入同目录下的模块
import ct_saver

# 导入大语言模型核心
from llm.llm_client import LLMClient

# agent 核心配置
load_dotenv("API.env")

# ======================== 初始化 LLM 客户端 ========================
llm = None
try:
    llm = LLMClient()
except ValueError as e:
    print(f"LLM 客户端初始化失败: {e}")
    # 可以选择让应用继续运行（但 LLM 功能不可用）

# ======================== 配置优化 ========================
BASE_DIR = Path(__file__).resolve().parent
ALLOWED_EXTENSIONS = {'nii', 'nii.gz', 'nrrd'}
BASE_UPLOAD_FOLDER = BASE_DIR / 'uploads'
DATA_FILE = BASE_DIR / 'patients.json'
REPORT_CACHE_FILE = BASE_DIR / 'report_cache.json'  # 新增：报告缓存文件
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB

CT_SAVER_DPI = int(os.getenv('CT_SAVER_DPI', 100))
CT_SAVER_CPU_CORES = max(1, os.cpu_count() - 2)
ct_saver.CPU_CORES = CT_SAVER_CPU_CORES

# ======================== 应用初始化 ========================
# 关键修复：正确配置静态文件目录和模板目录
app = Flask(__name__,
            static_folder='static',  # 静态文件根目录（对应项目下的static文件夹）
            static_url_path='/static',  # 访问静态文件的URL前缀（和HTML中的路径匹配）
            template_folder='templates')  # HTML模板目录（对应项目下的templates文件夹）

app.config['BASE_UPLOAD_FOLDER'] = str(BASE_UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# 确保目录和缓存文件存在
BASE_UPLOAD_FOLDER.mkdir(exist_ok=True)
if not DATA_FILE.exists():
    with open(DATA_FILE, 'w', encoding='utf-8') as f:
        json.dump([], f, ensure_ascii=False, indent=2)
if not REPORT_CACHE_FILE.exists():  # 新增：初始化报告缓存文件
    with open(REPORT_CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump({}, f, ensure_ascii=False, indent=2)

# 解决matplotlib中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
# 强制matplotlib使用非交互式后端，避免线程问题
plt.switch_backend('Agg')


# ======================== 装饰器 ========================
def error_handler(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            app.logger.error(f"Error in {func.__name__}: {str(e)}\n{traceback.format_exc()}")
            return jsonify({
                "success": False,
                "message": f"服务器错误: {str(e)}",
                "error_type": type(e).__name__
            }), 500

    return wrapper


# ======================== 辅助函数（核心修复/优化） ========================
def create_patient_directories(patient_id):
    """创建患者目录结构，固定返回root/med/images，新增label_files目录"""
    patient_root = BASE_UPLOAD_FOLDER / patient_id
    med_dir = patient_root / 'nii_files'
    image_dir = patient_root / 'images'
    label_dir = patient_root / 'label_files'  # 新增：label文件存储目录

    patient_root.mkdir(parents=True, exist_ok=True)
    med_dir.mkdir(exist_ok=True)
    image_dir.mkdir(exist_ok=True)
    label_dir.mkdir(exist_ok=True)  # 确保label目录存在

    return {'root': patient_root, 'med': med_dir, 'images': image_dir, 'label': label_dir}


def allowed_file(filename):
    """校验文件类型，支持nii/nii.gz/nrrd"""
    if not filename:
        return False
    if filename.lower().endswith('.nii.gz'):
        return True
    parts = filename.rsplit('.', 1)
    return len(parts) == 2 and parts[1].lower() in ALLOWED_EXTENSIONS


def get_patient_by_id(patient_id):
    """根据ID获取患者信息，兜底空值"""
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            patients = json.load(f)
        return next((p for p in patients if p['patientId'] == patient_id), None)
    except Exception as e:
        app.logger.error(f"获取患者信息失败: {e}")
        return None

def convert_paths_to_relative(ct_saver_result, patient_root):
    """
    将ct_saver返回的绝对路径转为极简相对路径（只保留维度+文件名）
    例如：images/1_1743620/Axial/ct_z_slice_0000.png → Axial/ct_z_slice_0000.png
    """
    if not ct_saver_result or not patient_root:
        return ct_saver_result

    result = ct_saver_result.copy()
    patient_root = Path(patient_root).absolute()

    # 提取路径的极简格式：维度目录/文件名
    def simplify_path(full_path):
        if not full_path or not Path(full_path).is_absolute():
            return full_path
        try:
            rel_path = Path(full_path).relative_to(patient_root)
            # 拆分路径：images/别名/维度/文件名 → 取最后两级（维度/文件名）
            parts = list(rel_path.parts)
            if len(parts) >= 2:
                return "/".join(parts[-2:])  # 核心优化：只保留最后两级
            return str(rel_path)
        except ValueError:
            return full_path

    # 转换X/Y/Z维度的切片路径
    for dim in ['X', 'Y', 'Z']:
        dim_data = result.get('dimensions', {}).get(dim, {})
        slices = dim_data.get('slices', [])
        for i, slice_info in enumerate(slices):
            slice_info['path'] = simplify_path(slice_info.get('path'))

    # 转换失败切片的路径
    failed_slices = result.get('failed', [])
    for i, failed_info in enumerate(failed_slices):
        failed_info['path'] = simplify_path(failed_info.get('path'))
    return result


def update_patient_status(patient_id,
                          status,
                          file_path=None,
                          ct_saver_result=None,
                          add_mode=False,
                          label_path=None,
                          label_ct_saver_result=None,
                          label_alias=None,
                          nii_alias_override=None,
                          ill_rate=None):
    """更新患者状态，支持CT/Label分开存储，保留ill_rate"""
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            patients = json.load(f)

        patient_found = False
        file_path_str = str(file_path) if file_path else None
        nii_alias = nii_alias_override

        # 自动推导别名（仅当未指定override时）
        if nii_alias is None and ct_saver_result and file_path_str:
            nii_basename = Path(file_path_str).stem
            nii_alias = Path(nii_basename).stem if nii_basename.endswith('.nii') else nii_basename

        image_paths_dict = {}
        failed_slices = []
        success_count = 0

        # 处理CT_SAVER结果，转换为相对路径并提取切片信息
        if ct_saver_result and file_path_str:
            patient_root = BASE_UPLOAD_FOLDER / patient_id
            ct_saver_result = convert_paths_to_relative(ct_saver_result, patient_root)
            # 提取各维度路径（兼容X/Y/Z和Axial/Coronal/Sagittal）
            for dim in ['X', 'Y', 'Z']:
                dim_data = ct_saver_result.get('dimensions', {}).get(dim, {})
                dim_paths = [s['path'] for s in dim_data.get('slices', [])]
                image_paths_dict[dim] = dim_paths
                # 映射医学维度名（X->Sagittal, Y->Coronal, Z->Axial）
                med_dim_map = {'X': 'Sagittal', 'Y': 'Coronal', 'Z': 'Axial'}
                if dim in med_dim_map:
                    image_paths_dict[med_dim_map[dim]] = dim_paths
            # 提取统计信息
            failed_slices = ct_saver_result.get('failed', [])
            success_count = ct_saver_result.get('success_count', 0)

        # 遍历患者列表更新信息
        for patient in patients:
            if patient['patientId'] == patient_id:
                patient_found = True
                patient['status'] = status
                patient['lastModified'] = datetime.now().isoformat()

                # 初始化必要的键
                if 'labelPaths' not in patient:
                    patient['labelPaths'] = {}
                if 'illRates' not in patient:
                    patient['illRates'] = {}
                if 'imagePathsDict' not in patient:
                    patient['imagePathsDict'] = {}
                if 'filePaths' not in patient:
                    patient['filePaths'] = []

                # 存储Label路径
                if label_path and nii_alias:
                    patient['labelPaths'][nii_alias] = str(label_path)
                # 存储重症率
                if ill_rate is not None and nii_alias:
                    patient['illRates'][nii_alias] = ill_rate
                # 存储文件路径
                if file_path_str and (not add_mode or file_path_str not in patient['filePaths']):
                    if add_mode:
                        patient['filePaths'].append(file_path_str)
                    else:
                        patient['filePaths'] = [file_path_str]

                # 存储切片路径字典（CT/Label各自独立条目）
                if ct_saver_result and nii_alias:
                    if add_mode and nii_alias in patient['imagePathsDict']:
                        existing = patient['imagePathsDict'][nii_alias]
                        for dim, paths in image_paths_dict.items():
                            if dim in existing:
                                existing[dim] = list(set(existing[dim] + paths))
                            else:
                                existing[dim] = paths
                        existing['failed'] = failed_slices
                        existing['success_count'] = success_count
                        existing['total_tasks'] = ct_saver_result.get('total_tasks', 0)
                    else:
                        patient['imagePathsDict'][nii_alias] = {
                            **image_paths_dict,
                            'failed': failed_slices,
                            'success_count': success_count,
                            'total_tasks': ct_saver_result.get('total_tasks', 0)
                        }
                break

        # 患者不存在则新建
        if not patient_found:
            new_patient = {
                "id": str(int(datetime.now().timestamp())),
                "patientId": patient_id,
                "status": status,
                "filePaths": [file_path_str] if file_path_str else [],
                "imagePathsDict": {},
                "labelPaths": {},
                "illRates": {},
                "createdAt": datetime.now().isoformat(),
                "lastModified": datetime.now().isoformat()
            }
            # 赋值Label和重症率
            if label_path and nii_alias:
                new_patient['labelPaths'][nii_alias] = str(label_path)
            if ill_rate is not None and nii_alias:
                new_patient['illRates'][nii_alias] = ill_rate
            # 赋值切片信息
            if ct_saver_result and nii_alias:
                new_patient['imagePathsDict'][nii_alias] = {
                    **image_paths_dict,
                    'failed': failed_slices,
                    'success_count': success_count,
                    'total_tasks': ct_saver_result.get('total_tasks', 0)
                }
            patients.append(new_patient)

        # 保存到JSON文件
        with open(DATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(patients, f, ensure_ascii=False, indent=2)

        return {
            "success": True,
            "nii_alias": nii_alias,
            "success_count": success_count,
            "failed_count": len(failed_slices)
        }
    except Exception as e:
        app.logger.error(f"更新患者状态失败: {e}\n{traceback.format_exc()}")
        return {"success": False, "error": str(e)}



def get_patient_label_files(patient_id):
    """获取患者的Label文件列表，返回详细信息"""
    try:
        patient = get_patient_by_id(patient_id)
        if not patient:
            return []

        label_info = []
        # 从labelPaths中获取Label文件信息
        label_paths = patient.get('labelPaths', {})

        for nii_alias, label_path in label_paths.items():
            fp = Path(label_path)
            if fp.exists():
                stat = fp.stat()
                label_info.append({
                    'path': str(fp),
                    'name': fp.name,
                    'alias': nii_alias,  # 关联的NII别名
                    'label_alias': f"{nii_alias}-label",
                    'size': stat.st_size,
                    'mtime': stat.st_mtime,
                    'mtime_str': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                })

        # 也从label_files目录直接读取
        patient_root = BASE_UPLOAD_FOLDER / patient_id
        label_dir = patient_root / 'label_files'
        if label_dir.exists():
            for label_file in label_dir.glob('*'):
                if label_file.is_file() and allowed_file(label_file.name):
                    # 跳过已经在labelPaths中的文件
                    if any(li['path'] == str(label_file) for li in label_info):
                        continue

                    stat = label_file.stat()
                    # 解析关联的NII别名
                    file_base = label_file.stem
                    if file_base.endswith('_label'):
                        nii_alias = file_base[:-6]
                    else:
                        nii_alias = file_base

                    label_info.append({
                        'path': str(label_file),
                        'name': label_file.name,
                        'alias': nii_alias,
                        'label_alias': f"{nii_alias}-label",
                        'size': stat.st_size,
                        'mtime': stat.st_mtime,
                        'mtime_str': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                    })

        label_info.sort(key=lambda x: x['mtime'], reverse=True)
        return label_info
    except Exception as e:
        app.logger.error(f"获取患者Label文件失败: {e}")
        return []

def get_patient_nii_files(patient_id):
    """获取患者的NII文件列表，返回详细信息"""
    try:
        patient = get_patient_by_id(patient_id)
        if not patient:
            return []
        file_info = []
        for file_path in patient.get('filePaths', []):
            fp = Path(file_path)
            if fp.exists():
                stat = fp.stat()
                file_info.append({
                    'path': str(fp),
                    'name': fp.name,
                    'alias': Path(fp.stem).stem if fp.stem.endswith('.nii') else fp.stem,
                    'size': stat.st_size,
                    'mtime': stat.st_mtime,
                    'mtime_str': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                })
        file_info.sort(key=lambda x: x['mtime'], reverse=True)
        return file_info
    except Exception as e:
        app.logger.error(f"获取患者NII文件失败: {e}")
        return []


def get_report_cache(patient_id, nii_alias):
    """从缓存获取报告，避免重复生成"""
    try:
        with open(REPORT_CACHE_FILE, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        return cache.get(f"{patient_id}_{nii_alias}", None)
    except Exception as e:
        app.logger.error(f"获取报告缓存失败: {e}")
        return None


def update_report_cache(patient_id, nii_alias, report_content):
    """将生成的报告存入缓存"""
    try:
        with open(REPORT_CACHE_FILE, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        cache_key = f"{patient_id}_{nii_alias}"
        cache[cache_key] = {
            "report": report_content,
            "generateTime": datetime.now().isoformat(),
            "updateTime": datetime.now().isoformat()
        }
        with open(REPORT_CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        app.logger.error(f"更新报告缓存失败: {e}")
        return False


def get_image_dimension_stats(image_data):
    """提取各维度切片数量统计"""
    dim_stats = {}
    for dim in ['Axial', 'Coronal', 'Sagittal']:
        dim_stats[dim] = len(image_data.get(dim, []))
    return dim_stats


# ======================== 核心：图片叠加函数（保留原有逻辑，修复细节） ========================
def overlay_ct_and_label(ct_img_path: str, label_img_path: str, alpha: float = 0.5) -> Image.Image:
    """
    CT灰度图与Label彩色标注图叠加，返回PIL Image
    :param ct_img_path: CT图片绝对路径
    :param label_img_path: Label图片绝对路径
    :param alpha: Label透明度(0-1)
    :return: 叠加后的RGB图片
    """
    # 读取CT图并转为RGB（兼容灰度图）
    ct_img = Image.open(ct_img_path).convert('RGB')
    # 读取Label图并转为RGBA（保留透明通道）
    try:
        label_img = Image.open(label_img_path).convert('RGBA')
    except FileNotFoundError:
        return ct_img

    # 强制Label图与CT图尺寸一致
    if label_img.size != ct_img.size:
        label_img = label_img.resize(ct_img.size, Image.Resampling.LANCZOS)

    # 调整Label透明度
    label_rgb, label_alpha = label_img.split()[:3], label_img.split()[3]
    label_alpha = label_alpha.point(lambda p: int(p * alpha))
    label_img = Image.merge('RGBA', label_rgb + (label_alpha,))

    # 叠加图片（CT为底，Label在上，透明通道遮罩）
    combined = Image.new('RGB', ct_img.size)
    combined.paste(ct_img, (0, 0))
    combined.paste(label_img, (0, 0), mask=label_img)
    return combined


# ======================== API路由（修复图片显示/叠加接口，保留原有接口名） ========================
@app.route('/')
def index():
    return render_template('统计面板.html')


@app.route('/submit-patient', methods=['POST'])
@error_handler
def submit_patient():
    """提交患者基本信息，创建患者目录"""
    data = request.get_json()
    required_fields = ['name', 'patientId', 'age', 'gender']
    for field in required_fields:
        if field not in data or not str(data[field]).strip():
            return jsonify({"success": False, "message": f"缺少必填字段: {field}"}), 400

    record = {
        "id": str(int(datetime.now().timestamp())),
        "name": data.get("name").strip(),
        "patientId": data.get("patientId").strip(),
        "age": int(data.get("age")),
        "gender": data.get("gender"),
        "customNotes": data.get("customNotes", "").strip(),
        "scanType": data.get("scanType", "CT 胰腺"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "status": "待上传文件",
        "filePaths": [],
        "imagePathsDict": {},
        "labelPaths": {},
        "illRates": {},
        "createdAt": datetime.now().isoformat(),
        "lastModified": datetime.now().isoformat()
    }

    # 检查患者ID是否已存在
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        patients = json.load(f)
    if any(p['patientId'] == record['patientId'] for p in patients):
        return jsonify({"success": False, "message": "该患者ID已存在！"}), 400

    # 创建患者目录
    create_patient_directories(record['patientId'])
    patients.append(record)

    # 保存患者信息
    with open(DATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(patients, f, ensure_ascii=False, indent=2)

    return jsonify({"success": True, "message": "患者信息已保存！", "patientId": record['patientId']}), 200


@app.route('/get-slice-range/<patient_id>/<nii_alias>', methods=['GET'])
@error_handler
def get_slice_range(patient_id, nii_alias):
    """获取指定中心附近的切片范围，返回相对路径"""
    dimension = request.args.get('dimension', 'Axial')
    try:
        center = int(request.args.get('center', 0))
    except (TypeError, ValueError):
        return jsonify({"success": False, "message": "center必须为整数"}), 400

    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    image_data = patient.get('imagePathsDict', {}).get(nii_alias, {})
    dim_paths = image_data.get(dimension, [])
    total = len(dim_paths)
    start = max(0, center - 10)
    end = min(total, center + 11)
    slice_range = dim_paths[start:end]

    return jsonify({
        "success": True,
        "patientId": patient_id,
        "niiAlias": nii_alias,
        "dimension": dimension,
        "center": center,
        "sliceRange": slice_range,
        "startIndex": start,
        "endIndex": end,
        "totalSlices": total,
        "requestedRange": [center - 10, center + 10]
    }), 200


@app.route('/get-patients', methods=['GET'])
@error_handler
def get_patients():
    """获取所有患者列表，按创建时间倒序"""
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            patients = json.load(f)
        patients.sort(key=lambda x: x.get('createdAt', ''), reverse=True)
        return jsonify(patients), 200
    except Exception as e:
        app.logger.error(f"获取患者列表失败: {e}")
        return jsonify([]), 200


@app.route('/get-patient-nii-files/<patient_id>', methods=['GET'])
@error_handler
def get_patient_nii_files_api(patient_id):
    """API：获取患者NII文件列表"""
    nii_files = get_patient_nii_files(patient_id)
    return jsonify({
        "success": True,
        "patientId": patient_id,
        "files": nii_files,
        "hasFiles": len(nii_files) > 0
    }), 200


@app.route('/get-patient-label-files/<patient_id>', methods=['GET'])
@error_handler
def get_patient_label_files_api(patient_id):
    """API：获取患者Label文件列表"""
    # 可选参数：nii_alias，过滤特定NII对应的Label
    nii_alias = request.args.get('nii_alias', '')
    label_files = get_patient_label_files(patient_id)

    # 如果指定了nii_alias，只返回对应的Label文件
    if nii_alias:
        label_files = [lf for lf in label_files if lf['alias'] == nii_alias]

    return jsonify({
        "success": True,
        "patientId": patient_id,
        "files": label_files,
        "hasFiles": len(label_files) > 0
    }), 200

@app.route('/generate-report', methods=['POST'])
@error_handler
def generate_report():
    """生成影像分析报告，带缓存"""
    if llm is None:
        return jsonify({
            "success": False,
            "message": "LLM服务未启用，请检查API.env配置"
        }), 500

    data = request.get_json()
    patient_id = data.get('patientId')
    nii_alias = data.get('niiAlias')
    if not patient_id or not nii_alias:
        return jsonify({"success": False, "message": "缺少patientId或niiAlias"}), 400

    # 优先从缓存获取
    cached_report = get_report_cache(patient_id, nii_alias)
    if cached_report:
        return jsonify({
            "success": True,
            "report": cached_report["report"],
            "generateTime": cached_report["generateTime"],
            "updateTime": cached_report["updateTime"],
            "patientId": patient_id,
            "niiAlias": nii_alias,
            "fromCache": True
        }), 200

    # 获取患者和影像信息
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404
    image_data = patient.get('imagePathsDict', {}).get(nii_alias, {})
    success_count = image_data.get('success_count', 0)
    failed_count = len(image_data.get('failed', []))
    total_tasks = image_data.get('total_tasks', 0)
    dim_stats = get_image_dimension_stats(image_data)

    # 检测Label是否存在
    has_label = nii_alias in patient.get('labelPaths', {})
    label_success_count = 0
    label_alias = f"{nii_alias}-label"
    if label_alias in patient.get('imagePathsDict', {}):
        label_success_count = patient['imagePathsDict'][label_alias].get('success_count', 0)

    # 构造专业Prompt
    prompt = f"""
你是资深胰腺影像学专家，根据以下信息生成简洁专业的临床分析摘要（180字内，分点阐述）：
【患者信息】
- 姓名：{patient.get('name', '未知')}
- 年龄：{patient.get('age', '未知')}岁  性别：{patient.get('gender', '未知')}
- 扫描类型：{patient.get('scanType', 'CT 胰腺')}  录入时间：{patient.get('createdAt', '未知').split('T')[0] if patient.get('createdAt') else '未知'}
- 重症率：{patient.get('illRates', {}).get(nii_alias, '未计算')}
【影像处理统计】
- 成功/失败/总切片：{success_count}/{failed_count}/{total_tasks}
- 各维度切片：轴位{dim_stats['Axial']} 冠状位{dim_stats['Coronal']} 矢状位{dim_stats['Sagittal']}
- 标注信息：{"有，成功生成" + str(label_success_count) + "张" if has_label else "无"}
【要求】
1. 影像质量评估；2. 异常提示（失败≥5张分析原因）；3. 标注参考价值（如有）；4. 临床建议。
""".strip()

    # 调用LLM生成报告，带兜底
    try:
        response = llm.invoke([{"role": "user", "content": prompt}])
        if not response or len(response.strip()) < 20:
            response = f"该患者CT影像处理完成，成功{success_count}张、失败{failed_count}张，各维度基本完整。{'' if not has_label else '含标注图像，可辅助诊断。'}建议结合临床症状评估，必要时复查。"
        # 存入缓存
        update_report_cache(patient_id, nii_alias, response)
        return jsonify({
            "success": True,
            "report": response,
            "generateTime": datetime.now().isoformat(),
            "updateTime": datetime.now().isoformat(),
            "patientId": patient_id,
            "niiAlias": nii_alias,
            "fromCache": False
        })
    except Exception as e:
        app.logger.error(f"LLM生成报告失败: {e}")
        default_report = f"报告生成失败（{str(e)}），影像处理成功{success_count}张、失败{failed_count}张，请手动分析或重试。"
        return jsonify({
            "success": False,
            "message": f"生成失败: {str(e)}",
            "report": default_report,
            "patientId": patient_id,
            "niiAlias": nii_alias
        }), 500


@app.route('/get-patient-images/<patient_id>/<nii_alias>', methods=['GET'])
@error_handler
def get_patient_images(patient_id, nii_alias):
    """获取患者CT/Label图片的相对路径，支持指定label_alias"""
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    # 获取指定的label_alias（前端传入）
    label_alias = request.args.get('label_alias', '')

    # CT图片数据
    ct_image_data = patient.get('imagePathsDict', {}).get(nii_alias, {})

    # Label图片数据（优先使用前端指定的，否则使用默认规则）
    if not label_alias:
        label_alias = f"{nii_alias.split('_')[-1]}-label" if '_' in nii_alias else f"{nii_alias}-label"

    label_image_data = patient.get('imagePathsDict', {}).get(label_alias, {})

    # 过滤有效路径
    def filter_valid_paths(data):
        valid = {}
        for dim in ['Axial', 'Coronal', 'Sagittal']:
            valid[dim] = [p for p in data.get(dim, []) if isinstance(p, str) and p.strip()]
        return valid

    ct_paths = filter_valid_paths(ct_image_data)
    label_paths = filter_valid_paths(label_image_data)
    all_ct_paths = sum(ct_paths.values(), [])

    return jsonify({
        "success": True,
        "patientId": patient_id,
        "niiAlias": nii_alias,
        "labelAlias": label_alias,
        "imagesByDimension": ct_paths,
        "labelImagesByDimension": label_paths,
        "hasLabelImages": bool(label_paths.get('Axial')),
        "successCount": ct_image_data.get('success_count', 0),
        "failedCount": len(ct_image_data.get('failed', [])),
        "totalTasks": ct_image_data.get('total_tasks', 0),
        "hasImages": len(all_ct_paths) > 0,
        "images": all_ct_paths
    }), 200


@app.route('/upload-nii', methods=['POST'])
@error_handler
def upload_nii():
    """上传NII/nii.gz文件，同时生成CT和Label图片（分开存储，匹配你的目录结构）"""
    if 'file' not in request.files or 'patientId' not in request.form:
        return jsonify({"success": False, "message": "缺少文件或patientId参数"}), 400

    file = request.files['file']
    patient_id = request.form['patientId'].strip()
    dpi = int(request.form.get('dpi', CT_SAVER_DPI))

    # 新增：获取自动分割参数（是否调用label_generation）
    auto_segment = request.form.get('auto_segment', 'false').lower() == 'true'

    if file.filename == '':
        return jsonify({"success": False, "message": "未选择文件"}), 400

    if file and allowed_file(file.filename):
        # 创建患者目录
        patient_dirs = create_patient_directories(patient_id)
        med_dir = patient_dirs['med']
        # 安全处理文件名，保留原后缀
        original_filename = secure_filename(file.filename)
        file_suffix = '.nii.gz' if original_filename.lower().endswith('.nii.gz') else Path(original_filename).suffix
        file_base = Path(original_filename).stem if not original_filename.lower().endswith('.nii.gz') else Path(
            original_filename[:-7]).stem
        # 重命名CT文件：patientId_原基名.后缀
        ct_filename = f"{patient_id}_{file_base}{file_suffix}"
        ct_file_path = med_dir / ct_filename
        file.save(str(ct_file_path))

        # 定义别名（核心：匹配你的目录结构）
        ct_alias = f"{patient_id}_{file_base}"  # CT别名：1_1743620
        label_alias = f"{file_base}-label"  # Label别名：1743620-label
        label_path = None
        label_ct_result = None
        ill_rate = None

        # 新增：仅当auto_segment为true时才调用label_generation
        if auto_segment:
            # 第一步：生成Label文件并生成Label图片
            try:
                label_path, ill_rate = label_generation.copy_file_by_name(str(ct_file_path))
                if label_path and Path(label_path).exists():
                    app.logger.info(f"Label文件生成成功：{label_path}，重症率：{ill_rate}")
                    # 生成Label图片（存储到：uploads/患者ID/images/1743620-label/）
                    label_ct_result = ct_saver.generate_medical_images(str(label_path), patient_id, dpi=dpi)
                    if label_ct_result:
                        # 更新Label的图片信息到患者状态
                        update_patient_status(
                            patient_id=patient_id,
                            status="文件上传中，生成标注图",
                            file_path=label_path,
                            ct_saver_result=label_ct_result,
                            add_mode=True,
                            nii_alias_override=label_alias,
                            ill_rate=ill_rate
                        )
                        app.logger.info(
                            f"Label图片生成成功：{label_alias}，成功{label_ct_result.get('success_count', 0)}张")
            except Exception as e:
                app.logger.error(f"Label处理失败：{e}\n{traceback.format_exc()}")

        # 第二步：生成CT图片（存储到：uploads/患者ID/images/1_1743620/）
        try:
            ct_saver_result = ct_saver.generate_medical_images(str(ct_file_path), patient_id, dpi=dpi)
            if ct_saver_result:
                update_result = update_patient_status(
                    patient_id=patient_id,
                    status="文件已上传待分析",
                    file_path=ct_file_path,
                    ct_saver_result=ct_saver_result,
                    add_mode=True,
                    label_path=label_path,
                    nii_alias_override=ct_alias,
                    ill_rate=ill_rate
                )
                if update_result['success']:
                    return jsonify({
                        "success": True,
                        "message": f"CT{'+' if auto_segment else ''}{'Label' if auto_segment else ''}上传成功，CT生成{update_result['success_count']}张，失败{update_result['failed_count']}张",
                        "filePath": str(ct_file_path),
                        "fileName": ct_filename,
                        "originalFileName": original_filename,
                        "fileAlias": ct_alias,
                        "labelAlias": label_alias,
                        "hasLabel": label_path is not None,
                        "illRate": ill_rate,
                        "patientId": patient_id,
                        "autoSegment": auto_segment,  # 新增：返回自动分割状态
                        "imageStats": {
                            "successCount": update_result['success_count'],
                            "failedCount": update_result['failed_count'],
                            "dpi": dpi
                        }
                    }), 200
                else:
                    return jsonify({"success": False, "message": f"更新状态失败：{update_result['error']}"}), 500
            else:
                update_patient_status(patient_id, "文件已上传（CT图生成失败）", ct_file_path, ill_rate=ill_rate)
                return jsonify({"success": True, "message": "文件上传成功，CT图生成失败"}), 200
        except Exception as e:
            app.logger.error(f"CT图生成失败：{e}\n{traceback.format_exc()}")
            update_patient_status(patient_id, "文件已上传（CT图生成失败）", ct_file_path, ill_rate=ill_rate)
            return jsonify({
                "success": True,
                "message": f"文件上传成功，CT图生成失败：{str(e)}",
                "illRate": ill_rate,
                "autoSegment": auto_segment  # 新增：返回自动分割状态
            }), 200
    else:
        return jsonify({"success": False, "message": f"不支持的文件类型，仅支持{ALLOWED_EXTENSIONS}"}), 400


# 新增：单独上传label文件的接口
@app.route('/upload-label', methods=['POST'])
@error_handler
def upload_label():
    """单独上传Label文件，保存到label_files目录"""
    if 'label_file' not in request.files or 'patientId' not in request.form:
        return jsonify({"success": False, "message": "缺少label文件或patientId参数"}), 400

    label_file = request.files['label_file']
    patient_id = request.form['patientId'].strip()

    if label_file.filename == '':
        return jsonify({"success": False, "message": "未选择label文件"}), 400

    if label_file and allowed_file(label_file.filename):
        # 创建患者目录（包含label_files）
        patient_dirs = create_patient_directories(patient_id)
        label_dir = patient_dirs['label']

        # 安全处理文件名
        original_filename = secure_filename(label_file.filename)
        file_suffix = '.nii.gz' if original_filename.lower().endswith('.nii.gz') else Path(original_filename).suffix
        file_base = Path(original_filename).stem if not original_filename.lower().endswith('.nii.gz') else Path(
            original_filename[:-7]).stem

        # 重命名label文件
        label_filename = f"{patient_id}_{file_base}_label{file_suffix}"
        label_file_path = label_dir / label_filename
        label_file.save(str(label_file_path))

        # 生成label图片
        dpi = int(request.form.get('dpi', CT_SAVER_DPI))
        label_ct_result = None
        ill_rate = None
        label_alias = f"{file_base}-label"

        try:
            label_ct_result = ct_saver.generate_medical_images(str(label_file_path), patient_id, dpi=dpi)
            # 更新患者状态
            update_result = update_patient_status(
                patient_id=patient_id,
                status="Label文件已上传并生成图片",
                file_path=label_file_path,
                ct_saver_result=label_ct_result,
                add_mode=True,
                nii_alias_override=label_alias,
                ill_rate=ill_rate
            )

            return jsonify({
                "success": True,
                "message": f"Label文件上传成功，生成{label_ct_result.get('success_count', 0)}张图片",
                "labelFilePath": str(label_file_path),
                "labelFileName": label_filename,
                "originalFileName": original_filename,
                "labelAlias": label_alias,
                "patientId": patient_id,
                "imageStats": {
                    "successCount": label_ct_result.get('success_count', 0),
                    "failedCount": len(label_ct_result.get('failed', [])),
                    "dpi": dpi
                }
            }), 200
        except Exception as e:
            app.logger.error(f"Label图片生成失败：{e}\n{traceback.format_exc()}")
            update_patient_status(patient_id, "Label文件已上传（图片生成失败）", label_file_path)
            return jsonify({
                "success": True,
                "message": f"Label文件上传成功，图片生成失败：{str(e)}",
                "labelFilePath": str(label_file_path),
                "patientId": patient_id
            }), 200
    else:
        return jsonify({"success": False, "message": f"不支持的label文件类型，仅支持{ALLOWED_EXTENSIONS}"}), 400


@app.route('/batch-process-patient/<patient_id>', methods=['POST'])
@error_handler
def batch_process_patient(patient_id):
    """批量处理患者的NII文件"""
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    patient_dirs = create_patient_directories(patient_id)
    try:
        batch_result = ct_saver.batch_process_patient_nii_files(str(patient_dirs['med']), dpi=CT_SAVER_DPI)
        status = f"批量处理完成（{len(batch_result['failed_files'])}个失败）" if batch_result[
            'failed_files'] else "批量处理完成"

        # 更新患者状态
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            patients = json.load(f)
        for p in patients:
            if p['patientId'] == patient_id:
                p['status'] = status
                p['lastModified'] = datetime.now().isoformat()
                # 合并批量处理的图片路径
                if 'imagePathsDict' not in p:
                    p['imagePathsDict'] = {}
                for file_info in batch_result.get('files', []):
                    alias = file_info.get('alias')
                    if alias and file_info.get('imagePathsDict'):
                        p['imagePathsDict'][alias] = file_info.get('imagePathsDict')
                break
        with open(DATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(patients, f, ensure_ascii=False, indent=2)

        return jsonify({
            "success": True,
            "message": f"批量处理：成功{len(batch_result['files'])}个，失败{len(batch_result['failed_files'])}个",
            "patientId": patient_id,
            "batchStats": {
                "totalFiles": batch_result['total_files'],
                "successFiles": len(batch_result['files']),
                "failedFiles": len(batch_result['failed_files']),
                "failedDetails": batch_result['failed_files']
            }
        }), 200
    except Exception as e:
        app.logger.error(f"批量处理失败：{e}\n{traceback.format_exc()}")
        return jsonify({"success": False, "message": f"批量处理失败：{str(e)}"}), 500


@app.route('/images/<patient_id>/<path:filename>')
@error_handler
def serve_image(patient_id, filename):
    """提供纯CT/纯Label图片的访问（适配极简路径）"""
    try:
        patient_root = BASE_UPLOAD_FOLDER / patient_id
        # 极简路径：Axial/ct_z_slice_0000.png → 遍历images目录下的所有子目录查找
        img_abs_path = None
        # 遍历images目录下的所有子目录（如1_1743620、1743620-label）
        for img_subdir in (patient_root / 'images').glob('*'):
            if img_subdir.is_dir():
                candidate_path = img_subdir / filename
                if candidate_path.exists() and candidate_path.is_file():
                    img_abs_path = candidate_path
                    break

        if not img_abs_path:
            return jsonify({"success": False, "message": "图片不存在"}), 404

        # 直接返回图片文件
        return send_from_directory(str(img_abs_path.parent), img_abs_path.name, mimetype='image/png')
    except Exception as e:
        app.logger.error(f"返回图片失败：{e}")
        return jsonify({"success": False, "message": "图片访问失败"}), 404


@app.route('/download/<patient_id>/<filename>')
@error_handler
def download_file(patient_id, filename):
    """下载NII原始文件"""
    try:
        med_dir = BASE_UPLOAD_FOLDER / patient_id / 'nii_files'
        file_path = med_dir / filename
        if not file_path.exists():
            return jsonify({"success": False, "message": "文件不存在"}), 404
        return send_from_directory(str(med_dir), filename, as_attachment=True)
    except Exception as e:
        app.logger.error(f"下载文件失败：{e}")
        return jsonify({"success": False, "message": "文件下载失败"}), 404


# 新增：下载label文件的接口
@app.route('/download-label/<patient_id>/<filename>')
@error_handler
def download_label_file(patient_id, filename):
    """下载Label原始文件"""
    try:
        label_dir = BASE_UPLOAD_FOLDER / patient_id / 'label_files'
        file_path = label_dir / filename
        if not file_path.exists():
            return jsonify({"success": False, "message": "Label文件不存在"}), 404
        return send_from_directory(str(label_dir), filename, as_attachment=True)
    except Exception as e:
        app.logger.error(f"下载Label文件失败：{e}")
        return jsonify({"success": False, "message": "Label文件下载失败"}), 404


@app.route('/overlay-slice/<patient_id>/<nii_alias>', methods=['GET'])
@error_handler
def get_overlay_slice(patient_id, nii_alias):
    """叠加接口适配极简路径"""
    # 1. 校验请求参数
    dimension = request.args.get('dimension', 'Axial')
    try:
        slice_idx = int(request.args.get('slice_idx', 0))
        alpha = float(request.args.get('alpha', 0.5))
        alpha = max(0.0, min(1.0, alpha))
    except (TypeError, ValueError):
        return jsonify({"success": False, "message": "slice_idx为整数，alpha为0-1的浮点数"}), 400

    # 2. 校验患者和CT图片是否存在
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404
    ct_image_data = patient.get('imagePathsDict', {}).get(nii_alias, {})
    ct_slice_paths = ct_image_data.get(dimension, [])
    if slice_idx < 0 or slice_idx >= len(ct_slice_paths):
        return jsonify({"success": False, "message": f"切片索引超出范围，该维度共{len(ct_slice_paths)}张"}), 400

    # 3. 构建CT绝对路径（适配极简路径）
    patient_root = BASE_UPLOAD_FOLDER / patient_id
    ct_rel_path = ct_slice_paths[slice_idx]  # 极简路径：Axial/ct_z_slice_0000.png
    ct_abs_path = None

    # 遍历images目录下的子目录查找CT图片
    for img_subdir in (patient_root / 'images').glob('*'):
        if img_subdir.is_dir() and nii_alias in img_subdir.name:
            candidate_path = img_subdir / ct_rel_path
            if candidate_path.exists():
                ct_abs_path = candidate_path
                break

    if not ct_abs_path or not ct_abs_path.exists():
        return jsonify({"success": False, "message": "CT图片不存在"}), 404

    # 4. 构建Label绝对路径（适配极简路径）
    ct_number = nii_alias.split('_')[-1] if '_' in nii_alias else nii_alias
    ct_filename = ct_abs_path.name
    label_filename = ct_filename.replace('ct_', 'label_', 1) if ct_filename.startswith(
        'ct_') else f"label_{ct_filename}"
    label_rel_path = f"{dimension}/{label_filename}"  # 极简路径：Axial/label_z_slice_0000.png
    label_abs_path = None

    # 遍历images目录下的label子目录查找
    for img_subdir in (patient_root / 'images').glob('*'):
        if img_subdir.is_dir() and f"{ct_number}-label" in img_subdir.name:
            candidate_path = img_subdir / label_rel_path
            if candidate_path.exists():
                label_abs_path = candidate_path
                break

    # 5. 实时叠加并返回数据流
    try:
        if label_abs_path and label_abs_path.exists():
            overlay_img = overlay_ct_and_label(str(ct_abs_path), str(label_abs_path), alpha)
        else:
            overlay_img = Image.open(str(ct_abs_path)).convert('RGB')

        img_buffer = io.BytesIO()
        overlay_img.save(img_buffer, format='PNG', optimize=True, compress_level=6)
        img_buffer.seek(0)

        return send_file(
            img_buffer,
            mimetype='image/png',
            as_attachment=False,
            download_name=f"overlay_{nii_alias}_{dimension}_{slice_idx}.png"
        )
    except Exception as e:
        app.logger.error(f"图片叠加失败：{e}\n{traceback.format_exc()}")
        return send_file(str(ct_abs_path), mimetype='image/png', as_attachment=False)


@app.route('/delete-patient/<patient_id>', methods=['DELETE'])
@error_handler
def delete_patient(patient_id):
    """删除患者信息，同时删除报告缓存"""
    try:
        # 删除患者列表中的记录
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            patients = json.load(f)
        new_patients = [p for p in patients if p['patientId'] != patient_id]
        if len(new_patients) == len(patients):
            return jsonify({"success": False, "message": "患者不存在"}), 404

        with open(DATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(new_patients, f, ensure_ascii=False, indent=2)

        # 删除该患者的报告缓存
        with open(REPORT_CACHE_FILE, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        cache_keys = [k for k in cache.keys() if k.startswith(f"{patient_id}_")]
        for k in cache_keys:
            del cache[k]
        with open(REPORT_CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)

        return jsonify({"success": True, "message": f"患者{patient_id}已删除"}), 200
    except Exception as e:
        app.logger.error(f"删除患者失败：{e}")
        return jsonify({"success": False, "message": f"删除失败：{str(e)}"}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """服务健康检查"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "upload_folder": str(BASE_UPLOAD_FOLDER.absolute()),
        "upload_folder_exists": BASE_UPLOAD_FOLDER.exists(),
        "report_cache_exists": REPORT_CACHE_FILE.exists(),
        "ct_saver_config": {"dpi": CT_SAVER_DPI, "cpu_cores": CT_SAVER_CPU_CORES},
        "matplotlib_backend": plt.get_backend()
    }), 200


# ======================== 工具函数：查找空闲端口 ========================
def find_free_port():
    """动态查找系统空闲端口，避免端口占用"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


# ======================== 主程序入口 ========================
if __name__ == '__main__':
    port = find_free_port()
    print("=" * 50)
    print(f"服务启动成功：http://localhost:{port}")
    print(f"上传目录：{BASE_UPLOAD_FOLDER.absolute()}")
    print(f"CT Saver配置：DPI={CT_SAVER_DPI}，CPU核心={CT_SAVER_CPU_CORES}")
    print("=" * 50)
    app.run(
        host='127.0.0.1',
        port=port,
        debug=True,
        threaded=True,
        use_reloader=False
    )