from flask import Flask, request, render_template, jsonify, send_from_directory, send_file, Response, session, redirect, url_for
import os
import json
import re
from datetime import datetime, timedelta
from werkzeug.utils import secure_filename
from pathlib import Path
from typing import Optional
import traceback
from functools import wraps
import matplotlib.pyplot as plt
import socket
from dotenv import load_dotenv
from PIL import Image
import io
import numpy as np
import pandas as pd
import joblib
import time
import threading
import hashlib
import tempfile
import shutil
import subprocess
import uuid
from werkzeug.http import parse_range_header

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None

# 导入同目录下的模块
import ct_saver
import label_generation
from pmodel_pipeline import MODEL_PATH as PMODEL_MODEL_PATH, SCALER_PATH as PMODEL_SCALER_PATH

# 导入大语言模型核心
from llm.llm_client import LLMClient

try:
    import shap
except Exception:
    shap = None

# agent 核心配置
load_dotenv("API.env")

# ======================== 初始化 LLM 客户端 ========================
llm = None
try:
    llm = LLMClient()
except ValueError as e:
    print(f"LLM 客户端初始化失败: {e}")

# ======================== 配置优化 ========================
BASE_DIR = Path(__file__).resolve().parent
ALLOWED_EXTENSIONS = {'nii', 'nii.gz', 'nrrd'}
CLINICAL_ALLOWED_EXTENSIONS = {
    'txt', 'md', 'json', 'csv',
    'pdf', 'doc', 'docx',
    'xls', 'xlsx',
    'jpg', 'jpeg', 'png', 'webp'
}
BASE_UPLOAD_FOLDER = BASE_DIR / 'uploads'
USER_FILE = BASE_DIR / 'users.json'
USER_DATA_DIR = BASE_DIR / 'user_data'  # 每个账号独立数据目录
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB

CT_SAVER_DPI = int(os.getenv('CT_SAVER_DPI', 100))
CT_SAVER_CPU_CORES = max(1, os.cpu_count() - 2)
ct_saver.CPU_CORES = CT_SAVER_CPU_CORES
TEAM_LOGO_PATH = Path(os.getenv(
    'TEAM_LOGO_PATH',
    str(BASE_DIR / 'assets' / 'team_logo.png')
))

# ======================== 应用初始化 ========================
app = Flask(__name__,
            static_folder='static',
            static_url_path='/static',
            template_folder='templates')

app.secret_key = "MEDI_SCAN_CT_PANCREAS_2025"

app.config['BASE_UPLOAD_FOLDER'] = str(BASE_UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH
app.config['TIMEOUT'] = 3600

# 允许前端读取医学影像二进制流（含 Range 相关响应头）
@app.after_request
def add_cors_headers(response):
    origin = request.headers.get('Origin')
    response.headers['Access-Control-Allow-Origin'] = origin if origin else '*'
    response.headers['Vary'] = 'Origin'
    response.headers['Access-Control-Allow-Methods'] = 'GET,POST,PUT,DELETE,OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization, Range'
    response.headers['Access-Control-Expose-Headers'] = 'Content-Length, Content-Range, Accept-Ranges'
    if origin:
        response.headers['Access-Control-Allow-Credentials'] = 'true'
    return response

# 确保基础目录存在
BASE_UPLOAD_FOLDER.mkdir(exist_ok=True)
USER_DATA_DIR.mkdir(exist_ok=True)

if not USER_FILE.exists():
    with open(USER_FILE, 'w', encoding='utf-8') as f:
        json.dump([], f, ensure_ascii=False, indent=2)

# 解决matplotlib中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.switch_backend('Agg')


# ======================== 登录拦截装饰器 ========================
def login_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        # 修复：严格判断登录状态
        if 'username' not in session or 'user_id' not in session:
            return redirect('/')
        return func(*args, **kwargs)
    return wrapper


# ======================== 错误处理 ========================
def error_handler(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            app.logger.error(f"Error: {str(e)}\n{traceback.format_exc()}")
            return jsonify({
                "success": False,
                "message": f"服务器错误: {str(e)}"
            }), 500
    return wrapper


# ======================== 账号工具 ========================
def load_users():
    with open(USER_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_users(users):
    with open(USER_FILE, 'w', encoding='utf-8') as f:
        json.dump(users, f, ensure_ascii=False, indent=2)

def encrypt_password(pwd):
    return hashlib.md5(pwd.encode()).hexdigest()

def check_user(username, password):
    users = load_users()
    pwd_enc = encrypt_password(password)
    for u in users:
        if u['username'] == username and u['password'] == pwd_enc:
            return True, u
    return False, None

def user_exists(username):
    users = load_users()
    return any(u['username'] == username for u in users)

def add_user(username, password):
    if user_exists(username):
        return False
    users = load_users()
    users.append({
        "username": username,
        "password": encrypt_password(password),
        "created_at": datetime.now().isoformat()
    })
    save_users(users)

    # 自动创建该用户的独立数据文件
    user_p_file, user_cache_file = get_user_data_files(username)
    for f in [user_p_file, user_cache_file]:
        if not f.exists():
            with open(f, 'w', encoding='utf-8') as f_obj:
                if f == user_p_file:
                    json.dump([], f_obj, ensure_ascii=False, indent=2)
                else:
                    json.dump({}, f_obj, ensure_ascii=False, indent=2)
    return True


# ======================== 核心：用户独立数据文件 ========================
def get_user_data_files(username):
    """返回当前用户的 患者数据文件 和 报告缓存文件"""
    user_dir = USER_DATA_DIR / username
    user_dir.mkdir(exist_ok=True)
    patient_file = user_dir / "patients.json"
    cache_file = user_dir / "report_cache.json"
    return patient_file, cache_file


# ======================== 【关键修复】自动创建用户JSON文件 ========================
def ensure_user_files(username):
    """确保用户的 patients.json 和 report_cache.json 一定存在"""
    p_file, c_file = get_user_data_files(username)
    if not p_file.exists():
        with open(p_file, 'w', encoding='utf-8') as f:
            json.dump([], f, ensure_ascii=False, indent=2)
    if not c_file.exists():
        with open(c_file, 'w', encoding='utf-8') as f:
            json.dump({}, f, ensure_ascii=False, indent=2)


# ======================== 核心：账号隔离路径 ========================
def get_user_upload_root(username=None):
    """当前账号专属根目录：uploads/用户名。传入 username 可在无 Flask 请求上下文（例如后台线程）中使用。"""
    un = username if username is not None else session.get('username')
    return BASE_UPLOAD_FOLDER / un

def create_patient_directories(patient_id, username=None):
    """【账号隔离】创建患者目录。传入 username 可在后台线程中使用。"""
    user_root = get_user_upload_root(username)
    patient_root = user_root / patient_id
    med_dir = patient_root / 'nii_files'
    image_dir = patient_root / 'images'
    label_dir = patient_root / 'label_files'

    user_root.mkdir(exist_ok=True)
    patient_root.mkdir(parents=True, exist_ok=True)
    med_dir.mkdir(exist_ok=True)
    image_dir.mkdir(exist_ok=True)
    label_dir.mkdir(exist_ok=True)
    return {'root': patient_root, 'med': med_dir, 'images': image_dir, 'label': label_dir}


# ======================== 账号隔离：患者数据（独立文件） ========================
def get_patient_by_id(patient_id):
    username = session.get('username')
    ensure_user_files(username)  # 修复：自动创建文件
    patient_file, _ = get_user_data_files(username)
    with open(patient_file, 'r', encoding='utf-8') as f:
        patients = json.load(f)
    return next((p for p in patients if p['patientId'] == patient_id), None)

def get_all_patients():
    username = session.get('username')
    ensure_user_files(username)  # 修复：自动创建文件
    patient_file, _ = get_user_data_files(username)
    with open(patient_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def _parse_iso_datetime(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace('Z', '+00:00')).replace(tzinfo=None)
    except Exception:
        return None


def append_timeline_point(patient_id, nii_alias, ill_rate_raw, pmodel_meta=None, source="report"):
    """为时序可视化追加一个时间点（不覆盖历史）。"""
    if not patient_id or not nii_alias:
        return
    meta = pmodel_meta if isinstance(pmodel_meta, dict) else {}
    now_iso = datetime.now().isoformat()
    item = {
        "time": now_iso,
        "illRate": ill_rate_raw,
        "source": source
    }
    if meta.get("specialId"):
        item["specialId"] = meta.get("specialId")
    if meta.get("generatedAt"):
        item["generatedAt"] = meta.get("generatedAt")

    def _updater(p):
        if "illRateHistory" not in p or not isinstance(p.get("illRateHistory"), dict):
            p["illRateHistory"] = {}
        history = p["illRateHistory"].get(nii_alias, [])
        if not isinstance(history, list):
            history = []
        history.append(item)
        p["illRateHistory"][nii_alias] = history[-50:]
        return True

    try:
        update_patient_record(patient_id, _updater)
    except Exception:
        pass


def _safe_pct(value):
    try:
        if value is None or str(value) == '':
            return None
        v = float(value)
        pct = v * 100 if v <= 1 else v
        return round(max(0.0, min(100.0, pct)), 2)
    except Exception:
        return None


def _stable_signed_jitter(seed_text: str, low=1.0, high=6.0) -> float:
    """稳定伪随机扰动（同一 seed 下结果固定），用于时序外推演示。"""
    digest = hashlib.md5(seed_text.encode('utf-8')).hexdigest()
    n = int(digest[:8], 16)
    unit = (n % 10000) / 10000.0
    mag = low + (high - low) * unit
    sign = -1.0 if (n % 2 == 0) else 1.0
    return round(sign * mag, 4)


def build_prediction_insights(patient: dict, nii_alias: str, ill_rate_pct: Optional[float], pmodel_meta: Optional[dict] = None) -> dict:
    """统一输出预测信息，供前端展示与报告生成共同使用。"""
    pmeta = pmodel_meta if isinstance(pmodel_meta, dict) else {}
    current_pct = _safe_pct(ill_rate_pct)
    if current_pct is None:
        current_pct = _safe_pct(pmeta.get('modelProbability'))

    # 全病种概率分布（演示层分布）
    base = current_pct if current_pct is not None else 0.0
    disease_probs = [
        {"name": "急性胰腺炎重症", "probabilityPercent": round(base, 2), "source": "model_current"},
        {"name": "胰腺导管腺癌（PDAC）", "probabilityPercent": round(min(12, max(0.5, base * 0.08 + 1.2)), 2), "source": "derived_distribution"},
        {"name": "胰腺神经内分泌肿瘤（pNET）", "probabilityPercent": round(min(8, max(0.3, base * 0.05 + 0.8)), 2), "source": "derived_distribution"},
        {"name": "胰腺囊性病变", "probabilityPercent": round(min(100, base * 0.32 + 8), 2), "source": "derived_distribution"},
        {"name": "慢性胰腺炎", "probabilityPercent": round(min(100, base * 0.46 + 5), 2), "source": "derived_distribution"},
    ]

    # 时序真实点
    ill_rates = patient.get('illRates', {}) if isinstance(patient.get('illRates', {}), dict) else {}
    history = patient.get('illRateHistory', {}) if isinstance(patient.get('illRateHistory', {}), dict) else {}
    events = []
    for alias, raw in ill_rates.items():
        his = history.get(alias, [])
        if isinstance(his, list) and his:
            for idx, item in enumerate(his):
                pct = _safe_pct(item.get('illRate'))
                if pct is None:
                    continue
                t = item.get('generatedAt') or item.get('time') or patient.get('lastModified') or patient.get('createdAt')
                events.append({
                    "alias": f"{alias}#{idx+1}" if idx > 0 else alias,
                    "probabilityPercent": pct,
                    "time": t,
                    "source": item.get('source', 'history')
                })
        else:
            pct = _safe_pct(raw)
            if pct is None:
                continue
            events.append({
                "alias": alias,
                "probabilityPercent": pct,
                "time": patient.get('lastModified') or patient.get('createdAt'),
                "source": "snapshot"
            })

    def _event_ts(e):
        d = _parse_iso_datetime(e.get('time'))
        return d.timestamp() if d else 0

    events.sort(key=_event_ts)

    # 外推预测点（模拟）
    forecast = None
    if events:
        last = events[-1]
        last_pct = last['probabilityPercent']
        prev_pct = events[-2]['probabilityPercent'] if len(events) > 1 else last_pct
        trend = last_pct - prev_pct
        seed = f"{patient.get('patientId', '')}|{nii_alias}|{pmeta.get('specialId', '')}|{len(events)}"
        jitter = _stable_signed_jitter(seed, low=1.0, high=6.0)
        delta = trend * 0.35 + jitter
        forecast_pct = round(max(0.0, min(100.0, last_pct + delta)), 2)
        forecast = {
            "alias": "预测点",
            "probabilityPercent": forecast_pct,
            "deltaFromLastPercent": round(forecast_pct - last_pct, 2),
            "isSimulated": True,
            "method": "temporal_trend_plus_stable_jitter",
            "note": "二次预测：基于一次预测序列做时序外推，仅用于趋势参考。"
        }

    return {
        "modelCurrent": {
            "alias": nii_alias,
            "probabilityPercent": current_pct,
            "specialId": pmeta.get('specialId'),
            "isModelOutput": True,
            "note": "一次预测：模型直接输出"
        },
        "diseaseProbabilities": disease_probs,
        "temporal": {
            "timeline": events,
            "forecast": forecast,
            "note": "时间轴为真实记录；forecast 为模拟外推。"
        }
    }


# ======================== 其余工具函数 ========================
def allowed_file(filename):
    if not filename:
        return False
    if filename.lower().endswith('.nii.gz'):
        return True
    parts = filename.rsplit('.', 1)
    return len(parts) == 2 and parts[1].lower() in ALLOWED_EXTENSIONS


def allowed_clinical_file(filename):
    if not filename:
        return False
    parts = filename.rsplit('.', 1)
    return len(parts) == 2 and parts[1].lower() in CLINICAL_ALLOWED_EXTENSIONS


def update_patient_record(patient_id, updater):
    """
    账号隔离下更新单个患者记录：
    updater 接收并修改患者 dict，返回 True 表示发生更新。
    """
    username = session.get('username')
    ensure_user_files(username)
    patient_file, _ = get_user_data_files(username)
    with open(patient_file, 'r', encoding='utf-8') as f:
        patients = json.load(f)

    updated = False
    for patient in patients:
        if patient.get('patientId') == patient_id:
            changed = bool(updater(patient))
            if changed:
                patient['lastModified'] = datetime.now().isoformat()
            updated = changed
            break

    if updated:
        with open(patient_file, 'w', encoding='utf-8') as f:
            json.dump(patients, f, ensure_ascii=False, indent=2)
    return updated


def resolve_nnunet_case_id(patient_id: str, original_filename: str) -> str:
    """
    nnUNet case 唯一 ID：优先使用表单 patientId；否则从上传文件名中取最长连续数字段。
    仅保留文件名安全字符，避免路径注入或非法字符。
    """
    pid = (patient_id or "").strip()
    if pid:
        return re.sub(r'[^\w\-.]', '_', pid)
    base = Path(original_filename or "").name
    runs = re.findall(r'\d+', base)
    if runs:
        return max(runs, key=len)
    stem = Path(base).stem
    if stem.lower().endswith('.nii'):
        stem = Path(stem).stem
    safe = secure_filename(stem) or 'case'
    return safe


def write_volume_as_nnunet_nii_gz(src_path: Path, dest_path: Path) -> None:
    """使用 SimpleITK 读取任意支持的体数据格式并写入为 .nii.gz（与 nnUNet 兼容）。

    Windows 上 ITK NIfTI 写入含中文等非 ASCII 路径时常失败，故先写入系统临时目录再复制到目标路径。
    """
    if sitk is None:
        raise RuntimeError('未安装 SimpleITK，无法完成格式转换：请 pip install SimpleITK')
    img = sitk.ReadImage(str(src_path))
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix='.nii.gz')
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        sitk.WriteImage(img, str(tmp_path), useCompression=True)
        shutil.copy2(str(tmp_path), str(dest_path))
    finally:
        tmp_path.unlink(missing_ok=True)


def send_nifti_with_range(file_path: Path) -> Response:
    """支持 Range Requests 的 NIfTI 下载，供 Niivue 流式加载使用。"""
    file_size = file_path.stat().st_size
    file_name = file_path.name.lower()
    mimetype = 'application/gzip' if file_name.endswith('.gz') else 'application/octet-stream'
    range_header = request.headers.get('Range', None)

    # 无 Range 头时仍返回可断点续传的完整响应
    if not range_header:
        response = send_file(str(file_path), mimetype=mimetype, conditional=True, as_attachment=False)
        response.headers['Accept-Ranges'] = 'bytes'
        return response

    byte_range = parse_range_header(range_header, make_inclusive=True)
    if not byte_range or byte_range.units != 'bytes' or len(byte_range.ranges) != 1:
        return Response(status=416, headers={'Content-Range': f'bytes */{file_size}'})

    start, end = byte_range.ranges[0]
    if start is None:
        # suffix-byte-range-spec: bytes=-N
        length = max(0, min(end or 0, file_size))
        start = max(0, file_size - length)
        end = file_size - 1
    else:
        if end is None or end >= file_size:
            end = file_size - 1

    if start < 0 or start >= file_size or end < start:
        return Response(status=416, headers={'Content-Range': f'bytes */{file_size}'})

    chunk_size = end - start + 1

    def generate():
        with open(file_path, 'rb') as fh:
            fh.seek(start)
            remaining = chunk_size
            while remaining > 0:
                data = fh.read(min(8192 * 16, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    response = Response(generate(), status=206, mimetype=mimetype, direct_passthrough=True)
    response.headers['Content-Range'] = f'bytes {start}-{end}/{file_size}'
    response.headers['Content-Length'] = str(chunk_size)
    response.headers['Accept-Ranges'] = 'bytes'
    return response


def _guess_label_filename_for_ct(ct_filename: str, label_dir: Path):
    """根据 CT 文件名在 label_files 中猜测对应标注（优先 nnUNet：case_{id}_0000 ↔ case_{id}）。"""
    if not label_dir.is_dir():
        return None
    names = [p.name for p in label_dir.iterdir() if p.is_file() and allowed_file(p.name)]
    if not names:
        return None
    m = re.match(r'^case_(.+)_0000\.nii(\.gz)?$', ct_filename, re.IGNORECASE)
    if m:
        cid = m.group(1)
        for cand in (f'case_{cid}.nii.gz', f'case_{cid}.nii'):
            if cand in names or (label_dir / cand).exists():
                return cand
    if len(names) == 1:
        return names[0]
    return None


def discover_patient_volume_pairs(patient_id: str) -> list:
    """
    扫描磁盘 nii_files（不依赖 patients.json 的 filePaths），便于加载已上传体数据。
    """
    user_root = get_user_upload_root()
    med_dir = user_root / patient_id / 'nii_files'
    label_dir = user_root / patient_id / 'label_files'
    if not med_dir.is_dir():
        return []
    rows = []
    for p in sorted(med_dir.iterdir(), key=lambda x: x.stat().st_mtime if x.is_file() else 0, reverse=True):
        if not p.is_file() or not allowed_file(p.name):
            continue
        lbl = _guess_label_filename_for_ct(p.name, label_dir)
        # 返回站点内相对路径，由前端用 window.location.origin 拼接，避免 localhost 与 127.0.0.1 混用丢 Cookie
        rows.append({
            'ctFilename': p.name,
            'labelFilename': lbl,
            'ctUrl': url_for('download_file', patient_id=patient_id, filename=p.name),
            'labelUrl': url_for('download_label_file', patient_id=patient_id, filename=lbl) if lbl else None,
            'displayName': p.name,
        })
    return rows


def convert_paths_to_relative(ct_saver_result, patient_root):
    if not ct_saver_result or not patient_root:
        return ct_saver_result
    result = ct_saver_result.copy()
    patient_root = Path(patient_root).absolute()
    for dim in ['X', 'Y', 'Z']:
        dim_data = result.get('dimensions', {}).get(dim, {})
        slices = dim_data.get('slices', [])
        for i, slice_info in enumerate(slices):
            slice_path = slice_info.get('path')
            if slice_path and Path(slice_path).is_absolute():
                try:
                    rel_path = Path(slice_path).relative_to(patient_root)
                    slices[i]['path'] = str(rel_path)
                except ValueError:
                    continue
    failed_slices = result.get('failed', [])
    for i, failed_info in enumerate(failed_slices):
        slice_path = failed_info.get('path')
        if slice_path and Path(slice_path).is_absolute():
            try:
                rel_path = Path(slice_path).relative_to(patient_root)
                failed_slices[i]['path'] = str(rel_path)
            except ValueError:
                continue
    return result

def _form_truthy(form, key: str, env_fallback=None) -> bool:
    """表单或环境变量开关：true/1/on/yes。"""
    if form.get(key) is not None:
        return str(form.get(key)).strip().lower() in ('1', 'true', 'yes', 'on')
    if env_fallback:
        ev = os.getenv(env_fallback)
        if ev:
            return str(ev).strip().lower() in ('1', 'true', 'yes', 'on')
    return False


# ======================== nnU-Net 自动分割（延后推理 + 进度） ========================
_nnunet_jobs: dict = {}
_nnunet_jobs_lock = threading.Lock()

try:
    import nibabel as nib
except ImportError:
    nib = None


def _nnunet_set_job(job_id: str, **kwargs):
    with _nnunet_jobs_lock:
        j = _nnunet_jobs.get(job_id, {})
        j.update(kwargs)
        _nnunet_jobs[job_id] = j


def _nnunet_get_job(job_id: str) -> dict:
    with _nnunet_jobs_lock:
        return dict(_nnunet_jobs.get(job_id, {}))


def _pick_nnunet_prediction_nii(output_dir: Path) -> Optional[Path]:
    if not output_dir.is_dir():
        return None
    cands = [p for p in output_dir.rglob('*.nii.gz') if p.is_file()]
    if not cands:
        cands = [p for p in output_dir.rglob('*.nii') if p.is_file()]
    if not cands:
        return None
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0]


def _write_mock_label_from_ct(ct_path: Path, label_path: Path) -> None:
    if nib is None:
        raise RuntimeError('需要 nibabel 以生成模拟分割：pip install nibabel')
    ref = nib.load(str(ct_path))
    data = ref.get_fdata()
    shp = data.shape[:3] if data.ndim >= 3 else data.shape
    seg = np.zeros(shp, dtype=np.uint8)
    if data.ndim >= 3 and shp[0] > 4 and shp[1] > 4 and shp[2] > 2:
        z0, y0, x0 = shp[0] // 4, shp[1] // 4, shp[2] // 4
        z1, y1, x1 = 3 * shp[0] // 4, 3 * shp[1] // 4, 3 * shp[2] // 4
        seg[z0:z1, y0:y1, x0:x1] = 1
    out = nib.Nifti1Image(seg, ref.affine, ref.header)
    out.set_data_dtype(np.uint8)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, str(label_path))


def _finalize_nnunet_label(
    patient_id: str,
    case_id: str,
    predicted_path: Path,
    dpi: int,
    skip_png: bool,
    username: str,
) -> dict:
    dirs = create_patient_directories(patient_id, username=username)
    ct_path = dirs['med'] / f'case_{case_id}_0000.nii.gz'
    label_name = f'case_{case_id}.nii.gz'
    label_dest = dirs['label'] / label_name
    shutil.copy2(str(predicted_path), str(label_dest))

    label_path = str(label_dest)
    ill_rate = None
    features = None
    label_result = None
    try:
        label_path2, ill_rate, features = label_generation.copy_file_by_name(str(ct_path), username=username)
        if label_path2:
            label_path = label_path2
    except Exception as e:
        print(f'⚠️ nnUNet 完成后 radiomics 概率计算失败：{e}')

    ct_alias = f'case_{case_id}_0000'
    label_alias = f'case_{case_id}-label'
    user_root = get_user_upload_root(username)

    if not skip_png:
        try:
            label_result = ct_saver.generate_medical_images(label_path, patient_id, user_root, dpi=dpi)
        except Exception as e:
            print(f'⚠️ Label PNG 切片生成失败：{e}')

    update_patient_status(
        patient_id=patient_id,
        status='已上传待分析',
        file_path=label_dest,
        ct_saver_result=label_result,
        add_mode=True,
        label_path=label_dest,
        nii_alias_override=label_alias,
        ill_rate=ill_rate,
        radiomics_features=features,
        username=username,
    )

    return {
        'labelFileName': label_name,
        'labelPath': label_path,
        'illRate': ill_rate,
    }


def _run_nnunet_predict_worker(job_id: str, patient_id: str, case_id: str, username: str):
    dpi = CT_SAVER_DPI
    skip_png = os.getenv('SKIP_PNG_ON_UPLOAD', '').strip().lower() in ('1', 'true', 'yes', 'on')
    _nnunet_set_job(job_id, patient_id=patient_id, case_id=case_id, username=username)

    try:
        dirs = create_patient_directories(patient_id, username=username)
        ct_src = dirs['med'] / f'case_{case_id}_0000.nii.gz'
        if not ct_src.is_file():
            _nnunet_set_job(job_id, status='error', progress=100, message=f'未找到 CT：{ct_src}')
            return

        work_root = dirs['root'] / 'nnunet_work' / job_id
        inp = work_root / 'input'
        out = work_root / 'output'
        inp.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)

        ct_in = inp / ct_src.name
        shutil.copy2(str(ct_src), str(ct_in))

        mock = os.getenv('NNUNET_MOCK', '').strip().lower() in ('1', 'true', 'yes', 'on')
        if mock:
            _nnunet_set_job(job_id, status='running', progress=10, message='演示模式：模拟自动标注…', log_tail='')
            for pct in range(15, 96, 12):
                time.sleep(0.35)
                _nnunet_set_job(job_id, progress=pct, message='演示模式：模拟推理中…')
            mock_out = out / 'mock_prediction.nii.gz'
            _write_mock_label_from_ct(ct_src, mock_out)
            meta = _finalize_nnunet_label(patient_id, case_id, mock_out, dpi, skip_png, username)
            _nnunet_set_job(
                job_id,
                status='done',
                progress=100,
                message='演示模式：模拟分割完成',
                log_tail='',
                **meta,
            )
            return

        shell_tmpl = os.getenv('NNUNET_SHELL_CMD', '').strip()
        env_name = os.getenv('NNUNET_CONDA_ENV', 'nnUNet')
        log_lines: list[str] = []

        def append_log(line: str):
            log_lines.append(line.rstrip()[:500])
            tail = '\n'.join(log_lines[-40:])
            _nnunet_set_job(job_id, log_tail=tail)

        _nnunet_set_job(job_id, status='running', progress=5, message='正在启动自动标注…', log_tail='')

        if shell_tmpl:
            cmd = shell_tmpl.format(input=str(inp.resolve()), output=str(out.resolve()))
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                shell=True,
                text=True,
                bufsize=1,
                encoding='utf-8',
                errors='replace',
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
            )
        else:
            cmd = [
                'conda', 'run', '--no-capture-output', '-n', env_name,
                'nnUNetv2_predict',
                '-i', str(inp.resolve()),
                '-o', str(out.resolve()),
                '-d', '2', '-c', '2d', '-f', '0',
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                encoding='utf-8',
                errors='replace',
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
            )

        prog = 10
        assert proc.stdout is not None
        for line in proc.stdout:
            append_log(line)
            lower = line.lower()
            if '%' in line or 'percent' in lower:
                prog = min(92, prog + 3)
            elif any(k in lower for k in ('predict', 'inference', 'export', 'done', 'saving')):
                prog = min(90, prog + 5)
            _nnunet_set_job(job_id, progress=min(prog, 92), message='自动标注处理中…')

        rc = proc.wait()
        if rc != 0:
            tail = '\n'.join(log_lines[-30:])
            _nnunet_set_job(job_id, status='error', progress=100, message=f'自动标注进程异常（退出码 {rc}）', log_tail=tail)
            return

        pred = _pick_nnunet_prediction_nii(out)
        if not pred or not pred.is_file():
            _nnunet_set_job(job_id, status='error', progress=100, message='输出目录未找到预测 .nii.gz', log_tail='\n'.join(log_lines[-40:]))
            return

        meta = _finalize_nnunet_label(patient_id, case_id, pred, dpi, skip_png, username)
        _nnunet_set_job(job_id, status='done', progress=100, message='分割完成', log_tail='\n'.join(log_lines[-40:]), **meta)

    except Exception as e:
        traceback.print_exc()
        _nnunet_set_job(job_id, status='error', progress=100, message=str(e))


def scan_patient_image_folder(patient_id, nii_alias):
    user_root = get_user_upload_root()
    image_dir = user_root / patient_id / 'images' / nii_alias
    dim_mapping = {'Axial': 'Axial', 'Z': 'Axial','Coronal': 'Coronal', 'Y': 'Coronal','Sagittal': 'Sagittal', 'X': 'Sagittal'}
    image_paths = {'Axial': [], 'Coronal': [], 'Sagittal': [], 'X': [], 'Y': [], 'Z': []}
    if not image_dir.exists():
        return image_paths
    for dim_folder in image_dir.iterdir():
        if not dim_folder.is_dir():
            continue
        dim_name = dim_folder.name
        std_dim = dim_mapping.get(dim_name, dim_name)
        png_files = sorted([f for f in dim_folder.glob('*.png')],key=lambda x: int(re.search(r'(\d+)', x.name).group(1)) if re.search(r'(\d+)', x.name) else 0)
        rel_paths = [str(f.relative_to(user_root)) for f in png_files]
        image_paths[dim_name] = rel_paths
        if std_dim != dim_name:
            image_paths[std_dim] = rel_paths
    return image_paths

def get_min_max_paths(image_paths):
    min_max_paths = {}
    for dim in ['Axial', 'Coronal', 'Sagittal', 'X', 'Y', 'Z']:
        paths = image_paths.get(dim, [])
        if len(paths) == 0:
            min_max_paths[dim] = []
        elif len(paths) == 1:
            min_max_paths[dim] = [paths[0]]
        else:
            min_max_paths[dim] = [paths[0], paths[-1]]
    return min_max_paths

def update_patient_status(patient_id,status,file_path=None,ct_saver_result=None,add_mode=False,label_path=None,label_ct_saver_result=None,label_alias=None,nii_alias_override=None,ill_rate=None,radiomics_features=None,username=None):
    un = username if username is not None else session.get('username')
    ensure_user_files(un)
    patient_file, _ = get_user_data_files(un)

    with open(patient_file, 'r', encoding='utf-8') as f:
        patients = json.load(f)
    patient_found = False
    file_path_str = str(file_path) if file_path else None
    nii_alias = nii_alias_override
    if nii_alias is None and ct_saver_result and file_path_str:
        nii_basename = Path(file_path_str).stem
        nii_alias = Path(nii_basename).stem if nii_basename.endswith('.nii') else nii_basename
    image_paths_dict = {}
    failed_slices = []
    success_count = 0
    if ct_saver_result and file_path_str:
        user_root = get_user_upload_root(un)
        patient_root = user_root / patient_id
        ct_saver_result = convert_paths_to_relative(ct_saver_result, patient_root)
        for dim in ['X', 'Y', 'Z']:
            dim_data = ct_saver_result.get('dimensions', {}).get(dim, {})
            dim_paths = [s['path'] for s in dim_data.get('slices', [])]
            image_paths_dict[dim] = dim_paths
            med_dim_map = {'X': 'Sagittal', 'Y': 'Coronal', 'Z': 'Axial'}
            if dim in med_dim_map:
                image_paths_dict[med_dim_map[dim]] = dim_paths
        image_paths_dict = get_min_max_paths(image_paths_dict)
        failed_slices = ct_saver_result.get('failed', [])
        success_count = ct_saver_result.get('success_count', 0)
    for patient in patients:
        if patient['patientId'] == patient_id:
            patient_found = True
            patient['status'] = status
            patient['lastModified'] = datetime.now().isoformat()
            if 'labelPaths' not in patient:patient['labelPaths'] = {}
            if 'illRates' not in patient:patient['illRates'] = {}
            if 'illRateHistory' not in patient:patient['illRateHistory'] = {}
            if 'imagePathsDict' not in patient:patient['imagePathsDict'] = {}
            if 'filePaths' not in patient:patient['filePaths'] = []
            if 'radiomicsFeatures' not in patient:patient['radiomicsFeatures'] = {}
            if label_path and nii_alias:
                patient['labelPaths'][nii_alias] = str(label_path)
            if nii_alias:
                # 始终覆盖当前序列概率，避免沿用历史旧值造成“静态概率”错觉
                patient['illRates'][nii_alias] = ill_rate
                # 保留时间序列历史（同一 case 多次推理不覆盖）
                if nii_alias not in patient['illRateHistory'] or not isinstance(patient['illRateHistory'].get(nii_alias), list):
                    patient['illRateHistory'][nii_alias] = []
                history_item = {
                    "time": datetime.now().isoformat(),
                    "illRate": ill_rate
                }
                try:
                    pmodel_meta = (radiomics_features or {}).get('pmodel', {})
                    if isinstance(pmodel_meta, dict):
                        if pmodel_meta.get('specialId'):
                            history_item['specialId'] = pmodel_meta.get('specialId')
                        if pmodel_meta.get('generatedAt'):
                            history_item['generatedAt'] = pmodel_meta.get('generatedAt')
                except Exception:
                    pass
                patient['illRateHistory'][nii_alias].append(history_item)
                patient['illRateHistory'][nii_alias] = patient['illRateHistory'][nii_alias][-30:]
                # 同步维护推理元信息；若本次无结果则清空旧值，避免串样本
                if radiomics_features is not None:
                    patient['radiomicsFeatures'][nii_alias] = radiomics_features
                else:
                    patient['radiomicsFeatures'].pop(nii_alias, None)
            if file_path_str and (not add_mode or file_path_str not in patient['filePaths']):
                if add_mode:
                    patient['filePaths'].append(file_path_str)
                else:
                    patient['filePaths'] = [file_path_str]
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
                    patient['imagePathsDict'][nii_alias] = {**image_paths_dict,'failed': failed_slices,'success_count': success_count,'total_tasks': ct_saver_result.get('total_tasks', 0)}
            break
    if not patient_found:
        new_patient = {
            "id": str(int(datetime.now().timestamp())),
            "patientId": patient_id,
            "status": status,
            "filePaths": [file_path_str] if file_path_str else [],
            "imagePathsDict": {},
            "labelPaths": {},
            "illRates": {},
            "illRateHistory": {},
            "createdAt": datetime.now().isoformat(),
            "lastModified": datetime.now().isoformat()
        }
        if label_path and nii_alias:
            new_patient['labelPaths'][nii_alias] = str(label_path)
        if ill_rate is not None and nii_alias:
            new_patient['illRates'][nii_alias] = ill_rate
            new_patient['illRateHistory'] = {
                nii_alias: [{
                    "time": datetime.now().isoformat(),
                    "illRate": ill_rate
                }]
            }
        if radiomics_features is not None and nii_alias:
            new_patient['radiomicsFeatures'] = {nii_alias: radiomics_features}
            try:
                pmodel_meta = (radiomics_features or {}).get('pmodel', {})
                if isinstance(pmodel_meta, dict) and new_patient.get('illRateHistory', {}).get(nii_alias):
                    if pmodel_meta.get('specialId'):
                        new_patient['illRateHistory'][nii_alias][0]['specialId'] = pmodel_meta.get('specialId')
                    if pmodel_meta.get('generatedAt'):
                        new_patient['illRateHistory'][nii_alias][0]['generatedAt'] = pmodel_meta.get('generatedAt')
            except Exception:
                pass
        if ct_saver_result and nii_alias:
            new_patient['imagePathsDict'][nii_alias] = {**image_paths_dict,'failed': failed_slices,'success_count': success_count,'total_tasks': ct_saver_result.get('total_tasks', 0)}
        patients.append(new_patient)
    with open(patient_file, 'w', encoding='utf-8') as f:
        json.dump(patients, f, ensure_ascii=False, indent=2)
    return {"success": True, "nii_alias": nii_alias, "success_count": success_count, "failed_count": len(failed_slices)}

def get_patient_label_files(patient_id):
    user_root = get_user_upload_root()
    patient_root = user_root / patient_id
    image_dir = patient_root / 'images'
    label_info = []
    if image_dir.exists():
        for subdir in image_dir.iterdir():
            if subdir.is_dir():
                stat = subdir.stat()
                img_count = len(list(subdir.glob('**/*.png')))
                label_info.append({'path': str(subdir),'name': subdir.name,'alias': subdir.name,'label_alias': f"{subdir.name}-label",'image_count': img_count,'size': stat.st_size,'mtime': stat.st_mtime,'mtime_str': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')})
    label_dir = patient_root / 'label_files'
    if label_dir.exists():
        nii_files = [f for f in label_dir.glob('*') if f.is_file() and allowed_file(f.name)]
        if nii_files:
            stat = label_dir.stat()
            label_info.append({'path': str(label_dir),'name': 'label_files','alias': 'label_files','label_alias': 'label_files-all','image_count': len(nii_files),'size': stat.st_size,'mtime': stat.st_mtime,'mtime_str': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')})
    seen_paths = set()
    unique_label_info = []
    for item in label_info:
        if item['path'] not in seen_paths:
            seen_paths.add(item['path'])
            unique_label_info.append(item)
    unique_label_info.sort(key=lambda x: x['mtime'], reverse=True)
    return unique_label_info

def get_patient_nii_files(patient_id):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return []
    user_root = get_user_upload_root()
    med_dir = user_root / patient_id / 'nii_files'
    patient_root = user_root / patient_id

    def _to_alias(p: Path) -> str:
        return Path(p.stem).stem if p.stem.endswith('.nii') else p.stem

    def _push_if_valid(path_obj: Path, bucket: list, seen: set):
        if not path_obj or not path_obj.exists() or not path_obj.is_file() or not allowed_file(path_obj.name):
            return
        rp = str(path_obj.resolve())
        if rp in seen:
            return
        stat = path_obj.stat()
        bucket.append({
            'path': str(path_obj),
            'name': path_obj.name,
            'alias': _to_alias(path_obj),
            'size': stat.st_size,
            'mtime': stat.st_mtime,
            'mtime_str': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
        })
        seen.add(rp)

    file_info = []
    seen_paths = set()

    # 1) 兼容历史 patients.json 记录（绝对路径 / 相对路径 / 已迁移路径）
    for file_path in patient.get('filePaths', []):
        raw = str(file_path or '').strip()
        if not raw:
            continue
        p = Path(raw)
        candidates = []
        if p.is_absolute():
            candidates.append(p)
            # 目录迁移后兜底：按文件名回落到当前用户患者目录
            candidates.append(med_dir / p.name)
        else:
            # 旧数据可能保存为相对当前工作目录，或相对患者目录
            candidates.append((Path.cwd() / p))
            candidates.append(patient_root / p)
            candidates.append(med_dir / p.name)
        for c in candidates:
            if c.exists():
                _push_if_valid(c, file_info, seen_paths)
                break

    # 2) 强兜底：直接扫描患者 nii_files，保证“已上传即可再次分析”
    if med_dir.is_dir():
        for p in sorted(
            [f for f in med_dir.iterdir() if f.is_file() and allowed_file(f.name)],
            key=lambda n: n.stat().st_mtime,
            reverse=True
        ):
            _push_if_valid(p, file_info, seen_paths)

    file_info.sort(key=lambda x: x['mtime'], reverse=True)
    return file_info

def get_report_cache(patient_id, nii_alias, report_mode="detailed"):
    username = session.get('username')
    ensure_user_files(username)
    _, cache_file = get_user_data_files(username)
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        cache_key = f"{patient_id}_{nii_alias}_{report_mode}"
        return cache.get(cache_key, None)
    except:
        return None

def update_report_cache(patient_id, nii_alias, report_content, duration_sec=None, report_mode="detailed", extra_meta=None):
    username = session.get('username')
    ensure_user_files(username)
    _, cache_file = get_user_data_files(username)
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        cache_key = f"{patient_id}_{nii_alias}_{report_mode}"
        payload = {
            "report": report_content,
            "generateTime": datetime.now().isoformat(),
            "updateTime": datetime.now().isoformat(),
            "reportMode": report_mode
        }
        if duration_sec is not None:
            try:
                payload["durationSec"] = float(duration_sec)
            except Exception:
                pass
        if isinstance(extra_meta, dict):
            payload.update(extra_meta)
        cache[cache_key] = payload
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        return True
    except:
        return False


def _safe_percent(num: float, den: float, default=0.0, digits=2) -> float:
    try:
        if den <= 0:
            return float(default)
        return round((float(num) / float(den)) * 100, digits)
    except Exception:
        return float(default)


def build_dynamic_report_context(patient: dict, patient_id: str, nii_alias: str, image_data: dict,
                                 dim_stats: dict, ill_rate_pct: Optional[float], report_mode: str) -> dict:
    """
    构建用于提示词的动态统计上下文（随患者录入信息与处理结果实时变化）。
    """
    profile = patient.get('clinicalProfile', {}) if isinstance(patient.get('clinicalProfile'), dict) else {}
    chief = profile.get('chiefComplaint') or patient.get('chiefComplaint') or ''
    duration = profile.get('symptomDuration') or patient.get('symptomDuration') or ''
    first_visit = profile.get('firstVisit') or patient.get('firstVisit') or ''

    success_count = int(image_data.get('success_count', 0) or 0)
    failed_count = len(image_data.get('failed', []) or [])
    total_tasks = int(image_data.get('total_tasks', 0) or 0)
    if total_tasks <= 0:
        total_tasks = success_count + failed_count

    process_success_rate = _safe_percent(success_count, total_tasks, default=0.0, digits=2)
    process_failed_rate = _safe_percent(failed_count, total_tasks, default=0.0, digits=2)

    core_fields = {
        "姓名": patient.get('name'),
        "年龄": patient.get('age'),
        "性别": patient.get('gender'),
        "扫描类型": patient.get('scanType'),
        "主诉": chief,
        "症状持续时间": duration,
        "首次就诊": first_visit,
        "临床备注": patient.get('customNotes')
    }
    filled_count = 0
    for _, v in core_fields.items():
        text = str(v).strip() if v is not None else ''
        if text and text.lower() not in ('unknown', 'none', 'null', 'nan'):
            filled_count += 1
    completeness_pct = _safe_percent(filled_count, len(core_fields), default=0.0, digits=1)

    if ill_rate_pct is None:
        risk_grade = "风险待评估"
        followup_priority = "中"
    elif ill_rate_pct >= 70:
        risk_grade = "高风险"
        followup_priority = "高"
    elif ill_rate_pct >= 40:
        risk_grade = "中风险"
        followup_priority = "中"
    else:
        risk_grade = "低风险"
        followup_priority = "低"

    report_history = {"totalReports": 0, "briefReports": 0, "detailedReports": 0, "lastMode": report_mode}
    try:
        _, cache_file = get_user_data_files(session.get('username'))
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        prefix = f"{patient_id}_"
        for k, item in (cache or {}).items():
            if not str(k).startswith(prefix):
                continue
            report_history["totalReports"] += 1
            mode = item.get("reportMode") if isinstance(item, dict) else None
            if mode == "brief":
                report_history["briefReports"] += 1
            elif mode == "detailed":
                report_history["detailedReports"] += 1
            if mode in ("brief", "detailed"):
                report_history["lastMode"] = mode
    except Exception:
        pass

    axial = int(dim_stats.get('Axial', 0) or 0)
    coronal = int(dim_stats.get('Coronal', 0) or 0)
    sagittal = int(dim_stats.get('Sagittal', 0) or 0)
    total_slices = axial + coronal + sagittal

    return {
        "信息完整度": {
            "核心字段填充率": f"{completeness_pct}%",
            "已填写字段数": filled_count,
            "总字段数": len(core_fields),
            "提示": "若填充率<60%，报告需强调信息不足导致的不确定性"
        },
        "动态影像统计": {
            "nii_alias": nii_alias,
            "切片总数(三平面)": total_slices,
            "轴向切片数": axial,
            "冠状切片数": coronal,
            "矢状切片数": sagittal,
            "处理任务总数": total_tasks,
            "处理成功数": success_count,
            "处理失败数": failed_count,
            "处理成功率": f"{process_success_rate}%",
            "处理失败率": f"{process_failed_rate}%"
        },
        "动态风险统计": {
            "综合风险等级": risk_grade,
            "推断随访优先级": followup_priority,
            "发病概率(%)": f"{ill_rate_pct}%" if ill_rate_pct is not None else "未计算"
        },
        "历史报告覆盖": report_history
    }

def overlay_ct_and_label(ct_img_path: str, label_img_path: str, alpha: float = 0.5) -> Image.Image:
    ct_img = Image.open(ct_img_path).convert('RGB')
    try:
        label_img = Image.open(label_img_path).convert('RGBA')
    except:
        return ct_img
    if label_img.size != ct_img.size:
        label_img = label_img.resize(ct_img.size, Image.Resampling.LANCZOS)
    label_rgb, label_alpha = label_img.split()[:3], label_img.split()[3]
    label_alpha = label_alpha.point(lambda p: int(p * alpha))
    label_img = Image.merge('RGBA', label_rgb + (label_alpha,))
    combined = Image.new('RGB', ct_img.size)
    combined.paste(ct_img, (0, 0))
    combined.paste(label_img, (0, 0), mask=label_img)
    return combined


# ======================== 登录路由 ========================
@app.route('/')
def login_page():
    # ==============================================
    # 【重要开关】注释下面这行 → 每次都必须登录！
    # 取消注释 → 保留session，可自动登录
    # session.clear()  # 每次打开登录页都清空session（强制重新登录）
    # ==============================================

    # 修复：严格判断登录
    if 'username' in session and 'user_id' in session:
        return redirect('/dashboard')
    return render_template('登录界面.html')

@app.route('/api/login', methods=['POST'])
@error_handler
def api_login():
    data = request.get_json()
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()
    if not username or not password:
        return jsonify({"success": False, "message": "请输入账号密码"})
    ok, user = check_user(username, password)
    if ok:
        session['user_id'] = user['username']
        session['username'] = user['username']
        # 登录时自动创建用户文件
        ensure_user_files(username)
        return jsonify({"success": True, "token": "login_success", "userId": user['username']})
    return jsonify({"success": False, "message": "账号或密码错误"})


@app.route('/api/register', methods=['POST'])
@error_handler
def api_register():
    data = request.get_json()
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()
    department = data.get('department', '').strip()  # 👈 新增接收科室

    # 验证
    if len(username) < 2 or len(password) < 3:
        return jsonify({"success": False, "message": "账号≥2位，密码≥3位"}), 400
    if not department:
        return jsonify({"success": False, "message": "请输入科室/身份"}), 400

    if user_exists(username):
        return jsonify({"success": False, "message": "账号已存在"}), 400

    # 保存用户（新增科室）
    users = load_users()
    users.append({
        "username": username,
        "password": encrypt_password(password),
        "department": department,  # 👈 保存科室
        "created_at": datetime.now().isoformat()
    })
    save_users(users)

    # 自动创建用户文件
    ensure_user_files(username)
    return jsonify({"success": True, "message": "注册成功"}), 200

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')


@app.route('/api/logout', methods=['POST'])
@login_required
def api_logout():
    """前端 Ajax 退出登录接口。"""
    session.clear()
    return jsonify({"success": True, "message": "已退出登录"}), 200


# ======================== 主页面 ========================
@app.route('/dashboard')
@login_required
def index():
    return render_template('统计面板.html')

@app.route('/product-intro')
@app.route('/product_intro')
@app.route('/intro')
def product_intro():
    return render_template('product_intro.html')


@app.route('/team-logo')
def team_logo():
    """前端统一团队 Logo 入口，避免模板里写绝对磁盘路径。"""
    if TEAM_LOGO_PATH.exists():
        return send_file(str(TEAM_LOGO_PATH), mimetype='image/png')
    return jsonify({"success": False, "message": "团队 Logo 不存在"}), 404


# ======================== 业务接口 ========================
@app.route('/submit-patient', methods=['POST'])
@login_required
@error_handler
def submit_patient():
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
        "chiefComplaint": data.get("chiefComplaint", "").strip(),
        "symptomDuration": data.get("symptomDuration", "").strip(),
        "firstVisit": data.get("firstVisit", "").strip(),
        "customNotes": data.get("customNotes", "").strip(),
        "clinicalProfile": {
            "chiefComplaint": data.get("chiefComplaint", "").strip(),
            "symptomDuration": data.get("symptomDuration", "").strip(),
            "firstVisit": data.get("firstVisit", "").strip()
        },
        "scanType": data.get("scanType", "CT 胰腺"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "status": "待上传文件",
        "filePaths": [],
        "imagePathsDict": {},
        "labelPaths": {},
        "illRates": {},
        "illRateHistory": {},
        "createdAt": datetime.now().isoformat(),
        "lastModified": datetime.now().isoformat()
    }
    patients = get_all_patients()
    if any(p['patientId'] == record['patientId'] for p in patients):
        return jsonify({"success": False, "message": "该患者ID已存在！"}), 400
    create_patient_directories(record['patientId'])

    username = session.get('username')
    patient_file, _ = get_user_data_files(username)
    with open(patient_file, 'r', encoding='utf-8') as f:
        all_p = json.load(f)
    all_p.append(record)
    with open(patient_file, 'w', encoding='utf-8') as f:
        json.dump(all_p, f, ensure_ascii=False, indent=2)
    return jsonify({"success": True, "message": "患者信息已保存！", "patientId": record['patientId']}), 200

@app.route('/get-slice-range/<patient_id>/<nii_alias>', methods=['GET'])
@login_required
@error_handler
def get_slice_range(patient_id, nii_alias):
    dimension = request.args.get('dimension', 'Axial')
    try:
        center = int(request.args.get('center', 0))
    except:
        return jsonify({"success": False, "message": "center必须为整数"}), 400
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404
    image_paths = scan_patient_image_folder(patient_id, nii_alias)
    dim_paths = image_paths.get(dimension, [])
    total = len(dim_paths)
    start = max(0, center - 10)
    end = min(total, center + 11)
    slice_range = dim_paths[start:end]
    return jsonify({"success": True,"patientId": patient_id,"niiAlias": nii_alias,"dimension": dimension,"center": center,"sliceRange": slice_range,"startIndex": start,"endIndex": end,"totalSlices": total,"requestedRange": [center - 10, center + 10]}), 200

@app.route('/get-patients', methods=['GET'])
@login_required
@error_handler
def get_patients():
    patients = get_all_patients()
    patients.sort(key=lambda x: x.get('createdAt', ''), reverse=True)
    return jsonify(patients), 200


@app.route('/api/realtime-metrics', methods=['GET'])
@login_required
@error_handler
def realtime_metrics():
    """
    返回仪表板/报告页实时指标（基于当前用户真实数据，不做前端随机）。
    """
    now = datetime.now()
    today_start = datetime(now.year, now.month, now.day)
    yesterday_start = today_start - timedelta(days=1)
    week_start = today_start - timedelta(days=today_start.weekday())

    patients = get_all_patients()
    username = session.get('username')
    ensure_user_files(username)
    _, cache_file = get_user_data_files(username)

    processed_today = 0
    processed_yesterday = 0
    pending_scans = 0
    week_processed = 0
    total_tasks_list = []
    patients_with_images = 0
    patients_with_report = 0
    week_daily = [0, 0, 0, 0, 0, 0]  # 最近6天（含今天）

    for p in patients:
        image_dict = p.get('imagePathsDict', {}) or {}
        has_images = bool(image_dict)
        status = str(p.get('status', '') or '')
        dt = _parse_iso_datetime(p.get('lastModified')) or _parse_iso_datetime(p.get('createdAt'))
        if not has_images or ('待' in status and '完成' not in status):
            pending_scans += 1

        if has_images:
            patients_with_images += 1
            for v in image_dict.values():
                tt = int(v.get('total_tasks', 0) or 0)
                if tt > 0:
                    total_tasks_list.append(tt)

        if dt:
            if has_images and dt >= today_start:
                processed_today += 1
            if has_images and yesterday_start <= dt < today_start:
                processed_yesterday += 1
            if has_images and dt >= week_start:
                week_processed += 1
            days_ago = (today_start - datetime(dt.year, dt.month, dt.day)).days
            if has_images and 0 <= days_ago < 6:
                week_daily[5 - days_ago] += 1

    # 统计当前账号仍在排队/运行中的自动分割任务（实时任务态）
    with _nnunet_jobs_lock:
        active_seg_jobs = sum(
            1
            for j in _nnunet_jobs.values()
            if j.get('username') == username and j.get('status') in ('queued', 'running')
        )

    pending_scans += active_seg_jobs

    # 报告缓存统计（生成时长 + 覆盖率）
    report_durations = []
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        for k, item in (cache or {}).items():
            if isinstance(item, dict):
                d = item.get('durationSec')
                if d is not None:
                    try:
                        report_durations.append(float(d))
                    except Exception:
                        pass
        patients_with_report = len(set(k.split('_', 1)[0] for k in (cache or {}).keys()))
    except Exception:
        pass

    # “平均分析时间（分钟）”：基于实际切片任务量估算（约 120 task/min）
    if total_tasks_list:
        avg_analysis_minutes = max(1, round((sum(total_tasks_list) / len(total_tasks_list)) / 120))
    else:
        avg_analysis_minutes = 0

    if report_durations:
        avg_report_seconds = max(1, round(sum(report_durations) / len(report_durations)))
    else:
        avg_report_seconds = 0

    if patients_with_images > 0:
        coverage_pct = round((patients_with_report / patients_with_images) * 100)
    else:
        coverage_pct = 0

    if processed_yesterday > 0:
        done_delta_pct = round(((processed_today - processed_yesterday) / processed_yesterday) * 100)
    else:
        done_delta_pct = 0

    # 让柱状图最少可见高度（纯展示）
    week_bars = [max(4, min(22, v * 3 + 4)) for v in week_daily]

    return jsonify({
        "success": True,
        "dashboard": {
            "pendingScans": pending_scans,
            "activeSegJobs": active_seg_jobs,
            "completedToday": processed_today,
            "doneDeltaPct": done_delta_pct,
            "avgAnalysisMinutes": avg_analysis_minutes,
        },
        "reports": {
            "weekProcessed": week_processed,
            "avgReportSeconds": avg_report_seconds,
            "coveragePct": coverage_pct,
            "weekBars": week_bars,
        },
        "updatedAt": now.isoformat()
    }), 200

@app.route('/get-patient-nii-files/<patient_id>', methods=['GET'])
@login_required
@error_handler
def get_patient_nii_files_api(patient_id):
    nii_files = get_patient_nii_files(patient_id)
    return jsonify({"success": True,"patientId": patient_id,"files": nii_files,"hasFiles": len(nii_files) > 0}), 200

@app.route('/get-patient-label-files/<patient_id>', methods=['GET'])
@login_required
@error_handler
def get_patient_label_files_api(patient_id):
    label_files = get_patient_label_files(patient_id)
    return jsonify({"success": True,"patientId": patient_id,"files": label_files,"hasFiles": len(label_files) > 0}), 200


@app.route('/generate-report', methods=['POST'])
@login_required
@error_handler
def generate_report():
    # 报告生成功能强制走 DeepSeek 配置（独立于其它聊天/模型配置）
    try:
        report_llm = LLMClient(
            provider="openai",
            api_key=os.getenv("LLM_API_KEY"),
            base_url="https://api.deepseek.com/v1",
            model_name=os.getenv("LLM_MODEL_ID", "deepseek-chat")
        )
    except Exception as e:
        return jsonify({"success": False, "message": f"报告LLM初始化失败: {str(e)}"}), 500

    data = request.get_json(silent=True) or {}
    patient_id = data.get('patientId')
    nii_alias = data.get('niiAlias')
    report_mode = (data.get('reportMode') or 'detailed').strip().lower()
    force_refresh = str(data.get('forceRefresh', 'true')).strip().lower() in ('1', 'true', 'yes', 'on')
    if report_mode not in ('brief', 'detailed'):
        report_mode = 'detailed'

    if not patient_id or not nii_alias:
        return jsonify({"success": False, "message": "缺少参数"}), 400

    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    inference_payload = (patient.get('radiomicsFeatures', {}) or {}).get(nii_alias)
    pmodel_meta_early = {}
    if isinstance(inference_payload, dict):
        pmodel_meta_early = inference_payload.get('pmodel', {}) if isinstance(inference_payload.get('pmodel', {}), dict) else {}
    ill_rate_raw_early = patient.get('illRates', {}).get(nii_alias)
    model_prob_early = pmodel_meta_early.get('modelProbability')
    # 缓存上下文签名绑定患者更新时间 + 序列 + 模式 + 概率 + 推理样本ID
    context_tag = f"{patient.get('lastModified', '')}|{nii_alias}|{report_mode}|ill:{ill_rate_raw_early}|sid:{pmodel_meta_early.get('specialId', '')}|dynamic_v2"

    # 1. 先查缓存（仅在上下文签名一致时命中）
    cached_report = get_report_cache(patient_id, nii_alias, report_mode=report_mode)

    # ==============================================
    # 【关键修复】无论是否缓存，都强制写入一次！
    # ==============================================
    if (not force_refresh) and cached_report and cached_report.get("contextTag") == context_tag:
        report = cached_report["report"]
        image_paths = scan_patient_image_folder(patient_id, nii_alias)
        dim_stats = {
            'Axial': len(image_paths.get('Axial', [])),
            'Coronal': len(image_paths.get('Coronal', [])),
            'Sagittal': len(image_paths.get('Sagittal', []))
        }
        image_data = patient.get('imagePathsDict', {}).get(nii_alias, {})
        ill_rate_raw = patient.get('illRates', {}).get(nii_alias)
        pmodel_meta = {}
        if isinstance(inference_payload, dict):
            pmodel_meta = inference_payload.get('pmodel', {}) if isinstance(inference_payload.get('pmodel', {}), dict) else {}
        ill_rate_float = None
        try:
            if ill_rate_raw is not None and str(ill_rate_raw) != '':
                ill_rate_float = float(ill_rate_raw)
        except Exception:
            ill_rate_float = None
        if ill_rate_float is None:
            try:
                if model_prob_early is not None and str(model_prob_early) != '':
                    ill_rate_float = float(model_prob_early)
            except Exception:
                ill_rate_float = None
        if ill_rate_float is not None:
            ill_rate_pct = round(ill_rate_float * 100, 2) if ill_rate_float <= 1 else round(ill_rate_float, 2)
        else:
            ill_rate_pct = None
        dynamic_stats = build_dynamic_report_context(
            patient=patient,
            patient_id=patient_id,
            nii_alias=nii_alias,
            image_data=image_data,
            dim_stats=dim_stats,
            ill_rate_pct=ill_rate_pct,
            report_mode=report_mode
        )
        prediction_insights = build_prediction_insights(
            patient=patient,
            nii_alias=nii_alias,
            ill_rate_pct=ill_rate_pct,
            pmodel_meta=pmodel_meta
        )
        # 实时写入（修复点）
        write_report_to_markdown(patient_id, nii_alias, report)
        # 记录一次报告阶段的时间点，保障时序视图可见连续点
        append_timeline_point(
            patient_id=patient_id,
            nii_alias=nii_alias,
            ill_rate_raw=ill_rate_raw if ill_rate_raw is not None else model_prob_early,
            pmodel_meta=pmodel_meta,
            source="report_cache"
        )

        return jsonify({
            "success": True,
            "report": report,
            "generateTime": cached_report["generateTime"],
            "updateTime": cached_report["updateTime"],
            "patientId": patient_id,
            "niiAlias": nii_alias,
            "reportMode": report_mode,
            "contextTag": context_tag,
            "dynamicStats": dynamic_stats,
            "inferenceMeta": pmodel_meta,
            "predictionInsights": prediction_insights,
            "fromCache": True,
            "durationSec": cached_report.get("durationSec")
        }), 200

    # 2. 无缓存 → 新生成

    # 构建提示词（患者录入信息 + 预测结果 + 影像处理统计）
    image_paths = scan_patient_image_folder(patient_id, nii_alias)
    dim_stats = {
        'Axial': len(image_paths.get('Axial', [])),
        'Coronal': len(image_paths.get('Coronal', [])),
        'Sagittal': len(image_paths.get('Sagittal', []))
    }
    image_data = patient.get('imagePathsDict', {}).get(nii_alias, {})
    success_count = image_data.get('success_count', 0)
    failed_count = len(image_data.get('failed', []))
    label_files = get_patient_label_files(patient_id)
    inference_payload = (patient.get('radiomicsFeatures', {}) or {}).get(nii_alias)
    pmodel_meta = {}
    if isinstance(inference_payload, dict):
        pmodel_meta = inference_payload.get('pmodel', {}) if isinstance(inference_payload.get('pmodel', {}), dict) else {}

    ill_rate_raw = patient.get('illRates', {}).get(nii_alias)
    ill_rate_float = None
    try:
        if ill_rate_raw is not None and str(ill_rate_raw) != '':
            ill_rate_float = float(ill_rate_raw)
    except Exception:
        ill_rate_float = None
    if ill_rate_float is None:
        try:
            model_prob = pmodel_meta.get('modelProbability')
            if model_prob is not None and str(model_prob) != '':
                ill_rate_float = float(model_prob)
        except Exception:
            ill_rate_float = None

    if ill_rate_float is not None:
        ill_rate_pct = round(ill_rate_float * 100, 2) if ill_rate_float <= 1 else round(ill_rate_float, 2)
        if ill_rate_pct >= 70:
            inferred_disease = "重症急性胰腺炎（高风险）"
        elif ill_rate_pct >= 40:
            inferred_disease = "急性胰腺炎（中风险）"
        else:
            inferred_disease = "急性胰腺炎（低风险）"
    else:
        ill_rate_pct = None
        inferred_disease = "胰腺相关病变待分层评估"

    # 前端若主动传入病种，优先使用
    input_disease = (data.get('disease') or data.get('diagnosis') or '').strip()
    disease_for_report = input_disease if input_disease else inferred_disease
    profile_dict = patient.get('clinicalProfile', {})
    if not isinstance(profile_dict, dict):
        profile_dict = {}

    patient_json_data = {
        "患者基本信息": {
            "姓名": patient.get('name', '未知'),
            "年龄": patient.get('age', '未知'),
            "性别": patient.get('gender', '未知'),
            "扫描类型": patient.get('scanType', 'CT 胰腺'),
            "录入备注": patient.get('customNotes', '未提供')
        },
        "患者录入临床信息": {
            "主诉": patient.get('chiefComplaint', profile_dict.get('chiefComplaint', '当前资料未提供')) or '当前资料未提供',
            "症状持续时间": patient.get('symptomDuration', profile_dict.get('symptomDuration', '当前资料未提供')) or '当前资料未提供',
            "是否首次就诊": patient.get('firstVisit', profile_dict.get('firstVisit', '当前资料未提供')) or '当前资料未提供'
        },
        "病种输入": disease_for_report,
        "预测结果": {
            "ill_rate_raw": ill_rate_raw if ill_rate_raw is not None else "未计算",
            "ill_rate_percent": f"{ill_rate_pct}%" if ill_rate_pct is not None else "未计算",
            "风险分层": inferred_disease
        },
        "模型推理链路": {
            "模型来源": "本地 Pmodel 大模型（LightGBM + Pyradiomics）",
            "推理样本ID(SpecialID)": pmodel_meta.get('specialId', '当前资料未提供'),
            "特征数量": pmodel_meta.get('featureCount', '当前资料未提供'),
            "合并特征CSV": pmodel_meta.get('mergedFeatureCsv', pmodel_meta.get('rawFeatureCsv', '当前资料未提供')),
            "医生级合并特征池CSV": pmodel_meta.get('doctorMergedFeaturePoolCsv', pmodel_meta.get('doctorFeaturePoolCsv', '当前资料未提供'))
        },
        "影像处理统计": {
            "nii_alias": nii_alias,
            "成功切片": success_count,
            "失败切片": failed_count,
            "轴向切片数": dim_stats.get('Axial', 0),
            "冠状切片数": dim_stats.get('Coronal', 0),
            "矢状切片数": dim_stats.get('Sagittal', 0),
            "可用标注文件数": len(label_files)
        },
        "随访相关时间": {
            "创建时间": patient.get('createdAt', '未知'),
            "最近更新时间": patient.get('lastModified', '未知')
        }
    }
    dynamic_stats = build_dynamic_report_context(
        patient=patient,
        patient_id=patient_id,
        nii_alias=nii_alias,
        image_data=image_data,
        dim_stats=dim_stats,
        ill_rate_pct=ill_rate_pct,
        report_mode=report_mode
    )
    prediction_insights = build_prediction_insights(
        patient=patient,
        nii_alias=nii_alias,
        ill_rate_pct=ill_rate_pct,
        pmodel_meta=pmodel_meta
    )
    patient_json_data["动态统计摘要"] = dynamic_stats
    patient_json_data["预测信息汇总"] = prediction_insights

    if report_mode == 'brief':
        output_structure = """# Output Format & Structure（必须使用 Markdown）
1. **病情评估摘要（门诊简版）**：3-5条要点，突出风险等级与当前关键问题。
2. **当前治疗与诊疗路径（48小时内）**：按“立即执行/今日复评”条目化给出。
3. **预后与随访计划（简版）**：给出复诊时间点、复查项目、危险信号。
4. **医学免责声明**：必须保留。"""
    else:
        output_structure = """# Output Format & Structure（必须使用 Markdown）
1. **病情评估要点概览**：结合输入数据说明当前病情严重度/风险等级（若无法分期需说明依据不足）。
2. **标准治疗与诊疗方案 (Standard of Care)**：
   - 第一线干预措施（药物、补液或手术）
   - 营养支持建议
   - 并发症预防性处理
3. **最新指南参考**：指出该方案参考的国际主流指南。
4. **预后评估 (Prognosis)**：
   - 关键预后因子（Prognostic Indicators）
   - 复发率或生存率的统计学参考
5. **后续随访建议**：长期监控频率与复查项目。"""

    prompt = f"""# Role
你是一位拥有20年临床经验的消化内科首席医师及胰腺外科专家。你擅长依据最新的国际医学指南（如 IAP/APA, NCCN, 或 ESPEN）撰写结构严谨、逻辑清晰的诊疗方案。

# Task
请针对【输入病症：{disease_for_report}】生成一份专业的标准治疗与预后评估报告。

# Clinical Context（系统自动注入，必须作为报告依据）
{json.dumps(patient_json_data, ensure_ascii=False, indent=2)}

{output_structure}

# Constraints & Tone
- 中文输出，语气专业、严谨、客观，聚焦治疗与诊疗路径，不写“影像诊断报告体裁”。
- 严禁脱离输入数据杜撰患者特异信息；若信息缺失，请明确写“当前资料未提供”。
- 可引用临床共识范围内的常见阈值/策略，但避免伪造具体文献条目编号。
- 需优先引用“动态统计摘要”中的客观指标（完整度、处理成功率、风险等级）给出可执行建议。
- 需将“模型推理链路”中的 SpecialID 与分箱结果视为主要证据来源之一。
- 必须区分“一次预测（模型直接输出）”与“二次预测（基于一次预测的时序外推）”，并明确二次预测仅作趋势参考。
- 报告末尾必须包含：
  **医学免责声明：本建议仅供参考，具体方案须由主管医生制定。**
"""

    try:
        t0 = time.time()
        response = report_llm.invoke([{"role": "user", "content": prompt}])
        if not response or len(response.strip()) < 20:
            response = f"CT处理完成，成功{success_count}张、失败{failed_count}张。"
        duration_sec = max(0.1, time.time() - t0)

        # 更新缓存
        update_report_cache(
            patient_id,
            nii_alias,
            response,
            duration_sec=duration_sec,
            report_mode=report_mode,
            extra_meta={"contextTag": context_tag}
        )

        # ==============================================
        # 【关键】新生成也写入
        # ==============================================
        write_report_to_markdown(patient_id, nii_alias, response)
        append_timeline_point(
            patient_id=patient_id,
            nii_alias=nii_alias,
            ill_rate_raw=ill_rate_raw if ill_rate_raw is not None else pmodel_meta.get('modelProbability'),
            pmodel_meta=pmodel_meta,
            source="report_fresh"
        )

        return jsonify({
            "success": True,
            "report": response,
            "generateTime": datetime.now().isoformat(),
            "updateTime": datetime.now().isoformat(),
            "patientId": patient_id,
            "niiAlias": nii_alias,
            "reportMode": report_mode,
            "contextTag": context_tag,
            "dynamicStats": dynamic_stats,
            "inferenceMeta": pmodel_meta,
            "predictionInsights": prediction_insights,
            "fromCache": False,
            "durationSec": round(duration_sec, 2)
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"生成失败: {str(e)}",
            "report": f"报告生成失败"
        }), 500

@app.route('/chat-with-report', methods=['POST'])
@login_required
@error_handler
def chat_with_report():
    if llm is None:
        return jsonify({"success": False, "message": "LLM 未启用"}), 500

    data = request.get_json()
    patient_id = data.get('patientId')
    message = data.get('message')
    if not patient_id or not message:
        return jsonify({"success": False, "message": "参数缺失"}), 400

    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    # ======================
    # 保存用户消息
    # ======================
    save_chat_message(patient_id, "user", message)

    # ======================
    # 加载历史对话
    # ======================
    history = load_chat_history(patient_id)

    patient_json = {
        "患者信息": {
            "姓名": patient.get('name'),
            "年龄": patient.get('age'),
            "性别": patient.get('gender'),
            "扫描类型": patient.get('scanType')
        },
        "影像状态": {
            "成功切片": next(iter(patient.get('imagePathsDict', {}).values()), {}).get('success_count', 0),
            "失败切片": len(next(iter(patient.get('imagePathsDict', {}).values()), {}).get('failed', [])),
            "重症率": next(iter(patient.get('illRates', {}).values()), '未计算')
        }
    }

    # ======================
    # 带历史对话提问
    # ======================
    prompt = f"""你是胰腺CT专业医师。
以下是【患者历史对话】：
{history}

----------------
患者数据：{json.dumps(patient_json, ensure_ascii=False)}
当前问题：{message}
请直接回答。"""

    try:
        reply = llm.invoke([{"role": "user", "content": prompt}])

        # ======================
        # 保存AI回复
        # ======================
        save_chat_message(patient_id, "assistant", reply)

        return jsonify({
            "success": True,
            "reply": reply,
            "patientId": patient_id
        })
    except Exception as e:
        return jsonify({"success": False, "message": f"出错：{str(e)}"}), 500

@app.route('/get-patient-images/<patient_id>/<nii_alias>', methods=['GET'])
@login_required
@error_handler
def get_patient_images(patient_id, nii_alias):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404
    label_alias = request.args.get('label_alias', '')
    ct_image_paths = scan_patient_image_folder(patient_id, nii_alias)
    all_label_paths = {}
    for alias, img_data in patient.get('imagePathsDict', {}).items():
        for dim in ['Axial', 'Coronal', 'Sagittal']:
            if dim not in all_label_paths:
                all_label_paths[dim] = []
            all_label_paths[dim].extend(img_data.get(dim, []))
    for dim in all_label_paths:
        all_label_paths[dim] = list(set(all_label_paths[dim]))
    def filter_valid(data):
        res = {}
        for d in ['Axial', 'Coronal', 'Sagittal']:
            res[d] = [p for p in data.get(d, []) if isinstance(p, str)]
        return res
    ct = filter_valid(ct_image_paths)
    lb = filter_valid(all_label_paths)
    all_ct = sum(ct.values(), [])
    img_data = patient.get('imagePathsDict', {}).get(nii_alias, {})
    return jsonify({"success": True,"patientId": patient_id,"niiAlias": nii_alias,"labelAlias": label_alias or "all_labels","imagesByDimension": ct,"labelImagesByDimension": lb,"hasLabelImages": bool(lb.get('Axial')),"successCount": img_data.get('success_count', 0),"failedCount": len(img_data.get('failed', [])),"totalTasks": img_data.get('total_tasks', 0),"hasImages": len(all_ct) > 0,"images": all_ct}), 200

@app.route('/upload-nii', methods=['POST'])
@login_required
@error_handler
def upload_nii():
    if 'file' not in request.files or 'patientId' not in request.form:
        return jsonify({"success": False, "message": "缺少参数"}), 400
    file = request.files['file']
    patient_id = request.form['patientId'].strip()
    dpi = int(request.form.get('dpi', CT_SAVER_DPI))
    auto_segment = request.form.get('auto_segment', 'false').lower() == 'true'
    defer_nnunet = _form_truthy(request.form, 'defer_nnunet_predict')

    if file.filename == '':
        return jsonify({"success": False, "message": "未选择文件"}), 400

    if file and allowed_file(file.filename):
        dirs = create_patient_directories(patient_id)
        med_dir = dirs['med']
        original = secure_filename(file.filename) or 'upload'
        lower = original.lower()
        if lower.endswith('.nii.gz'):
            tmp_suffix = '.nii.gz'
        elif lower.endswith('.nrrd'):
            tmp_suffix = '.nrrd'
        elif lower.endswith('.nii'):
            tmp_suffix = '.nii'
        else:
            tmp_suffix = Path(original).suffix or '.nii'

        case_id = resolve_nnunet_case_id(patient_id, file.filename)
        filename = f"case_{case_id}_0000.nii.gz"
        path = med_dir / filename

        fd, tmp_name = tempfile.mkstemp(suffix=tmp_suffix)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            file.save(str(tmp_path))
            write_volume_as_nnunet_nii_gz(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)

        ct_alias = f"case_{case_id}_0000"
        label_alias = f"case_{case_id}-label"
        label_path = None
        ill_rate = None
        features = None
        label_result = None

        skip_png = _form_truthy(request.form, 'skip_png_slices', env_fallback='SKIP_PNG_ON_UPLOAD')

        # ==============================================
        # 【修复 1】自动分割：全监督（磁盘已有 Label）立即计算；半监督演示则延后 nnUNet 按钮
        # ==============================================
        pending_nnunet = bool(auto_segment and defer_nnunet)
        if auto_segment and not defer_nnunet:
            try:
                label_path, ill_rate, features = label_generation.copy_file_by_name(str(path), username=session.get('username'))

                if not skip_png and label_path and Path(label_path).exists():
                    user_root = get_user_upload_root()
                    label_result = ct_saver.generate_medical_images(
                        str(label_path),
                        patient_id,
                        user_root,
                        dpi=dpi
                    )
                    print(f"✅ Label 图片生成成功：{label_path}")
                elif skip_png and label_path:
                    print(f"✅ 已跳过 Label PNG 切片（skip_png_slices / SKIP_PNG_ON_UPLOAD）")
            except Exception as e:
                print(f"❌ Label 处理失败：{e}")
        elif pending_nnunet:
            print('ℹ️ 已勾选自动分割且本次未上传 Label：跳过 copy_file；请在界面点击「启动自动分割」运行 nnUNetv2_predict')
        else:
            # 自动分割未开启时，若已有同 case 的 label，仍执行一次动态模型推理，避免出现静态旧结果
            existing_label = dirs['label'] / f"case_{case_id}.nii.gz"
            if existing_label.exists():
                try:
                    label_path, ill_rate, features = label_generation.copy_file_by_name(str(path), username=session.get('username'))
                    print(f"✅ 复用已有 Label 完成 Pmodel 推理：{existing_label.name}")
                except Exception as e:
                    print(f"⚠️ 复用已有 Label 推理失败：{e}")

        # ==============================================
        # 【修复 2】生成 CT PNG 切片（可与 Niivue 解耦；跳过则仅保存体数据）
        # ==============================================
        ct_result = None
        try:
            user_root = get_user_upload_root()
            if not skip_png:
                ct_result = ct_saver.generate_medical_images(str(path), patient_id, user_root, dpi=dpi)
            else:
                print("ℹ️ 已跳过 CT PNG 切片生成（Niivue 仅需 nii.gz，不需 png 预览图）")

            update = update_patient_status(
                patient_id=patient_id,
                status="已上传待分析",
                file_path=path,
                ct_saver_result=ct_result,
                add_mode=True,
                label_path=label_path,
                nii_alias_override=ct_alias,
                ill_rate=ill_rate,
                radiomics_features=features
            )

            if label_result:
                update_patient_status(
                    patient_id=patient_id,
                    status="已上传待分析",
                    file_path=label_path,
                    ct_saver_result=label_result,
                    add_mode=True,
                    nii_alias_override=label_alias
                )

            return jsonify({
                "success": True,
                "message": "上传成功" + ("（未生成 PNG 切片）" if skip_png else ""),
                "filePath": str(path),
                "fileName": filename,
                "originalFileName": original,
                "fileAlias": ct_alias,
                "labelAlias": label_alias,
                "hasLabel": label_path is not None,
                "illRate": ill_rate,
                "modelReady": ill_rate is not None,
                "modelMessage": "Pmodel 大模型已完成推理" if ill_rate is not None else "Pmodel 大模型未返回有效概率",
                "patientId": patient_id,
                "caseId": case_id,
                "autoSegment": auto_segment,
                "pendingNnunet": pending_nnunet,
                "pngSlicesGenerated": not skip_png,
                "imageStats": {
                    "successCount": update['success_count'],
                    "failedCount": update['failed_count'],
                    "dpi": dpi
                }
            }), 200
        except Exception as e:
            print(f"CT 处理失败：{e}")

        return jsonify({"success": True, "message": "上传成功，元数据写入可能不完整"}), 200

@app.route('/upload-label', methods=['POST'])
@login_required
@error_handler
def upload_label():
    if 'label_file' not in request.files or 'patientId' not in request.form:
        return jsonify({"success": False, "message": "缺少参数"}), 400
    f = request.files['label_file']
    pid = request.form['patientId'].strip()
    if f.filename == '':
        return jsonify({"success": False, "message": "未选择文件"}), 400
    if f and allowed_file(f.filename):
        dirs = create_patient_directories(pid)
        label_dir = dirs['label']
        original = secure_filename(f.filename) or 'label_upload'
        lower = original.lower()
        if lower.endswith('.nii.gz'):
            tmp_suffix = '.nii.gz'
        elif lower.endswith('.nrrd'):
            tmp_suffix = '.nrrd'
        elif lower.endswith('.nii'):
            tmp_suffix = '.nii'
        else:
            tmp_suffix = Path(original).suffix or '.nii'

        case_id = resolve_nnunet_case_id(pid, f.filename)
        name = f"case_{case_id}.nii.gz"
        path = label_dir / name

        fd, tmp_name = tempfile.mkstemp(suffix=tmp_suffix)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            f.save(str(tmp_path))
            write_volume_as_nnunet_nii_gz(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)

        dpi = int(request.form.get('dpi', CT_SAVER_DPI))
        alias = f"case_{case_id}-label"
        skip_png = _form_truthy(request.form, 'skip_png_slices', env_fallback='SKIP_PNG_ON_UPLOAD')
        try:
            user_root = get_user_upload_root()
            res = None if skip_png else ct_saver.generate_medical_images(str(path), pid, user_root, dpi=dpi)
            update_patient_status(patient_id=pid, status="Label已上传", file_path=path, ct_saver_result=res,
                                  add_mode=True, nii_alias_override=alias)
            return jsonify({
                "success": True,
                "message": "上传成功" + ("（未生成 PNG 切片）" if skip_png else ""),
                "labelFilePath": str(path),
                "labelFileName": name,
                "originalFileName": original,
                "labelAlias": alias,
                "patientId": pid,
                "pngSlicesGenerated": not skip_png,
                "imageStats": {
                    "successCount": (res.get('success_count', 0) if res else 0),
                    "failedCount": (len(res.get('failed', [])) if res else 0),
                    "dpi": dpi,
                },
            }), 200
        except Exception:
            return jsonify({"success": True, "message": "上传成功，生成失败"}), 200


@app.route('/api/nnunet-predict/start', methods=['POST'])
@login_required
@error_handler
def nnunet_predict_start():
    """勾选自动分割且无预上传 Label 时，由前端触发本地 nnUNetv2_predict。"""
    data = request.get_json(silent=True) or {}
    patient_id = (data.get('patientId') or '').strip()
    case_id = (data.get('caseId') or '').strip()
    if not patient_id or not case_id:
        return jsonify({'success': False, 'message': '缺少 patientId 或 caseId'}), 400
    if not get_patient_by_id(patient_id):
        return jsonify({'success': False, 'message': '患者不存在'}), 404
    account_user = session.get('username')
    if not account_user:
        return jsonify({'success': False, 'message': '未登录'}), 401
    ct_path = get_user_upload_root(account_user) / patient_id / 'nii_files' / f'case_{case_id}_0000.nii.gz'
    if not ct_path.is_file():
        return jsonify({'success': False, 'message': f'未找到 CT 体数据：{ct_path.name}'}), 400

    job_id = uuid.uuid4().hex
    with _nnunet_jobs_lock:
        _nnunet_jobs[job_id] = {
            'username': account_user,
            'patient_id': patient_id,
            'case_id': case_id,
            'status': 'queued',
            'progress': 0,
            'message': '排队中',
            'log_tail': '',
        }
    t = threading.Thread(
        target=_run_nnunet_predict_worker,
        args=(job_id, patient_id, case_id, account_user),
        daemon=True,
    )
    t.start()
    return jsonify({'success': True, 'jobId': job_id})


@app.route('/api/nnunet-predict/status/<job_id>', methods=['GET'])
@login_required
@error_handler
def nnunet_predict_status(job_id):
    j = _nnunet_get_job(job_id)
    if not j:
        return jsonify({'success': False, 'message': '任务不存在或已过期'}), 404
    out = {'success': True, **j}
    fn = j.get('labelFileName')
    pid = j.get('patient_id')
    if fn and pid:
        out['downloadUrl'] = url_for('download_label_file', patient_id=pid, filename=fn)
    return jsonify(out)


@app.route('/batch-process-patient/<patient_id>', methods=['POST'])
@login_required
@error_handler
def batch_process_patient(patient_id):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404
    dirs = create_patient_directories(patient_id)
    try:
        res = ct_saver.batch_process_patient_nii_files(str(dirs['med']), dpi=CT_SAVER_DPI)
        username = session.get('username')
        patient_file, _ = get_user_data_files(username)
        with open(patient_file, 'r', encoding='utf-8') as f:
            ps = json.load(f)
        for p in ps:
            if p['patientId'] == patient_id:
                p['status'] = "批量处理完成"
                p['lastModified'] = datetime.now().isoformat()
                break
        with open(patient_file, 'w', encoding='utf-8') as f:
            json.dump(ps, f, ensure_ascii=False, indent=2)
        return jsonify({"success": True,"message": "批量处理完成","patientId": patient_id}), 200
    except:
        return jsonify({"success": False, "message": "批量处理失败"}), 500

@app.route('/images/<patient_id>/<path:filename>')
@login_required
@error_handler
def serve_image(patient_id, filename):
    user_root = get_user_upload_root()
    img_path = user_root / filename
    if not img_path.exists():
        return jsonify({"success": False, "message": "图片不存在"}), 404
    return send_from_directory(str(img_path.parent), img_path.name, mimetype='image/png')

@app.route('/download/<patient_id>/<filename>', methods=['GET', 'OPTIONS'])
@login_required
@error_handler
def download_file(patient_id, filename):
    if request.method == 'OPTIONS':
        return Response(status=204)
    user_root = get_user_upload_root()
    path = user_root / patient_id / 'nii_files' / filename
    if not path.exists():
        return jsonify({"success": False, "message": "文件不存在"}), 404
    return send_nifti_with_range(path)

@app.route('/download-label/<patient_id>/<filename>', methods=['GET', 'OPTIONS'])
@login_required
@error_handler
def download_label_file(patient_id, filename):
    if request.method == 'OPTIONS':
        return Response(status=204)
    user_root = get_user_upload_root()
    p1 = user_root / patient_id / 'label_files' / filename
    if p1.exists():
        return send_nifti_with_range(p1)
    p2 = user_root / patient_id / 'nii_files' / filename
    if p2.exists():
        return send_nifti_with_range(p2)
    return jsonify({"success": False, "message": "文件不存在"}), 404


@app.route('/api/viewer-volumes/<patient_id>', methods=['GET'])
@login_required
@error_handler
def api_viewer_volumes(patient_id):
    if not get_patient_by_id(patient_id):
        return jsonify({"success": False, "message": "患者不存在"}), 404
    volumes = discover_patient_volume_pairs(patient_id)
    user_root = get_user_upload_root()
    label_dir = user_root / patient_id / 'label_files'
    all_labels = []
    if label_dir.is_dir():
        all_labels = sorted(
            [p.name for p in label_dir.iterdir() if p.is_file() and allowed_file(p.name)],
            key=lambda n: (label_dir / n).stat().st_mtime,
            reverse=True,
        )
    return jsonify({
        "success": True,
        "patientId": patient_id,
        "volumes": volumes,
        "allLabels": all_labels,
    })


@app.route('/viewer/<patient_id>/<case_id>', methods=['GET'])
@login_required
@error_handler
def niivue_viewer(patient_id, case_id):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    safe_case_id = re.sub(r'[^\w\-.]', '_', (case_id or '').strip())
    volumes = discover_patient_volume_pairs(patient_id)
    if not volumes:
        return jsonify({"success": False, "message": "该患者 nii_files 下未找到可加载的 NIfTI 体数据"}), 404

    user_root = get_user_upload_root()
    pick = None
    strict_ct = f"case_{safe_case_id}_0000.nii.gz"
    if (user_root / patient_id / 'nii_files' / strict_ct).exists():
        for v in volumes:
            if v['ctFilename'] == strict_ct:
                pick = v
                break
    if pick is None and safe_case_id:
        for v in volumes:
            if safe_case_id in v['ctFilename'].replace(' ', ''):
                pick = v
                break
    if pick is None:
        pick = volumes[0]

    return render_template(
        'viewer.html',
        patient_id=patient_id,
        case_id=safe_case_id or Path(pick['ctFilename']).stem,
        ct_url=pick['ctUrl'],
        label_url=pick.get('labelUrl'),
        ct_filename=pick['ctFilename'],
        label_filename=pick.get('labelFilename'),
    )

@app.route('/get-patient-detail/<patient_id>', methods=['GET'])
@login_required
@error_handler
def get_patient_detail(patient_id):
    p = get_patient_by_id(patient_id)
    if not p:
        return jsonify({"success": False, "message": "不存在"}), 404
    return jsonify({"success": True, "patientId": patient_id, "detail": p}), 200


# ========================
# 【新增】实时把治疗/诊疗方案报告写入患者 Markdown
# ========================
# ========================
# 【修复】实时把治疗/诊疗方案报告写入患者 Markdown（100% 可用版）
# ========================
def write_report_to_markdown(patient_id, nii_alias, report_content):
    """
    把 AI 生成的胰腺 CT 治疗与诊疗方案报告
    实时写入 患者专属的 report.md 文件
    【修复】：统一路径、强制写入、兼容所有场景
    """
    try:
        username = session.get('username')
        if not username:
            return

        report_file = get_patient_report_file(patient_id, username)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 获取患者信息
        patient = get_patient_by_id(patient_id)
        patient_name = patient.get('name', '未知') if patient else "未知"

        # 覆盖写入：只保留当前最新分析结果，不保留历史分析
        lines = [
            "# 胰腺 CT 治疗与诊疗方案报告\n",
            f"患者：{patient_name} | ID：{patient_id}\n",
            f"报告文件：{nii_alias}\n",
            "-" * 50 + "\n\n",
            f"### 🕒 {now}\n",
            f"**序列：** {nii_alias}\n\n",
            report_content.strip() + "\n",
            "-" * 50 + "\n"
        ]

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        print(f"✅ 报告已实时写入：{report_file}")  # 控制台可看到是否成功

    except Exception as e:
        print(f"❌ 写入报告失败：{e}")


def get_patient_report_file(patient_id, username):
    """当前用户某患者报告文件路径。"""
    user_patients_dir = USER_DATA_DIR / username / "patients"
    patient_dir = user_patients_dir / patient_id
    patient_dir.mkdir(parents=True, exist_ok=True)
    return patient_dir / "report.md"


# ========================
# 【修复】流式实时写入对话（无请求上下文版）
# ========================
def write_chat_stream_real_time(patient_id, role, text_chunk, username):
    """
    流式对话专用：
    模型每输出一段文字，就立即写入 markdown，实现真正实时记录
    🔥 修复：直接接收 username，不再读 session
    """
    try:
        chat_file = get_patient_chat_file(patient_id, username)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 首次创建文件时写头部
        if not chat_file.exists():
            patient = get_patient_by_id(patient_id)
            name = patient.get('name', '未知') if patient else '未知'
            header = f"# 患者：{name}（{patient_id}）- 对话历史\n"
            header += f"开始时间：{now}\n\n"
            with open(chat_file, 'w', encoding='utf-8') as f:
                f.write(header)

        # 实时追加内容
        with open(chat_file, 'a', encoding='utf-8') as f:
            f.write(text_chunk)

    except Exception as e:
        print(f"⚠️ 流式写入失败：{e}")


@app.route('/overlay-slice/<patient_id>/<nii_alias>', methods=['GET'])
@login_required
@error_handler
def get_overlay_slice(patient_id, nii_alias):
    dim = request.args.get('dimension', 'Axial')
    try:
        idx = int(request.args.get('slice_idx', 0))
        alpha = float(request.args.get('alpha', 0.5))
    except:
        return jsonify({"success": False, "message": "参数错误"}), 400

    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    # ==============================================
    # 【修复 1】获取 CT 切片路径（正确路径）
    # ==============================================
    user_root = get_user_upload_root()
    ct_image_dir = user_root / patient_id / 'images' / nii_alias / dim
    ct_slices = sorted([f for f in ct_image_dir.glob('*.png')],
                       key=lambda x: int(re.search(r'(\d+)', x.name).group(1)))

    if idx < 0 or idx >= len(ct_slices):
        return jsonify({"success": False, "message": "CT切片索引越界"}), 404

    ct_path = ct_slices[idx]
    if not ct_path.exists():
        return send_file(str(ct_path), mimetype='image/png')

    # ==============================================
    # 【修复 2】精准匹配 Label 切片（按切片序号匹配）
    # ==============================================
    label_path = None
    slice_num = re.search(r'slice_(\d+)', ct_path.name).group(1)

    # 遍历所有 Label 文件夹，找同序号 Label 切片
    label_aliases = [k for k in patient.get('imagePathsDict', {}) if 'label' in k.lower()]
    for la in label_aliases:
        label_dir = user_root / patient_id / 'images' / la / dim
        if not label_dir.exists():
            continue
        for f in label_dir.glob(f'*slice_{slice_num}.png'):
            label_path = f
            break
        if label_path:
            break

    # ==============================================
    # 【修复 3】执行叠加
    # ==============================================
    try:
        if label_path and label_path.exists():
            img = overlay_ct_and_label(str(ct_path), str(label_path), alpha)
        else:
            img = Image.open(str(ct_path)).convert('RGB')

        buf = io.BytesIO()
        img.save(buf, 'PNG')
        buf.seek(0)
        return send_file(buf, mimetype='image/png')
    except:
        return send_file(str(ct_path), mimetype='image/png')

@app.route('/delete-patient/<patient_id>', methods=['DELETE'])
@login_required
@error_handler
def delete_patient(patient_id):
    username = session.get('username')
    ensure_user_files(username)
    patient_file, cache_file = get_user_data_files(username)

    with open(patient_file, 'r', encoding='utf-8') as f:
        ps = json.load(f)
    new_ps = [p for p in ps if p['patientId'] != patient_id]
    if len(new_ps) == len(ps):
        return jsonify({"success": False, "message": "不存在"}), 404
    with open(patient_file, 'w', encoding='utf-8') as f:
        json.dump(new_ps, f, ensure_ascii=False, indent=2)

    with open(cache_file, 'r', encoding='utf-8') as f:
        cache = json.load(f)
    to_del = [k for k in cache if k.startswith(f"{patient_id}_")]
    for k in to_del:
        del cache[k]
    with open(cache_file, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

    return jsonify({"success": True, "message": "删除成功"}), 200

# ========================
# 🔥 修复完成版：流式对话（无请求上下文报错）
# ========================
@app.route('/chat-stream', methods=['POST'])
@login_required
@error_handler
def chat_stream():
    if llm is None:
        return jsonify({"success": False, "message": "LLM 未启用"}), 500

    data = request.get_json()
    pid = data.get('patientId')
    msg = data.get('message')
    if not pid or not msg:
        return jsonify({"success": False, "message": "参数缺失"}), 400

    p = get_patient_by_id(pid)
    if not p:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    # 先保存用户消息（实时写入）
    save_chat_message(pid, "user", msg)

    history = load_chat_history(pid)

    j = {
        "患者信息": {
            "姓名": p.get('name'),
            "年龄": p.get('age'),
            "性别": p.get('gender'),
            "扫描类型": p.get('scanType')
        },
        "影像状态": {
            "成功切片": next(iter(p.get('imagePathsDict', {}).values()), {}).get('success_count', 0),
            "失败切片": len(next(iter(p.get('imagePathsDict', {}).values()), {}).get('failed', [])),
            "重症率": next(iter(p.get('illRates', {}).values()), '未计算')
        }
    }

    prompt = f"""你是胰腺临床诊疗与预后管理专家。
请严格输出“治疗方案和预后方案报告”，不要写成“影像诊断报告”。

## 输出要求（必须严格遵守）
1) 必须使用 Markdown。
2) 必须包含且仅包含以下一级标题：
- # 治疗与诊疗方案报告
- ## 病情评估摘要
- ## 当前治疗与诊疗路径（0-72小时）
- ## 住院期治疗与监测计划（3-7天）
- ## 出院后预后与随访方案
- ## 风险预警与升级处理触发条件
- ## 医学免责声明
3) 每个章节优先使用短句和条目，不要大段堆叠文字。
4) 若资料缺失，写“当前资料未提供”，禁止臆造。
5) 回答必须围绕治疗、管理、预后，不输出“诊断报告体裁”。

历史对话：
{history}
----------------
患者数据：{json.dumps(j, ensure_ascii=False)}
医生提问：{msg}
"""

    full_reply = []
    MAX_RETRY = 3

    # ==============================================
    # 🔥 修复点：提前在请求上下文内获取 username
    # ==============================================
    current_username = session.get('username')

    def generate():
        retries = 0
        while retries < MAX_RETRY:
            try:
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                title = f"## {now} AI\n"
                # ==============================================
                # 🔥 修复点：传入 username，不再读 session
                # ==============================================
                write_chat_stream_real_time(pid, "assistant", title, current_username)

                # 流式输出
                for content in llm.stream_invoke([{"role": "user", "content": prompt}]):
                    if content:
                        full_reply.append(content)
                        # ==============================================
                        # 🔥 修复点：传入 username
                        # ==============================================
                        write_chat_stream_real_time(pid, "assistant", content, current_username)
                        yield f"data: {json.dumps({'text': content}, ensure_ascii=False)}\n\n"

                yield "data: [DONE]\n\n"
                return

            except Exception as e:
                retries += 1
                app.logger.error(f"流式失败，重试 {retries}/{MAX_RETRY}: {str(e)}")
                time.sleep(1)

        error_msg = "（生成中断，请重试）"
        write_chat_stream_real_time(pid, "assistant", error_msg + "\n\n", current_username)
        yield f"data: {json.dumps({'text': error_msg}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return Response(
        generate(),
        mimetype='text/event-stream; charset=utf-8',
        headers={'Cache-Control': 'no-cache', 'Connection': 'keep-alive'}
    )

@app.route('/health')
def health():
    return jsonify({"status": "ok"}), 200


# ======================== 病人对话历史保存（Markdown） ========================
def get_patient_chat_file(patient_id, username):
    """
    🔥 修复：直接接收 username，无 session 依赖
    获取当前用户 → 某个病人的对话历史 markdown 文件路径
    """
    user_dir = USER_DATA_DIR / username
    patient_dir = user_dir / "patients" / patient_id
    patient_dir.mkdir(parents=True, exist_ok=True)
    return patient_dir / "chat_history.md"

def save_chat_message(patient_id, role, text):
    """保存单条对话到 Markdown（role: user / assistant）"""
    username = session.get('username')
    chat_file = get_patient_chat_file(patient_id, username)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 文件不存在则创建标题
    if not chat_file.exists():
        patient = get_patient_by_id(patient_id)
        name = patient.get('name', '未知') if patient else '未知'
        header = f"# 患者：{name}（{patient_id}）- 对话历史\n"
        header += f"生成时间：{now}\n\n"
        with open(chat_file, 'w', encoding='utf-8') as f:
            f.write(header)

    # 追加对话
    role_caption = "你" if role == "user" else "AI"
    line = f"## {now} {role_caption}\n{text}\n\n"

    with open(chat_file, 'a', encoding='utf-8') as f:
        f.write(line)

def load_chat_history(patient_id):
    """加载历史对话（返回纯文本，用于带入AI上下文）"""
    username = session.get('username')
    chat_file = get_patient_chat_file(patient_id, username)
    if not chat_file.exists():
        return ""
    with open(chat_file, 'r', encoding='utf-8') as f:
        return f.read()


@app.route('/api/patient-report/<patient_id>', methods=['GET'])
@login_required
@error_handler
def get_patient_report_content(patient_id):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404
    username = session.get('username')
    report_file = get_patient_report_file(patient_id, username)
    if not report_file.exists():
        return jsonify({"success": True, "patientId": patient_id, "content": "", "exists": False}), 200
    with open(report_file, 'r', encoding='utf-8') as f:
        content = f.read()
    return jsonify({"success": True, "patientId": patient_id, "content": content, "exists": True}), 200


@app.route('/api/patient-report/<patient_id>', methods=['POST'])
@login_required
@error_handler
def save_patient_report_content(patient_id):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404
    data = request.get_json(silent=True) or {}
    content = (data.get('content') or '').strip()
    if not content:
        return jsonify({"success": False, "message": "报告内容不能为空"}), 400
    username = session.get('username')
    report_file = get_patient_report_file(patient_id, username)
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(content + '\n')
    return jsonify({"success": True, "patientId": patient_id, "message": "报告已保存"}), 200


@app.route('/api/patient-report/<patient_id>/download', methods=['GET'])
@login_required
@error_handler
def download_patient_report_content(patient_id):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404
    username = session.get('username')
    report_file = get_patient_report_file(patient_id, username)
    if not report_file.exists():
        return jsonify({"success": False, "message": "报告不存在"}), 404
    filename = f"{patient_id}_report.md"
    return send_file(str(report_file), mimetype='text/markdown', as_attachment=True, download_name=filename)


@app.route('/api/patient-clinical-data/<patient_id>', methods=['POST'])
@login_required
@error_handler
def save_patient_clinical_data(patient_id):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    ctype = request.content_type or ""
    is_form = "multipart/form-data" in ctype
    payload = request.form if is_form else (request.get_json(silent=True) or {})

    chief_raw = payload.get('chiefComplaint') if 'chiefComplaint' in payload else None
    symptom_raw = payload.get('symptomDuration') if 'symptomDuration' in payload else None
    first_visit_raw = payload.get('firstVisit') if 'firstVisit' in payload else None
    clinical_text_raw = payload.get('clinicalText') if 'clinicalText' in payload else None
    lab_summary_raw = payload.get('labSummary') if 'labSummary' in payload else None
    pathology_summary_raw = payload.get('pathologySummary') if 'pathologySummary' in payload else None

    chief_complaint = chief_raw.strip() if isinstance(chief_raw, str) else None
    symptom_duration = symptom_raw.strip() if isinstance(symptom_raw, str) else None
    first_visit = first_visit_raw.strip() if isinstance(first_visit_raw, str) else None
    clinical_text = clinical_text_raw.strip() if isinstance(clinical_text_raw, str) else None
    lab_summary = lab_summary_raw.strip() if isinstance(lab_summary_raw, str) else None
    pathology_summary = pathology_summary_raw.strip() if isinstance(pathology_summary_raw, str) else None

    username = session.get('username')
    dirs = create_patient_directories(patient_id, username=username)
    clinical_dir = dirs['root'] / 'clinical_uploads'
    clinical_dir.mkdir(parents=True, exist_ok=True)

    incoming_files = {
        'text': request.files.get('clinicalTextFile'),
        'lab': request.files.get('labFile'),
        'pathology': request.files.get('pathologyFile'),
    }
    new_uploaded = {}
    now_iso = datetime.now().isoformat()

    for key, f in incoming_files.items():
        if not f or not f.filename:
            continue
        if not allowed_clinical_file(f.filename):
            return jsonify({"success": False, "message": f"不支持的文件类型: {f.filename}"}), 400
        safe_name = secure_filename(f.filename)
        target_name = f"{key}_{now_iso.replace(':', '').replace('-', '').replace('.', '')}_{safe_name}"
        target_path = clinical_dir / target_name
        f.save(str(target_path))
        new_uploaded[key] = {
            "name": safe_name,
            "storedName": target_name,
            "uploadedAt": now_iso
        }

    def _updater(p):
        if chief_complaint is not None:
            p['chiefComplaint'] = chief_complaint
        if symptom_duration is not None:
            p['symptomDuration'] = symptom_duration
        if first_visit is not None:
            p['firstVisit'] = first_visit
        if clinical_text is not None:
            p['clinicalText'] = clinical_text
        if lab_summary is not None:
            p['labSummary'] = lab_summary
        if pathology_summary is not None:
            p['pathologySummary'] = pathology_summary
        prof = p.get('clinicalProfile', {}) if isinstance(p.get('clinicalProfile', {}), dict) else {}
        if chief_complaint is not None:
            prof['chiefComplaint'] = chief_complaint
        if symptom_duration is not None:
            prof['symptomDuration'] = symptom_duration
        if first_visit is not None:
            prof['firstVisit'] = first_visit
        if clinical_text is not None:
            prof['clinicalText'] = clinical_text
        if lab_summary is not None:
            prof['labSummary'] = lab_summary
        if pathology_summary is not None:
            prof['pathologySummary'] = pathology_summary
        p['clinicalProfile'] = prof
        files_meta = p.get('clinicalFiles', {}) if isinstance(p.get('clinicalFiles', {}), dict) else {}
        for k, meta in new_uploaded.items():
            history = files_meta.get(k, [])
            if not isinstance(history, list):
                history = []
            history.insert(0, meta)
            files_meta[k] = history[:10]
        p['clinicalFiles'] = files_meta
        return True

    ok = update_patient_record(patient_id, _updater)
    if not ok:
        return jsonify({"success": False, "message": "保存失败"}), 500

    return jsonify({
        "success": True,
        "patientId": patient_id,
        "message": "临床文本/检验/病理信息已保存",
        "uploadedFiles": new_uploaded
    }), 200


@app.route('/api/patient-clinical-data/<patient_id>', methods=['GET'])
@login_required
@error_handler
def get_patient_clinical_data(patient_id):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    def _build_download_list(items, patient_id_):
        out = []
        for it in (items or []):
            if not isinstance(it, dict):
                continue
            stored_name = it.get('storedName')
            if not stored_name:
                continue
            out.append({
                "name": it.get('name') or stored_name,
                "uploadedAt": it.get('uploadedAt'),
                "downloadUrl": f"/api/patient-clinical-file/{patient_id_}/{stored_name}"
            })
        return out

    files_meta = patient.get('clinicalFiles', {}) if isinstance(patient.get('clinicalFiles', {}), dict) else {}
    return jsonify({
        "success": True,
        "patientId": patient_id,
        "clinicalData": {
            "chiefComplaint": patient.get('chiefComplaint', ''),
            "symptomDuration": patient.get('symptomDuration', ''),
            "firstVisit": patient.get('firstVisit', ''),
            "clinicalText": patient.get('clinicalText', ''),
            "labSummary": patient.get('labSummary', ''),
            "pathologySummary": patient.get('pathologySummary', ''),
            "files": {
                "text": _build_download_list(files_meta.get('text', []), patient_id),
                "lab": _build_download_list(files_meta.get('lab', []), patient_id),
                "pathology": _build_download_list(files_meta.get('pathology', []), patient_id),
            }
        }
    }), 200


@app.route('/api/patient-clinical-file/<patient_id>/<stored_name>', methods=['GET'])
@login_required
@error_handler
def download_patient_clinical_file(patient_id, stored_name):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    username = session.get('username')
    dirs = create_patient_directories(patient_id, username=username)
    clinical_dir = dirs['root'] / 'clinical_uploads'
    file_path = clinical_dir / secure_filename(stored_name)
    if not file_path.exists() or not file_path.is_file():
        return jsonify({"success": False, "message": "文件不存在"}), 404
    return send_file(str(file_path), as_attachment=True, download_name=file_path.name)


def _get_expected_model_columns(model, scaler, current_columns):
    if hasattr(scaler, "feature_names_in_"):
        return [str(x) for x in scaler.feature_names_in_]
    if hasattr(model, "feature_name_"):
        names = list(getattr(model, "feature_name_") or [])
        if names:
            return [str(x) for x in names]
    return [str(x) for x in current_columns]


def _build_model_input_from_merged_df(merged_df: pd.DataFrame, expected_cols):
    source = merged_df.copy()
    if "SpecialID" in source.columns:
        source = source.set_index("SpecialID")
    x_df = pd.DataFrame(index=source.index)
    for col in expected_cols:
        if col in source.columns:
            x_df[col] = source[col]
            continue
        if f"raw_{col}" in source.columns:
            x_df[col] = source[f"raw_{col}"]
            continue
        base_col = col[len("raw_"):] if str(col).startswith("raw_") else None
        if base_col and base_col in source.columns:
            x_df[col] = source[base_col]
            continue
        x_df[col] = 0.0
    return x_df.fillna(0.0)


@app.route('/api/pmodel-shap/<patient_id>/<nii_alias>', methods=['GET'])
@login_required
@error_handler
def pmodel_shap_for_sample(patient_id, nii_alias):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    radiomics_map = patient.get('radiomicsFeatures', {}) or {}
    inference_payload = radiomics_map.get(nii_alias)
    pmodel_meta = inference_payload.get('pmodel', {}) if isinstance(inference_payload, dict) else {}
    actual_alias = nii_alias

    # 前端传来的 alias 可能没有 pmodel 元信息，自动回退到最近可用样本
    if not isinstance(pmodel_meta, dict) or not pmodel_meta:
        fallback_alias = None
        fallback_ts = None
        for alias, payload in radiomics_map.items():
            if not isinstance(payload, dict):
                continue
            meta = payload.get('pmodel', {})
            if not isinstance(meta, dict) or not meta:
                continue
            ts = meta.get('generatedAt') or ''
            pts = _parse_iso_datetime(ts)
            if fallback_alias is None or (pts is not None and (fallback_ts is None or pts > fallback_ts)):
                fallback_alias = alias
                fallback_ts = pts
        if fallback_alias is None:
            return jsonify({"success": False, "message": "当前患者暂无可用于 SHAP 的 Pmodel 推理样本"}), 404
        actual_alias = fallback_alias
        inference_payload = radiomics_map.get(actual_alias, {})
        pmodel_meta = inference_payload.get('pmodel', {}) if isinstance(inference_payload, dict) else {}
        if not isinstance(pmodel_meta, dict) or not pmodel_meta:
            return jsonify({"success": False, "message": "当前样本无 Pmodel 元信息"}), 404

    merged_csv = Path(
        pmodel_meta.get('mergedFeatureCsv')
        or pmodel_meta.get('rawFeatureCsv')
        or ''
    )
    model_path = Path(pmodel_meta.get('modelPath') or PMODEL_MODEL_PATH)
    scaler_path = Path(pmodel_meta.get('scalerPath') or PMODEL_SCALER_PATH)

    if not merged_csv.exists():
        return jsonify({"success": False, "message": f"特征文件不存在: {merged_csv}"}), 404
    if not model_path.exists() or not scaler_path.exists():
        return jsonify({"success": False, "message": "模型或 scaler 文件不存在"}), 404

    merged_df = pd.read_csv(merged_csv, encoding='utf-8-sig')
    if merged_df.empty:
        return jsonify({"success": False, "message": "样本特征为空"}), 400

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    expected_cols = _get_expected_model_columns(model, scaler, [c for c in merged_df.columns if c != 'SpecialID'])
    x_df = _build_model_input_from_merged_df(merged_df.head(1), expected_cols)
    x_scaled = scaler.transform(x_df)

    if shap is None:
        return jsonify({"success": False, "message": "环境缺少 shap 依赖，请安装后重试"}), 500

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_scaled)
    if isinstance(shap_values, list):
        shap_row = np.asarray(shap_values[-1])[0]
    else:
        shap_arr = np.asarray(shap_values)
        if shap_arr.ndim == 3:
            shap_row = shap_arr[0, :, -1]
        else:
            shap_row = shap_arr[0]

    base_value = explainer.expected_value
    if isinstance(base_value, (list, tuple, np.ndarray)):
        base_value = float(np.asarray(base_value).reshape(-1)[-1])
    else:
        base_value = float(base_value)

    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(x_scaled)[0][1])
    else:
        pred = float(model.predict(x_scaled)[0])
        prob = max(0.0, min(1.0, pred))

    feature_values = x_df.iloc[0].to_dict()
    rows = []
    for i, col in enumerate(expected_cols):
        sv = float(shap_row[i]) if i < len(shap_row) else 0.0
        rows.append({
            "feature": str(col),
            "shapValue": sv,
            "absShap": abs(sv),
            "direction": "positive" if sv >= 0 else "negative",
            "featureValue": float(feature_values.get(col, 0.0))
        })
    rows.sort(key=lambda r: r["absShap"], reverse=True)
    top_rows = rows[:8]

    return jsonify({
        "success": True,
        "patientId": patient_id,
        "niiAlias": actual_alias,
        "modelProbability": round(prob, 6),
        "baseValue": base_value,
        "topFeatures": top_rows
    }), 200


@app.route('/api/prediction-insights/<patient_id>/<nii_alias>', methods=['GET'])
@login_required
@error_handler
def get_prediction_insights_api(patient_id, nii_alias):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    inference_payload = (patient.get('radiomicsFeatures', {}) or {}).get(nii_alias)
    pmodel_meta = {}
    if isinstance(inference_payload, dict):
        pmodel_meta = inference_payload.get('pmodel', {}) if isinstance(inference_payload.get('pmodel', {}), dict) else {}
    ill_rate_raw = (patient.get('illRates', {}) or {}).get(nii_alias)
    ill_rate_pct = _safe_pct(ill_rate_raw)
    insights = build_prediction_insights(
        patient=patient,
        nii_alias=nii_alias,
        ill_rate_pct=ill_rate_pct,
        pmodel_meta=pmodel_meta
    )
    return jsonify({
        "success": True,
        "patientId": patient_id,
        "niiAlias": nii_alias,
        "predictionInsights": insights
    }), 200

# ======================== 【新增】实时同步患者信息 ========================
@app.route('/update-patient-live', methods=['POST'])
@login_required
@error_handler
def update_patient_live():
    """
    前端实时输入 → 立即保存到后端 patient
    支持只传部分字段（name/age/gender/customNotes 等）
    """
    data = request.get_json()
    patient_id = data.get("patientId")
    if not patient_id:
        return jsonify({"success": False, "message": "缺少 patientId"}), 400

    # 取出要更新的字段（只更新前端传过来的）
    update_fields = {}
    for field in ["name", "age", "gender", "customNotes", "scanType"]:
        if field in data:
            update_fields[field] = data[field]

    if not update_fields:
        return jsonify({"success": True, "message": "无字段需要更新"}), 200

    # 读取当前用户的患者列表
    username = session.get('username')
    patient_file, _ = get_user_data_files(username)
    with open(patient_file, 'r', encoding='utf-8') as f:
        patients = json.load(f)

    # 找到对应患者并更新
    updated = False
    for p in patients:
        if p["patientId"] == patient_id:
            # 只覆盖传过来的字段
            for k, v in update_fields.items():
                p[k] = v
            p["lastModified"] = datetime.now().isoformat()
            updated = True
            break

    if not updated:
        return jsonify({"success": False, "message": "患者不存在"}), 404

    # 保存回文件
    with open(patient_file, 'w', encoding='utf-8') as f:
        json.dump(patients, f, ensure_ascii=False, indent=2)

    return jsonify({
        "success": True,
        "message": "实时保存成功",
        "patientId": patient_id,
        "updatedFields": list(update_fields.keys())
    }), 200


# ======================== 启动 ========================
# 访问模式规范（环境变量）：
#   （默认）           仅本机 · 随机端口 —— 日常开发
#   DEMO_PORT / PORT   固定端口 · 仍仅本机 —— 配 ngrok：ngrok http <端口>
#   EXTERNAL_ACCESS=1  或 LAN_ACCESS=1 —— 监听 0.0.0.0，供局域网内手机/其它电脑访问
#                      未指定端口时使用 DEFAULT_BIND_PORT（默认 5000），也可用 DEMO_PORT 覆盖
#   FLASK_HOST=...     显式绑定地址（优先于上述开关）
# 可选：DEFAULT_BIND_PORT=5000  —— 外机模式下的默认端口（默认即为 5000）
DEFAULT_BIND_PORT = int(os.getenv("DEFAULT_BIND_PORT", "5000"))


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


def _guess_lan_ipv4():
    """用于控制台提示局域网访问地址（非 100% 准确，以 ipconfig 为准）"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.3)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None


def _env_truthy(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes", "on")


if __name__ == '__main__':
    # 【修复】只在用户文件为空时创建 admin，不影响注册
    users = load_users()
    if len(users) == 0:
        add_user("admin", "123456")
        print("✅ 默认账号创建成功：admin / 123456")

    _explicit_host = (os.environ.get("FLASK_HOST") or "").strip()
    _external = _env_truthy("EXTERNAL_ACCESS") or _env_truthy("LAN_ACCESS")
    _port_env = os.environ.get("DEMO_PORT") or os.environ.get("PORT")

    if _port_env:
        port = int(_port_env)
        if not _external:
            print("ℹ️ 固定端口 %s（本机 / ngrok：ngrok http %s）" % (port, port))
    elif _external:
        port = DEFAULT_BIND_PORT
        print(
            "ℹ️ 外机/局域网模式：监听 0.0.0.0，端口 %s（可用 DEMO_PORT 覆盖；默认端口可用 DEFAULT_BIND_PORT 修改）"
            % port
        )
    else:
        port = find_free_port()

    if _explicit_host:
        bind_host = _explicit_host
    elif _external:
        bind_host = "0.0.0.0"
    else:
        bind_host = "127.0.0.1"

    print("✅ 本机浏览器：http://127.0.0.1:%s" % port)
    if bind_host == "0.0.0.0":
        _lip = _guess_lan_ipv4()
        if _lip:
            print("📶 局域网其它设备（须同一网络）：http://%s:%s" % (_lip, port))
        else:
            print("📶 已监听 0.0.0.0:%s —— 用 ipconfig 查 IPv4 后访问 http://<局域网IP>:%s" % (port, port))
        print("🌐 公网访问请另开终端执行：ngrok http %s   （与 Flask 同时保持运行）" % port)
        print("ℹ️ 外机连不上时检查：Windows 防火墙放行 Python 或 TCP %s" % port)
    elif _port_env:
        print("🌐 穿透示例（本机已监听）：ngrok http %s" % port)

    app.run(host=bind_host, port=port, debug=True, threaded=True, use_reloader=False)