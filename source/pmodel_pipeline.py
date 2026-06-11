import json
import uuid
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
import nibabel as nib

try:
    import SimpleITK as sitk
    from radiomics import featureextractor
except Exception:  # pragma: no cover
    sitk = None
    featureextractor = None


BASE_DIR = Path(__file__).resolve().parent
PMODEL_DIR = BASE_DIR / "Pmodel"
USER_DATA_DIR = BASE_DIR / "user_data"

CONFIG_PATH = PMODEL_DIR / "ct.yaml"
MODEL_PATH = PMODEL_DIR / "LightGBM_best_fold_model.pkl"
SCALER_PATH = PMODEL_DIR / "LightGBM_best_fold_scaler.pkl"

_DOCTOR_LOCK_GUARD = threading.Lock()
_DOCTOR_LOCKS = {}


def _must_exist(path: Path, name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{name} 不存在: {path}")


def _get_doctor_lock(username: str) -> threading.Lock:
    with _DOCTOR_LOCK_GUARD:
        if username not in _DOCTOR_LOCKS:
            _DOCTOR_LOCKS[username] = threading.Lock()
        return _DOCTOR_LOCKS[username]


def _build_extractor():
    if sitk is None or featureextractor is None:
        raise RuntimeError("缺少 pyradiomics/SimpleITK 依赖，无法执行 Pmodel 流程")

    _must_exist(CONFIG_PATH, "Pmodel 配置文件")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # 兼容 ct.yaml 中 setting/settings 写法差异
    settings = cfg.get("settings", cfg.get("setting", {})) or {}
    image_types = cfg.get("imageType", {}) or {}
    feature_classes = cfg.get("featureClass", {}) or {}

    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.settings.update(settings)

    for image_type, params in image_types.items():
        extractor.enableImageTypeByName(image_type, customArgs=(params or {}))

    for cls_name, features in feature_classes.items():
        if features is None or isinstance(features, dict):
            extractor.enableFeatureClassByName(cls_name)
        elif isinstance(features, list):
            extractor.enableFeaturesByName({cls_name: features})

    return extractor


def _extract_numeric_features(ct_path: str, label_path: str) -> Dict[str, float]:
    extractor = _build_extractor()
    ct_img = _read_image_with_fallback(ct_path, is_label=False)
    lb_img = _read_image_with_fallback(label_path, is_label=True)
    result = extractor.execute(ct_img, lb_img)

    numeric = {}
    for k, v in result.items():
        if str(k).startswith("diagnostics_"):
            continue
        try:
            fv = float(v)
            if np.isfinite(fv):
                numeric[str(k)] = fv
        except Exception:
            continue
    return numeric


def _nib_to_sitk(path: str, is_label: bool):
    """SimpleITK 读取失败时，使用 nibabel 兜底并转回 sitk.Image。"""
    nii = nib.load(path)
    data = np.asanyarray(nii.dataobj)
    if data.ndim > 3:
        data = np.squeeze(data)
    if data.ndim != 3:
        raise RuntimeError(f"影像维度异常（期望3D）: {path}, shape={tuple(data.shape)}")

    if is_label:
        data = data.astype(np.int16, copy=False)
    else:
        data = data.astype(np.float32, copy=False)

    # nib 通常为 [x,y,z]，sitk.GetImageFromArray 期望 [z,y,x]
    arr_zyx = np.transpose(data, (2, 1, 0))
    img = sitk.GetImageFromArray(arr_zyx, isVector=False)

    zooms = nii.header.get_zooms()[:3]
    spacing = tuple(float(z) if float(z) > 0 else 1.0 for z in zooms)
    img.SetSpacing(spacing)
    return img


def _read_image_with_fallback(path: str, is_label: bool):
    """优先用 SimpleITK 读取，失败时自动回退 nibabel。"""
    try:
        return sitk.ReadImage(path)
    except Exception as sitk_err:
        try:
            return _nib_to_sitk(path, is_label=is_label)
        except Exception as nib_err:
            role = "Label" if is_label else "CT"
            raise RuntimeError(
                f"{role} 读取失败: {path}; SimpleITK错误: {sitk_err}; nibabel回退错误: {nib_err}"
            )


def _safe_qcut(series: pd.Series, bins: int = 10) -> pd.Series:
    # 数据重复值较多时 qcut 会失败，先用 rank 打散再分位分箱
    if series.nunique(dropna=True) <= 1:
        return pd.Series([0] * len(series), index=series.index, dtype="int64")
    ranked = series.rank(method="first")
    out = pd.qcut(ranked, q=min(bins, len(series)), labels=False, duplicates="drop")
    return out.fillna(0).astype("int64")


def _equal_width_bins(df: pd.DataFrame, numeric_cols) -> pd.DataFrame:
    out = df.copy()
    for c in numeric_cols:
        s = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
        if s.nunique(dropna=True) <= 1:
            out[c] = 0
        else:
            out[c] = pd.cut(s, bins=10, labels=False, duplicates="drop").fillna(0).astype("int64")
    return out


def _equal_freq_bins(df: pd.DataFrame, numeric_cols) -> pd.DataFrame:
    out = df.copy()
    for c in numeric_cols:
        s = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
        out[c] = _safe_qcut(s, bins=10)
    return out


def _get_expected_columns(model, scaler, feature_names):
    if hasattr(scaler, "feature_names_in_"):
        return [str(x) for x in scaler.feature_names_in_]
    if hasattr(model, "feature_name_"):
        fn = list(getattr(model, "feature_name_") or [])
        if fn:
            return [str(x) for x in fn]
    return sorted(feature_names)


def _merge_feature_tables(
    raw_df: pd.DataFrame,
    width_df: pd.DataFrame,
    freq_df: pd.DataFrame,
) -> pd.DataFrame:
    """将原始特征 + 等距分箱 + 等频分箱合并为一张表。"""
    numeric_cols = [c for c in raw_df.columns if c != "SpecialID"]
    # 保留 raw 原列（兼容已训练模型常见输入列名），并附加两套分箱特征
    merged = raw_df.copy()
    merged = merged.join(width_df[numeric_cols].add_prefix("bw10_"))
    merged = merged.join(freq_df[numeric_cols].add_prefix("bf10_"))
    return merged


def _restore_raw_from_merged(merged_df: pd.DataFrame) -> pd.DataFrame:
    """从历史 merged 池中恢复 raw 视图，以便为新样本重算分箱。"""
    if "SpecialID" not in merged_df.columns:
        return pd.DataFrame(columns=["SpecialID"])
    # 优先恢复非分箱前缀列；若历史 merged 仅有 raw_ 前缀，则回退兼容
    raw_cols = [
        c for c in merged_df.columns
        if c != "SpecialID" and not c.startswith("bw10_") and not c.startswith("bf10_")
    ]
    if raw_cols:
        out = merged_df[["SpecialID"] + raw_cols].copy()
        return out

    prefixed_raw_cols = [c for c in merged_df.columns if c.startswith("raw_")]
    if not prefixed_raw_cols:
        return pd.DataFrame(columns=["SpecialID"])
    out = merged_df[["SpecialID"] + prefixed_raw_cols].copy()
    out = out.rename(columns={c: c[len("raw_") :] for c in prefixed_raw_cols})
    return out


def _build_model_input_from_merged(sample_merged_df: pd.DataFrame, expected_cols) -> pd.DataFrame:
    """从 merged 表中按模型期望列构造输入，兼容 raw_/bw10_/bf10_ 历史命名差异。"""
    source = sample_merged_df.set_index("SpecialID")
    x_df = pd.DataFrame(index=source.index)
    for col in expected_cols:
        if col in source.columns:
            x_df[col] = source[col]
            continue
        if f"raw_{col}" in source.columns:
            x_df[col] = source[f"raw_{col}"]
            continue
        base_col = col[len("raw_") :] if str(col).startswith("raw_") else None
        if base_col and base_col in source.columns:
            x_df[col] = source[base_col]
            continue
        x_df[col] = 0.0
    return x_df.fillna(0.0)


def run_pmodel_inference(
    ct_path: str,
    label_path: str,
    username: str,
    patient_id: str,
    case_id: str,
) -> Tuple[float, Dict]:
    """
    执行 Pmodel 推理（仅本地文件）：
    1) pyradiomics 特征提取（ct.yaml）
    2) 医生级特征集合进行 10 箱等距 + 等频分箱
    3) 将 raw/等距/等频三张表合并为一张 merged 表（仅保留 merged）
    4) 使用 merged 表对齐 LightGBM + scaler 进行推理
    """
    _must_exist(MODEL_PATH, "Pmodel 模型文件")
    _must_exist(SCALER_PATH, "Pmodel scaler 文件")

    username = (username or "anonymous").strip()
    special_id = f"{username}_{patient_id}_{case_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"

    features = _extract_numeric_features(ct_path, label_path)
    if not features:
        raise RuntimeError("Pmodel 特征提取为空，无法推理")

    doctor_root = USER_DATA_DIR / username / "pmodel"
    samples_root = doctor_root / "samples"
    sample_root = samples_root / special_id
    sample_root.mkdir(parents=True, exist_ok=True)

    sample_df = pd.DataFrame([features])
    sample_df.insert(0, "SpecialID", special_id)

    # 医生级总表（数据隔离：每个医生单独一个 merged 池）；并发写入时加锁避免样本串写
    doctor_merged_pool_csv = doctor_root / "features_master_merged.csv"
    sample_merged_csv = sample_root / "features_merged.csv"

    # 历史版本遗留文件：按“仅保留 merged”要求清理
    legacy_doctor_csvs = [
        doctor_root / "features_master.csv",
        doctor_root / "features_master_bin_width10.csv",
        doctor_root / "features_master_bin_freq10.csv",
    ]
    legacy_sample_csvs = [
        sample_root / "features_raw.csv",
        sample_root / "features_bin_width10.csv",
        sample_root / "features_bin_freq10.csv",
    ]

    doctor_lock = _get_doctor_lock(username)
    with doctor_lock:
        if doctor_merged_pool_csv.exists():
            merged_pool_df = pd.read_csv(doctor_merged_pool_csv, encoding="utf-8-sig")
            master_df = _restore_raw_from_merged(merged_pool_df)
        else:
            master_df = pd.DataFrame(columns=sample_df.columns)

        # 保证列并集（不同样本可能有少量特征缺失）
        all_cols = sorted(set(master_df.columns).union(set(sample_df.columns)))
        if "SpecialID" in all_cols:
            all_cols.remove("SpecialID")
        all_cols = ["SpecialID"] + all_cols

        master_df = master_df.reindex(columns=all_cols)
        sample_df = sample_df.reindex(columns=all_cols)
        master_df = pd.concat([master_df, sample_df], ignore_index=True)

        numeric_cols = [c for c in master_df.columns if c != "SpecialID"]
        width_df = _equal_width_bins(master_df, numeric_cols)
        freq_df = _equal_freq_bins(master_df, numeric_cols)
        merged_df = _merge_feature_tables(master_df, width_df, freq_df)

        merged_df.to_csv(doctor_merged_pool_csv, index=False, encoding="utf-8-sig")
        sample_merged_df = merged_df[merged_df["SpecialID"] == special_id]
        sample_merged_df.to_csv(sample_merged_csv, index=False, encoding="utf-8-sig")

        for old_csv in legacy_doctor_csvs + legacy_sample_csvs:
            if old_csv.exists():
                old_csv.unlink()

    merged_feature_cols = [c for c in sample_merged_df.columns if c != "SpecialID"]

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    expected_cols = _get_expected_columns(model, scaler, merged_feature_cols)
    x_df = _build_model_input_from_merged(sample_merged_df, expected_cols)

    x_scaled = scaler.transform(x_df)
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(x_scaled)[0][1])
    else:
        pred = float(model.predict(x_scaled)[0])
        prob = max(0.0, min(1.0, pred))

    prob = round(prob, 4)
    meta = {
        "specialId": special_id,
        "doctor": username,
        "patientId": patient_id,
        "caseId": case_id,
        "configPath": str(CONFIG_PATH),
        "modelPath": str(MODEL_PATH),
        "scalerPath": str(SCALER_PATH),
        "mergedFeatureCsv": str(sample_merged_csv),
        "doctorMergedFeaturePoolCsv": str(doctor_merged_pool_csv),
        # 兼容旧字段：统一指向 merged
        "rawFeatureCsv": str(sample_merged_csv),
        "binWidthCsv": str(sample_merged_csv),
        "binFreqCsv": str(sample_merged_csv),
        "doctorFeaturePoolCsv": str(doctor_merged_pool_csv),
        "doctorBinWidthPoolCsv": str(doctor_merged_pool_csv),
        "doctorBinFreqPoolCsv": str(doctor_merged_pool_csv),
        "featureCount": len(merged_feature_cols),
        "modelProbability": prob,
        "generatedAt": datetime.now().isoformat(),
    }
    with open(sample_root / "inference_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return prob, meta
