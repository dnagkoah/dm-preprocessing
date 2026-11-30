"""Tải và làm sạch cơ bản tập Hotel Booking Demand, dùng chung cho Chương 1 và Chương 2.

Mọi quyết định làm sạch ở đây được giải thích và kiểm chứng bằng số liệu trong
Chương 1, mục "Vấn đề chất lượng dữ liệu" và "Cột rò rỉ nhãn".
"""
from pathlib import Path
import shutil

import kagglehub
import numpy as np
import pandas as pd

KAGGLE_ID = "jessemostipak/hotel-booking-demand"
RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "hotel_bookings.csv"
TARGET = "is_canceled"

# Thông tin chỉ có sau khi booking kết thúc (huỷ hoặc check-in), không dùng để dự đoán huỷ.
LEAKAGE_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type"]


def load_raw() -> pd.DataFrame:
    """Tải CSV từ Kaggle (kagglehub tự cache) và giữ một bản trong data/raw/."""
    if not RAW_PATH.exists():
        src = Path(kagglehub.dataset_download(KAGGLE_ID)) / RAW_PATH.name
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, RAW_PATH)
    return pd.read_csv(RAW_PATH)


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ cột rò rỉ, chuẩn hoá giá trị 'Undefined', bỏ booking không có khách."""
    df = df.drop(columns=LEAKAGE_COLS)
    # Theo tài liệu gốc (Antonio et al., 2019), meal 'Undefined' và 'SC' cùng nghĩa: không gói ăn.
    df["meal"] = df["meal"].replace("Undefined", "SC")
    # Ở hai cột này 'Undefined' là giá trị thiếu trá hình.
    for col in ["market_segment", "distribution_channel"]:
        df[col] = df[col].replace("Undefined", np.nan)
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    return df[guests > 0].reset_index(drop=True)
