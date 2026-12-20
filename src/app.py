from pathlib import Path

import streamlit as st
import torch
from torch import nn
from torchvision import models
from PIL import Image
import csv
import hashlib
from datetime import datetime
import pandas as pd

st.set_page_config(page_title="包装模拟分拣", layout="centered")

PROJECT = Path(__file__).resolve().parent.parent
RECORD_DIR = PROJECT / "records"
RECORD_DIR.mkdir(exist_ok=True)
RECORD_FILE = RECORD_DIR / "sorting_records.csv"

FIELDS = [
    "时间", "图片名", "图片指纹", "模型",
    "原始预测", "置信度", "是否人工复核",
    "确认类别", "分拣口", "状态"
]
NAMES = {
    "cardboard": "纸箱包装",
    "plastic_mailer": "塑料快递袋",
    "bubble_wrap": "气泡缓冲包装"
}

BINS = {
    "cardboard": "1号分拣口",
    "plastic_mailer": "2号分拣口",
    "bubble_wrap": "3号分拣口"
}


@st.cache_resource
def load_model():
    checkpoint = torch.load(
        PROJECT / "models" / "packaging_resnet18_best.pt",
        map_location="cpu",
        weights_only=True
    )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    idx_to_class = {
        index: name
        for name, index in checkpoint["class_to_idx"].items()
    }

    transform = models.ResNet18_Weights.DEFAULT.transforms()
    return model, idx_to_class, transform


st.title("📦 回收包装识别与模拟分拣")
st.caption("支持纸箱包装、塑料快递袋、气泡缓冲包装。仅为软件演示。")

# 只是演示设置，尚未通过验证集确定
threshold = st.slider(
    "人工复核阈值（演示设置）",
    min_value=0.0,
    max_value=1.0,
    value=0.80,
    step=0.05
)

st.caption("置信度不保证预测正确，也不能可靠识别所有范围外物品。")

uploaded = st.file_uploader(
    "上传一张单物品包装图片",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception:
        st.error("图片无法读取，请重新上传。")
        st.stop()

    st.image(image, caption="待识别图片", width=350)

    try:
        model, idx_to_class, transform = load_model()

        with torch.no_grad():
            x = transform(image).unsqueeze(0)
            scores = torch.softmax(model(x), dim=1)[0]

        index = scores.argmax().item()
        category = idx_to_class[index]
        confidence = scores[index].item()

    except Exception as error:
        st.error(f"识别失败：{error}")
        st.stop()

    st.subheader("识别结果")
    st.write("预测类别：", NAMES[category])
    st.write(f"模型置信度：{confidence:.2%}")

    needs_review = confidence < threshold
    selected = category

    if needs_review:
        st.warning("低于演示阈值，等待人工确认，暂不模拟分拣。")

        choice = st.selectbox(
            "人工确认类别",
            ["请选择", "无法判断"] + list(NAMES.values())
        )

        if choice in ["请选择", "无法判断"]:
            selected = None
        else:
            selected = next(
                key for key, value in NAMES.items()
                if value == choice
            )

    st.subheader("模拟分拣箱")

    columns = st.columns(3)

    for column, key in zip(columns, NAMES):
        with column:
            if selected == key:
                st.success(f"✅ {BINS[key]}\n\n{NAMES[key]}")
            else:
                st.info(f"{BINS[key]}\n\n{NAMES[key]}")

    if selected is not None:
        st.write("建议送往：", BINS[selected])

        if st.button("执行软件模拟分拣"):
            # 同一会话中，同一图片只记录一次
            image_hash = hashlib.sha256(
                uploaded.getvalue()
            ).hexdigest()

            if "recorded_images" not in st.session_state:
                st.session_state.recorded_images = set()

            if image_hash in st.session_state.recorded_images:
                st.warning("当前会话中这张图片已经记录，请勿重复提交。")
            else:
                row = {
                    "时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "图片名": uploaded.name,
                    "图片指纹": image_hash,
                    "模型": "packaging_resnet18_best.pt",
                    "原始预测": NAMES[category],
                    "置信度": f"{confidence:.4f}",
                    "是否人工复核": "是" if needs_review else "否",
                    "确认类别": NAMES[selected] if needs_review else "",
                    "分拣口": BINS[selected],
                    "状态": "软件模拟完成"
                }

                try:
                    write_header = (
                        not RECORD_FILE.exists()
                        or RECORD_FILE.stat().st_size == 0
                    )

                    with open(
                        RECORD_FILE,
                        "a",
                        newline="",
                        encoding="utf-8-sig"
                    ) as file:
                        writer = csv.DictWriter(
                            file, fieldnames=FIELDS
                        )

                        if write_header:
                            writer.writeheader()

                        writer.writerow(row)

                except OSError as error:
                    st.error(f"记录保存失败：{error}")
                else:
                    st.session_state.recorded_images.add(image_hash)

                    st.success(
                        f"软件模拟完成："
                        f"{NAMES[selected]} → {BINS[selected]}"
                    )
                    st.caption("记录已保存；未控制实体设备。")


# 以下代码从最左边开始，不要缩进
st.divider()
st.subheader("处理记录")

if RECORD_FILE.exists():
    try:
        records = pd.read_csv(
            RECORD_FILE,
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False
        )

        st.write(f"已保存 {len(records)} 条模拟分拣记录")

        st.dataframe(
            records.drop(columns=["图片指纹"]).tail(20),
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "下载全部记录CSV",
            data=RECORD_FILE.read_bytes(),
            file_name="sorting_records.csv",
            mime="text/csv"
        )

    except Exception as error:
        st.error(f"记录读取失败：{error}")
else:
    st.info("暂无记录，完成一次模拟分拣后会显示在这里。")