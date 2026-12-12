import streamlit as st
import cv2
import numpy as np
import zipfile
import os
import tempfile
import shutil
import re
import pandas as pd
import io
from ultralytics import YOLO

# ================= 配置区 =================
MODEL_PATH = "best.pt"  # 你的 YOLOv8 模型路径
st.set_page_config(page_title="电导仪自动读数系统", layout="wide")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"找不到模型文件：{MODEL_PATH}。请确保已上传至仓库。")
        return None
    return YOLO(MODEL_PATH)

model = load_model()

# ================= 核心处理逻辑 =================
def process_image(img_path, model, temp_c):
    img = cv2.imread(img_path)
    if img is None:
        return None, None, None
    
    results = model(img, verbose=False)[0]
    boxes = results.boxes
    if len(boxes) == 0:
        return img, pd.DataFrame(), pd.DataFrame()

    img_width = img.shape[1]
    mid_x = img_width / 2.0

    left_digits = []
    right_digits = []

    for box in boxes:
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        xyxy = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = map(int, xyxy)
        
        digit_text = model.names[cls_id]
        if not digit_text.isdigit():
            continue

        center_x = (x1 + x2) / 2
        digit_data = {'digit': digit_text, 'x': x1, 'conf': conf, 'box': (x1, y1, x2, y2)}
        
        if center_x < mid_x:
            left_digits.append(digit_data)
        else:
            right_digits.append(digit_data)

    def draw_and_extract(digits_list, is_left):
        digits_list.sort(key=lambda d: d['x'])
        if len(digits_list) == 0:
            return 0.0, 0.0

        for d in digits_list:
            x1, y1, x2, y2 = d['box']
            color = (0, 255, 0) if is_left else (255, 0, 0) # 左边绿，右边蓝
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{d['digit']} ({d['conf']:.2f})"
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        text_result = "".join([d['digit'] for d in digits_list])
        
        # 数据格式化：整数部分1位，小数部分3位 (例如 2.000)
        if len(text_result) >= 4:
            formatted_val = f"{text_result[0]}.{text_result[1:4]}"
        elif len(text_result) > 0:
            formatted_val = text_result
        else:
            formatted_val = "0.000"

        try:
            final_float = float(formatted_val)
        except ValueError:
            final_float = 0.0
            
        avg_conf = np.mean([d['conf'] for d in digits_list]) if digits_list else 0.0
        return final_float, avg_conf

    float_L, conf_L = draw_and_extract(left_digits, True)
    float_R, conf_R = draw_and_extract(right_digits, False)

    base_name = os.path.basename(img_path)
    time_match = re.search(r'(\d+)', base_name)
    time_sec = int(time_match.group(1)) if time_match else 0

    # 若需计算公式，请修改这里
    g_L = float_L 
    g_R = float_R

    df_left = pd.DataFrame([{'time(s)': time_sec, 'G(S)': g_L, 'Confidence Level': round(conf_L, 4)}])
    df_right = pd.DataFrame([{'time(s)': time_sec, 'G(S)': g_R, 'Confidence Level': round(conf_R, 4)}])

    return img, df_left, df_right

# ================= Streamlit UI =================
st.title("📊 电导仪 YOLOv8 自动读数系统")

if model is None:
    st.stop()

with st.sidebar:
    st.header("参数设置")
    temp_c = st.number_input("实验温度 (°C)", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
    st.info("导出的文件将按该温度命名。")

uploaded_zip = st.file_uploader("上传图片压缩包 (.zip)", type=['zip'])

if uploaded_zip is not None:
    if st.button("开始识别与生成结果", type="primary"):
        temp_dir = tempfile.mkdtemp()
        zip_extract_dir = os.path.join(temp_dir, "extracted")
        os.makedirs(zip_extract_dir, exist_ok=True)
        
        try:
            with zipfile.ZipFile(uploaded_zip, 'r') as z:
                z.extractall(zip_extract_dir)
            
            image_files = [f for f in os.listdir(zip_extract_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if not image_files:
                st.error("压缩包内没有找到图片文件！")
                st.stop()
                
            image_files.sort(key=lambda x: int(re.search(r'(\d+)', x).group(1)) if re.search(r'(\d+)', x) else 0)
            
            temp_str = str(int(temp_c))
            
            data_L_list = []
            data_R_list = []
            
            # 使用内存字节流创建图片压缩包，避免占用过多磁盘 I/O
            img_zip_buffer = io.BytesIO()

            progress_bar = st.progress(0)
            status_text = st.empty()

            with zipfile.ZipFile(img_zip_buffer, 'w', zipfile.ZIP_DEFLATED) as z:
                for i, img_name in enumerate(image_files):
                    status_text.text(f"正在处理: {img_name} ({i+1}/{len(image_files)})")
                    img_path = os.path.join(zip_extract_dir, img_name)
                    
                    processed_img, df_L, df_R = process_image(img_path, model, temp_c)
                    
                    if processed_img is not None:
                        # 将画好框的图片写入内存 ZIP
                        _, img_encoded = cv2.imencode('.jpg', processed_img)
                        # 图片直接命名跟原图一致，方便对比，按原图名字存入
                        z.writestr(img_name, img_encoded.tobytes())

                        if not df_L.empty:
                            data_L_list.append(df_L)
                        if not df_R.empty:
                            data_R_list.append(df_R)

                    progress_bar.progress((i + 1) / len(image_files))

            status_text.text("识别完成！")
            
            # --- 准备三个下载文件 ---
            st.success("🎉 处理完成！请分别下载识别结果图片和两份CSV数据文件。")
            
            col1, col2, col3 = st.columns(3)
            
            # 按钮 1：下载结果图片 ZIP
            with col1:
                st.download_button(
                    label="🖼️ 下载识别图片 (ZIP)",
                    data=img_zip_buffer.getvalue(),
                    file_name=f"Recognized_Images_{temp_str}C.zip",
                    mime="application/zip",
                    use_container_width=True
                )

            # 按钮 2：下载左侧电导仪 CSV (1)
            if data_L_list:
                final_df_L = pd.concat(data_L_list).sort_values('time(s)')
                csv_L_data = final_df_L.to_csv(index=False).encode('utf-8-sig') # utf-8-sig 防 Excel 乱码
                with col2:
                    st.download_button(
                        label=f"📄 下载 CSV {temp_str}(1)",
                        data=csv_L_data,
                        file_name=f"{temp_str}(1).csv",
                        mime="text/csv",
                        use_container_width=True
                    )
            else:
                col2.warning("未识别到左侧数据")

            # 按钮 3：下载右侧电导仪 CSV (2)
            if data_R_list:
                final_df_R = pd.concat(data_R_list).sort_values('time(s)')
                csv_R_data = final_df_R.to_csv(index=False).encode('utf-8-sig')
                with col3:
                    st.download_button(
                        label=f"📄 下载 CSV {temp_str}(2)",
                        data=csv_R_data,
                        file_name=f"{temp_str}(2).csv",
                        mime="text/csv",
                        use_container_width=True
                    )
            else:
                col3.warning("未识别到右侧数据")

        except Exception as e:
            st.error(f"处理出错: {e}")
        finally:
            shutil.rmtree(temp_dir)