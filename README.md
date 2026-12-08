# Maritime AIS Spatio-Temporal Clustering

**Đề tài:** Cải tiến thuật toán phân cụm dựa trên mật độ trong không gian mạng đường biển cho dữ liệu nỗ lực đánh bắt AIS vùng biển Nam Trung Bộ (trọng tâm Khánh Hòa).

- **Sinh viên thực hiện:** Nguyễn Ngọc Gia Bảo (MSSV: 65130193 – Lớp: 65.CNTT-1, Trường Đại học Nha Trang)
- **Giảng viên hướng dẫn:** TS. Nguyễn Thủy Đoan Trang
- **Phạm vi nghiên cứu:** Khung tọa độ $10.5^\circ\text{N} - 13.5^\circ\text{N}$, $108.5^\circ\text{E} - 111.0^\circ\text{E}$ (Vùng lõi đánh giá: $11.3^\circ\text{N} - 13.2^\circ\text{N}$, $< 110^\circ\text{E}$).

## 1. Cấu trúc thư mục
```text
├── .streamlit/            # Cấu hình giao diện Dark Ocean cho Streamlit
├── data/
│   ├── raw/               # Dữ liệu thô GFW & đường bờ OSM (bị loại trừ khỏi Git qua .gitignore)
│   └── processed/         # Đồ thị biển 8 hướng (.pkl) và các bảng kết quả đã tổng hợp phục vụ dashboard
├── docs/
│   └── figures/           # Biểu đồ phân tích độ nhạy tham số, toàn vùng và biến động mùa gió
├── scripts/               # Trích xuất dữ liệu thô, kiểm tra dữ liệu và phân tích dịch chuyển mùa gió
├── src/                   # Lõi thuật toán (đồ thị biển 8 hướng, baselines, Adaptive NS-DBSCAN)
├── app.py                 # Dashboard bản đồ tương tác (Streamlit + Folium)
├── .gitignore
├── requirements.txt
└── README.md
```

## 2. Cài đặt & Chạy Dashboard
Yêu cầu Python 3.11+ (khuyến nghị 3.11 hoặc 3.12 khi deploy lên Streamlit Community Cloud):

```bash
pip install -r requirements.txt
streamlit run app.py
```

*(Thư mục `data/processed/` đã đính kèm sẵn đồ thị biển và các tệp kết quả tổng hợp để khởi chạy trực tiếp dashboard mà không cần tải lại dữ liệu thô.)*

## 3. Thứ tự chạy toàn bộ Pipeline xử lý
Nếu muốn tái tạo lại toàn bộ kết quả từ dữ liệu thô trong `data/raw/`, chạy tuần tự các bước sau:

1. `python scripts/extract_gfw.py` — Trích xuất bản ghi AIS vùng Khánh Hòa – Nam Trung Bộ năm 2024.
2. `python src/maritime_graph.py` — Cắt ranh giới đất liền OSM và dựng đồ thị mặt biển 8 hướng (`maritime_graph_8dir.pkl`: 59.106 nút, 233.643 cạnh).
3. `python src/prepare_data.py` — Ánh xạ 138 ô sát mép bờ qua `cKDTree` và tổng hợp đặc trưng không gian – thời gian (`ais_grid_features_2024.csv`, `ais_monthly_grid_2024.csv`).
4. `python src/baselines.py` — Chạy đối chứng DBSCAN chuẩn (Haversine) và NS-DBSCAN tĩnh ($\varepsilon = 3,5\text{ km}$).
5. `python src/adaptive_ns_dbscan.py` — Chạy Adaptive NS-DBSCAN đề xuất ($k = 18$, $\alpha = 1,05$, $\varepsilon_i \in [2,5;\ 8,5]\text{ km}$).
6. `python src/sensitivity_and_full_region.py` — Khảo sát độ nhạy tham số $(k, \alpha)$ và mở rộng phân cụm toàn vùng Nam Trung Bộ.
7. `python src/spatiotemporal_analysis.py` & `python scripts/analyze_monsoon_shifts.py` — Tính hồ sơ cụm và phân tích dịch chuyển ngư trường giữa mùa gió Đông Bắc (T11–T4) và Tây Nam (T5–T10).

## 4. Kết quả thực nghiệm chính

### Đối chứng thuật toán trên vùng lõi Khánh Hòa (4.152 nút cốt lõi, $\ge 20\text{ giờ}$)
| Thuật toán | Số cụm | Tỷ lệ điểm nhiễu | Giờ đánh bắt bảo toàn | Khoảng cách nội cụm TB ($k=10$) |
| :--- | :---: | :---: | :---: | :---: |
| DBSCAN chuẩn (Haversine, $\varepsilon = 3,5\text{ km}$) | 6 | 11,75% (488 nút) | 92,52% | 2,00 km |
| NS-DBSCAN tĩnh (Đường biển, $\varepsilon = 3,5\text{ km}$) | 8 | 13,61% (565 nút) | 91,01% | 1,97 km |
| **Adaptive NS-DBSCAN (Đề xuất)** | **7** | **5,39% (224 nút)** | **96,63%** | **2,38 km** |

- **Mở rộng toàn vùng Nam Trung Bộ (`10.5°N–13.5°N`):** Phát hiện **15 cụm** ngư trường lớn, tỷ lệ nhiễu **10,60%**, bảo toàn **95,35%** tổng giờ đánh bắt.
- **Động lực mùa gió 2024:** Cường độ khai thác mùa gió Tây Nam (T5–T10) đạt **538.461,6 giờ** trên **11.156 ô** có cụm (gấp **2,62 lần** mùa gió Đông Bắc T11–T4 với **205.481,5 giờ** trên **5.519 ô**).

![Khảo sát độ nhạy tham số và phân cụm toàn vùng](docs/figures/fig6_sensitivity_and_full_region.png)
![Dịch chuyển trọng tâm ngư trường theo mùa gió](docs/figures/fig7_monsoon_seasonal_shifts.png)