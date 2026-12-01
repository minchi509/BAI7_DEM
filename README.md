# Bài 7: Mô hình tuyến tính tổng quát cho dữ liệu đếm (AS3179 Mô hình thống kê)

Kho mã: https://github.com/minchi509/BAI7_DEM

Báo cáo và mã Python kiểm chứng lý thuyết Bài 7 về dữ liệu đếm trên hai bộ dữ liệu:

- (ii) Yêu cầu bồi thường bảo hiểm: hồi quy Poisson với số hạng bù (offset), tỷ số tỷ suất.
- (iii) Số khiếu nại tuần mô phỏng tại 200 cửa hàng: quá phân tán, tựa Poisson, nhị thức âm.

Các thuật toán được cài đặt trực tiếp bằng numpy và scipy: bình phương tối thiểu có trọng số lặp (IRLS),
khoảng tin cậy hàm hợp lý hồ sơ, ước lượng hợp lý cực đại cho nhị thức âm, phần dư phân vị ngẫu nhiên hóa,
sai số chuẩn sandwich và mô phỏng. Mọi tệp trong kho đều ứng với một nội dung có trong báo cáo.

## Bố cục

```
BAI7_DEM/
├── README.md
├── requirements.txt
├── .gitignore
├── bai7_count_models.py        mã nguồn đầy đủ, chạy một lần ra toàn bộ kết quả của báo cáo
├── bai7_count_models.ipynb     cùng mã, dạng notebook đã chạy sẵn, có ô giải thích trước và sau mỗi mục
├── report/
│   ├── BaoCao_Bai7_DuLieuDem.tex   báo cáo LaTeX (XeLaTeX), lấy hình từ outputs/figures
│   └── BaoCao_Bai7_DuLieuDem.pdf   báo cáo PDF
└── outputs/
    ├── data/
    │   ├── insurance_claims_raw.csv                      (ii) bản gốc, đúng như Bảng 1
    │   ├── insurance_claims_processed.csv                (ii) đã xử lý: young, urban, log_t, tỷ suất
    │   ├── complaints_simulated.csv                      (iii) dữ liệu phân tích: store_id, x, y
    │   └── complaints_simulated_with_latent_truth.csv    (iii) thêm kỳ vọng thật và mức khiếu nại riêng
    │                                                     của từng cửa hàng (dùng ở Mục 1.2)
    ├── figures/
    │   ├── hinh1_ty_suat_bao_hiem.pdf                    Hình 1
    │   ├── hinh2_hieu_chuan_phuong_sai_qq.pdf            Hình 2
    │   └── hinh3_khieu_nai_tan_suat.pdf                  Hình 3
    └── results/
        ├── bang2_hoi_quy_poisson_bao_hiem.csv            Bảng 2
        ├── bang3_tinh_chat_uoc_luong_hop_ly_cuc_dai.csv  Bảng 3
        ├── bang4_phan_tich_do_lech_mo_hinh.csv           Bảng 4 (cột trái: các mô hình)
        ├── bang4_phan_tich_do_lech_kiem_dinh.csv         Bảng 4 (cột phải: các kiểm định)
        ├── bang5_so_sanh_mo_hinh_khieu_nai.csv           Bảng 5
        ├── bang6_mo_phong_do_bao_phu.csv                 Bảng 6 và các số liệu mô phỏng ở Mục 3.6
        ├── results.json                                  mọi con số xuất hiện trong báo cáo
        └── run_log.txt                                   nhật ký lần chạy
```

Bảng 7 (so sánh hai bài toán) là bảng nhận xét; các con số trong đó lấy từ các bảng trên. Các bảng kiểm chứng
nhỏ không đánh số trong báo cáo (cột "Đánh giá") lấy số trực tiếp từ `results.json`.

## Chạy

Trên Google Colab (không cần cài gì): mở https://colab.research.google.com, chọn File → Upload notebook,
tải `bai7_count_models.ipynb` lên rồi chọn Runtime → Run all. Hình hiện ngay dưới ô lệnh.

Trên máy tính:

```
pip install -r requirements.txt
python bai7_count_models.py
```

Chương trình chạy khoảng 15 giây và ghi lại thư mục `outputs/`. Mọi thủ tục ngẫu nhiên có hạt giống
cố định (7 cho dữ liệu (iii); 2026 đến 2030 và 2033 cho các mô phỏng), nên chạy lại cho đúng các con số
trong báo cáo. Kết quả trong kho được tạo bằng Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0, matplotlib 3.11
(phiên bản ghi ở dòng đầu `run_log.txt`); dữ liệu (iii) sinh ra trùng với số liệu của bài giảng.

Biên dịch báo cáo: vào thư mục `report/`, chạy `xelatex BaoCao_Bai7_DuLieuDem.tex` hai lần.

## Đối chiếu mục báo cáo với mã nguồn

Các phần trong `bai7_count_models.py` được đánh số trùng với mục của báo cáo.

| Mục trong báo cáo | Bảng, hình |
|---|---|
| 1.1 Dữ liệu (ii) | Bảng 1, Hình 1 |
| 1.2 Dữ liệu (iii) | |
| 2.1 Phân phối Poisson thuộc họ phân tán mũ | |
| 2.2 Hồi quy Poisson với số hạng bù và tỷ số tỷ suất | Bảng 2 |
| 2.3 Tính chất của ước lượng hợp lý cực đại | Bảng 3 |
| 2.4 Vai trò của số hạng bù | |
| 2.5 Độ lệch, kiểm định tỷ số hợp lý và tương tác | Bảng 4 |
| 2.6 Phần dư và độ phân tán | |
| 3.1 Quá phân tán sinh ra từ hỗn hợp Poisson–gamma | |
| 3.2 Phát hiện quá phân tán | Hình 2 |
| 3.3 Tựa Poisson và sai số chuẩn vững | |
| 3.4 Hồi quy nhị thức âm | Bảng 5, Hình 3 |
| 3.5 Phần dư phân vị ngẫu nhiên hóa | Hình 2 (phải) |
| 3.6 Kiểm chứng bằng mô phỏng | Bảng 6 |
| 4 Đối chiếu hai bài toán số đếm, ý nghĩa thực tiễn | Bảng 7 |

## Kết quả chính

| Nội dung | Kết quả |
|---|---|
| (ii) Tỷ số tỷ suất của tài xế trẻ (khoảng tin cậy 95%) | 2.21 (1.68; 2.89) |
| (ii) Tỷ số tỷ suất của đô thị (khoảng tin cậy 95%) | 1.43 (1.07; 1.92) |
| (ii) Độ lệch của mô hình, số bậc tự do | 0.148; 1 |
| (ii) Tỷ số tỷ suất theo tuổi khi bỏ số hạng bù | 0.68 (đảo chiều kết luận) |
| (iii) Độ phân tán Pearson của mô hình Poisson | 3.12 |
| (iii) AIC của Poisson / nhị thức âm | 1137.8 / 959.3 |
| (iii) κ̂ của nhị thức âm (giá trị thật 2) | 1.97 |
| Mô phỏng: tỷ lệ khoảng tin cậy 95% của β₁ chứa giá trị thật, sai số chuẩn Poisson | 72.2% |
| Mô phỏng: cùng tỷ lệ với tựa Poisson / sandwich / nhị thức âm | 94.7% / 94.3% / 94.8% |

## Nguồn dữ liệu

- (ii): dữ liệu minh họa trong bài giảng Bài 7 của học phần AS3179 Mô hình thống kê (Khoa Khoa học Ứng dụng,
  Trường Đại học Bách khoa, Đại học Quốc gia Thành phố Hồ Chí Minh); toàn bộ số liệu nằm trong `insurance_claims_raw.csv`.
- (iii): mô phỏng theo thiết kế trong bài giảng Bài 7 với `numpy.random.default_rng(7)`; mã sinh dữ liệu ở mục 1.2
  của `bai7_count_models.py`.
