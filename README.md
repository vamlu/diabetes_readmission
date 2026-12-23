# Dự đoán tái nhập viện trong 30 ngày ở bệnh nhân tiểu đường

Manuscript V2 khảo sát ảnh hưởng của thiết kế đánh giá lên kết quả dự đoán. Cohort Main gồm 99.343 encounters của 69.990 bệnh nhân, với 11.314 encounters dương tính. Sáu protocol A, A′, B, C, C0 và C00 được đánh giá với Logistic Regression và LightGBM qua 10 seed. Trong mỗi seed, các scenario dùng chung Common Test tách theo bệnh nhân.

Nguồn dữ liệu UCI: [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008).

## Cấu trúc

- `Protocol_V2/` chứa mã scenario, model, cấu hình V2 và kết quả cấp lần chạy. Các script Python ở gốc cung cấp hàm dùng chung cho cohort, preprocessing và đánh giá.
- `results/Manuscript/RQ_Postprocessing/` chứa bốn bảng RQ và [ghi chú phương pháp](results/Manuscript/RQ_Postprocessing/Methods_and_Manuscript_Notes.md).
- `results/P4_FINAL_AUDIT/` chứa kết quả tổng hợp lineage, calibration và [báo cáo audit](results/P4_FINAL_AUDIT/FINAL_AUDIT_REPORT.md). Các đường dẫn provenance bên trong tài liệu và CSV có thể trỏ đến artifact của project gốc.
- `figures/` chứa Figures 1–8 đã audit. `manuscript/` chứa bản Edited với Appendix Table A1.

Mở README, hình, CSV và Word để demo trực tiếp. Các script huấn luyện cần dữ liệu UCI và môi trường của dự án gốc. Gói demo dùng bảng và hình đã lưu, nên phần trình chiếu chạy được ngay sau khi giải nén.
