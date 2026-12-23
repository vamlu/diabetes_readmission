# Dự đoán tái nhập viện trong 30 ngày ở bệnh nhân tiểu đường

Manuscript V2 khảo sát ảnh hưởng của thiết kế đánh giá lên kết quả dự đoán. Cohort Main gồm 99.343 encounters của 69.990 bệnh nhân, với 11.314 encounters dương tính. Sáu protocol A, A′, B, C, C0 và C00 được đánh giá với Logistic Regression và LightGBM qua 10 seed. Trong mỗi seed, các scenario dùng chung Common Test tách theo bệnh nhân.

Nguồn dữ liệu UCI: [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008).

## Demo khoảng 6 phút

1. **0:00–1:00 · Dữ liệu và cohort.** Giới thiệu mục tiêu, sau đó mở [cohort và split gốc](day01.py) và [tiền xử lý V2](Protocol_V2/src/preparation.py).
2. **1:00–2:00 · Thiết kế đánh giá.** Mở phần Methods trong [manuscript Edited](manuscript/Manuscript_V2_Reviewer_Resolved_Edited.docx) rồi chỉ phần split, scenario và hai model trong [engine V2](Protocol_V2/engine.py). Giải thích Common Test tách theo bệnh nhân.
3. **2:00–3:40 · RQ1 và RQ2.** Mở [Figure 1 · AUROC](figures/Figure_1_scenario_ROC_AUC.png), [Figure 2 · AP](figures/Figure_2_scenario_Average_Precision.png), [Figure 4 · chênh lệch](figures/Figure_4_optimism_delta.png) và [bảng RQ1](results/Manuscript/RQ_Postprocessing/RQ1_internal_vs_common.csv). Internal và Common Test là hai quần thể đánh giá khác nhau, nên diễn giải chênh lệch theo hướng mô tả. Mở [lineage của B](results/P4_FINAL_AUDIT/scenario_B_audit/lineage_summary.csv) để chỉ các contributor từ Internal Test và số lượt contributor từ Common Test bằng 0 trong audit. [Bảng RQ2](results/Manuscript/RQ_Postprocessing/RQ2_imbalance.csv) so sánh SMOTENC, class weighting và no adjustment.
4. **3:40–5:00 · RQ3.** Mở Table 5 trong [manuscript](manuscript/Manuscript_V2_Reviewer_Resolved_Edited.docx), [bảng calibration](results/Manuscript/RQ_Postprocessing/RQ3_calibration.csv) và [Figure 5 · Recall tại 0,5](figures/Figure_5_recall_at_0_5.png). Mapping được chọn bằng Validation Brier. Trình bày riêng mức giảm Brier và Recall tại ngưỡng cố định 0,5. [Figure 3 · Brier](figures/Figure_3_scenario_Brier.png) là hình tham chiếu.
5. **5:00–6:00 · RQ4 và kết luận.** Chọn một hình subgroup theo [age](figures/Figure_6_fairness_age.png), [gender](figures/Figure_7_fairness_gender.png) hoặc [race](figures/Figure_8_fairness_race.png). Đối chiếu [bảng RQ4](results/Manuscript/RQ_Postprocessing/RQ4_subgroup_gaps.csv) hoặc Appendix Table A1 nhúng trong bản Word. Trình bày Recall, FPR, Brier và gap max–min trên các nhóm đủ điều kiện. Pilot có một seed và kết quả subgroup mang tính mô tả.

## Cấu trúc

- `Protocol_V2/` chứa mã scenario, model, cấu hình V2 và kết quả cấp lần chạy. Các script Python ở gốc cung cấp hàm dùng chung cho cohort, preprocessing và đánh giá.
- `results/Manuscript/RQ_Postprocessing/` chứa bốn bảng RQ và [ghi chú phương pháp](results/Manuscript/RQ_Postprocessing/Methods_and_Manuscript_Notes.md).
- `results/P4_FINAL_AUDIT/` chứa kết quả tổng hợp lineage, calibration và [báo cáo audit](results/P4_FINAL_AUDIT/FINAL_AUDIT_REPORT.md). Các đường dẫn provenance bên trong tài liệu và CSV có thể trỏ đến artifact của project gốc.
- `figures/` chứa Figures 1–8 đã audit. `manuscript/` chứa bản Edited với Appendix Table A1.

Mở README, hình, CSV và Word để demo trực tiếp. Các script huấn luyện cần dữ liệu UCI và môi trường của dự án gốc. Gói demo dùng bảng và hình đã lưu, nên phần trình chiếu chạy được ngay sau khi giải nén.
