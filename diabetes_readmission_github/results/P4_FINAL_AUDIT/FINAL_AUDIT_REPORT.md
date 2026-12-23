# FINAL AUDIT REPORT

## PASS — Tính nhất quán của calibration và metrics

Đã kiểm tra 172 ô fit và tái tính 1.376 dòng đánh giá từ prediction đã khóa. Xác suất raw khớp prob_none. Xác suất selected và nhãn tại 0,5 khớp cột phương pháp đã chọn. Áp lại từng calibrator lên raw probability khớp các cột xác suất đã lưu trong dung sai 1e-10 và giữ cùng quyết định tại 0,5. Phương pháp được chọn khớp bảng xếp hạng Validation Brier và quy tắc tie-break đã lưu. Không có sai khác ở confusion matrix, Precision, Recall, F1, AUROC, AP hay Brier.

## WARNING — Recall tại ngưỡng 0,5

Trên 120 ô Main Common Test, sau calibration đã chọn có 100 ô Recall < 1% và 48 ô Recall bằng 0. Raw probability có TP > 0 ở cả 120 ô. Trong 48 ô Recall bằng 0, 47 ô không có xác suất đạt 0,5 và một ô có prediction dương nhưng TP = 0. Có 37 ô không có prediction dương khi chọn sigmoid và 10 ô khi chọn isotonic.

Ví dụ A / LightGBM / seed 101 giảm từ 179 prediction dương và 66 TP xuống 0 prediction dương và 0 TP. Brier giảm từ 0,105598 xuống 0,099091. Phân phối xác suất sau hiệu chỉnh và quy tắc >= 0,5 giải thích kết quả. Chọn theo Validation Brier không tối ưu trực tiếp Recall tại ngưỡng này. Phép replay không tìm thấy lỗi áp calibration hoặc so ngưỡng. Đây là audit của calibrator và predictions đã lưu, không phải kiểm toán lại toàn bộ quá trình fit. Manuscript nên báo cả số prediction dương, TP và Recall bên cạnh Brier, AP và AUROC. Ngưỡng Common Test giữ ở 0,5.

## PASS và WARNING — Scenario B

Đối chiếu lineage, assignment theo anchor và tổng nguồn chéo khớp cho 22 ô B. Cờ synthetic trong predictions Internal/Common đạt kiểm tra. Không phát hiện nguồn synthetic thuộc Common Test trong lineage của B. Nguồn từ Internal Test vào synthetic Train có thật và là giới hạn của nhánh B. Khi diễn giải B so với C, ghi rõ cả ảnh hưởng của đồ thị và nguồn synthetic chéo.

## PASS và WARNING — Fairness

Đối chiếu 3.188 dòng subgroup Common Test với bảng fairness đã lưu. Có 2.384 dòng đủ điều kiện và 804 dòng bị đánh dấu thiếu mẫu. Gap chỉ tính trên các nhóm đủ điều kiện và là mô tả, không dùng để suy ra ý nghĩa thống kê hoặc kết luận công bằng.

## PASS — Tái tạo 7 hình

Dùng 7 PNG Protocol V2 đã giao làm tập đối chiếu P3D. Cả 7 bản tái tạo khớp từng byte và từng pixel với PNG gốc. CSV nguồn, tên hình và kết quả so sánh nằm trong figure_reproduction/figure_checks.csv. Fairness trong hình dùng Main và lấy trung bình các subgroup/seed đủ điều kiện. Hình scenario dùng mean và SD qua seeds, còn hình optimism dùng mean AP Internal trừ Common.

## WARNING — Hai trường Audit Gate gây hiểu nhầm

main_fits_completed và sensitivity_fits_completed bằng 0 vì code gán cố định khi ghi JSON. Số fit thực tế là 120 Main, 40 Sensitivity và 12 Pilot, đối chiếu từ manifest và các gate hoàn thành. Cần chú thích phạm vi khi trích gate.

## FAIL — Không phát hiện trong các phép kiểm đã chạy

Không có bằng chứng yêu cầu rerun hoặc sửa pipeline ở phạm vi audit này. Các lưu ý cần giữ khi viết manuscript là Recall rất thấp ở ngưỡng cố định, ảnh hưởng nguồn chéo ở Internal Test của B, giới hạn subgroup và ý nghĩa thực của hai trường gate.
