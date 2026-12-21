# Kiểm tra tần suất vocabulary decoder

Đếm lại đúng tokens/NFKC/lower trên113287ảnhTRAIN(train+restval),566747caption. Metadata SHA2fd99922… khớp input đãkhóa. Tổng26933token khácnhau. Sắp(-count,word), lấy9996token rồi thêm4special. Kết quả khớp từng phần tử với vocabulary Baseline vàM2 TEST đã dùng.

Từ cuối ởvocabindex9999 là `11:20`, tần suất4. Tần suất nhỏnhất trongvocab là4, khôngcótừ tần suất1. Có3token dưới5lần `$1`, `10:20`, `11:20`, mỗi token4lần. Token đầu bịloại `1800s` cũng4lần vì thứtự lexicographic khi bằngtầnsuất. Các từ tầnsuất1toànTRAIN có10887 vàđều khônglọt top9996.

Quy tắc vẫn là top9996, không phải lọcminfrequency5. Khôngthayvocab/checkpoint/notebooktrain. Chỉthốngkêmetadata,khôngmodel.
