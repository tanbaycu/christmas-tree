# ASCII Snow Globe

Hoạt ảnh 3D Quả cầu tuyết mùa đông bằng ký tự ASCII, viết bằng Python, NumPy và `pygame-ce`.

## Điểm nổi bật
- **Tiểu cảnh 3D xoay 360°**: Ngôi nhà gỗ mùa đông mái phủ tuyết dày, cửa sổ chia ô sáng vàng ấm ở cả 4 mặt hắt sáng xuống nền tuyết, cửa chính treo vòng nguyệt quế, dây đèn hiên 20 bóng nhiều màu, ống khói nhả khói uốn lượn và 3 cây thông phủ tuyết.
- **Vòm cầu thủy tinh giải tích**: Viền cầu bằng ký tự tiếp tuyến (`- / | \`) trong suốt hoàn toàn ở giữa, kèm hai dải phản quang cong giữ cố định theo hướng nguồn sáng thật khi tiểu cảnh xoay.
- **320 bông tuyết xoáy bên trong**: Quả cầu rung nhẹ kích hoạt cơn lốc tuyết 3D có kiểm tra độ sâu z-buffer (bay cả trước lẫn sau ngôi nhà), đi kèm bầu trời sao bên ngoài và dòng chữ `L E T   I T   S N O W`.

## Cách chạy

```powershell
cd SNOW-GLOBE
pip install -r requirements.txt
python snow_globe.py
```

Phím điều khiển: `Space` tạm dừng · `R` chạy lại · `S` chụp ảnh PNG · `Esc` thoát.
