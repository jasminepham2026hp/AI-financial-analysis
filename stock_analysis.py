#Dự án phân tích giá cổ phiếu
import numpy as np

np.random.seed(42)
returns = np.random.normal(0.0005, 0.01, 250)
prices = 100 * np.cumprod(1 + returns)

#np.random.seed(42) cố định số ngẫu nhiên, nên lần nào chạy cũng ra cùng kết quả.
# returns là 250 mức sinh lời hằng ngày (trung bình 0.05%, độ lệch chuẩn 1%).
# np.cumprod nhân dồn, biến sinh lời mỗi ngày thành đường giá bắt đầu từ 100.

#Yêu cầu phân tích, in kết quả có định dạng:
# 1.Giá đầu, giá cuối, tổng lợi nhuận (%)
# 2.Ngày giá cao nhất và giá thấp nhất (dùng argmax, argmin)
# 3.Số ngày tăng và số ngày giảm
# 4.Ngày lãi nhiều nhất và ngày lỗ nhiều nhất (%)=
# 5.Trung bình trượt 20 ngày: in giá trị cuối cùng
# 6.Thách thức nhỏ: mức sụt giảm lớn nhất từ đỉnh (maximum drawdown). Mình sẽ giải thích nếu bạn muốn làm.
#Vì dữ liệu ngẫu nhiên nên mình không có sẵn con số mong đợi, nhưng bạn kiểm tra hợp lý: len(prices) là 250, số ngày tăng cộng số ngày giảm xấp xỉ 249, và giá luôn dương.

#Làm bài 
#1.Giá đầu, giá cuối, tổng lợi nhuận (%)
profit_percent = ((prices[-1] - prices[0]) / prices[0]) * 100
#print(f"Giá đầu: {prices[0]:.2f}, Giá cuối: {prices[-1]:.2f}, Lợi nhuận: {profit_percent:.2f}%")


#2.Ngày giá cao nhất và giá thấp nhất (dùng argmax, argmin)
argmax = np.argmax(prices)
argmin = np.argmin(prices)
#print(f"Ngày giá cao nhất: {argmax} ({np.max(prices):.2f}), Ngày giá thấp nhất: {argmin}({np.min(prices):.2f})")


# 3.Số ngày tăng và số ngày giảm
#Số ngày tăng
diff = np.diff(prices)
day_up = np.sum(diff > 0)
day_down = np.sum(diff < 0)
#print(f"Số ngày tăng: {day_up}, Số ngày giảm: {day_down}")


# 4.Ngày lãi nhiều nhất và ngày lỗ nhiều nhất (%)=
#Tính tỉ suất sinh lời hàng ngày giữa các phiên liên tiếp
daily_return = (np.diff(prices) / prices[:-1]) * 100
profit_max_date = np.argmax(daily_return)
profit_min_date = np.argmin(daily_return)

#print(f"Ngày lãi nhiều nhất: {profit_max_date} ({np.max(daily_return):.2f}%), Ngày lỗ nhiều nhất: {profit_min_date} ({np.min(daily_return):.2f}%)")


# 5.Trung bình trượt 20 ngày: in giá trị cuối cùng
tbt = np.ones(20) / 20
tbt30 = np.convolve(prices, tbt, mode='valid') 
#print(f"Trung bình trượt 20 ngày (giá trị cuối cùng): {tbt30[-1]:.2f}")



# 6.Thách thức nhỏ: mức sụt giảm lớn nhất từ đỉnh (maximum drawdown). 
#np.maximum.accumulate(prices) => giá cao nhất từ đầu đến ngày đó
running_max = np.maximum.accumulate(prices)
#Tính tỷ lệ sụt giảm (%) so với đỉnh tại mỗi ngày
drawdowns = (prices - running_max) / running_max * 100

#lấy mức sụt giảm sâu nhất
max_drawdown = np.min(drawdowns)
#Ví dụ nếu mảng giá là [100, 105, 102, 110], thì running_max sẽ là [100, 105, 105, 110] 
# (tại ngày thứ 3 dù giá tụt xuống 102 nhưng đỉnh cao nhất trước đó vẫn là 105)
print(f"Mức sụt giảm lớn nhất từ đỉnh: {max_drawdown:.2f}%")
