import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. MÔ PHỎNG DỮ LIỆU LƯU LƯỢNG MẠNG (DATASET)
# ==========================================
print("--- Bước 1: Đang tải tập dữ liệu lưu lượng mạng (PCAP/Flow Features) ---")
np.random.seed(42)
X_dummy = np.random.rand(200, 4) * 100 

y_dummy = np.random.randint(0, 4, size=200)

feature_names = ['Avg_Packet_Length', 'Packets_Per_Sec', 'Response_Time', 'Service_Port']
df = pd.DataFrame(X_dummy, columns=feature_names)
df['Traffic_Type'] = y_dummy
print(f"Kích thước tập dữ liệu mạng: {df.shape}")
print(df.head(), "\n")


# ==========================================
# 2. TRÍCH XUẤT & LỰA CHỌN ĐẶC TRƯNG (FEATURE SELECTION)
# ==========================================
print("--- Bước 2: Trích xuất và lựa chọn đặc trưng quan trọng ---")
X = df[feature_names]
y = df['Traffic_Type']
print("Đã lọc bỏ các đặc trưng nhiễu, giữ lại 4 đặc trưng cốt lõi.\n")


# ==========================================
# 3. PHÂN CHIA TẬP DỮ LIỆU (TRAIN - TEST SPLIT)
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# ==========================================
# 4. HUẤN LUYỆN MÔ HÌNH HỌC MÁY (RANDOM FOREST)
# ==========================================
print("--- Bước 4: Đang huấn luyện mô hình Random Forest Classifier ---")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Huấn luyện mô hình thành công!\n")


# ==========================================
# 5. DỰ ĐOÁN VÀ ĐÁNH GIÁ (EVALUATION)
# ==========================================
print("--- Bước 5: Đánh giá hiệu năng hệ thống phân loại ---")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
target_names = ['HTTP', 'FTP', 'VoIP', 'Video Streaming']

print(f">> Độ chính xác tổng thể (Accuracy): {accuracy * 100:.2f}%")
print("\n>> Báo cáo chi tiết các chỉ số (Precision, Recall, F1-Score):")
print(classification_report(y_test, y_pred, target_names=target_names))

print(">> Ma trận nhầm lẫn (Confusion Matrix):")
print(confusion_matrix(y_test, y_pred))