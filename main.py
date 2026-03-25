import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

# --- 1. VERİYİ YERELDEN OKUMA ---
print("Veri seti yükleniyor...")

try:
    dataset = pd.read_csv('Churn_Modelling.csv')
    print("Veri başarıyla okundu!")
except FileNotFoundError:
    print("HATA: 'Churn_Modelling.csv' dosyası bulunamadı!")
    print("Lütfen csv dosyasını bu kod dosyasının (main.py) olduğu klasöre attığından emin ol.")
    exit()

# Gereksiz sütunları (Sıra No, Müşteri ID, Soyisim) atıyoruz
# Verideki ilk 3 sütun (RowNumber, CustomerId, Surname) çöp, onları almıyoruz.
X = dataset.iloc[:, 3:-1].values
y = dataset.iloc[:, -1].values

# -- Kategorik Verileri Sayısala Çevirme --
# Cinsiyet (Kadın/Erkek -> 0/1)
le = LabelEncoder()
X[:, 2] = le.fit_transform(X[:, 2])

# Ülke (Fransa/Almanya/İspanya) -> One Hot Encoding
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [1])], remainder='passthrough')
X = np.array(ct.fit_transform(X))

# Eğitim ve Test setine ayırma (%80 Eğitim - %20 Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# -- Ölçekleme (Scaling) --
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# --- 2. YAPAY SİNİR AĞI MİMARİSİ ---
print("YSA Modeli oluşturuluyor...")

model = Sequential()

# Giriş Katmanı + 1. Gizli Katman (12 nöronlu)
model.add(Dense(units=12, activation='relu'))

# 2. Gizli Katman (12 nöronlu)
model.add(Dense(units=12, activation='relu'))

# Çıkış Katmanı (1 nöronlu - Sigmoid)
model.add(Dense(units=1, activation='sigmoid'))

# Modeli Derleme (Compile)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- 3. EĞİTİM AŞAMASI ---
print("Eğitim başlıyor...")

# epoch: 50 tur dönecek
history = model.fit(X_train, y_train, batch_size=32, epochs=50, validation_data=(X_test, y_test))

# --- 4. SONUÇLARI GÖRSELLEŞTİRME ---
print("Grafikler çiziliyor...")

plt.figure(figsize=(12, 5))

# Sol Grafik: Hata (Loss)
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Eğitim Hatası (Train Loss)')
plt.plot(history.history['val_loss'], label='Test Hatası (Val Loss)')
plt.title('Hata Değişimi (Öğrenme Kanıtı)')
plt.xlabel('Epoch')
plt.ylabel('Hata')
plt.legend()

# Sağ Grafik: Başarı (Accuracy)
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Eğitim Başarısı')
plt.plot(history.history['val_accuracy'], label='Test Başarısı')
plt.title('Model Başarısı')
plt.xlabel('Epoch')
plt.ylabel('Başarı Oranı')
plt.legend()

plt.tight_layout()
plt.show()

# ==========================================
# SLAYT 9: CANLI SENARYO TESTİ (DEMO)
# ==========================================
print("\n" + "="*40)
print("   CANLI SENARYO TESTİ BAŞLATILIYOR   ")
print("="*40)

# SENARYO VERİLERİ (Slayt 9 ile birebir uyumlu):
# ---------------------------------------------
# Ülke: Fransa (OneHot: 1, 0, 0)
# Kredi Skoru: 650
# Cinsiyet: Kadın (0)
# Yaş: 42
# Müşteri Yılı: 5 (Varsayılan)
# Bakiye: 0
# Ürün Sayısı: 1
# Kredi Kartı: Var (1)
# Aktif Üye: Evet (1)
# Maaş: 60000 (Varsayılan)

# Veri Sırası: [Fransa, Almanya, İspanya, Skor, Cinsiyet, Yaş, Yıl, Bakiye, Ürün, Kart, Aktif, Maaş]
musteri = [[1, 0, 0, 650, 0, 42, 5, 0, 1, 1, 1, 60000]]

# Modeli eğitirken kullandığımız ölçekleyiciyi (scaler) buna da uyguluyoruz
musteri_scaled = sc.transform(musteri)

# Tahmin yap
tahmin_sonucu = model.predict(musteri_scaled)
olasilik_degeri = tahmin_sonucu[0][0]

# EKRANA YAZDIRMA (SUNUM İÇİN)
print(f"Müşteri Profili:")
print(f"- Kredi Skoru: 650")
print(f"- Ülke: Fransa")
print(f"- Cinsiyet: Kadın")
print(f"- Yaş: 42")
print("-" * 30)

print(f"YSA Model Tahmini (Olasılık): %{olasilik_degeri*100:.2f}")

if olasilik_degeri > 0.5:
    print("SONUÇ KARARI: 🚨 Müşteri Yüksek İhtimalle BANKAYI TERK EDECEK!")
else:
    print("SONUÇ KARARI: ✅ Müşteri Bankada KALACAK.")
print("="*40 + "\n")