# Vesikalık ve Altın Oran Stüdyosu

Python, OpenCV ve NumPy ile geliştirilmiş; tamamen çevrimdışı çalışan, kamera tabanlı vesikalık/CV fotoğrafı ve Altın Oran ($\Phi = 1.618$) analizi uygulamasıdır.

## Neler Yapar?
- Kameradan gerçek zamanlı yüz ve göz tespiti yaparak standart **3:4 (600×800 px)** vesikalık kadrajı oluşturur.
- Çekim öncesinde **yüz konumu, ışık dengesi, netlik (Laplacian)** ve **baş eğikliği açısını** canlı olarak kontrol eder.
- **LAB-CLAHE** ışık dengeleme ve **Bilateral + Unsharp Mask** keskinleştirme ile webcam kaynaklı solukluk ve bulanıklığı giderir.
- **Renkli vesikalık**, **Siyah-Beyaz CV**, **Altın Oran kılavuzlu fotoğraf** ve kesim çizgili **4'lü (2×2) baskı şablonu** üretir.
- Yüz oranlarını ve simetrisini hesaplayarak maskeleriyle birlikte **Altın Oran Analiz Kartı** kaydeder.

## Kullanılan Görüntü İşleme Teknikleri
- **Haar Cascade Sınıflandırıcıları:** Gerçek zamanlı yüz ve göz çifti tespiti.
- **LAB Renk Uzayı & CLAHE:** Parlama oluşturmadan uyarlamalı kontrast ve ışık dengeleme.
- **Bilateral Filtre & Unsharp Masking:** Kenarları koruyarak gürültü azaltma ve detay keskinleştirme.
- **Laplacian Varyansı:** Gerçek zamanlı bulanıklık/netlik ölçümü.
- **Gaussian Blur, Otsu Eşikleme & Morfolojik İşlemler (`OPEN`/`CLOSE`):** Yüz simetrisi maskesi ve gürültü temizliği.
- **YCrCb Cilt Segmentasyonu:** Yüz-çene sınırının tespit edilmesi.

## Kurulum ve Çalıştırma
Haar Cascade desteği için OpenCV 4.x sürümü kullanılmalıdır:

```bash
pip install "opencv-python<5" numpy
python proje.py
```

Kaydedilen tüm çıktılar otomatik olarak `vesikalik_fotograflar/` klasörüne kaydedilir.

## Kısayol Tuşları

### Canlı Çekim Ekranı
- **Boşluk / C:** 3 saniye geri sayımlı çekim
- **Enter:** Anında çekim
- **L:** LAB-CLAHE otomatik ışık dengeleme aç/kapa
- **G:** Canlı Altın Oran kılavuzu aç/kapa
- **Q / ESC:** Çıkış

### İnceleme ve Kayıt Ekranı
- **1 / 2 / 3:** Renkli Vesikalık / Siyah-Beyaz CV / Altın Oran Kılavuzlu görünüm
- **L:** LAB-CLAHE ışık dengeleme aç/kapa
- **E:** Netleştirme ve gürültü azaltma (Bilateral + Unsharp Mask) aç/kapa
- **S:** Tekli fotoğraf kaydet
- **B:** 4'lü (2×2) baskı şablonu kaydet
- **A:** Altın Oran Analiz Kartı kaydet
- **R / ESC:** Canlı ekrana dön (yeniden çek)
- **Q:** Çıkış