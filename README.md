# Vesikalık Stüdyo

Python, OpenCV ve NumPy ile geliştirilmiş; tamamen çevrimdışı çalışan kamera tabanlı vesikalık/CV fotoğrafı ve Altın Oran analizi uygulamasıdır.

## Neler Yapar?
- Kameradan gerçek zamanlı yüz ve göz tespiti yaparak standart **3:4 (600×800 px)** vesikalık kadrajı oluşturur.
- Çekim öncesinde ışık dengesi, yüz konumu ve netliği kontrol eder; otomatik parlaklık dengelemesi uygular.
- **Renkli vesikalık**, **Siyah-Beyaz CV** ve kesim çizgili **4'lü (2×2) baskı şablonu** çıktısı üretir.
- Yüz oranları ve simetrisini ölçerek **Altın Oran (1.618)** kılavuzlu fotoğraf ve **Analiz Kartı** kaydeder.

## Kurulum ve Çalıştırma
```bash
pip install opencv-python numpy
python proje.py
```

## Temel Kısayollar
- **Boşluk / Enter:** 3 sn geri sayımlı çekim / Anında çekim
- **L / G:** Otomatik ışık / Altın Oran kılavuzu aç-kapa
- **1 / 2 / 3:** Renkli / Siyah-Beyaz CV / Altın Oran görünümü
- **S / B / A:** Tekli kaydet / 4'lü baskı kaydet / Analiz kartı kaydet
- **R / Q:** Yeniden çek / Çıkış