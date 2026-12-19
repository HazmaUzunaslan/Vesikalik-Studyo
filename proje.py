import os
import time
from datetime import datetime
import cv2
import numpy as np

# --- AYARLAR VE RENKLER (BGR) ---
KLASOR, W, H = "vesikalik_fotograflar", 600, 800
BG, PANEL, YAZI, SOLUK = (38, 42, 48), (50, 55, 63), (232, 236, 242), (165, 173, 185)
IYI, UYARI, HATA, VURGU = (115, 200, 110), (90, 195, 235), (95, 105, 225), (210, 160, 95)


def yazi(img, metin, konum, renk=YAZI, olcek=0.5, kalin=1):
    cv2.putText(img, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalin, cv2.LINE_AA)


def isik_dengele(bgr):
    """YCrCb donusumu ile cilt rengini bozmadan sadece parlaklik (Y) matrisini dengeler."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)
    p2, p98 = np.percentile(y, (2, 98))
    y2 = np.clip((y - p2) * 215.0 / (p98 - p2) + 20.0, 0, 255) if p98 - p2 > 12 else y.copy()
    ort = float(np.mean(y2))
    if ort < 120:
        y2 = np.clip(y2 + (120.0 - ort) * 0.55, 0, 255)
    elif ort > 170:
        y2 = np.clip(y2 - (ort - 170.0) * 0.45, 0, 255)
    ycrcb[:, :, 0] = np.clip(0.55 * y2 + 0.45 * y, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def kadraj_hesapla(yuz, kw, kh):
    """Yuz kutusundan bas ve omuzlari kapsayan standart 3:4 kirpma kutusunu hesaplar."""
    fx, fy, fw, fh = yuz
    ch = min(int(fh * 2.55), kh)
    cw = int(ch * 0.75)
    if cw > kw:
        cw, ch = kw, min(kh, int(kw * 4 / 3))
    x1 = max(0, min(fx + fw // 2 - cw // 2, kw - cw))
    y1 = max(0, min(int(fy - fh * 0.62), kh - ch))
    return np.array([x1, y1, x1 + cw, y1 + ch], dtype=np.float32)


def kalite_kontrol(gri, yuz, kw, kh):
    """NumPy matris dilimleme ile isik/golge, piksel farki (np.diff) ile netlik olcer."""
    fx, fy, fw, fh = yuz
    yg = gri[fy:fy + fh, fx:fx + fw]
    ort = float(np.mean(yg))
    fark = abs(float(np.mean(yg[:, :fw // 2])) - float(np.mean(yg[:, fw // 2:])))
    isik = ("COK KARANLIK", HATA, False) if ort < 70 else ("COK PARLAK", HATA, False) if ort > 205 else ("GOLGE FARKI", UYARI, False) if fark > 32 else ("DENGELI", IYI, True)

    yg_k = cv2.resize(yg, (160, 160)).astype(np.float32)
    skor = float(np.abs(np.diff(yg_k, axis=1)).mean() + np.abs(np.diff(yg_k, axis=0)).mean())
    net = (f"IYI ({skor:.1f})", IYI, True) if skor >= 7.0 else (f"BULANIK ({skor:.1f})", UYARI, False)

    oran, sapma = fh / float(kh), abs((fx + fw / 2.0) - kw / 2.0) / float(kw)
    kon = ("BIRAZ YAKLAS", UYARI, False) if oran < 0.20 else ("BIRAZ UZAKLAS", UYARI, False) if oran > 0.48 else ("YUZU ORTALA", UYARI, False) if sapma > 0.16 else ("UYGUN", IYI, True)
    return {"konum": kon, "isik": isik, "netlik": net, "skor": skor, "ok": isik[2] and net[2] and kon[2]}


def baski_4lu(img):
    """Kesim cizgili 2x2 (4'lu) vesikalik baski sayfasi uretir."""
    b = 30
    sayfa = np.full((2 * H + 3 * b, 2 * W + 3 * b, 3), 245, np.uint8)
    for r in range(2):
        for c in range(2):
            x, y = b + c * (W + b), b + r * (H + b)
            sayfa[y:y + H, x:x + W] = img
            cv2.rectangle(sayfa, (x, y), (x + W - 1, y + H - 1), (185, 185, 185), 2)
    return sayfa


def inceleme_ciz(sonuc, stil, isik_acik, net_skor, bildirim):
    """Cekim sonrasi vesikalik, gri seviye CV ve 4'lu baski kayit ekrani."""
    tuval = np.full((560, 1020, 3), BG, np.uint8)
    cv2.rectangle(tuval, (36, 24), (386, 484), PANEL, -1)
    tuval[34:474, 46:376] = cv2.resize(sonuc, (330, 440), interpolation=cv2.INTER_AREA)

    cv2.rectangle(tuval, (414, 24), (984, 484), PANEL, -1)
    yazi(tuval, "VESIKALIK HAZIR - INCELE VE KAYDET", (438, 60), IYI, 0.64, 2)

    stil_ad = {1: "Renkli Vesikalik (BGR)", 2: "Siyah-Beyaz CV (Gri Seviye)"}[stil]
    bilgi = [
        ("Boyut", f"{W} x {H} px (3:4 Oran)"),
        ("Aktif Stil", stil_ad),
        ("Oto Isik (L)", "ACIK (YCrCb)" if isik_acik else "KAPALI"),
        ("Netlik", f"{net_skor:.1f} (NumPy Piksel Farki)"),
    ]
    for i, (k, v) in enumerate(bilgi):
        yazi(tuval, f"{k}:", (438, 112 + i * 34), SOLUK, 0.52)
        yazi(tuval, v, (578, 112 + i * 34), YAZI, 0.52)

    komutlar = [
        ("[1] Renkli Vesikalik", 1),
        ("[2] Siyah-Beyaz CV (Gri Seviye)", 2),
        ("[S] Tekli Kaydet   [B] 4'lu Baski Kaydet", -1),
        ("[R] Yeniden Cek    [L] Isik Ac/Kapa", -2),
    ]
    for i, (m, kod) in enumerate(komutlar):
        renk = VURGU if kod == stil else IYI if kod == -1 else UYARI if kod == -2 else YAZI
        yazi(tuval, m, (438, 290 + i * 34), renk, 0.52)

    cv2.line(tuval, (0, 506), (1020, 506), (70, 76, 86), 1)
    yazi(tuval, "[1/2] Stil Sec   [L] Isik   [S] Tekli Kaydet   [B] 4'lu Baski   [R] Yeni Cekim   [Q] Cikis", (18, 540), YAZI, 0.49)
    if bildirim:
        cv2.rectangle(tuval, (24, 16), (560, 54), (45, 95, 55), -1)
        yazi(tuval, bildirim, (36, 41), (238, 248, 238), 0.55, 2)
    return tuval


def main():
    os.makedirs(KLASOR, exist_ok=True)
    yuz_bul = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if yuz_bul.empty() or not cap.isOpened():
        return print("Hata: Kamera veya yuz tespit dosyasi acilamadi.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    pencere, mod, stil = "Vesikalik ve CV Studyosu", "CANLI", 1
    kutu, kayip, isik_acik = None, 0, True
    sayac_bitis, bildirim, bildirim_sure = None, "", 0
    ham_k, son_skor = None, 0.0

    while True:
        if mod == "CANLI":
            ok, kare = cap.read()
            if not ok:
                break
            ham = cv2.flip(kare, 1)
            kh, kw = ham.shape[:2]
            gri = cv2.cvtColor(ham, cv2.COLOR_BGR2GRAY)
            yuzler = yuz_bul.detectMultiScale(gri, 1.15, 6, minSize=(90, 90))

            analiz, kesit = None, None
            if len(yuzler) > 0:
                yuz = max(yuzler, key=lambda b: b[2] * b[3])
                hedef = kadraj_hesapla(yuz, kw, kh)
                kutu = hedef if kutu is None else 0.25 * hedef + 0.75 * kutu
                analiz, kayip = kalite_kontrol(gri, yuz, kw, kh), 0
            else:
                kayip += 1
                if kayip > 12:
                    kutu, sayac_bitis = None, None

            gh, gw = 480, int(kw * 480 / kh)
            tuval = np.full((gh + 54, gw + 320, 3), BG, np.uint8)
            sol = cv2.resize(ham, (gw, gh), interpolation=cv2.INTER_AREA)
            cv2.line(sol, (gw // 2, 20), (gw // 2, gh - 20), (110, 120, 130), 1)

            if kutu is not None:
                x1, y1, x2, y2 = [int(v) for v in kutu]
                renk = IYI if (analiz and analiz["ok"]) else UYARI
                cv2.rectangle(sol, (int(x1 * gw / kw), int(y1 * gh / kh)), (int(x2 * gw / kw), int(y2 * gh / kh)), renk, 2)
                parca = ham[y1:y2, x1:x2]
                if parca.size > 0:
                    kesit = cv2.resize(parca, (W, H), interpolation=cv2.INTER_CUBIC if parca.shape[1] < W else cv2.INTER_AREA)

            cekim = False
            if sayac_bitis is not None:
                kalan = sayac_bitis - time.time()
                if kalan > 0:
                    cv2.circle(sol, (gw // 2, gh // 2), 50, (35, 40, 48), -1)
                    cv2.circle(sol, (gw // 2, gh // 2), 50, IYI, 3)
                    yazi(sol, str(int(np.ceil(kalan))), (gw // 2 - 20, gh // 2 + 22), YAZI, 2.1, 4)
                else:
                    sayac_bitis, cekim = None, True

            tuval[:gh, :gw] = sol
            cv2.rectangle(tuval, (gw + 12, 12), (gw + 308, gh - 12), PANEL, -1)
            yazi(tuval, "CANLI 3:4 ONIZLEME", (gw + 62, 36), YAZI, 0.52)
            ox, oy = gw + 55, 46
            if kesit is not None:
                tuval[oy:oy + 280, ox:ox + 210] = cv2.resize(isik_dengele(kesit) if isik_acik else kesit, (210, 280), interpolation=cv2.INTER_AREA)
            else:
                cv2.rectangle(tuval, (ox, oy), (ox + 210, oy + 280), BG, -1)
                yazi(tuval, "Yuz Araniyor...", (ox + 42, oy + 145), SOLUK, 0.56)

            if analiz:
                for i, (ad, key) in enumerate([("Konum", "konum"), ("Isik", "isik"), ("Netlik", "netlik")]):
                    yazi(tuval, f"{ad}:", (gw + 28, 356 + i * 26), SOLUK, 0.5)
                    yazi(tuval, analiz[key][0], (gw + 102, 356 + i * 26), analiz[key][1], 0.5)
            yazi(tuval, f"Oto Isik (L): {'ACIK' if isik_acik else 'KAPALI'}", (gw + 28, gh - 22), SOLUK, 0.47)
            yazi(tuval, "[BOSLUK] 3 sn Cek  [ENTER] Aninda Cek  [L] Isik Denge  [Q] Cikis", (18, gh + 34), YAZI, 0.49)
            cv2.imshow(pencere, tuval)

            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), 27):
                break
            elif tus == ord("l"):
                isik_acik = not isik_acik
            elif tus in (ord(" "), ord("c")) and kesit is not None and sayac_bitis is None:
                sayac_bitis = time.time() + 3.0
            elif tus in (13, 10) and kesit is not None:
                sayac_bitis, cekim = None, True

            if cekim and kesit is not None:
                ham_k = kesit.copy()
                son_skor = analiz["skor"] if analiz else 0.0
                stil, bildirim, bildirim_sure, mod = 1, "", 0, "INCELEME"
        else:
            temel = isik_dengele(ham_k) if isik_acik else ham_k.copy()
            sonuc = cv2.cvtColor(cv2.cvtColor(temel, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) if stil == 2 else temel
            cv2.imshow(pencere, inceleme_ciz(sonuc, stil, isik_acik, son_skor, bildirim if bildirim_sure > 0 else ""))
            bildirim_sure = max(0, bildirim_sure - 1)

            tus = cv2.waitKey(30) & 0xFF
            if tus == ord("q"):
                break
            elif tus in (ord("r"), 27):
                mod = "CANLI"
            elif tus in (ord("1"), ord("2")):
                stil = tus - ord("0")
            elif tus == ord("l"):
                isik_acik = not isik_acik
            elif tus in (ord("s"), ord("b")):
                etiket = {1: "renkli", 2: "gri_cv"}[stil]
                dosya = f"vesikalik_{'4lu_' if tus == ord('b') else ''}{etiket}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(os.path.join(KLASOR, dosya), baski_4lu(sonuc) if tus == ord("b") else sonuc, [cv2.IMWRITE_JPEG_QUALITY, 95])
                bildirim, bildirim_sure = f"KAYDEDILDI: {dosya}", 40
                print(f"Kaydedildi: {os.path.join(KLASOR, dosya)}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()