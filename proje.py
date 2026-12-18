import os
from datetime import datetime
import cv2
import numpy as np

# --- AYARLAR VE RENKLER (BGR) ---
KLASOR, W, H = "vesikalik_fotograflar", 600, 800
BG, PANEL, YAZI, SOLUK = (38, 42, 48), (50, 55, 63), (232, 236, 242), (165, 173, 185)
IYI, UYARI = (115, 200, 110), (90, 195, 235)


def yazi(img, metin, konum, renk=YAZI, olcek=0.5, kalin=1):
    cv2.putText(img, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalin, cv2.LINE_AA)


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

    pencere = "Otomatik Vesikalik Olusturucu"
    kutu, kayip = None, 0
    bildirim, bildirim_sure = "", 0

    while True:
        ok, kare = cap.read()
        if not ok:
            break

        ham = cv2.flip(kare, 1)
        kh, kw = ham.shape[:2]
        gri = cv2.cvtColor(ham, cv2.COLOR_BGR2GRAY)
        yuzler = yuz_bul.detectMultiScale(gri, 1.15, 6, minSize=(90, 90))

        kesit = None
        if len(yuzler) > 0:
            yuz = max(yuzler, key=lambda b: b[2] * b[3])
            hedef = kadraj_hesapla(yuz, kw, kh)
            kutu = hedef if kutu is None else 0.25 * hedef + 0.75 * kutu
            kayip = 0
        else:
            kayip += 1
            if kayip > 12:
                kutu = None

        gh, gw = 480, int(kw * 480 / kh)
        tuval = np.full((gh + 54, gw + 320, 3), BG, np.uint8)
        sol = cv2.resize(ham, (gw, gh), interpolation=cv2.INTER_AREA)
        cv2.line(sol, (gw // 2, 20), (gw // 2, gh - 20), (110, 120, 130), 1)

        if kutu is not None:
            x1, y1, x2, y2 = [int(v) for v in kutu]
            cv2.rectangle(sol, (int(x1 * gw / kw), int(y1 * gh / kh)), (int(x2 * gw / kw), int(y2 * gh / kh)), IYI, 2)
            parca = ham[y1:y2, x1:x2]
            if parca.size > 0:
                kesit = cv2.resize(parca, (W, H), interpolation=cv2.INTER_CUBIC if parca.shape[1] < W else cv2.INTER_AREA)

        tuval[:gh, :gw] = sol

        # Sag panel: Canli 3:4 onizleme
        cv2.rectangle(tuval, (gw + 12, 12), (gw + 308, gh - 12), PANEL, -1)
        yazi(tuval, "CANLI 3:4 ONIZLEME", (gw + 62, 36), YAZI, 0.52)
        ox, oy = gw + 55, 46
        if kesit is not None:
            tuval[oy:oy + 280, ox:ox + 210] = cv2.resize(kesit, (210, 280), interpolation=cv2.INTER_AREA)
            yazi(tuval, "Durum: Yuz Tespit Edildi", (gw + 32, 364), IYI, 0.5)
            yazi(tuval, f"Cikti: {W}x{H} px (3:4)", (gw + 32, 394), SOLUK, 0.48)
        else:
            cv2.rectangle(tuval, (ox, oy), (ox + 210, oy + 280), BG, -1)
            yazi(tuval, "Yuz Araniyor...", (ox + 42, oy + 145), SOLUK, 0.56)
            yazi(tuval, "Kameraya dogru bakiniz", (gw + 46, 364), UYARI, 0.5)

        if bildirim_sure > 0:
            cv2.rectangle(tuval, (20, 16), (460, 54), (45, 95, 55), -1)
            yazi(tuval, bildirim, (32, 41), (238, 248, 238), 0.54, 2)
            bildirim_sure -= 1

        yazi(tuval, "[BOSLUK / S] Vesikalik Kaydet   [Q] Cikis", (18, gh + 34), YAZI, 0.5)
        cv2.imshow(pencere, tuval)

        tus = cv2.waitKey(1) & 0xFF
        if tus in (ord("q"), 27):
            break
        elif tus in (ord(" "), ord("s")) and kesit is not None:
            dosya = f"vesikalik_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(os.path.join(KLASOR, dosya), kesit, [cv2.IMWRITE_JPEG_QUALITY, 95])
            bildirim, bildirim_sure = f"KAYDEDILDI: {dosya}", 45
            print(f"Kaydedildi: {os.path.join(KLASOR, dosya)}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()