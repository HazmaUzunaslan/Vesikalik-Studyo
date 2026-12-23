import os
import time
from datetime import datetime
import cv2
import numpy as np

KLASOR, W, H = "vesikalik_fotograflar", 600, 800
BG, PANEL, YAZI, SOLUK = (38, 42, 48), (50, 55, 63), (232, 236, 242), (165, 173, 185)
IYI, UYARI, HATA, VURGU = (115, 200, 110), (90, 195, 235), (95, 105, 225), (210, 160, 95)
AP_AD = {0: "Orijinal", 1: "Biyometrik Beyaz", 2: "Vesikalik Mavi", 3: "Studyo Gri", 4: "Koyu Lacivert"}
AP_RENK = {1: (245, 246, 248), 2: (235, 210, 175), 3: (212, 215, 218), 4: (115, 82, 52)}


def yazi(img, metin, konum, renk=YAZI, olcek=0.5, kalin=1):
    cv2.putText(img, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalin, cv2.LINE_AA)


def isik_dengele(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    l_son = cv2.addWeighted(l2, 0.65, l, 0.35, 0)
    return cv2.cvtColor(cv2.merge((l_son, a, b)), cv2.COLOR_LAB2BGR)


def goruntu_iyilestir(bgr):
    yumusak = cv2.bilateralFilter(bgr, 5, 35, 35)
    bulanik = cv2.GaussianBlur(yumusak, (0, 0), 1.5)
    return cv2.addWeighted(yumusak, 1.45, bulanik, -0.45, 0)


def arka_plan_maskesi(bgr):
    try:
        kw, kh = W // 2, H // 2
        kucuk = cv2.resize(bgr, (kw, kh), interpolation=cv2.INTER_AREA)
        maske = np.full((kh, kw), cv2.GC_PR_BGD, np.uint8)
        maske[:25, :] = cv2.GC_BGD
        maske[:int(kh * 0.65), :20] = cv2.GC_BGD
        maske[:int(kh * 0.65), -20:] = cv2.GC_BGD
        cv2.ellipse(maske, (kw // 2, int(kh * 0.42)), (int(kw * 0.34), int(kh * 0.32)), 0, 0, 360, cv2.GC_PR_FGD, -1)
        cv2.ellipse(maske, (kw // 2, kh), (int(kw * 0.55), int(kh * 0.36)), 0, 0, 360, cv2.GC_PR_FGD, -1)
        cv2.ellipse(maske, (kw // 2, int(kh * 0.44)), (int(kw * 0.16), int(kh * 0.18)), 0, 0, 360, cv2.GC_FGD, -1)
        maske[int(kh * 0.72):, int(kw * 0.32):int(kw * 0.68)] = cv2.GC_FGD
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(kucuk, maske, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        onplan = np.where((maske == cv2.GC_FGD) | (maske == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        onplan = cv2.resize(onplan, (W, H), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(onplan, (11, 11), 0).astype(np.float32) / 255.0
    except cv2.error:
        return None


def arka_plan_uygula(bgr, alpha, ap_mod):
    if ap_mod == 0 or alpha is None:
        return bgr
    arka = np.full((H, W, 3), AP_RENK[ap_mod], np.uint8)
    a = alpha[:, :, None]
    return np.clip(bgr.astype(np.float32) * a + arka.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)


def kadraj_hesapla(yuz, kw, kh):
    fx, fy, fw, fh = yuz
    ch = min(int(fh * 2.55), kh)
    cw = int(ch * 0.75)
    if cw > kw:
        cw, ch = kw, min(kh, int(kw * 4 / 3))
    x1, y1 = max(0, min(fx + fw // 2 - cw // 2, kw - cw)), max(0, min(int(fy - fh * 0.62), kh - ch))
    return np.array([x1, y1, x1 + cw, y1 + ch], dtype=np.float32)


def goz_cifti_bul(gri, yuz, goz_bul):
    fx, fy, fw, fh = yuz
    ust = gri[fy:fy + max(1, int(fh * 0.55)), fx:fx + fw]
    if ust.size == 0:
        return None
    gozler = goz_bul.detectMultiScale(ust, 1.1, 5, minSize=(max(16, int(fw * 0.12)), max(12, int(fh * 0.08))))
    sollar, saglar = [], []
    for ex, ey, ew, eh in gozler:
        if ew <= fw * 0.48:
            cx, cy = ex + ew / 2.0, ey + eh / 2.0
            (sollar if cx < fw * 0.5 else saglar).append((fx + int(cx), fy + int(cy), fx + ex, fx + ex + ew, abs(cx - fw * (0.30 if cx < fw * 0.5 else 0.70))))
    if not sollar or not saglar:
        return None
    sol, sag = min(sollar, key=lambda g: g[4]), min(saglar, key=lambda g: g[4])
    return None if (abs(sol[1] - sag[1]) > fh * 0.18 or sag[0] - sol[0] < fw * 0.18) else (sol[:4], sag[:4])


def kalite_kontrol(gri, yuz, kw, kh):
    fx, fy, fw, fh = yuz
    yg = gri[fy:fy + fh, fx:fx + fw]
    ort, fark = float(np.mean(yg)), abs(float(np.mean(yg[:, :fw // 2])) - float(np.mean(yg[:, fw // 2:])))
    isik = ("COK KARANLIK", HATA, False) if ort < 70 else ("COK PARLAK", HATA, False) if ort > 205 else ("GOLGE FARKI", UYARI, False) if fark > 32 else ("DENGELI", IYI, True)
    yg_k = cv2.resize(yg, (160, 160))
    skor = float(cv2.Laplacian(yg_k, cv2.CV_64F).var())
    net = (f"IYI ({skor:.0f})", IYI, True) if skor >= 45.0 else (f"BULANIK ({skor:.0f})", UYARI, False)
    oran, sapma = fh / float(kh), abs((fx + fw / 2.0) - kw / 2.0) / float(kw)
    kon = ("BIRAZ YAKLAS", UYARI, False) if oran < 0.20 else ("BIRAZ UZAKLAS", UYARI, False) if oran > 0.48 else ("YUZU ORTALA", UYARI, False) if sapma > 0.16 else ("UYGUN", IYI, True)
    return {"konum": kon, "isik": isik, "netlik": net, "skor": skor, "ok": isik[2] and net[2] and kon[2]}


def baski_4lu(img):
    b = 30
    sayfa = np.full((2 * H + 3 * b, 2 * W + 3 * b, 3), 245, np.uint8)
    for r in range(2):
        for c in range(2):
            x, y = b + c * (W + b), b + r * (H + b)
            sayfa[y:y + H, x:x + W] = img
            cv2.rectangle(sayfa, (x, y), (x + W - 1, y + H - 1), (185, 185, 185), 2)
    return sayfa


def inceleme_ciz(sonuc, stil, ap_mod, isik_acik, iyilestir_acik, net_skor, bildirim):
    tuval = np.full((560, 1020, 3), BG, np.uint8)
    cv2.rectangle(tuval, (36, 24), (386, 484), PANEL, -1)
    tuval[34:474, 46:376] = cv2.resize(sonuc, (330, 440), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tuval, (414, 24), (984, 484), PANEL, -1)
    yazi(tuval, "VESIKALIK HAZIR - INCELE VE KAYDET", (438, 56), IYI, 0.62, 2)
    stiller = {1: "Renkli Vesikalik (BGR)", 2: "Siyah-Beyaz CV (Gri Seviye)"}
    sat = [
        ("Boyut", f"{W} x {H} px (3:4 Oran)"),
        ("Aktif Stil", stiller[stil]),
        ("Arka Plan (F)", AP_AD[ap_mod]),
        ("CLAHE Isik (L)", "ACIK (LAB)" if isik_acik else "KAPALI"),
        ("Netlik/Bilateral (E)", "ACIK" if iyilestir_acik else "KAPALI"),
        ("Netlik Skoru", f"{net_skor:.0f} (Laplacian)"),
    ]
    for i, (k, v) in enumerate(sat):
        yazi(tuval, f"{k}:", (438, 94 + i * 27), SOLUK, 0.48)
        yazi(tuval, v, (615, 94 + i * 27), YAZI, 0.48)
    komutlar = [
        ("[1] Renkli Vesikalik (BGR)", 1),
        ("[2] Siyah-Beyaz CV (Gri Seviye)", 2),
        ("[S] Tekli Kaydet   [B] 4'lu Baski Sablonu", -1),
        ("[F] Arka Plan Degistir   [L] Isik   [E] Netlik", -2),
        ("[R] Yeniden Cek", -2),
    ]
    for i, (m, kod) in enumerate(komutlar):
        yazi(tuval, m, (438, 286 + i * 32), VURGU if kod == stil else IYI if kod == -1 else UYARI if kod == -2 else YAZI, 0.48)
    cv2.line(tuval, (0, 506), (1020, 506), (70, 76, 86), 1)
    yazi(tuval, "[1/2] Stil  [F] Arka Plan  [L] Isik  [E] Netlik  [S] Tekli  [B] 4'lu Baski  [R] Yeni  [Q] Cikis", (18, 540), YAZI, 0.45)
    if bildirim:
        cv2.rectangle(tuval, (24, 16), (620, 54), (45, 95, 55), -1)
        yazi(tuval, bildirim, (36, 41), (238, 248, 238), 0.54, 2)
    return tuval


def main():
    os.makedirs(KLASOR, exist_ok=True)
    yuz_bul = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    goz_bul = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if yuz_bul.empty() or goz_bul.empty() or not cap.isOpened():
        return print("Hata: Kamera veya yuz/goz tespit dosyalari acilamadi.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    pencere, mod, stil = "Vesikalik Studyosu", "CANLI", 1
    kutu, kayip, isik_acik, iyilestir_acik = None, 0, True, True
    sayac_bitis, bildirim, bildirim_sure = None, "", 0
    ham_k, son_skor, son_maske, ap_mod = None, 0.0, None, 0

    while True:
        if mod == "CANLI":
            ok, kare = cap.read()
            if not ok:
                break
            ham = cv2.flip(kare, 1)
            kh, kw = ham.shape[:2]
            gri = cv2.cvtColor(ham, cv2.COLOR_BGR2GRAY)
            yuzler = yuz_bul.detectMultiScale(gri, 1.15, 6, minSize=(90, 90))
            analiz, kesit, canli_goz = None, None, None
            if len(yuzler) > 0:
                yuz = max(yuzler, key=lambda b: b[2] * b[3])
                hedef = kadraj_hesapla(yuz, kw, kh)
                kutu = hedef if kutu is None else 0.25 * hedef + 0.75 * kutu
                analiz, kayip, canli_goz = kalite_kontrol(gri, yuz, kw, kh), 0, goz_cifti_bul(gri, yuz, goz_bul)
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
                sx1, sy1, sx2, sy2 = int(x1 * gw / kw), int(y1 * gh / kh), int(x2 * gw / kw), int(y2 * gh / kh)
                cv2.rectangle(sol, (sx1, sy1), (sx2, sy2), IYI if (analiz and analiz["ok"]) else UYARI, 2)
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
                if canli_goz is not None:
                    egim = abs(np.degrees(np.arctan2(canli_goz[1][1] - canli_goz[0][1], canli_goz[1][0] - canli_goz[0][0])))
                    goz_durum = (f"BAS EGIK ({egim:.0f})", UYARI) if egim > 6.0 else ("DUZ / HAZIR", IYI)
                else:
                    goz_durum = ("ARANIYOR", UYARI)
                for i, (ad, dg, rk) in enumerate([("Konum", *analiz["konum"][:2]), ("Isik", *analiz["isik"][:2]), ("Netlik", *analiz["netlik"][:2]), ("Goz", *goz_durum)]):
                    yazi(tuval, f"{ad}:", (gw + 28, 350 + i * 24), SOLUK, 0.48)
                    yazi(tuval, dg, (gw + 98, 350 + i * 24), rk, 0.48)

            yazi(tuval, f"Isik(L): {'ACIK' if isik_acik else 'KAPALI'}", (gw + 24, gh - 22), SOLUK, 0.43)
            yazi(tuval, "[BOSLUK] 3 sn Cek  [ENTER] Aninda  [L] Isik  [Q] Cikis", (18, gh + 34), YAZI, 0.48)
            cv2.imshow(pencere, tuval)

            tus = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tus in (ord("q"), 27):
                break
            elif tus == ord("l"):
                isik_acik = not isik_acik
            elif tus in (ord(" "), ord("c")) and kesit is not None and sayac_bitis is None:
                sayac_bitis = time.time() + 3.0
            elif tus in (13, 10) and kesit is not None:
                sayac_bitis, cekim = None, True

            if cekim and kesit is not None:
                ham_k, son_skor = kesit.copy(), analiz["skor"] if analiz else 0.0
                son_maske = arka_plan_maskesi(ham_k)
                stil, ap_mod, bildirim, bildirim_sure, mod = 1, 0, "", 0, "INCELEME"
        else:
            temel = ham_k.copy()
            if isik_acik:
                temel = isik_dengele(temel)
            if iyilestir_acik:
                temel = goruntu_iyilestir(temel)
            temel = arka_plan_uygula(temel, son_maske, ap_mod)

            sonuc = cv2.cvtColor(cv2.cvtColor(temel, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) if stil == 2 else temel
            cv2.imshow(pencere, inceleme_ciz(sonuc, stil, ap_mod, isik_acik, iyilestir_acik, son_skor, bildirim if bildirim_sure > 0 else ""))
            bildirim_sure = max(0, bildirim_sure - 1)

            tus = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tus == ord("q"):
                break
            elif tus in (ord("r"), 27):
                mod = "CANLI"
            elif tus in (ord("1"), ord("2")):
                stil = tus - ord("0")
            elif tus == ord("f"):
                ap_mod = (ap_mod + 1) % len(AP_AD)
            elif tus == ord("e"):
                iyilestir_acik = not iyilestir_acik
            elif tus == ord("l"):
                isik_acik = not isik_acik
            elif tus in (ord("s"), ord("b")):
                zaman = datetime.now().strftime("%Y%m%d_%H%M%S")
                etiket = {1: "renkli", 2: "gri_cv"}[stil]
                dosya, cikti = f"vesikalik_{'4lu_' if tus == ord('b') else ''}{etiket}_{zaman}.jpg", baski_4lu(sonuc) if tus == ord("b") else sonuc
                cv2.imwrite(os.path.join(KLASOR, dosya), cikti, [cv2.IMWRITE_JPEG_QUALITY, 95])
                bildirim, bildirim_sure = f"KAYDEDILDI: {dosya}", 40
                print(f"Kaydedildi: {os.path.join(KLASOR, dosya)}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()