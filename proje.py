import os
import time
from datetime import datetime
import cv2
import numpy as np

KLASOR, W, H, PHI = "vesikalik_fotograflar", 600, 800, 1.618
BG, PANEL, YAZI, SOLUK = (38, 42, 48), (50, 55, 63), (232, 236, 242), (165, 173, 185)
IYI, UYARI, HATA, VURGU, ALTIN = (115, 200, 110), (90, 195, 235), (95, 105, 225), (210, 160, 95), (45, 170, 225)
CEK = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def yazi(img, metin, konum, renk=YAZI, olcek=0.5, kalin=1, kontur=False):
    if kontur:
        cv2.putText(img, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, olcek, (25, 28, 32), kalin + 2, cv2.LINE_AA)
    cv2.putText(img, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalin, cv2.LINE_AA)


def morf_temizle(maske):
    return cv2.morphologyEx(cv2.morphologyEx(maske, cv2.MORPH_OPEN, CEK), cv2.MORPH_CLOSE, CEK)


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


def altin_oran_analiz(bgr, yuz_bul, goz_bul):
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    yuzler = yuz_bul.detectMultiScale(gri, 1.1, 5, minSize=(120, 120))
    fx, fy, fw, fh = [int(v) for v in max(yuzler, key=lambda b: b[2] * b[3])] if len(yuzler) > 0 else (150, 200, 300, 300)

    _, esik = cv2.threshold(cv2.GaussianBlur(gri[fy:fy + fh, fx:fx + fw], (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    morf = morf_temizle(esik)
    yarim = morf.shape[1] // 2
    simetri = float(np.mean(morf[:, :yarim] == cv2.flip(morf[:, morf.shape[1] - yarim:], 1))) * 100.0 if yarim > 0 else 0.0

    cilt = morf_temizle(cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb), np.array([0, 133, 77], np.uint8), np.array([255, 173, 127], np.uint8)))
    cy1, cy2 = max(0, fy - int(fh * 0.20)), min(H, fy + int(fh * 1.06))
    cilt_roi = cilt[cy1:cy2, max(0, fx):min(W, fx + fw)]
    sat = np.where(np.sum(cilt_roi > 0, axis=1) > fw * 0.18)[0]
    tepe = max(20, fy - int(fh * 0.30))
    cene_ham = cy1 + int(sat[-1]) if len(sat) > 15 else fy + int(fh * 1.02)
    cene = min(H - 20, max(fy + int(fh * 0.94), min(cene_ham, fy + int(fh * 1.06))))
    oran_yuz = (cene - tepe) / float(max(1, fw))

    goz = goz_cifti_bul(gri, (fx, fy, fw, fh), goz_bul)
    phi_u = lambda r: max(0.0, min(100.0, 100.0 - abs(r - PHI) / PHI * 100.0))
    skorlar, oran_goz, oran_dis = [phi_u(oran_yuz), simetri], None, None
    if goz is not None:
        s_g, r_g = goz
        goz_y = (s_g[1] + r_g[1]) / 2.0
        oran_goz, oran_dis = (cene - goz_y) / max(1.0, float(r_g[0] - s_g[0])), fw / max(1.0, float(r_g[3] - s_g[2]))
        skorlar.extend([phi_u(oran_goz), phi_u(oran_dis)])
    else:
        goz_y = tepe + (cene - tepe) * 0.382
    return {"yuz": (fx, fy, fw, fh), "tepe": tepe, "cene": cene, "goz_y": int(goz_y), "goz": goz, "oran_yuz": oran_yuz, "oran_goz": oran_goz, "oran_dis": oran_dis, "simetri": simetri, "genel": float(np.mean(skorlar)), "morf": morf, "cilt_roi": cilt_roi}


def altin_oran_ciz(img, b):
    out = img.copy()
    fx, fy, fw, fh = b["yuz"]
    cx, tepe, cene, gy = fx + fw // 2, b["tepe"], b["cene"], b["goz_y"]
    cv2.line(out, (cx, max(10, tepe - 20)), (cx, min(H - 10, cene + 20)), ALTIN, 1, cv2.LINE_AA)
    cv2.rectangle(out, (fx, tepe), (fx + fw, cene), (95, 145, 185), 1)
    for yk, et in [(tepe, "Tepe"), (gy, "0.382 / Goz"), (int(tepe + (cene - tepe) * 0.618), "0.618"), (cene, "Cene")]:
        cv2.line(out, (max(15, fx - 24), yk), (min(W - 15, fx + fw + 24), yk), ALTIN, 1, cv2.LINE_AA)
        yazi(out, et, (min(W - 105, fx + fw + 28), yk + 4), ALTIN, 0.40, 1, kontur=True)
    if b["goz"] is not None:
        s_g, r_g = b["goz"]
        cv2.line(out, s_g[:2], r_g[:2], IYI, 2, cv2.LINE_AA)
        for p in (s_g[:2], r_g[:2]):
            cv2.circle(out, p, 5, IYI, -1, cv2.LINE_AA)
    cv2.rectangle(out, (14, H - 46), (265, H - 14), (30, 34, 40), -1)
    yazi(out, f"Phi = 1.618 | Uyum: %{b['genel']:.1f}", (24, H - 25), ALTIN, 0.5)
    return out


def altin_oran_karti(sonuc, b):
    kart = np.full((H, 1120, 3), BG, np.uint8)
    kart[:, :W] = altin_oran_ciz(sonuc, b)
    cv2.rectangle(kart, (620, 20), (1100, H - 20), PANEL, -1)
    yazi(kart, "ALTIN ORAN ANALIZI (Phi = 1.618)", (650, 76), ALTIN, 0.6, 2)
    cv2.line(kart, (650, 98), (1070, 98), (75, 82, 92), 1)
    sat = [
        ("Yuz Boy / En", f"{b['oran_yuz']:.2f}"),
        ("Goz-Cene / Goz", f"{b['oran_goz']:.2f}" if b["oran_goz"] else "-"),
        ("Yuz Eni / Goz Dis", f"{b['oran_dis']:.2f}" if b["oran_dis"] else "-"),
        ("Yuz Simetrisi", f"%{b['simetri']:.1f}"),
    ]
    for i, (ad, dg) in enumerate(sat):
        yazi(kart, f"{ad}:", (650, 148 + i * 44), SOLUK, 0.52)
        yazi(kart, dg, (920, 148 + i * 44), YAZI, 0.52)
    renk = IYI if b["genel"] >= 75 else ALTIN
    yazi(kart, f"GENEL UYUM: %{b['genel']:.1f}", (650, 360), renk, 0.64, 2)
    cv2.rectangle(kart, (650, 382), (1070, 406), BG, -1)
    cv2.rectangle(kart, (650, 382), (650 + int(420 * b["genel"] / 100.0), 406), renk, -1)
    yazi(kart, "ANALIZ MASKELERI", (650, 476), YAZI, 0.54)
    for baslik, maske, mx in [("Simetri Maskesi", b["morf"], 655), ("Cilt Maskesi", b["cilt_roi"], 875)]:
        yazi(kart, baslik, (mx, 510), SOLUK, 0.46)
        kc = cv2.resize(maske, (190, 190), interpolation=cv2.INTER_AREA) if maske.size > 0 else np.zeros((190, 190), np.uint8)
        kart[524:714, mx:mx + 190] = cv2.cvtColor(kc, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(kart, (mx, 524), (mx + 190, 714), (95, 102, 112), 1)
    return kart


def baski_4lu(img):
    b = 30
    sayfa = np.full((2 * H + 3 * b, 2 * W + 3 * b, 3), 245, np.uint8)
    for r in range(2):
        for c in range(2):
            x, y = b + c * (W + b), b + r * (H + b)
            sayfa[y:y + H, x:x + W] = img
            cv2.rectangle(sayfa, (x, y), (x + W - 1, y + H - 1), (185, 185, 185), 2)
    return sayfa


def inceleme_ciz(sonuc, stil, isik_acik, iyilestir_acik, net_skor, b, bildirim):
    tuval = np.full((560, 1020, 3), BG, np.uint8)
    cv2.rectangle(tuval, (36, 24), (386, 484), PANEL, -1)
    tuval[34:474, 46:376] = cv2.resize(sonuc, (330, 440), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tuval, (414, 24), (984, 484), PANEL, -1)
    yazi(tuval, "VESIKALIK HAZIR - INCELE VE KAYDET", (438, 56), IYI, 0.62, 2)
    stiller = {1: "Renkli Vesikalik (BGR)", 2: "Siyah-Beyaz CV (Gri Seviye)", 3: "Altin Oran Kilavuzlu (Phi)"}
    sat = [
        ("Boyut", f"{W} x {H} px (3:4 Oran)"),
        ("Aktif Stil", stiller[stil]),
        ("CLAHE Isik (L)", "ACIK (LAB)" if isik_acik else "KAPALI"),
        ("Netlik/Bilateral (E)", "ACIK" if iyilestir_acik else "KAPALI"),
        ("Netlik / Altin Oran", f"{net_skor:.0f} (Laplacian)  |  Phi: %{b['genel']:.1f}"),
        ("Simetri", f"%{b['simetri']:.1f}  (Otsu + Morfoloji)"),
    ]
    for i, (k, v) in enumerate(sat):
        yazi(tuval, f"{k}:", (438, 94 + i * 27), SOLUK, 0.48)
        yazi(tuval, v, (615, 94 + i * 27), ALTIN if "Altin" in k else YAZI, 0.48)
    komutlar = [
        ("[1] Renkli Vesikalik (BGR)", 1),
        ("[2] Siyah-Beyaz CV (Gri Seviye)", 2),
        ("[3] Altin Oran Kilavuzlu (Phi)", 3),
        ("[S] Tekli Kaydet   [B] 4'lu Baski   [A] Analiz Karti", -1),
        ("[R] Yeniden Cek    [L] Isik         [E] Netlik/Temizleme", -2),
    ]
    for i, (m, kod) in enumerate(komutlar):
        yazi(tuval, m, (438, 290 + i * 32), VURGU if kod == stil else IYI if kod == -1 else UYARI if kod == -2 else YAZI, 0.48)
    cv2.line(tuval, (0, 506), (1020, 506), (70, 76, 86), 1)
    yazi(tuval, "[1/2/3] Stil  [L] Isik  [E] Netlik  [S] Tekli  [B] 4'lu Baski  [A] Analiz Karti  [R] Yeni  [Q] Cikis", (18, 540), YAZI, 0.45)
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

    pencere, mod, stil = "Vesikalik ve Altin Oran Studyosu", "CANLI", 1
    kutu, kayip, isik_acik, iyilestir_acik, altin_kilavuz = None, 0, True, True, True
    sayac_bitis, bildirim, bildirim_sure = None, "", 0
    ham_k, son_skor, son_bilgi = None, 0.0, None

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
                if altin_kilavuz:
                    phi_y = int(sy1 + (sy2 - sy1) * 0.382)
                    cv2.line(sol, (sx1, phi_y), (sx2, phi_y), ALTIN, 1, cv2.LINE_AA)
                    cv2.line(sol, ((sx1 + sx2) // 2, sy1), ((sx1 + sx2) // 2, sy2), ALTIN, 1, cv2.LINE_AA)
                    if canli_goz is not None:
                        p1, p2 = [(int(g[0] * gw / kw), int(g[1] * gh / kh)) for g in canli_goz]
                        cv2.line(sol, p1, p2, ALTIN, 1, cv2.LINE_AA)
                        for p in (p1, p2):
                            cv2.circle(sol, p, 4, ALTIN, -1, cv2.LINE_AA)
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

            yazi(tuval, f"Isik(L):{'ACIK' if isik_acik else 'KAP'}  Kilavuz(G):{'ACIK' if altin_kilavuz else 'KAP'}", (gw + 24, gh - 22), SOLUK, 0.43)
            yazi(tuval, "[BOSLUK] 3 sn Cek  [ENTER] Aninda  [L] Isik  [G] Altin Kilavuz  [Q] Cikis", (18, gh + 34), YAZI, 0.48)
            cv2.imshow(pencere, tuval)

            tus = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tus in (ord("q"), 27):
                break
            elif tus == ord("l"):
                isik_acik = not isik_acik
            elif tus == ord("g"):
                altin_kilavuz = not altin_kilavuz
            elif tus in (ord(" "), ord("c")) and kesit is not None and sayac_bitis is None:
                sayac_bitis = time.time() + 3.0
            elif tus in (13, 10) and kesit is not None:
                sayac_bitis, cekim = None, True

            if cekim and kesit is not None:
                ham_k, son_skor = kesit.copy(), analiz["skor"] if analiz else 0.0
                son_bilgi = altin_oran_analiz(isik_dengele(ham_k) if isik_acik else ham_k, yuz_bul, goz_bul)
                stil, bildirim, bildirim_sure, mod = 1, "", 0, "INCELEME"
        else:
            temel = ham_k.copy()
            if isik_acik:
                temel = isik_dengele(temel)
            if iyilestir_acik:
                temel = goruntu_iyilestir(temel)

            sonuc = cv2.cvtColor(cv2.cvtColor(temel, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) if stil == 2 else altin_oran_ciz(temel, son_bilgi) if stil == 3 else temel
            cv2.imshow(pencere, inceleme_ciz(sonuc, stil, isik_acik, iyilestir_acik, son_skor, son_bilgi, bildirim if bildirim_sure > 0 else ""))
            bildirim_sure = max(0, bildirim_sure - 1)

            tus = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tus == ord("q"):
                break
            elif tus in (ord("r"), 27):
                mod = "CANLI"
            elif tus in (ord("1"), ord("2"), ord("3")):
                stil = tus - ord("0")
            elif tus == ord("e"):
                iyilestir_acik = not iyilestir_acik
            elif tus == ord("l"):
                isik_acik = not isik_acik
                son_bilgi = altin_oran_analiz(isik_dengele(ham_k) if isik_acik else ham_k, yuz_bul, goz_bul)
            elif tus in (ord("s"), ord("b"), ord("a")):
                zaman = datetime.now().strftime("%Y%m%d_%H%M%S")
                if tus == ord("a"):
                    dosya, cikti = f"altin_oran_analiz_{zaman}.jpg", altin_oran_karti(temel, son_bilgi)
                else:
                    etiket = {1: "renkli", 2: "gri_cv", 3: "altin_oran"}[stil]
                    dosya, cikti = f"vesikalik_{'4lu_' if tus == ord('b') else ''}{etiket}_{zaman}.jpg", baski_4lu(sonuc) if tus == ord("b") else sonuc
                cv2.imwrite(os.path.join(KLASOR, dosya), cikti, [cv2.IMWRITE_JPEG_QUALITY, 95])
                bildirim, bildirim_sure = f"KAYDEDILDI: {dosya}", 40
                print(f"Kaydedildi: {os.path.join(KLASOR, dosya)}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()