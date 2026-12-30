import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent
TARGET = "Attack_type"

# Status Normal/Serangan tidak ditulis di sini, tetapi dibaca dari info_model.json
PENJELASAN = {
    "MQTT_Publish": "Perangkat IoT mengirim data lewat protokol MQTT.",
    "Thing_Speak": "Perangkat IoT mengirim data ke layanan ThingSpeak.",
    "Wipro_bulb": "Aktivitas lampu pintar Wipro.",
    "ARP_poisioning": "Penyerang menyamar sebagai perangkat lain di jaringan lokal.",
    "DDOS_Slowloris": "Membuat server sibuk dengan banyak koneksi lambat.",
    "DOS_SYN_Hping": "Membanjiri server dengan permintaan koneksi (SYN).",
    "Metasploit_Brute_Force_SSH": "Menebak kata sandi SSH berulang kali.",
    "NMAP_FIN_SCAN": "Memindai port dengan paket FIN.",
    "NMAP_OS_DETECTION": "Mencari tahu sistem operasi target.",
    "NMAP_TCP_scan": "Memindai port TCP yang terbuka.",
    "NMAP_UDP_SCAN": "Memindai port UDP yang terbuka.",
    "NMAP_XMAS_TREE_SCAN": "Memindai port dengan paket FIN, PSH, dan URG sekaligus.",
}


@st.cache_resource
def muat_model():
    return joblib.load(FOLDER / "model_terbaik.pkl")


@st.cache_data
def muat_data():
    info = json.loads((FOLDER / "info_model.json").read_text(encoding="utf-8"))
    return info, pd.read_csv(FOLDER / "contoh_data.csv")


def status(kelas):
    return "Normal" if kelas in info["kelas_normal"] else "Serangan"


def periksa_csv(data, fitur_angka, fitur):
    """Mengembalikan (data siap prediksi, pesan error)."""
    hilang = [k for k in fitur if k not in data.columns]
    if hilang:
        return None, "Kolom berikut tidak ada di file: " + ", ".join(hilang)
    if data.empty:
        return None, "File tidak berisi baris data."
    data = data[fitur].copy()
    data[fitur_angka] = data[fitur_angka].apply(pd.to_numeric, errors="coerce")
    angka = data[fitur_angka]
    rusak = data.isna().any(axis=1) | np.isinf(angka).any(axis=1) | (angka < 0).any(axis=1)
    if rusak.any():
        nomor = ", ".join(str(n + 1) for n in np.flatnonzero(rusak)[:5])
        return None, (
            f"{rusak.sum()} baris berisi nilai kosong, bukan angka, tak hingga, atau negatif. "
            f"Perbaiki dulu file-nya, mulai dari baris data ke-{nomor}."
        )
    kategori = [k for k in fitur if k not in fitur_angka]
    data[kategori] = data[kategori].astype(str)  # encoder gagal jika satu kolom kategori berisi angka semua
    return data, None


st.set_page_config(page_title="Deteksi Serangan IoT", layout="wide")
st.title("Deteksi Serangan Jaringan IoT")

hilang = [n for n in ("model_terbaik.pkl", "info_model.json", "contoh_data.csv") if not (FOLDER / n).exists()]
if hilang:
    st.error(f"File berikut belum ada di folder app.py: {', '.join(hilang)}. Unduh dari tab Output di Kaggle.")
    st.stop()

model = muat_model()
info, contoh = muat_data()
FITUR_ANGKA = info["fitur_angka"]
FITUR = FITUR_ANGKA + list(info["kategori"])

st.write(f"Aplikasi ini menebak jenis koneksi jaringan dengan model {info['model']} dari dataset RT-IoT2022.")
tab_satu, tab_csv, tab_model = st.tabs(["Satu koneksi", "Banyak koneksi (CSV)", "Tentang model"])

with tab_satu:
    pilihan = st.selectbox(
        "Isi formulir dari contoh data uji",
        contoh.index,
        format_func=lambda i: f"Contoh {i + 1}: {contoh.at[i, TARGET]}",
    )
    awal = contoh.loc[pilihan]
    with st.form("formulir"):
        kolom = st.columns(3)
        isian = {}
        # key memuat nomor contoh supaya isian berganti saat contoh lain dipilih
        for n, f in enumerate(FITUR_ANGKA):
            isian[f] = kolom[n % 3].number_input(
                f, min_value=0.0, value=float(awal[f]), format="%.6f", key=f"{f}-{pilihan}"
            )
        for n, (f, opsi) in enumerate(info["kategori"].items(), start=len(FITUR_ANGKA)):
            posisi = opsi.index(awal[f]) if awal[f] in opsi else 0
            isian[f] = kolom[n % 3].selectbox(f, opsi, index=posisi, key=f"{f}-{pilihan}")
        kirim = st.form_submit_button("Tebak jenis koneksi", type="primary")

    if kirim:
        peluang = pd.Series(model.predict_proba(pd.DataFrame([isian])[FITUR])[0], index=model.classes_)
        hasil = peluang.idxmax()
        teks = f"**{status(hasil)}: {hasil}** (peluang {peluang.max():.1%}). {PENJELASAN.get(hasil, '')}"
        (st.success if status(hasil) == "Normal" else st.error)(teks)
        st.caption(f"Label asli contoh yang dipilih: {awal[TARGET]}. Abaikan jika angkanya sudah kamu ubah.")
        st.bar_chart(peluang[peluang > 0].sort_values(ascending=False).head(5), horizontal=True, sort=False)

with tab_csv:
    st.write("File CSV harus punya kolom berikut: " + ", ".join(f"`{f}`" for f in FITUR))
    st.download_button("Unduh contoh CSV", contoh.to_csv(index=False), "contoh_data.csv", "text/csv")
    berkas = st.file_uploader("Pilih file CSV", type="csv")
    if berkas:
        try:
            mentah = pd.read_csv(berkas)
            data, pesan = periksa_csv(mentah, FITUR_ANGKA, FITUR)
        except (ValueError, UnicodeDecodeError) as e:
            data, pesan = None, f"File tidak bisa dibaca sebagai CSV: {e}"
        if pesan:
            st.error(pesan)
        else:
            for k, dikenal in info["kategori"].items():
                asing = sorted(set(data[k]) - set(dikenal))
                if asing:
                    st.warning(
                        f"Nilai {k} ini tidak pernah dipelajari model, jadi tebakannya kurang bisa dipercaya: "
                        f"{', '.join(asing[:10])}. Yang dikenal: {', '.join(dikenal)}."
                    )
            tebakan = model.predict(data)
            hasil_csv = mentah.drop(columns=["tebakan", "status"], errors="ignore")
            hasil_csv.insert(0, "status", [status(t) for t in tebakan])
            hasil_csv.insert(0, "tebakan", tebakan)
            a, b = st.columns(2)
            a.metric("Jumlah koneksi", len(hasil_csv))
            b.metric("Terdeteksi serangan", int((hasil_csv["status"] == "Serangan").sum()))
            st.dataframe(hasil_csv)
            st.download_button("Unduh hasil", hasil_csv.to_csv(index=False), "hasil_prediksi.csv", "text/csv")

with tab_model:
    for kol, (nama, nilai) in zip(st.columns(3), info["skor_uji"].items()):
        kol.metric(f"{nama} (data uji)", f"{nilai:.3f}")
    st.write(f"Dilatih dengan {info['jumlah_latih']:,} koneksi dan diuji dengan {info['jumlah_uji']:,} koneksi.")
    st.subheader("Perbandingan model (cross-validation)")
    st.dataframe(pd.DataFrame(info["perbandingan"]).round(4), hide_index=True)
    st.subheader("Batasan")
    st.write(
        "Data berasal dari satu jaringan percobaan, jadi hasil di jaringan lain bisa berbeda. "
        f"Kelas yang tidak dikenali model: {', '.join(info['kelas_dibuang']) or 'tidak ada'}."
    )
