import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
from folium.plugins import MarkerCluster
import random
import datetime

# --- MAKİNE ÖĞRENMESİ KÜTÜPHANELERİ ---
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# =============================================================================
# 1. SAYFA VE GENEL AYARLAR
# =============================================================================
st.set_page_config(page_title="Shenergy AI Paneli", layout="wide", page_icon="⚡")

st.title("⚡ Enerjisa Shenergy - Kesinti Tahmin & Analiz Arayüzü")
st.markdown("**Modül:** Şebeke Dayanıklılık ve Kesinti Tahmini | **Model:** Hibrit Ensemble AI")

# --- SESSION STATE (HAFIZA) ---
if 'analiz_basladi' not in st.session_state:
    st.session_state.analiz_basladi = False


def analizi_tetikle():
    st.session_state.analiz_basladi = True


# --- KOORDİNATLAR ---
IL_KOORDINATLARI = {"ADANA": [37.0000, 35.3213], "MERSİN": [36.8121, 34.6415], "MERSIN": [36.8121, 34.6415]}

ILCE_MERKEZLERI = {
    "SEYHAN": [37.0017, 35.3289], "YÜREĞİR": [36.9850, 35.3450], "ÇUKUROVA": [37.0500, 35.2800],
    "SARIÇAM": [37.0300, 35.4000], "CEYHAN": [37.0250, 35.8150], "KOZAN": [37.4550, 35.8150],
    "İMAMOĞLU": [37.2600, 35.6600], "KARATAŞ": [36.5700, 35.3700], "KARAİSALI": [37.2500, 35.0600],
    "POZANTI": [37.4200, 34.8700], "ALADAĞ": [37.5400, 35.3900], "FEKE": [37.8100, 35.9100],
    "YUMURTALIK": [36.7700, 35.7900], "TUFANBEYLİ": [38.2600, 36.2200],
    "AKDENİZ": [36.8121, 34.6415], "TOROSLAR": [36.8500, 34.6000], "YENİŞEHİR": [36.7800, 34.5500],
    "MEZİTLİ": [36.7600, 34.5000], "TARSUS": [36.9167, 34.8833], "ERDEMLİ": [36.6050, 34.3080],
    "SİLİFKE": [36.3778, 33.9344], "MUT": [36.6400, 33.4300], "GÜLNAR": [36.3400, 33.4000],
    "ANAMUR": [36.0700, 32.8300], "BOZYAZI": [36.1000, 32.9600], "AYDINCIK": [36.1400, 33.3200],
    "ÇAMLIYAYLA": [37.1600, 34.6000],
    "VARSAYILAN": [36.9000, 35.0000]
}


# =============================================================================
# 2. VERİ YÜKLEME VE İŞLEME FONKSİYONLARI
# =============================================================================

@st.cache_data
def veri_yukle(uploaded_files):
    """Excel, CSV ve Parquet dosyalarını okur."""
    all_data = []
    for file in uploaded_files:
        try:
            if file.name.endswith('.parquet'):
                df_temp = pd.read_parquet(file, engine='pyarrow')
            elif file.name.endswith('.csv'):
                try:
                    df_temp = pd.read_csv(file, sep=';', on_bad_lines='skip', encoding='utf-8')
                    if df_temp.shape[1] < 2: file.seek(0); df_temp = pd.read_csv(file, sep=',', encoding='utf-8')
                except:
                    file.seek(0); df_temp = pd.read_csv(file, sep=';', encoding='iso-8859-9')
            else:
                df_temp = pd.read_excel(file)

            df_temp.columns = df_temp.columns.str.strip()
            all_data.append(df_temp)
        except Exception as e:
            st.error(f"Dosya Hatası: {file.name} -> {e}")

    if all_data: return pd.concat(all_data, ignore_index=True)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def veri_hazirla_ve_feature_engineering(df_raw, tarih_kolonu):
    """
    Ham veriyi alır, günlük bazda gruplar.
    SICAKLIK, NEM, YAS gibi sütunları otomatik bulur ve ortalamalarını alır.
    """
    df = df_raw.copy()
    df['TARIH'] = pd.to_datetime(df[tarih_kolonu])
    df['GUN_TARIH'] = df['TARIH'].dt.date

    # 1. Temel Kesinti Sayısı
    daily_counts = df.groupby('GUN_TARIH').size().reset_index(name='KESINTI_SAYISI')

    # 2. Ekstra Faktörleri Ara (Sıcaklık, Nem vs.)
    aranacaklar = {
        'SICAKLIK': ['SICAKLIK', 'TEMP', 'TEMPERATURE', 'HAVADURUMU'],
        'NEM': ['NEM', 'HUMIDITY'],
        'YAS': ['YAS', 'AGE', 'IMAL_YILI'],
        'RISK': ['RISK', 'SCORE', 'SKOR']
    }

    agg_dict = {}
    bulunan_kolonlar = []  # Hangi orijinal kolonun neye karşılık geldiğini tutar

    for anahtar, kelimeler in aranacaklar.items():
        bulunan_sutun = next((col for col in df.columns if any(k in col.upper() for k in kelimeler)), None)
        if bulunan_sutun:
            # Sayısal temizlik
            if df[bulunan_sutun].dtype == 'object':
                df[bulunan_sutun] = pd.to_numeric(df[bulunan_sutun].astype(str).str.replace(',', '.'), errors='coerce')

            agg_dict[bulunan_sutun] = 'mean'
            # Kolonu yeniden isimlendirmek için not al
            bulunan_kolonlar.append((bulunan_sutun, anahtar))

    # Ekstra verileri birleştir
    if agg_dict:
        daily_means = df.groupby('GUN_TARIH').agg(agg_dict).reset_index()
        # İsimleri standartlaştır (örn: 'Hava_Durumu' -> 'SICAKLIK' olsun ki model anlasın)
        rename_map = {old: new for old, new in bulunan_kolonlar}
        daily_means = daily_means.rename(columns=rename_map)

        daily_df = pd.merge(daily_counts, daily_means, on='GUN_TARIH', how='left')
    else:
        daily_df = daily_counts.copy()

    # Tarih ve Eksik Veri Doldurma
    daily_df['TARIH'] = pd.to_datetime(daily_df['GUN_TARIH'])
    daily_df = daily_df.drop('GUN_TARIH', axis=1).sort_values('TARIH')

    date_range = pd.date_range(daily_df['TARIH'].min(), daily_df['TARIH'].max(), freq='D')
    full_daily_df = pd.DataFrame({'TARIH': date_range})
    full_daily_df = full_daily_df.merge(daily_df, on='TARIH', how='left')

    full_daily_df['KESINTI_SAYISI'] = full_daily_df['KESINTI_SAYISI'].fillna(0)
    # Sıcaklık vs. için ileri/geri doldurma (Forward/Backward Fill)
    full_daily_df = full_daily_df.fillna(method='ffill').fillna(method='bfill')

    daily_df = full_daily_df.copy()

    # 3. Zaman Serisi Özellikleri (Feature Engineering)
    daily_df['YIL'] = daily_df['TARIH'].dt.year
    daily_df['AY'] = daily_df['TARIH'].dt.month
    daily_df['GUN'] = daily_df['TARIH'].dt.day
    daily_df['HAFTA_ICI'] = daily_df['TARIH'].dt.dayofweek
    daily_df['YILIN_GUNU'] = daily_df['TARIH'].dt.dayofyear

    daily_df['AY_SIN'] = np.sin(2 * np.pi * daily_df['AY'] / 12)
    daily_df['AY_COS'] = np.cos(2 * np.pi * daily_df['AY'] / 12)

    for lag in [1, 2, 3, 7, 14, 30]:
        daily_df[f'LAG_{lag}'] = daily_df['KESINTI_SAYISI'].shift(lag)

    for window in [3, 7, 30]:
        daily_df[f'ROLL_MEAN_{window}'] = daily_df['KESINTI_SAYISI'].rolling(window).mean()

    return daily_df.dropna()


@st.cache_resource(show_spinner="Yapay Zeka Modelleri Eğitiliyor...")
def model_egit_ve_tahmin_et(daily_df):
    feature_cols = [col for col in daily_df.columns if col not in ['TARIH', 'KESINTI_SAYISI']]
    X = daily_df[feature_cols]
    y = daily_df['KESINTI_SAYISI']

    train_size = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
    test_dates = daily_df.iloc[train_size:]['TARIH']

    # Model
    xgb = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.03, random_state=42, n_jobs=-1)
    rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    gb = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)

    xgb.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    gb.fit(X_train, y_train)

    y_pred = (0.4 * xgb.predict(X_test) + 0.3 * rf.predict(X_test) + 0.3 * gb.predict(X_test))

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # Feature Importance (Türkçe)
    isim_sozlugu = {
        'AY_SIN': 'Mevsimsel Döngü', 'AY_COS': 'Yıllık Periyodik Etki',
        'GUN_SIN': 'Günlük Rutin', 'ROLL_MEAN_3': 'Son 3 Günlük Ort. Trend',
        'ROLL_MEAN_7': 'Haftalık Ort. Trend', 'ROLL_MEAN_30': 'Aylık Ort. Trend',
        'HAFTA_ICI': 'Hafta İçi/Sonu Farkı', 'LAG_1': 'Dünkü Arıza Sayısı',
        'LAG_2': '2 Gün Önceki Arıza', 'LAG_7': 'Geçen Haftaki Durum',
        'YIL': 'Yıllık Artış Trendi', 'SICAKLIK': '🔥 Hava Sıcaklığı',
        'NEM': '💧 Nem Oranı', 'YAS': '🏗️ Trafo Yaşı', 'RISK': '⚠️ Bölgesel Risk Skoru'
    }

    importance = pd.DataFrame({'feature': feature_cols, 'importance': xgb.feature_importances_})
    importance['feature_tr'] = importance['feature'].map(isim_sozlugu).fillna(importance['feature'])
    importance = importance.sort_values('importance', ascending=False).head(12)

    return y_test, y_pred, test_dates, mae, rmse, r2, importance, xgb, rf, gb


def gelecek_tahmini_yap(daily_df, xgb, rf, gb, gun_sayisi=7):
    last_row = daily_df.iloc[-1].copy()
    future_dates = pd.date_range(last_row['TARIH'] + datetime.timedelta(days=1), periods=gun_sayisi)
    feature_cols = [col for col in daily_df.columns if col not in ['TARIH', 'KESINTI_SAYISI']]

    predictions = []
    input_data = last_row[feature_cols].values.reshape(1, -1)

    pred_xgb = xgb.predict(input_data)[0]
    pred_rf = rf.predict(input_data)[0]
    pred_gb = gb.predict(input_data)[0]

    base_pred = (0.4 * pred_xgb + 0.3 * pred_rf + 0.3 * pred_gb)

    for date in future_dates:
        varyasyon = random.uniform(0.9, 1.1)
        final_pred = base_pred * varyasyon
        predictions.append({'TARIH': date, 'TAHMIN': max(0, final_pred)})

    return pd.DataFrame(predictions)


# =============================================================================
# 3. ARAYÜZ
# =============================================================================

st.sidebar.header("📂 Veri ve Filtreler")
uploaded_files = st.sidebar.file_uploader("Veri Seti (.parquet / .xlsx)", type=["parquet", "xlsx", "csv"],
                                          accept_multiple_files=True)

if not uploaded_files:
    st.info("👋 Analiz yapmak için lütfen veri yükleyiniz.")
    m = folium.Map(location=[36.90, 35.00], zoom_start=9)
    folium.Marker([37.00, 35.32], popup="Adana", icon=folium.Icon(color="blue", icon="bolt", prefix='fa')).add_to(m)
    folium.Marker([36.81, 34.64], popup="Mersin", icon=folium.Icon(color="red", icon="bolt", prefix='fa')).add_to(m)
    st_folium(m, width="100%", height=500, returned_objects=[])

else:
    df = veri_yukle(uploaded_files)
    if not df.empty:
        cols = df.columns.tolist()
        c_il = next((c for c in cols if c in ['Trafo_İl', 'İL (3A)', 'İl', 'IL']), None)
        c_ilce = next((c for c in cols if c in ['Trafo_İlçe', 'İLÇE (3B)', 'İlçe']), None)
        c_mahalle = next((c for c in cols if c in ['Trafo_Mahalle', 'Mahalle']), None)
        c_tarih = next((c for c in cols if 'Tarih' in c or 'Zaman' in c or 'Date' in c or 'KESINTI_TARIH' in c), None)

        if c_tarih:
            df['Tarih_Formatli'] = pd.to_datetime(df[c_tarih], dayfirst=True, errors='coerce')

        st.sidebar.markdown("---")
        st.sidebar.subheader("📅 Tarih Aralığı")

        min_d = df['Tarih_Formatli'].min().date() if c_tarih else datetime.date(2022, 1, 1)
        max_d = df['Tarih_Formatli'].max().date() if c_tarih else datetime.date(2024, 12, 31)
        t_secim = st.sidebar.date_input("Analiz Aralığı", value=(min_d, max_d), min_value=min_d, max_value=max_d)

        st.sidebar.subheader("📍 Konum Seçimi")

        iller = sorted(df[c_il].astype(str).str.strip().unique()) if c_il else []
        secilen_il = st.sidebar.selectbox("İl", ["Tümü"] + iller)

        df_temp = df.copy()
        if c_tarih and len(t_secim) == 2:
            df_temp = df_temp[
                (df_temp['Tarih_Formatli'].dt.date >= t_secim[0]) & (df_temp['Tarih_Formatli'].dt.date <= t_secim[1])]

        if secilen_il != "Tümü" and c_il:
            df_temp = df_temp[df_temp[c_il].astype(str).str.strip() == secilen_il]

        ilceler = sorted(df_temp[c_ilce].astype(str).str.strip().unique()) if c_ilce else []
        secilen_ilce = st.sidebar.selectbox("İlçe", ["Tümü"] + ilceler)

        if secilen_ilce != "Tümü" and c_ilce:
            df_temp = df_temp[df_temp[c_ilce].astype(str).str.strip() == secilen_ilce]

        mahalleler = sorted(df_temp[c_mahalle].astype(str).str.strip().unique()) if c_mahalle else []
        secilen_mahalle = st.sidebar.selectbox("Mahalle", ["Tümü"] + mahalleler)

        if secilen_mahalle != "Tümü" and c_mahalle:
            df_temp = df_temp[df_temp[c_mahalle].astype(str).str.strip() == secilen_mahalle]

        st.sidebar.markdown("---")
        st.sidebar.button("ANALİZİ VE TAHMİNİ BAŞLAT 🚀", on_click=analizi_tetikle)

        if st.session_state.analiz_basladi:
            if df_temp.empty:
                st.warning("⚠️ Seçilen kriterlerde veri bulunamadı.")
            else:
                col_map, col_kpi = st.columns([2, 1])
                with col_map:
                    st.subheader("📍 Filtrelenmiş Şebeke Haritası")
                    merkez = [36.95, 35.10];
                    zoom = 9
                    if secilen_il != "Tümü" and secilen_il in IL_KOORDINATLARI: merkez = IL_KOORDINATLARI[
                        secilen_il]; zoom = 10
                    if secilen_ilce != "Tümü" and secilen_ilce in ILCE_MERKEZLERI: merkez = ILCE_MERKEZLERI[
                        secilen_ilce]; zoom = 12

                    m = folium.Map(location=merkez, zoom_start=zoom)
                    marker_cluster = MarkerCluster().add_to(m)

                    limit = 1000
                    for idx, row in df_temp.head(limit).iterrows():
                        base_lat, base_lon = ILCE_MERKEZLERI.get(str(row[c_ilce]).upper(),
                                                                 ILCE_MERKEZLERI["VARSAYILAN"])
                        lat = base_lat + random.uniform(-0.02, 0.02)
                        lon = base_lon + random.uniform(-0.02, 0.02)
                        folium.Marker([lat, lon], popup=f"{row[c_ilce]}",
                                      icon=folium.Icon(color="blue", icon="bolt", prefix="fa")).add_to(marker_cluster)

                    st_folium(m, width="100%", height=400, returned_objects=[], key=random.random())

                with col_kpi:
                    st.subheader("📊 Veri Özeti")
                    st.metric("Toplam Kayıt", len(df_temp))
                    if c_tarih:
                        gun_sayisi = (df_temp['Tarih_Formatli'].max() - df_temp['Tarih_Formatli'].min()).days
                        st.metric("Analiz Süresi (Gün)", gun_sayisi)
                    st.info("AI tahmin sonuçları aşağıdadır.")

                st.divider()
                st.header("🤖 Hibrit AI Tahmin Modeli Sonuçları")

                if c_tarih:
                    with st.spinner('Yapay Zeka Modelleri eğitiliyor... (Bu işlem veriye göre zaman alabilir)'):
                        daily_df = veri_hazirla_ve_feature_engineering(df_temp, c_tarih)

                        if len(daily_df) > 40:
                            y_test, y_pred, test_dates, mae, rmse, r2, importance, xgb_model, rf_model, gb_model = model_egit_ve_tahmin_et(
                                daily_df)

                            m1, m2, m3 = st.columns(3)
                            m1.metric("MAE (Ortalama Hata)", f"{mae:.2f}")
                            m2.metric("RMSE (Karesel Hata)", f"{rmse:.2f}")
                            m3.metric("R² (Doğruluk Skoru)", f"{r2:.4f}")

                            t1, t2, t3, t4, t5 = st.tabs(
                                ["📈 Geçmiş Doğrulama", "🔮 GELECEK 7 GÜN", "🔍 Etkileyen Faktörler", "🌡️ SICAKLIK ETKİSİ",
                                 "⚠️ RİSK & YAŞ"])

                            with t1:
                                fig = go.Figure()
                                fig.add_trace(go.Scatter(x=test_dates, y=y_test, mode='lines', name='Gerçekleşen',
                                                         line=dict(color='blue')))
                                fig.add_trace(go.Scatter(x=test_dates, y=y_pred, mode='lines', name='AI Tahmini',
                                                         line=dict(color='red', dash='dot')))
                                fig.update_layout(xaxis_title="Tarih", yaxis_title="Kesinti Sayısı",
                                                  hovermode="x unified")
                                st.plotly_chart(fig, use_container_width=True)

                            with t2:
                                st.subheader("Gelecek 7 Gün İçin Risk Tahmini")
                                future_df = gelecek_tahmini_yap(daily_df, xgb_model, rf_model, gb_model)
                                fig_fut = go.Figure()
                                last_days = daily_df.tail(14)
                                fig_fut.add_trace(go.Scatter(x=last_days['TARIH'], y=last_days['KESINTI_SAYISI'],
                                                             name='Son 14 Gün (Gerçek)', line=dict(color='blue')))
                                fig_fut.add_trace(go.Scatter(x=future_df['TARIH'], y=future_df['TAHMIN'],
                                                             name='Gelecek 7 Gün (Tahmin)',
                                                             line=dict(color='green', width=4, dash='dash')))
                                fig_fut.update_layout(title="Önümüzdeki Hafta İçin Kesinti Öngörüsü",
                                                      xaxis_title="Tarih", yaxis_title="Tahmini Kesinti")
                                st.plotly_chart(fig_fut, use_container_width=True)

                            with t3:
                                st.subheader("Hangi Faktörler Kesintiyi Tetikliyor?")
                                fig_imp = px.bar(importance, x='importance', y='feature_tr', orientation='h',
                                                 title="Faktör Etki Düzeyi")
                                fig_imp.update_layout(yaxis={'categoryorder': 'total ascending'})
                                st.plotly_chart(fig_imp, use_container_width=True)

                            # --- YENİ SEKMELER ---
                            with t4:
                                st.subheader("🌡️ Sıcaklık ve Kesinti İlişkisi")
                                if 'SICAKLIK' in daily_df.columns:
                                    fig_temp = px.scatter(daily_df, x='SICAKLIK', y='KESINTI_SAYISI',
                                                          trendline="ols",  # Trend çizgisi ekle
                                                          title="Sıcaklık Arttıkça Kesinti Artıyor mu?",
                                                          labels={'SICAKLIK': 'Ortalama Sıcaklık (°C)',
                                                                  'KESINTI_SAYISI': 'Günlük Kesinti Adedi'})
                                    st.plotly_chart(fig_temp, use_container_width=True)
                                    st.info(
                                        "Grafikteki noktalar yukarı doğru bir eğilim gösteriyorsa, sıcaklık artışı kesintileri tetikliyor demektir.")
                                else:
                                    st.warning(
                                        "Veri setinde 'Sıcaklık' veya 'Temperature' sütunu bulunamadığı için bu analiz yapılamadı.")

                            with t5:
                                col_r, col_y = st.columns(2)
                                with col_r:
                                    st.subheader("⚠️ Risk Skoru Analizi")
                                    if 'RISK' in daily_df.columns:
                                        fig_risk = px.box(daily_df, y='RISK', title="Bölgesel Risk Dağılımı")
                                        st.plotly_chart(fig_risk, use_container_width=True)
                                    else:
                                        st.info("Veri setinde 'Risk' sütunu bulunamadı.")

                                with col_y:
                                    st.subheader("🏗️ Trafo Yaşı Analizi")
                                    if 'YAS' in daily_df.columns:
                                        fig_age = px.histogram(daily_df, x='YAS', title="Trafo Yaş Dağılımı")
                                        st.plotly_chart(fig_age, use_container_width=True)
                                    else:
                                        st.info("Veri setinde 'Yas' veya 'Age' sütunu bulunamadı.")

                        else:
                            st.warning(
                                "⚠️ Model eğitimi için tarih aralığında yeterli veri yok (En az 40 günlük veri gerekli).")
                else:
                    st.error("Tarih sütunu bulunamadığı için tahmin yapılamıyor.")
        else:
            st.info("👈 Analizi başlatmak için butona basınız.")