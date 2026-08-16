import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import streamlit.components.v1 as components
from sklearn.preprocessing import LabelEncoder
color="#297CE2"

st.set_page_config(
    page_title="MediGuard",
    page_icon="🩺",
    layout="wide"
)
#حذف منوی اصلی
st.markdown("""
<style>
    /* مخفی کردن منوی بالا سمت راست */
    #MainMenu {visibility: hidden;}
    
    /* مخفی کردن فوتر پیش‌فرض Streamlit */
    footer {visibility: hidden;}
    
    /* مخفی کردن هدر پیش‌فرض */
    header {visibility: hidden;}
    
    /* مخفی کردن دکمه Deploy */
    .stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)


#استایل
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap');
    
    * { 
        font-family: 'Vazirmatn', sans-serif !important; 
    }
    
    h1 { font-size: 45px !important; text-align: center; color: #5c4033;}
    h2 { font-size: 35px !important; text-align: center; color: #5c4033;}
    h3 { font-size: 20px !important; text-align: center; color: #5c4033;}
    p, li, label, .stMarkdown { font-size: 18px !important; }
    
    
    /* پس‌زمینه تیره بنفش */
    .stApp {
        background: linear-gradient(135deg, #1a0b2e 0%, #2d1b4e 40%, #3b1f5e 100%);
        background-attachment: fixed;
    }
    
    h1, h2, h3 {
        color: white !important;
        text-align: center !important;
    }
    
    /* دکمه‌های بنفش شیشه‌ای */
    .stButton > button {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.7), rgba(168, 85, 247, 0.7)) !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        color: white !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        border-radius: 16px !important;
        height: 65px !important;
        font-size: 18px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 20px rgba(124, 58, 237, 0.4);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.9), rgba(168, 85, 247, 0.9)) !important;
        transform: translateY(-3px);
        box-shadow: 0 8px 30px rgba(124, 58, 237, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.5) !important;
    }
    
    /* کادر شیشه‌ای برای محتوا */
    .glass-box {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 18px;
        padding: 25px;
        margin: 15px 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    /* ورودی‌ها */
    .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
        background: rgba(255, 255, 255, 0.1) !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        border-radius: 12px !important;
        color: black !important;
        backdrop-filter: blur(8px);
    }
    
    p, label, .stMarkdown {
        color: #e0e0e0 !important;
    }
</style>
""", unsafe_allow_html=True)

components.html("""
<link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">

<div style="
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.25), rgba(168, 85, 247, 0.15));
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(168, 85, 247, 0.35);
    border-radius: 24px;
    padding: 32px 25px 32px 25px;
    box-shadow: 0 10px 40px rgba(124, 58, 237, 0.25);
    text-align: center;
    font-family: 'Vazirmatn', sans-serif !important;
    box-sizing: border-box;
">
    <div style="
        display: inline-block;
        background: rgba(255,255,255,0.1);
        border-radius: 50%;
        width: 65px;
        height: 65px;
        line-height: 65px;
        font-size: 32px;
        margin-bottom: 14px;
        border: 1px solid rgba(255,255,255,0.2);
    ">🩺</div>
    
    <h1 style="
        color: white;
        margin: 0 0 8px 0;
        font-size: 45px;
        font-weight: 700;
        letter-spacing: 1px;
    ">مدی گارد</h1>
    
    <p style="
        color: #d8b4fe;
        margin: 0 0 12px 0;
        font-size: 21px;
        font-weight: 500;
    ">پلتفرم هوشمند سلامت</p>
    
    <div style="
        width: 55px;
        height: 3px;
        background: linear-gradient(90deg, transparent, #a855f7, transparent);
        margin: 0 auto 14px auto;
        border-radius: 2px;
    "></div>
    
    <p style="
        color: #c4b5fd;
        margin: 0;
        font-size: 20px;
    ">بخش مورد نظر خود را انتخاب کنید</p>
</div>
""", height=335, scrolling=False)

st.markdown("<hr style='border: none; height: 1px; background: rgba(255,255,255,0.15); margin: 20px 0 25px 0;'>", unsafe_allow_html=True)

# Navigation
col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("تشخیص سرطان ریه", use_container_width=True):
        st.session_state.page = "lung"
with col2:
    if st.button(" تحلیل چک‌آپ", use_container_width=True):
        st.session_state.page = "lab"
with col3:
    if st.button(" BMI محاسبه ", use_container_width=True):
        st.session_state.page = "bmi"
with col4:
    if st.button(" اورژانس", use_container_width=True):
        st.session_state.page = "emergency"

if 'page' not in st.session_state:
    st.session_state.page = "home"

st.markdown("<hr style='border: none; height: 1px; background: rgba(255,255,255,0.2); margin: 25px 0 20px 0;'>", unsafe_allow_html=True)

# ====================== LUNG MODEL ======================
@st.cache_resource
def get_lung_model():
    excel_path = os.path.join(os.path.dirname(__file__), "streamlit_data.xlsx")
    
    try:
        df = pd.read_excel(excel_path, header=[0, 1])
    except FileNotFoundError:
        st.error(f"فایل اکسل پیدا نشد: {excel_path}")
        return None, None
    
    # تمیز کردن نام ستون‌ها
    df.columns = [f"{col[0]} {col[1]}".strip() if isinstance(col, tuple) else str(col) for col in df.columns]
    
    rename_dict = {
        'Total (ml)': 'Total_ml',
        'Function  al(ml)': 'Functional_ml',
        'Function  al(%)': 'Functional_pct',
        'Emphyse ma(ml)': 'Emphysema_ml',
        'Emphyse ma(%)': 'Emphysema_pct',
        'Infiltrat ed(ml)': 'Infiltrate_ml',
        'Infiltrat d(%)': 'Infiltrate_pct',
        'collapse d(ml)': 'Collapse_ml',
        'collapse d(%)': 'Collapse_pct',
        'Affected (ml)': 'Affected_ml',
        'Affected (%)': 'Affected_pct'
    }
    df = df.rename(columns=rename_dict)
    
    feature_cols = ['Functional_pct', 'Emphysema_pct', 'Infiltrate_pct', 'Collapse_pct', 'Affected_pct', 'Total_ml']
    
    for col in feature_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())
    
    df = df[feature_cols]
    
    # ساخت لیبل‌ها
    conditions = [
        (df['Affected_pct'] < 5),
        (df['Affected_pct'] >= 5) & (df['Affected_pct'] < 12),
        (df['Affected_pct'] >= 12) & (df['Affected_pct'] < 25),
        (df['Affected_pct'] >= 25) & (df['Affected_pct'] < 40),
        (df['Affected_pct'] >= 40)
    ]
    labels = ['Normal', 'Low_Risk', 'Moderate_Risk', 'High_Risk', 'Severe']
    df['Label'] = np.select(conditions, labels, default='Moderate_Risk')
    
    X = df[feature_cols]
    y = df['Label']
    
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    model = xgb.XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        eval_metric='mlogloss'
    )
    model.fit(X_train, y_train)
    
    return model, label_encoder


# ====================== LUNG PAGE ======================
if st.session_state.page == "lung":
    st.header(" تشخیص سرطان ریه")
    st.write("")
    
    st.markdown("<p style='text-align: center; color: #c4b5fd;'>را وارد کنید Lung CT Analyzer مقادیر گزارش</p>", unsafe_allow_html=True)
    st.write("")
    
    col1, col2 = st.columns(2)
    with col1:
        functional = st.number_input("Functional (%)", 0.0, 100.0, 0.0)
        emphysema = st.number_input("Emphysema (%)", 0.0, 100.0, 0.0)
        infiltrate = st.number_input("Infiltrate (%)", 0.0, 100.0, 0.0)
    with col2:
        collapse = st.number_input("Collapse (%)", 0.0, 100.0, 0.0)
        affected = st.number_input("Affected (%)", 0.0, 100.0, 0.0)
        total_ml = st.number_input("Total (ml)", 0.0, 15000.0, 0.0)
    
    st.write("")
    st.write("")
    
    if st.button("تحلیل و تشخیص", use_container_width=True):
        
        findings = []
        all_zero = (functional == 0 and emphysema == 0 and infiltrate == 0 and collapse == 0 and affected == 0 and total_ml == 0)
        
        if all_zero:
            findings.append("تمام مقادیر صفر هستند — لطفاً داده‌های واقعی را وارد کنید")
            status_fa = "نامشخص"
            bg_color = "rgba(100, 100, 100, 0.4)"
            border_color = "#6b7280"
            summary = "داده‌ای برای تحلیل وجود ندارد"
        else:
            # ---------- بررسی Functional ----------
            if functional > 0:
                if functional < 70:
                    findings.append(f"عملکرد ریه بسیار پایین است ({functional:.1f}%)")
                elif functional < 80:
                    findings.append(f"عملکرد ریه کمتر از حد مطلوب است ({functional:.1f}%)")
                elif functional >= 90:
                    findings.append(f"عملکرد ریه عالی است ({functional:.1f}%)")
            
            # ---------- بررسی Emphysema ----------
            if emphysema >= 10:
                findings.append(f"درصد آمفیزم بالا است ({emphysema:.1f}%) — تخریب بافت ریوی قابل توجه")
            elif emphysema >= 5:
                findings.append(f"درصد آمفیزم متوسط است ({emphysema:.1f}%)")
            elif emphysema >= 2:
                findings.append(f"درصد آمفیزم خفیف است ({emphysema:.1f}%)")
            
            # ---------- بررسی Infiltrate ----------
            if infiltrate >= 20:
                findings.append(f"نفوذ و التهاب شدید در ریه ({infiltrate:.1f}%)")
            elif infiltrate >= 12:
                findings.append(f"نفوذ و التهاب متوسط در ریه ({infiltrate:.1f}%)")
            elif infiltrate >= 8:
                findings.append(f"نفوذ خفیف در ریه ({infiltrate:.1f}%)")
            
            # ---------- بررسی Collapse ----------
            if collapse >= 8:
                findings.append(f"کلاپس قابل توجه ریه ({collapse:.1f}%)")
            elif collapse >= 4:
                findings.append(f"کلاپس خفیف تا متوسط ریه ({collapse:.1f}%)")
            
            # ---------- بررسی Affected ----------
            if affected >= 40:
                findings.append(f"درصد درگیری کلی ریه بسیار بالا است ({affected:.1f}%)")
            elif affected >= 25:
                findings.append(f"درصد درگیری کلی ریه بالا است ({affected:.1f}%)")
            elif affected >= 12:
                findings.append(f"درصد درگیری کلی ریه در حد متوسط است ({affected:.1f}%)")
            elif affected >= 5:
                findings.append(f"درصد درگیری کلی ریه خفیف است ({affected:.1f}%)")
            
            # ---------- بررسی Total ----------
            if total_ml > 0:
                if total_ml < 2500:
                    findings.append(f"حجم کلی ریه پایین است ({total_ml:.0f} ml)")
                elif total_ml > 7500:
                    findings.append(f"حجم کلی ریه بالاتر از میانگین است ({total_ml:.0f} ml)")
            
            # ---------- تعیین وضعیت نهایی (منطق اصلاح‌شده) ----------
            # سالم قطعی: درگیری کم + آمفیزم کم + نفوذ کم + کلاپس کم
            if affected < 5 and emphysema < 5 and infiltrate < 8 and collapse < 4:
                status_fa = "سالم"
                bg_color = "rgba(34, 197, 94, 0.4)"
                border_color = "#22c55e"
                summary = "وضعیت کلی ریه در محدوده طبیعی قرار دارد"
                if not findings:
                    findings.append("هیچ مورد غیرطبیعی در مقادیر وارد شده مشاهده نشد")
            
            elif affected < 12 and emphysema < 8 and infiltrate < 12:
                status_fa = "خطر کم"
                bg_color = "rgba(234, 179, 8, 0.4)"
                border_color = "#eab308"
                summary = "تغییرات خفیف مشاهده می‌شود — نیاز به پیگیری دوره‌ای"
            
            elif affected < 25:
                status_fa = "خطر متوسط"
                bg_color = "rgba(249, 115, 22, 0.4)"
                border_color = "#f97316"
                summary = "درگیری متوسط ریه — بررسی و پیگیری تخصصی توصیه می‌شود"
            
            elif affected < 40:
                status_fa = "خطر بالا"
                bg_color = "rgba(239, 68, 68, 0.4)"
                border_color = "#ef4444"
                summary = "درگیری قابل توجه ریه — مراجعه فوری به متخصص ضروری است"
            
            else:
                status_fa = "شدید"
                bg_color = "rgba(127, 29, 29, 0.5)"
                border_color = "#7f1d1d"
                summary = "درگیری شدید ریه — نیاز به اقدامات درمانی اورژانسی"
        
        findings_html = "".join([f"<p style='margin: 8px 0; font-size: 16px; color: #ffb4b4;'>{f}</p>" for f in findings])
        
        components.html(f"""
        <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
        
        <div style="
            background: rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 18px;
            padding: 30px 25px;
            margin: 20px auto;
            max-width: 560px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            text-align: center;
            color: #e0e0e0;
            font-family: 'Vazirmatn', sans-serif !important;
            direction: rtl;
        ">
            <h3 style="color: white; margin-bottom: 18px; font-size: 22px;">نتیجه تشخیص:</h3>
            
            <div style="
                background: {bg_color};
                border: 2px solid {border_color};
                border-radius: 14px;
                padding: 14px;
                margin: 0 auto 18px auto;
                max-width: 240px;
            ">
                <h3 style="color: white; margin: 0;">{status_fa}</h3>
            </div>

            <p style="margin: 10px 0 18px 0; font-size: 16px; color: #d1d5db;">{summary}</p>
                                
            <br>
            
            <p style="font-weight: bold; margin-bottom: 10px; color: white;">جزئیات بررسی:</p>
            {findings_html}
            
            <br>
            <p style="font-weight: bold; margin-bottom: 8px;">رنج کلی درگیری (Affected):</p>
            <p style="margin: 5px 0; font-size: 17px;">۰٪ تا ۵٪ = سالم</p>
            <p style="margin: 5px 0; font-size: 17px;">۵٪ تا ۱۲٪ = خطر کم</p>
            <p style="margin: 5px 0; font-size: 17px;">۱۲٪ تا ۲۵٪ = خطر متوسط</p>
            <p style="margin: 5px 0; font-size: 17px;">۲۵٪ تا ۴۰٪ = خطر بالا</p>
            <p style="margin: 5px 0; font-size: 17px;">بیشتر از ۴۰٪ = شدید</p>
        
            <br>
            
            <p style="margin-top: 20px; font-size: 16px; color: #9ca3af;">
                این نتیجه بر اساس تحلیل چندپارامتری است و جایگزین تشخیص پزشک نمی‌باشد
            </p>
        </div>
        """, height=750, scrolling=False)
        
        
elif st.session_state.page == "lab":
    st.write(" ")
    st.header("تحلیل هوشمند چک‌آپ آزمایشگاهی")
    st.write(" ")
    st.write(" ")

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("سن", 1, 120, 1)
    with col2:    
        gender = st.selectbox("جنسیت", ["آقا", "خانم"])
    with col3:
        weight = st.number_input("وزن", 1, 200, 1)
    
    st.write(" ")
    st.write(" ")
    st.subheader(":نتایج آزمایش خود را وارد کنید")
    st.write(" ")
    st.write(" ")

    col1, col2, col3 = st.columns(3)
    
    with col1:
        hb = st.number_input("Hemoglobin (g/dL)", 0.0, 20.0, 0.0)
        rbc = st.number_input("RBC (M/uL)", 0.0, 8.0, 0.0)
        wbc = st.number_input("WBC (K/uL)", 0.0, 30.0, 0.0)
        ferritin = st.number_input("Ferritin (ng/mL)", 0, 500, 0)
        vitd = st.number_input("Vitamin D (ng/mL)", 0, 100, 0)
    
    with col2:
        zinc = st.number_input("Zinc (ug/dL)", 0, 150, 0)
        mg = st.number_input("Magnesium (mg/dL)", 0.0, 3.0, 0.0)
        tsh = st.number_input("TSH (mIU/L)", 0.0, 10.0, 0.0)
        fbs = st.number_input("FBS (mg/dL)", 0, 300, 0)
        chol = st.number_input("Total Cholesterol (mg/dL)", 0, 400, 0)
    
    with col3:
        hdl = st.number_input("HDL (mg/dL)", 0, 100, 0)
        creatinine = st.number_input("Creatinine (mg/dL)", 0.0, 5.0, 0.0)
        urea = st.number_input("Urea (mg/dL)", 0, 100, 0)
        tg = st.number_input("TG (mg/dL)", 0, 500, 0)
        b12 = st.number_input("Vitamin B12 (pg/mL)", 0, 1000, 0)

    st.write("")
    st.write("")
    
    if st.button("تحلیل هوشمند نتایج", use_container_width=True):
        
        findings = []
        
        all_zero = (
            hb == 0 and rbc == 0 and wbc == 0 and ferritin == 0 and vitd == 0 and
            zinc == 0 and mg == 0 and tsh == 0 and fbs == 0 and chol == 0 and
            hdl == 0 and creatinine == 0 and urea == 0 and tg == 0 and b12 == 0
        )
        
        if all_zero:
            results_html = "<p style='margin: 12px 0; font-size: 18px; font-weight: 600; color: #fbbf24;'>داده‌ای وارد نشده است<br>لطفاً نتایج آزمایش را وارد کنید</p>"
            title = "توجه"
        else:
            # Hemoglobin
            if gender == "خانم":
                if 0 < hb < 12:
                    findings.append("هموگلوبین پایین — احتمال کم‌خونی")
                elif hb > 16:
                    findings.append("هموگلوبین بالا")
            else:
                if 0 < hb < 13.5:
                    findings.append("هموگلوبین پایین — احتمال کم‌خونی")
                elif hb > 17.5:
                    findings.append("هموگلوبین بالا")
            
            # RBC
            if gender == "خانم":
                if 0 < rbc < 4.0:
                    findings.append("RBC پایین")
                elif rbc > 5.5:
                    findings.append("RBC بالا")
            else:
                if 0 < rbc < 4.5:
                    findings.append("RBC پایین")
                elif rbc > 6.0:
                    findings.append("RBC بالا")
            
            # WBC
            if 0 < wbc < 4.0:
                findings.append("WBC پایین — احتمال ضعف سیستم ایمنی")
            elif wbc > 11.0:
                findings.append("WBC بالا — احتمال عفونت یا التهاب")
            
            # Ferritin
            if 0 < ferritin < 30:
                findings.append("فریتین پایین — کمبود شدید آهن")
            elif ferritin > 300:
                findings.append("فریتین بالا — نیاز به بررسی بیشتر")
            
            # Vitamin D
            if 0 < vitd < 20:
                findings.append("ویتامین D بسیار پایین — کمبود شدید")
            elif 0 < vitd < 30:
                findings.append("ویتامین D ناکافی")
            elif vitd > 100:
                findings.append("ویتامین D بالاتر از محدوده طبیعی")
            
            # Vitamin B12
            if 0 < b12 < 200:
                findings.append("ویتامین B12 پایین — کمبود")
            elif b12 > 900:
                findings.append("ویتامین B12 بالا")
            
            # Zinc
            if 0 < zinc < 70:
                findings.append("زینک پایین — کمبود زینک")
            elif zinc > 120:
                findings.append("زینک بالا")
            
            # Magnesium
            if 0 < mg < 1.7:
                findings.append("منیزیم پایین — کمبود منیزیم")
            elif mg > 2.5:
                findings.append("منیزیم بالا")
            
            # TSH
            if tsh > 4.5:
                findings.append("TSH بالا — احتمال کم‌کاری تیروئید")
            elif 0 < tsh < 0.4:
                findings.append("TSH پایین — احتمال پرکاری تیروئید")
            
            # FBS
            if fbs >= 126:
                findings.append("قند خون ناشتا بالا — احتمال دیابت")
            elif fbs >= 100:
                findings.append("قند خون ناشتا در محدوده پیش‌دیابت")
            
            # Total Cholesterol
            if chol >= 240:
                findings.append("کلسترول کل خیلی بالا")
            elif chol >= 200:
                findings.append("کلسترول کل بالا")
            
            # TG
            if tg >= 200:
                findings.append("تری‌گلیسیرید بالا")
            elif tg >= 150:
                findings.append("تری‌گلیسیرید در مرز بالا")
            
            # HDL
            if 0 < hdl < 40:
                findings.append("HDL پایین — افزایش خطر قلبی عروقی")
            elif hdl >= 60:
                findings.append("HDL در محدوده محافظتی")
            
            # Creatinine
            if gender == "خانم":
                if creatinine > 1.1:
                    findings.append("کراتینین بالا — احتمال مشکل کلیوی")
                elif 0 < creatinine < 0.5:
                    findings.append("کراتینین پایین")
            else:
                if creatinine > 1.3:
                    findings.append("کراتینین بالا — احتمال مشکل کلیوی")
                elif 0 < creatinine < 0.6:
                    findings.append("کراتینین پایین")
            
            # Urea
            if urea > 50:
                findings.append("اوره بالا — احتمال مشکل کلیه یا کم‌آبی")
            elif 0 < urea < 10:
                findings.append("اوره پایین")
            
            if findings:
                results_html = "".join([
                    f"<p style='margin: 12px 0; font-size: 18px; font-weight: 600; color: #ff6b6b;'>{f}</p>"
                    for f in findings
                ])
                title = "نتایج مهم"
            else:
                results_html = "<p style='margin: 12px 0; font-size: 18px; font-weight: 600; color: #4ade80;'>نتایج عموماً در محدوده نرمال هستند</p>"
                title = "وضعیت کلی"
        
        components.html(f"""
        <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
        <div style="
            background: rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 18px;
            padding: 30px 25px;
            margin: 20px auto;
            max-width: 560px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            text-align: center;
            color: #e0e0e0;
            font-family: 'Vazirmatn', sans-serif !important;
            direction: rtl;
        ">
            <h3 style="color: white; margin-bottom: 22px; font-size: 22px;">{title}</h3>
            {results_html}
            <br>
            <p style="margin-top: 22px; font-size: 18px; color: white;">
                توصیه کلی: برای تفسیر دقیق به پزشک مراجعه کنید
            </p>
        </div>
        """, height=800, scrolling=False)
        
# ====================== BMI ======================
elif st.session_state.page == "bmi":
    st.header(" BMI")
    
    col1, col2, col3 = st.columns(3)
    with col2:
        weight = st.number_input("وزن (کیلوگرم)", 0, 200, 0)
        height = st.number_input("قد (سانتی‌متر)", 0, 220, 0)
    
    st.write("")
    
    col_a, col_b, col_c = st.columns([1, 1, 1])
    with col_b:
        if st.button("محاسبه BMI", use_container_width=True):
            if height > 0:
                bmi = weight / ((height / 100) ** 2)
                
                if bmi < 18.5:
                    status = "کم‌وزن"
                    bg_color = "rgba(59, 130, 246, 0.4)"
                    border_color = "#3b82f6"
                elif bmi < 25:
                    status = "نرمال"
                    bg_color = "rgba(34, 197, 94, 0.4)"
                    border_color = "#22c55e"
                elif bmi < 30:
                    status = "اضافه وزن"
                    bg_color = "rgba(234, 179, 8, 0.4)"
                    border_color = "#eab308"
                else:
                    status = "چاق"
                    bg_color = "rgba(239, 68, 68, 0.4)"
                    border_color = "#ef4444"
                
                components.html(f"""
                <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
                
                <div style="
                    background: rgba(255, 255, 255, 0.08);
                    backdrop-filter: blur(16px);
                    -webkit-backdrop-filter: blur(16px);
                    border: 1px solid rgba(255, 255, 255, 0.18);
                    border-radius: 18px;
                    padding: 30px 25px;
                    margin: 10px auto;
                    max-width: 420px;
                    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                    text-align: center;
                    color: #e0e0e0;
                    font-family: 'Vazirmatn', sans-serif !important;
                ">
                    <h2 style="color: white; margin-bottom: 20px;">BMI: {bmi:.1f}</h2>
                    
                    <div style="
                        background: {bg_color};
                        border: 2px solid {border_color};
                        border-radius: 14px;
                        padding: 14px;
                        margin: 0 auto 25px auto;
                        max-width: 220px;
                    ">
                        <h3 style="color: white; margin: 0;">{status}</h3>
                    </div>
                    
                    <p style="margin: 8px 0;">کمتر از ۱۸.۵ = کمبود وزن</p>
                    <p style="margin: 8px 0;">بین ۱۸.۵ تا ۲۵ = نرمال</p>
                    <p style="margin: 8px 0;">بین ۲۵ تا ۳۰ = اضافه وزن</p>
                    <p style="margin: 8px 0;">بیشتر از ۳۰ = چاق</p>
                </div>
                """, height=380, scrolling=False)
                
            else:
                st.markdown("""
                <div style="text-align: center; color: #fbbf24; margin-top: 20px;">
                    <p>لطفاً قد را وارد کنید</p>
                </div>
                """, unsafe_allow_html=True)
                
# ====================== EMERGENCY ======================
elif st.session_state.page == "emergency":
    st.header(" راهنمای اورژانس پزشکی")
    st.markdown("<h3 style='text-align: center;'>لطفاً نوع آسیب را انتخاب کنید</h3>", unsafe_allow_html=True)
    
    emergency_type = st.selectbox(
        " ",
        [
            "انتخاب کنید...",
            "ایست قلبی و تنفسی",
            "سکته مغزی",
            "سکته قلبی",
            "گرمازدگی",
            "سرمازدگی",
            "سوختگی",
            "فشار خون بالا",
            "خونریزی شدید",
            "چاقو خوردگی",
            "برق گرفتگی",
            "قطع عضو",
            "گاز گرفتگی",
            "خفگی با جسم خارجی",
            "تشنج",
            "شکستگی ها",
            "زلزله",
            "سیل"
        ]
    )
    
    if emergency_type == "نوع آسیب را انتخاب کنید":
        st.markdown("<h2 style='text-align: center; background-color: #297CE2; padding: 10px; border-radius: 10px; color: black;'> لطفا از لیست بالا نوع آسیب را انتخاب بکنید</h2>", unsafe_allow_html=True)
    else:
        st.divider()
        
        if emergency_type == "ایست قلبی و تنفسی":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>ایست قلبی و تنفسی</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>علائم خطر: عدم تنفس، عدم حرکت، رنگ پریدگی شدید، بیهوشی، لب‌های آبی</p>
                <p>علایم حیاتی: نبض گردن قابل لمس نیست، تنفس قطع شده</p>
                
                <br>
                
                <p style="font-weight: bold;">اقدامات فوری:</p>
                <p>⏺️ بلافاصله با ۱۱۵ تماس بگیرید و موقعیت را توضیح دهید</p>
                <p>⏺️ بیمار را روی سطح سخت و صاف قرار دهید</p>
                <p>⏺️ احیای قلبی - ریوی باید به ترتیبی انجام شود که در ادامه ذکر می‌کنیم</p>
                <p>⏺️ به مرکز قفسه سینه به اندازه‌ای فشار وارد کنید که به اندازه ۵ سانتی‌متر فرو برود (حداکثر ۶ سانتی‌متر)</p>
                <p>⏺️ فشار را از روی قفسه سینه بردارید تا یک بار فرآیند ماساژ قلبی کامل انجام شود</p>
                <p>⏺️ این فرآیند را به طور پیوسته انجام دهید. ماساژ قلبی باید با سرعتی معادل ۱۰۰ الی ۱۲۰ بار در دقیقه انجام شود</p>
                <p>⏺️ پس از ۳۰ بار ماساژ قلبی باید ۲ بار تنفس مصنوعی انجام شود</p>
                <p>⏺️ پیش از تنفس مصنوعی از باز بودن مسیرهای هوایی اطمینان حاصل کنید</p>
                <p>⏺️ برای تنفس مصنوعی ابتدا با دو انگشت شست و اشاره پره‌های بینی بیمار را فشار دهید تا بینی بسته شود</p>
                <p>⏺️ پس از یک نفس عمیق، دهان خود را روی دهان بیمار گذاشته و بازدم را به آرامی در دهان او آزاد کنید</p>
                <p>⏺️ از بیمار فاصله بگیرید و واکنش بدن او را تحت نظر بگیرید. اگر شروع به نفس کشیدن کرد، نیازی به ادامه احیا نیست</p>
                <p>⏺️ اگر بیمار نفس نکشید، پس از یک ثانیه برای دومین بار تنفس دهان به دهان را انجام دهید</p>
                <p>⏺️ در صورتی که دستگاه شوک خودکار در دسترس است و یک امدادگر آموزش‌دیده در محل حضور دارد می‌توان از این دستگاه استفاده کرد</p>
                <p>⏺️ در صورتی که قلب بیمار دوباره شروع به تپیدن کرد و هنوز نیروهای امدادی نرسیده بودند، او را در وضعیت ریکاوری قرار دهید</p>
                
                <br>
                
                <p style="font-weight: bold;">وضعیت ریکاوری:</p>
                <p>⏺️ به صدای نفس فرد مصدوم گوش دهید و مطمئن شوید که می‌تواند نفس بکشد</p>
                <p>⏺️ دست مصدوم را از ناحیه آرنج خم کنید تا کف دست او به سمت بالا و جهت انگشتان نیز به سمت سر باشد</p>
                <p>⏺️ دست دیگر مصدوم را به آرامی خم کنید و کف دست را روی شانه سمت مخالف بگذارید</p>
                <p>⏺️ زانوی پایی که نسبت به محل قرارگیری شما دورتر قرار دارد را خم کنید</p>
                <p>⏺️ به آرامی زانوی فرد را گرفته و او را به سمت خود بچرخانید تا به پهلو بخوابد</p>
                <p>⏺️ پایی که خم شده بود را کمی به جلو بکشید تا مصدوم مانند کسی باشد که دراز کشیده و در حال استراحت است</p>
                <p>⏺️ سر مصدوم را به آرامی کمی به سمت عقب خم کنید تا مسیر هوایی مسدود نشود</p>
                <p>موارد ایمنی: از ماسک یا پارچه تمیز برای تنفس مصنوعی استفاده کنید</p>
            </div>
            """, height=1500, scrolling=False)

        elif emergency_type == "سکته مغزی":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>سکته مغزی</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.9;
            ">
                <p>در حین وقوع سکته مغزی، شناسایی علائم و اطمینان از رسیدن کمک‌های پزشکی، کمک‌های اولیه‌ای به حساب می‌آیند که نتیجه آن‌ها به حداقل رساندن آسیب‌های مغزی است</p>
                <p>سکته مغزی به دلیل توقف یا اختلال لحظه‌ای در جریان خون به سمت مغز پیش می‌آید که به طور معمول عامل آن لخته خون یا پارگی مویرگی است</p>
                
                <br>
                
                <p style="font-weight: bold;">علائم خطر:</p>
                <p>⏺️ تغییر سطح هوشیاری</p>
                <p>⏺️ نامفهوم یا گنگ صحبت کردن</p>
                <p>⏺️ از دست دادن قدرت حرکت یا حس کردن</p>
                <p>⏺️ سردرد شدید</p>
                
                <br>
                
                <p style="font-weight: bold;">برای تشخیص بهتر از روش زیر استفاده کنید:</p>
                
                <div style="text-align: center; margin: 25px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/Recognising-Stroke-Symptoms-for-first-aids.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p>⏺️ فلج صورت: آیا فرد توانایی لبخند زدن را دارد؟ آیا یک سمت صورت افتادگی دارد؟</p>
                <p>⏺️ ضعف بازو: آیا یکی از بازوها افتاده به نظر می‌رسد؟</p>
                <p>⏺️ اختلال گفتاری: آیا بیمار گنگ و مبهم صحبت می‌کند؟</p>
                <p>⏺️ زمان: با شروع علائم سریع با فوریت‌های پزشکی تماس بگیرید</p>
                
                <br>
                
                <p style="font-weight: bold;">روش مواجه با سکته مغزی:</p>
                <p>⏺️ به بیمار کمک کنید آرام باشد و استراحت کند</p>
                <p>⏺️ علائمی که مشاهده کردید را یادداشت کنید</p>
                <p>⏺️ به هوشیاری و تنفس بیمار توجه داشته باشید</p>
                <p>⏺️ اجازه مصرف غذا یا نوشیدنی را به بیمار ندهید</p>
            </div>
            """, height=1500, scrolling=False)
           
        elif emergency_type == "سکته قلبی":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>سکته قلبی</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>حمله قلبی به دلیل آسیب به بافت قلب ایجاد می‌شود که دلیل آن کاهش یا توقف جریان خون به سمت ماهیچه قلب است</p>
                
                <p>علائم خطر: درد در ناحیه سینه، درد یا ناراحتی در شانه، بازو، پشت، گردن، چانه، دندان‌ها یا بالای شکم، عرق سرد، احساس سبک شدن سر، تهوع</p>
                
                <p>علایم حیاتی: فشار خون نامنظم، نبض سریع یا ضعیف</p>
                
                <br>
                
                <p style="font-weight: bold;">اقدامات فوری:</p>
                <p>⏺️ بلافاصله با ۱۱۵ تماس بگیرید</p>
                <p>⏺️ بیمار را آرام کنید و از او بخواهید که بنشیند و نایستد</p>
                <p>⏺️ در صورتی که به آسپرین آلرژی ندارد، از او بخواهید که قرص آسپرین را بجود</p>
                <p>⏺️ تنفس و نبض او را تحت نظر داشته باشید</p>
                <p>⏺️ برای انجام احیای قلبی آماده باشید</p>
                
                <br>
                
                <p style="font-weight: bold;">نحوه انجام احیای قلبی:</p>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://www.darmankade.com/blog/wp-content/uploads/2022/11/cpr1.png" style="max-width: 80%; border-radius: 12px; margin-bottom: 15px;">
                    <img src="https://www.darmankade.com/blog/wp-content/uploads/2022/11/cpr2.png" style="max-width: 80%; border-radius: 12px; margin-bottom: 15px;">
                    <img src="https://www.darmankade.com/blog/wp-content/uploads/2022/11/cpr3.png" style="max-width: 80%; border-radius: 12px; margin-bottom: 15px;">
                    <img src="https://www.darmankade.com/blog/wp-content/uploads/2022/11/cpr4.png" style="max-width: 80%; border-radius: 12px;">
                </div>
            </div>
            """, height=4000, scrolling=False)           
            
        elif emergency_type == "گرمازدگی":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>گرمازدگی</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>کمک‌های اولیه متناسب با شرایطی که فردی دچار گرمازدگی شده است، شامل خنک کردن بدن فرد و جلوگیری از بدتر شدن شرایط است</p>
                <p>گرمازدگی دارای طیفی است که از سطح خفیف تا شدید می‌تواند علائم متفاوتی ایجاد کند</p>
                
                <br>
                
                <p style="font-weight: bold;">علائم گرمازدگی خفیف:</p>
                <p>⏺️ خستگی زیاد به دلیل از دست دادن مایعات بدن در نتیجه تعریق شدید</p>
                <p>⏺️ گرفتگی عضلات پا، دست یا شکم</p>
                <p>⏺️ ضعف، سرگیجه یا سردرد</p>
                <p>⏺️ صورت رنگ‌پریده</p>
                <p>⏺️ نفس‌نفس زدن یا ضربان قلب بالا</p>
                <p>⏺️ حالت تهوع یا استفراغ</p>
                
                <br>
                
                <p style="font-weight: bold;">علائم گرمازدگی شدید:</p>
                <p>⏺️ دمای بدن بالای ۴۰ درجه سانتی‌گراد (تعریق متوقف شده)</p>
                <p>⏺️ سردرد ضربان‌دار، سرگیجه و ناراحتی شدید</p>
                <p>⏺️ بی‌تابی و گیجی</p>
                <p>⏺️ پوست خشک، داغ و سرخ</p>
                <p>⏺️ نبض ضعیف و سریع</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/diagram-of-Heatstroke-symptoms-rv.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p style="font-weight: bold;">اقدامات فوری:</p>
                <p>⏺️ شخص گرمازده را به محلی خنک‌تر هدایت کنید</p>
                <p>⏺️ لباس‌های اضافه را در بیاورید</p>
                <p>⏺️ به او کمک کنید تا مایعات خنک بنوشد</p>
                <p>⏺️ از کمپرس‌های سرد یا دوش آب سرد استفاده کنید</p>
                <p>⏺️ در صورتی که فرد از هوش رفته است، با فوریت‌های پزشکی تماس بگیرید</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/Heatstroke-First-Aid-steps.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
            </div>
            """, height=2300, scrolling=False)
            
        elif emergency_type == "سرمازدگی":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>سرمازدگی</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>سرمازدگی شرایطی است که دمای بدن فردی به کمتر از ۳۵ درجه سانتی‌گراد کاهش یافته است. دمای طبیعی بدن حدود ۳۷ درجه است و این کاهش دما می‌تواند زندگی فرد را به خطر بیندازد</p>
                
                <p>برای کمک‌رسانی اولیه باید بدن او را آرام‌آرام گرم کرد تا دمای بدن بیشتر افت نکند و این کار را تا رسیدن امدادگران ادامه داد</p>
                
                <br>
                
                <p style="font-weight: bold;">علائم خطر:</p>
                <p>⏺️ لرز</p>
                <p>⏺️ پوست رنگ‌پریده و سرد</p>
                <p>⏺️ کاهش سطح واکنش فرد به اتفاقات</p>
                <p>⏺️ تنفس آرام و ضعیف</p>
                <p>⏺️ خستگی، گیجی و رفتارهای غیرمعمول</p>
                <p>⏺️ ضربان قلب ضعیف</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/Hypothermia-symptoms.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p style="font-weight: bold;">روش مواجه با سرمازدگی:</p>
                <p>⏺️ او را به محلی گرم منتقل کنید</p>
                <p>⏺️ لباس‌های مرطوب یا خیس را در بیاورید</p>
                <p>⏺️ دور او پتو بپیچید</p>
                <p>⏺️ در صورتی که به هوش است، برای او نوشیدنی گرم آماده کنید</p>
                <p>⏺️ او را به طور مستقیم در معرض منابع گرمایی قرار ندهید</p>
                <p>⏺️ در صورتی که فرد علائم حیاتی ندارد و به هوش نیست، می‌توانید از احیای قلبی - ریوی استفاده کنید</p>
            </div>
            """, height=1700, scrolling=False)
            
        elif emergency_type == "سوختگی":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>سوختگی</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>سوختگی‌ها انواعی از آسیب‌های بافتی هستند که می‌توانند به دلایل متفاوتی مانند گرما، مواد شیمیایی، الکتریسیته و حتی بیش از اندازه در معرض نور خورشید بودن ایجاد شوند</p>
                
                <br>
                
                <p style="font-weight: bold;">شدت آسیب بر اساس عمق و اندازه سطح سوختگی اندازه‌گیری می‌شود و سه درجه متفاوت دارد:</p>
                <p>⏺️ سوختگی درجه یک (سطحی): تنها لایه رویی پوست دچار آسیب شده است</p>
                <p>⏺️ سوختگی درجه دو: دو لایه اولیه پوست درگیر می‌شوند</p>
                <p>⏺️ سوختگی درجه سه: سوختگی تا لایه چربی زیر پوست پیش رفته است</p>
                
                <br>
                
                <p style="font-weight: bold;">کمک‌های اولیه برای درمان سوختگی:</p>
                <p>⏺️ ابتدا به سرعت منبع آب جوش را خاموش کرده و فرد را از آن دور کنید</p>
                <p>⏺️ لباس‌ها و اکسسوری‌ها را در صورت امکان بردارید (اگر به پوست چسبیده از برداشتن خودداری کنید)</p>
                <p>⏺️ پوست را به مدت ۲۰ دقیقه زیر آب خنک بگیرید (از یخ استفاده نکنید)</p>
                <p>⏺️ محل سوختگی را با پارچه تمیز یا گاز استریل به آرامی خشک کنید و بپوشانید</p>
                <p>⏺️ از قرار دادن چسب زخم روی سوختگی خودداری کنید</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/dos-and-donts-of-burn-treatment.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p style="font-weight: bold;">پمادهای مفید برای سوختگی:</p>
                
                <table style="width:100%; border-collapse: collapse; margin-top: 10px; direction: rtl; text-align: center; font-family: 'Vazirmatn', sans-serif;">
                    <thead>
                        <tr style="background-color: #3b82f6; color: white;">
                            <th style="padding: 12px; border: 1px solid #ddd;">نام پماد</th>
                            <th style="padding: 12px; border: 1px solid #ddd;">مزایا</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr style="background-color: rgba(255,255,255,0.05);">
                            <td style="padding: 12px; border: 1px solid #ddd;">پماد آلفا</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">تمیزکننده زخم، ترمیم‌کننده زخم و سوختگی و تسکین‌دهنده درد و التهاب</td>
                        </tr>
                        <tr>
                            <td style="padding: 12px; border: 1px solid #ddd;">پماد ریکا</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">تسکین درد و سوزش ناشی از سوختگی، جلوگیری از ایجاد تاول‌های جدید و کاهش تورم</td>
                        </tr>
                        <tr style="background-color: rgba(255,255,255,0.05);">
                            <td style="padding: 12px; border: 1px solid #ddd;">پماد کالاندولا</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">کاهش التهاب، درد و تورم</td>
                        </tr>
                        <tr>
                            <td style="padding: 12px; border: 1px solid #ddd;">پماد ادیب درم</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">کاهش التهاب، تسریع روند بازسازی پوست و کنترل عفونت</td>
                        </tr>
                        <tr style="background-color: rgba(255,255,255,0.05);">
                            <td style="padding: 12px; border: 1px solid #ddd;">پماد ایران ناژو</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">تسکین سوختگی‌های خفیف و زخم‌های سطحی</td>
                        </tr>
                    </tbody>
                </table>
            </div>
            """, height=2000, scrolling=False)

        elif emergency_type == "فشار خون بالا":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>فشار خون بالا</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>برای درمان فشار خون بالا باید آن را بدون اینکه فرد دچار افت فشار، سرگیجه، ضعف یا عوارض دارویی شود، به محدوده‌ای امن و پایدار رساند</p>
                <p>درمان فشار خون بالا معمولاً شامل اصلاح سبک زندگی، مصرف دارو در صورت نیاز، پیگیری منظم عدد فشار خون و بررسی علت‌های زمینه‌ای است</p>
                
                <br>
                
                <p style="font-weight: bold;">اقدامات فوری برای کاهش فشار خون:</p>
                <p>⏺️ ۱۵ دقیقه دوش آب گرم بگیرید</p>
                <p>⏺️ تمرینات تنفسی انجام دهید</p>
                <p>⏺️ برای کاهش استرس اقداماتی مانند مدیتیشن انجام دهید</p>
                <p>⏺️ اگر پزشک داروی فشارخون تجویز کرده است، آن را مصرف کنید</p>
                
                <br>
                
                <p style="font-weight: bold;">روش‌های درمانی:</p>
                
                <table style="width:100%; border-collapse: collapse; margin-top: 10px; direction: rtl; text-align: center; font-family: 'Vazirmatn', sans-serif;">
                    <thead>
                        <tr style="background-color: #3b82f6; color: white;">
                            <th style="padding: 12px; border: 1px solid #ddd;">روش درمان</th>
                            <th style="padding: 12px; border: 1px solid #ddd;">کاربرد اصلی</th>
                            <th style="padding: 12px; border: 1px solid #ddd;">نکته مهم</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr style="background-color: rgba(255,255,255,0.05);">
                            <td style="padding: 12px; border: 1px solid #ddd;">مصرف داروهای فشار خون</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">کنترل فشار خون متوسط تا شدید یا پرخطر</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">نوع دارو باید بر اساس وضعیت فرد انتخاب شود</td>
                        </tr>
                        <tr>
                            <td style="padding: 12px; border: 1px solid #ddd;">کاهش نمک</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">کاهش فشار وارد بر رگ‌ها</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">غذاهای آماده معمولاً نمک پنهان زیادی دارند</td>
                        </tr>
                        <tr style="background-color: rgba(255,255,255,0.05);">
                            <td style="padding: 12px; border: 1px solid #ddd;">رژیم غذایی سالم</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">کاهش فشار خون و چربی خون</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">سبزیجات، میوه، غلات کامل و لبنیات کم‌چرب مفیدند</td>
                        </tr>
                        <tr>
                            <td style="padding: 12px; border: 1px solid #ddd;">کاهش وزن</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">کمک به پایین آمدن فشار خون</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">حتی کاهش وزن تدریجی هم اثر دارد</td>
                        </tr>
                        <tr style="background-color: rgba(255,255,255,0.05);">
                            <td style="padding: 12px; border: 1px solid #ddd;">ورزش</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">تقویت قلب و کمک به کنترل فشار خون</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">ورزش باید منظم و متناسب با وضعیت فرد باشد</td>
                        </tr>
                        <tr>
                            <td style="padding: 12px; border: 1px solid #ddd;">خواب کافی</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">کمک به تنظیم فشار خون شبانه</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">خر و پف شدید و وقفه تنفسی باید بررسی شود</td>
                        </tr>
                        <tr style="background-color: rgba(255,255,255,0.05);">
                            <td style="padding: 12px; border: 1px solid #ddd;">کنترل استرس</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">کاهش افزایش‌های موقت فشار خون</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">تنفس آرام، پیاده‌روی و مدیتیشن کمک می‌کند</td>
                        </tr>
                        <tr>
                            <td style="padding: 12px; border: 1px solid #ddd;">پرهیز از سیگار و الکل</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">کاهش خطر قلبی عروقی</td>
                            <td style="padding: 12px; border: 1px solid #ddd;">ترک سیگار یکی از مهم‌ترین اقدامات محافظتی است</td>
                        </tr>
                    </tbody>
                </table>
            </div>
            """, height=2100, scrolling=False)

        elif emergency_type == "خونریزی شدید":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>خونریزی شدید</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>در صورتی که در سطوح خارجی بدن زخمی ایجاد شود، شاهد خون‌ریزی خارجی خواهیم بود که در صورت شدید بودن می‌تواند زندگی فرد را به خطر بیندازد. گاهی نیز جراحات داخلی هستند و خون‌ریزی داخلی ایجاد می‌شود که خطرات بیشتری دارد.</p>
                
                <br>
                
                <p style="font-weight: bold;">روش‌های کنترل خون‌ریزی:</p>
                <p>⏺️ وارد کردن فشار به محل زخم</p>
                <p>⏺️ استفاده از بانداژ یا پارچه‌ای تمیز برای بستن محل زخم</p>
                <p>⏺️ استفاده از دستگاه رگ‌بند برای خون‌ریزی‌های شدید</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/first-aid-wound-on-skin.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p style="font-weight: bold;">اقدامات کلی کنترل خون‌ریزی خارجی:</p>
                <p>⏺️ اعمال فشار در محل زخم</p>
                <p>⏺️ بالا بردن محل زخم نسبت به باقی بدن در صورت امکان</p>
                <p>⏺️ استفاده از بانداژ یا زخم‌پوش تمیز</p>
                <p>⏺️ استفاده از رگ‌بند در صورت نیاز و توسط فرد آموزش‌دیده</p>
                <p>⏺️ آرام و به هوش نگه‌داشتن مصدوم</p>
                
                <br>
                
                <p style="font-weight: bold;">خون‌ریزی از بینی:</p>
                <p>⏺️ بنشیند، سپس کمی به جلو خم شود</p>
                <p>⏺️ با استفاده از انگشت‌های اشاره و شست پره‌های بینی را به سمت هم فشار دهد</p>
                <p>⏺️ اعمال فشار روی بینی را تا پنج دقیقه ادامه دهد</p>
                <p>⏺️ اگر خون‌ریزی بیش از بیست دقیقه طول کشید، فوراً کمک پزشکی بگیرید</p>
                
                <br>
                
                <p style="font-weight: bold;">خون‌ریزی داخلی:</p>
                <p>⏺️ خون‌ریزی داخلی قابل مشاهده: کبودی‌ها</p>
                <p>⏺️ خون‌ریزی داخلی غیرقابل مشاهده: درد در محل آسیب، التهاب شکم، تهوع، پوست رنگ‌پریده و سرد، نفس کم آوردن، تشنگی شدید، ناهوشیاری</p>
                
                <br>
                
                <p style="font-weight: bold;">علائم خون‌ریزی داخلی در ناحیه سر:</p>
                <p>⏺️ سردرد یا سرگیجه</p>
                <p>⏺️ از دست دادن حافظه</p>
                <p>⏺️ گیجی و تغییر سطح هوشیاری</p>
                <p>⏺️ وجود زخم روی سر و صورت</p>
                <p>⏺️ تهوع و استفراغ</p>
            </div>
            """, height=22000, scrolling=False)

        elif emergency_type == "قطع عضو":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>قطع عضو</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>یک عضو ممکن است به صورت کامل یا نیمه قطع شود. معمولاً پس از قطع عضو، خونریزی اتفاق می‌افتد و شدت آن در مصدومان متفاوت است</p>
                
                <br>
                
                <p>با دانستن روش‌های کنترل خونریزی خارجی و شرایط نگهداری از عضو قطع شده، فاصله بین مرگ و زندگی مشخص می‌شود</p>
                
                <br>
                
                <p style="font-weight: bold;">کمک‌های اولیه قطع عضو:</p>
                <p>⏺️ با اورژانس تماس بگیرید</p>
                <p>⏺️ دستان خود را تمیز و ضدعفونی کنید</p>
                <p>⏺️ کنترل خونریزی در اولویت است</p>
                <p>⏺️ با کمک فشار مستقیم، پانسمان و بانداژ، خونریزی را کنترل کنید</p>
                <p>⏺️ اگر خونریزی کنترل نشد و آموزش دیده‌اید، از تورنیکه (شریان‌بند) استفاده کنید</p>
                <p>⏺️ به مصدوم اجازه خوردن و آشامیدن ندهید</p>
                <p>⏺️ هر ماده غیر بهداشتی که زخم را آلوده می‌کند بردارید (اجسام نافذ را بیرون نکشید)</p>
                <p>⏺️ از شست‌وشوی عضو قطع شده خودداری کنید</p>
                
                <br>
                
                <p style="font-weight: bold;">انتقال صحیح عضو قطع شده:</p>
                <p>⏺️ عضو قطع شده را داخل گاز استریل یا پارچه تمیز بپیچید</p>
                <p>⏺️ آن را داخل یک کیسه پلاستیکی یا دستکش گذاشته، هوایش را خالی کرده و سر آن را گره بزنید</p>
                <p>⏺️ این مجموعه را داخل یک کیسه یا ظرف حاوی آب و یخ قرار داده و همراه مصدوم به مرکز درمانی منتقل کنید</p>
                <p>⏺️ در مناطق دورافتاده می‌توان از یخچال خودروهای سنگین استفاده کرد</p>
                
                <br>
                
                <p style="font-weight: bold;">هشدارهای مهم:</p>
                <p>⏺️ هرگز عضو قطع شده را بدون پوشش پلاستیکی داخل آب یا روی یخ قرار ندهید</p>
                <p>⏺️ هرگز عضو قطع شده را داخل ظرف یخ خالص نگذارید و از یخ خشک استفاده نکنید</p>
                <p>⏺️ در مورد اینکه عضو کوچک است یا قابل پیوند نیست قضاوت نکنید و کوچک‌ترین قطعه را هم طبق دستورالعمل نگهداری و منتقل کنید</p>
                <p>⏺️ عضو قطع شده را همراه مصدوم انتقال دهید</p>
            </div>
            """, height=2000, scrolling=False)
            
        elif emergency_type == "برق گرفتگی":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>برق گرفتگی</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>برق گرفتگی به تاثیر جریان الکتریسیته بر ارگان‌ها و بافت‌های بدن گفته می‌شود که بر اساس مسیر عبور جریان، آثار متفاوتی بر جای می‌گذارد. این حادثه ممکن است در منزل و محیط کار رخ دهد</p>
                <p>آگاهی از کمک‌های اولیه در برخورد با افراد دچار این حادثه، امکان نجات جان آنان را به میزان زیادی افزایش می‌دهد</p>
                
                <br>
                
                <p style="font-weight: bold;">اقدامات اولیه در مواجهه با برق گرفتگی:</p>
                <p>⏺️ جدا کردن فرد دچار برق گرفتگی از شبکه برق</p>
                <p>⏺️ قطع برق از طریق کلید اصلی مدار</p>
                <p>⏺️ جدا کردن سیم برقدار با استفاده از وسیله عایقی مناسب</p>
                <p>⏺️ گرفتن قسمتی از لباس خشک فرد و جدا کردن آن از هادی برقدار</p>
                <p>⏺️ بریدن هادی برقدار با ابزار برنده و عایقی مناسب</p>
                <p>⏺️ در صورت امکان اطلاع‌رسانی به مرکز مربوطه جهت قطع مدار</p>
                <p>⏺️ ایجاد اتصال کوتاه در مدار برای تحریک تجهیزات حفاظتی (آخرین روش)</p>
                <p>⏺️ انتقال فرد برق‌گرفته به محل امن</p>
                <p>⏺️ بررسی وجود خطرات دیگر در محل حادثه (گازگرفتگی، سقوط، آتش‌سوزی)</p>
                <p>⏺️ کنترل علائم حیاتی بدن مانند تنفس، نبض، درجه حرارت، هوشیاری و رنگ پوست</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://samparstebekar.com/wp-content/uploads/2022/12/%D8%A8%D8%B1%D9%82-1-min.jpg" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
            </div>
            """, height=2000, scrolling=False)
         
        elif emergency_type == "گاز گرفتگی":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>گاز گرفتگی</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>گاز مونوکسید کربن یکی از خطرناک‌ترین گازهای سمی است که به‌دلیل بی‌رنگ و بی‌بو بودن به آن لقب «قاتل خاموش» داده‌اند. این گاز معمولاً در اثر سوخت ناقص وسایل گرمایشی، بخاری، آب‌گرمکن، موتورخانه یا خودرو در محیط‌های بسته تولید می‌شود</p>
                
                <br>
                
                <p style="font-weight: bold;">علائم خفیف و اولیه:</p>
                <p>⏺️ سردرد و سنگینی سر</p>
                <p>⏺️ سرگیجه و خستگی غیرعادی</p>
                <p>⏺️ حالت تهوع یا استفراغ</p>
                <p>⏺️ تاری دید و اختلال در تمرکز</p>
                <p>⏺️ احساس خواب‌آلودگی و بی‌حالی</p>
                
                <br>
                
                <p style="font-weight: bold;">علائم متوسط:</p>
                <p>⏺️ درد قفسه سینه و تپش قلب</p>
                <p>⏺️ ضعف عضلانی و ناتوانی در ایستادن</p>
                <p>⏺️ گیجی شدید و عدم توانایی تصمیم‌گیری</p>
                <p>⏺️ تنگی نفس و احساس فشار در سینه</p>
                
                <br>
                
                <p style="font-weight: bold;">علائم شدید و خطرناک:</p>
                <p>⏺️ از دست دادن تعادل و زمین خوردن</p>
                <p>⏺️ تشنج</p>
                <p>⏺️ بیهوشی</p>
                <p>⏺️ تغییر رنگ پوست (گاهی قرمز گیلاسی)</p>
                <p>⏺️ مرگ ناگهانی در اثر غلظت بالا</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://www.zagrosgas.com/wp-content/uploads/2025/08/%D9%85%D8%B3%D9%88%D9%85%DB%8C%D8%AA-%DA%AF%D8%A7%D8%B2.avif" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p style="font-weight: bold;">اقدامات اولیه و اورژانسی:</p>
                <p>⏺️ فرد را سریعاً به هوای آزاد منتقل کنید</p>
                <p>⏺️ درها و پنجره‌ها را برای تهویه باز کنید</p>
                <p>⏺️ با اورژانس (۱۱۵) تماس بگیرید</p>
                <p>⏺️ در صورت ایست قلبی یا تنفسی، احیای قلبی ریوی را آغاز کنید</p>
                
                <br>
                
                <p style="font-weight: bold;">پیشگیری از گازگرفتگی:</p>
                <p>⏺️ نصب آشکارساز مونوکسید کربن در منزل و محل کار</p>
                <p>⏺️ سرویس منظم وسایل گرمایشی و دودکش‌ها</p>
                <p>⏺️ روشن نکردن خودرو در پارکینگ بسته</p>
                <p>⏺️ اطمینان از تهویه کافی در محیط‌های بسته</p>
                <p>⏺️ استفاده از بخاری و آب‌گرمکن استاندارد</p>
            </div>
            """, height=2700, scrolling=False)
         
        elif emergency_type == "خفگی با جسم خارجی":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>خفگی با جسم خارجی</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>منظور از رفع خفگی خارج کردن جسم خارجی از مسیرهای هوایی است، زیرا گیر کردن اجسام خارجی می‌تواند منجر به بسته شدن مسیرهای هوایی و نرسیدن اکسیژن به ریه‌ها شود</p>
                <p>انتخاب روش رفع خفگی به سن و میزان هوشیاری فرد بستگی دارد</p>
                
                <br>
                
                <p style="font-weight: bold;">علائم نیاز به کمک:</p>
                <p>⏺️ افراد به طور ناخودآگاه به سینه و گردن خود چنگ می‌زنند یا روی سینه خود می‌کوبند</p>
                <p>⏺️ توانایی صحبت، سرفه و نفس کشیدن ندارند</p>
                
                <br>
                
                <p style="font-weight: bold;">روش رفع خفگی (مانور هایملیش برای بزرگسالان و کودکان):</p>
                <p>⏺️ در صورتی که فرد بزرگسال است پشت او بایستید و اگر کودک است زانو بزنید</p>
                <p>⏺️ دستان خود را دور میان‌تنه او حلقه کنید</p>
                <p>⏺️ یکی از دست‌ها را مشت کنید و در فاصله بین ناف و زائده خنجری قرار دهید</p>
                <p>⏺️ با دست دیگر مشت خود را بگیرید</p>
                <p>⏺️ با بالا کشیدن بازوها به سمت عقب و بالا، فشار قوی به سمت بالا و داخل وارد کنید</p>
                <p>⏺️ این کار را شش تا ده بار به سرعت تکرار کنید تا جسم خارج شود</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/Heimlich-Maneuver.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p style="font-weight: bold;">برای افراد با اضافه وزن و زنان باردار:</p>
                <p>⏺️ پشت فرد بایستید و دستان خود را دور میان‌تنه او حلقه کنید</p>
                <p>⏺️ یکی از دست‌ها را مشت کرده و در نیمه پایینی استخوان جناغ قرار دهید</p>
                <p>⏺️ با دست دیگر مشت خود را بگیرید و فشار قوی به سمت داخل قفسه سینه وارد کنید</p>
                <p>⏺️ این کار را شش تا ده بار تکرار کنید</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/Choking-first-aid-for-pregnant-woman.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p style="font-weight: bold;">برای نوزادان:</p>
                <p>⏺️ پشت او ضربات وارد کنید یا به قفسه سینه فشار آورید</p>
                <p>⏺️ تا زمانی که مطمئن شوید جسم خارجی کاملاً خارج شده ادامه دهید</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/heimlich-maneuver-for-infants.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p>⏺️ پس از خروج جسم خارجی، تنفس و هوشیاری فرد را بررسی کنید و در صورت نیاز از امداد پزشکی کمک بگیرید</p>
            </div>
            """, height=3000, scrolling=False)
            
        elif emergency_type == "شکستگی ها":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>شکستگی‌ها</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>کمک‌های اولیه در مواجه با شکستگی استخوان یا کشیدگی رباط شامل تثبیت ناحیه آسیب‌دیده، کاهش تورم و پیشگیری از گسترش آسیب است</p>
                <p>این آسیب‌ها باید تحت درمان قرار بگیرند و کمک‌های اولیه تنها برای مدیریت شرایط تا زمان رسیدن نیروهای امدادی یا مراجعه به مراکز پزشکی هستند</p>
                
                <br>
                
                <p style="font-weight: bold;">کمک‌های اولیه:</p>
                <p>⏺️ فوراً با اورژانس تماس بگیرید</p>
                <p>⏺️ به بیمار اطمینان دهید که مراقب او هستید</p>
                <p>⏺️ وقتی مطمئن نیستید که آیا اندام مورد نظر شکسته است یا خیر، با آن مانند یک اندام شکسته رفتار کنید</p>
                <p>⏺️ اندام آسیب‌دیده را فقط در موارد ضروری حرکت دهید و از حرکت دادن بی‌مورد و مکرر آن اجتناب کنید</p>
                <p>⏺️ اولویت اول کنترل هوشیاری، تنفس، فشار خون و خونریزی بیمار است. اگر بیمار بیهوش است، نفس نمی‌کشد، نبض ضعیف شده یا خونریزی دارد، اول به این مشکلات رسیدگی کنید</p>
                <p>⏺️ اندام مشکوک به شکستگی باید بی‌حرکت شود (با بستن به تنه یا اندام مقابل یا با آتل‌گیری)</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://www.iranorthoped.com/wp-content/uploads/2013/03/2125.jpg" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p style="font-weight: bold;">درمان اولیه شکستگی:</p>
                <p>⏺️ مهم‌ترین مراقبت اولیه، بی‌حرکت کردن اندام شکسته شده است</p>
                <p>⏺️ بی‌حرکتی درد بیمار را کاهش می‌دهد</p>
                <p>⏺️ بی‌حرکتی مانع از بیشتر شدن آسیب اندام می‌گردد</p>
                <p>⏺️ این بی‌حرکتی را می‌توان با آتل گرفتن اندام شکسته شده یا بستن اندام فوقانی به تنه و اندام تحتانی به اندام مقابل انجام داد</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/First-aid-for-bone-store-fracture.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
            </div>
            """, height=3000, scrolling=False)
        
        elif emergency_type == "تشنج":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>تشنج</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>بیماری صرع به وضعیتی گفته می‌شود که در آن فرد در معرض تشنج‌های مکرر قرار می‌گیرد. در طول تشنج، مغز دچار فعالیت الکتریکی غیرطبیعی و بیش از حد می‌شود که می‌تواند باعث تغییر در هوشیاری و بروز رفتارها یا حرکت‌های غیرطبیعی شود.</p>
                
                <br>
                
                <p style="font-weight: bold;">اگر فردی در کنار ما تشنج کند، چه اقداماتی انجام دهیم؟</p>
                <p>⏺️ با حفظ آرامش و خونسردی در کنار او بمانیم</p>
                <p>⏺️ اگر فرد با صورت روی زمین است و چیزی در دهان دارد، او را به پهلو بخوابانیم</p>
                <p>⏺️ هر چیزی که می‌تواند به او آسیب بزند را از نزدیکش دور کنیم</p>
                <p>⏺️ فرد را جابه‌جا نکنیم مگر اینکه در خطر باشد (نزدیک خیابان یا اشیای داغ)</p>
                <p>⏺️ اگر روی زمین است، زیر سرش یک بالشتک یا جسم نرم قرار دهیم</p>
                <p>⏺️ لباس‌های تنگ اطراف گردن (یقه یا کراوات) را شل کنیم</p>
                <p>⏺️ بعد از تمام شدن تشنج، فرد را به پهلو بچرخانیم</p>
                <p>⏺️ تا زمان بهبودی کامل در کنار او بمانیم، آرام صحبت کنیم و اتفاق را توضیح دهیم</p>
                <p>⏺️ زمان شروع و پایان تشنج را یادداشت کنیم. اگر بیشتر از ۵ دقیقه طول کشید با فوریت‌های پزشکی تماس بگیریم</p>
                
                <br>
                
                <div style="text-align: center; margin: 15px 0;">
                    <img src="https://blog.faradars.org/wp-content/uploads/2025/02/first-aid-for-epileptic-seizures.png.webp" 
                         style="max-width: 100%; border-radius: 12px;">
                </div>
                
                <br>
                
                <p style="font-weight: bold;">چه کارهایی را انجام ندهیم؟</p>
                <p>⏺️ فرد را محکم نگیریم و مانع حرکتش نشویم</p>
                <p>⏺️ چیزی (از جمله انگشت) در دهان یا بین دندان‌های او قرار ندهیم</p>
                <p>⏺️ تنفس دهان‌به‌دهان انجام ندهیم</p>
                <p>⏺️ تا زمانی که هوشیاری کامل به‌دست نیاورده، آب یا غذا ندهیم</p>
                
                <br>
                
                <p style="font-weight: bold;">چه زمانی با فوریت‌های پزشکی تماس بگیریم؟</p>
                <p>⏺️ بعد از تشنج هوشیاری کامل به‌دست نیاورد یا چند تشنج پی‌درپی داشته باشد</p>
                <p>⏺️ در حین تشنج به‌شدت آسیب ببیند</p>
                <p>⏺️ بعد از تشنج در تنفس مشکل داشته باشد</p>
                <p>⏺️ در حالی‌که در آب است دچار تشنج شود</p>
                <p>⏺️ باردار یا مبتلا به دیابت باشد</p>
                
                <br>
                
                <p>نکته: افراد مبتلا به صرع همیشه نیاز به تماس با اورژانس ندارند. نکات مراقبتی متناسب با شرایط هر فرد معمولاً توسط پزشک به خانواده توضیح داده می‌شود.</p>
            </div>
            """, height=2100, scrolling=False)
            
        elif emergency_type == "سیل":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>سیل</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>سیل عبارت است از سرریز شدن آب رودخانه یا منبع مشابه که در اثر باران سنگین، ذوب سریع برف یا عوامل دیگر رخ می‌دهد. سیل یکی از شایع‌ترین حوادث طبیعی در ایران است.</p>
                
                <br>
                
                <p style="font-weight: bold;">انواع سیل:</p>
                <p>⏺️ سیل رودخانه‌ای</p>
                <p>⏺️ سیل دریایی</p>
                <p>⏺️ سیل شهری (ناشی از ضعف سیستم زهکشی)</p>
                <p>⏺️ سیل بارانی یا برکه‌ساز</p>
                
                <br>
                
                <p style="font-weight: bold;">اقدامات قبل از وقوع سیل:</p>
                <p>⏺️ از تاریخچه وقوع سیل در منطقه خود مطلع شوید</p>
                <p>⏺️ محدوده خطر را شناسایی و نقشه خطر رسم کنید</p>
                <p>⏺️ مسیرهای خروج و محل ملاقات خانواده را از قبل مشخص کنید</p>
                <p>⏺️ از ساخت‌وساز در حریم رودخانه بپرهیزید</p>
                <p>⏺️ در زمان بارش شدید از توقف در مسیر رودخانه خودداری کنید</p>
                <p>⏺️ مدارک مهم را در کیف ضدآب نگهداری کنید</p>
                <p>⏺️ کیف شرایط اضطراری (آب، غذا، کمک‌های اولیه، چراغ‌قوه و ...) آماده کنید</p>
                <p>⏺️ شماره‌های اضطراری را در تلفن ذخیره کنید</p>
                <p>⏺️ دامداران حیوانات را به محل مرتفع منتقل کنند</p>
                
                <br>
                
                <p style="font-weight: bold;">اقدامات هنگام وقوع سیل:</p>
                <p>⏺️ اخبار را از منابع رسمی دنبال کنید و در صورت دستور تخلیه، فوراً منطقه را ترک کنید</p>
                <p>⏺️ قبل از ترک خانه جریان آب، برق و گاز را قطع کنید</p>
                <p>⏺️ به مناطق مرتفع دور از رودخانه بروید</p>
                <p>⏺️ در آب سیلاب راه نروید (۱۵ سانتی‌متر آب جاری می‌تواند تعادل را به‌هم بزند)</p>
                <p>⏺️ در منطقه سیل‌زده رانندگی نکنید و اگر خودرو گیر کرد فوراً آن را ترک کنید</p>
                <p>⏺️ از روی پل‌های آب‌گرفته عبور نکنید</p>
                <p>⏺️ در جریان سیل شنا نکنید</p>
                
                <br>
                
                <p style="font-weight: bold;">اقدامات بعد از وقوع سیل:</p>
                <p>⏺️ به نزدیک‌ترین مرکز امدادرسانی مراجعه کنید</p>
                <p>⏺️ فقط بعد از اعلام رسمی رفع خطر به خانه برگردید</p>
                <p>⏺️ از تماس با آب سیل خودداری کنید (ممکن است آلوده یا برق‌دار باشد)</p>
                <p>⏺️ با احتیاط وارد ساختمان شوید و از استحکام آن مطمئن شوید</p>
                <p>⏺️ وسایل برقی را قبل از استفاده کاملاً خشک کنید</p>
                <p>⏺️ سیم‌های سقوط‌کرده برق را لمس نکنید</p>
                <p>⏺️ آب آشامیدنی را از منابع مطمئن تأمین کنید</p>
                <p>⏺️ دست‌ها را مرتب با صابون بشویید و بهداشت فردی را رعایت کنید</p>
                <p>⏺️ مواد غذایی و داروهایی که با آب آلوده تماس داشته‌اند را دور بریزید</p>
                <p>⏺️ مراقب مارها و حیوانات وحشی خارج‌شده از لانه باشید</p>
            </div>
            """, height=2300, scrolling=False)
            
        elif emergency_type == "زلزله":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>زلزله</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>بسیاری از نقاط کشور ما در معرض خطر زلزله است. بنابراین همه ما در صورتی که آمادگی کافی برای مواجهه صحیح با زلزله را نداشته باشیم؛ ممکن است از عواقب ناشی از آن، آسیب‌های شدیدی ببینیم. همه ما می‌توانیم با انجام اقدامات ساده، از سلامت خود و اطرافیانمان، به نحو مؤثری محافظت کنیم</p>
                <p>با دانش فعلی بشر زمان، مکان و بزرگای زلزله قابل پیش‌بینی نیست. بنابراین اسیر شایعات بی‌اساس در این زمینه نشوید</p>
                <p>حفظ آرامش و خونسردی، لازمه رویارویی با هر حادثه‌ای است. رفتارهای هیجانی و احساسی در زلزله، می‌تواند منجر به آسیب‌های جسمی و روانشناختی شود</p>
                
                <br>
                
                <p style="font-weight: bold;">قبل از وقوع زلزله:</p>
                <p>⏺️ هنگام خرید یا اجاره خانه، نقشه سازه را بررسی کنید و از یک مهندس ساختمان در مورد مقاومت آن مشورت بگیرید</p>
                <p>⏺️ عیوب سیم‌کشی، نشت گاز و ترکیدگی لوله‌ها را رفع کنید</p>
                <p>⏺️ آبگرمکن، یخچال، اجاق گاز و اشیای سنگین را با بست به دیوار و کف محکم کنید</p>
                <p>⏺️ اشیای سنگین و شکستنی را در قفسه‌های پایین قرار دهید</p>
                <p>⏺️ لوسترها را محکم کنید</p>
                <p>⏺️ در هر اتاق محل‌های امن (زیر میز محکم یا کنار ستون) را مشخص کنید</p>
                <p>⏺️ با اعضای خانواده مراحل پناهگیری را تمرین کنید</p>
                <p>⏺️ محل ملاقات خانواده بعد از زلزله را از قبل مشخص کنید</p>
                <p>⏺️ کیف شرایط اضطراری (کمک‌های اولیه، آب، غذای خشک، چراغ‌قوه، رادیو، مدارک و ...) آماده کنید</p>
                <p>⏺️ کمک‌های اولیه و مهارت‌های خودامدادی را بیاموزید</p>
                
                <br>
                
                <p style="font-weight: bold;">در زمان وقوع زلزله (داخل منزل):</p>
                <p>⏺️ بهترین اقدام پناهگیری است</p>
                <p>⏺️ روی زانو بنشینید و سر و گردن را با دست و بازو بپوشانید</p>
                <p>⏺️ در صورت امکان زیر میز یا نیمکت محکم پناه بگیرید</p>
                <p>⏺️ کنار دیوار داخلی قرار بگیرید و از شیشه، پنجره و اشیای قابل سقوط دوری کنید</p>
                <p>⏺️ تا اتمام لرزش‌ها در همان محل بمانید</p>
                <p>⏺️ از آسانسور استفاده نکنید</p>
                
                <br>
                
                <p style="font-weight: bold;">در فضای باز:</p>
                <p>⏺️ از ساختمان‌ها و تیرک‌های برق فاصله بگیرید</p>
                <p>⏺️ بنشینید، سر و گردن را بپوشانید و صبر کنید تا لرزه‌ها تمام شود</p>
                
                <br>
                
                <p style="font-weight: bold;">داخل خودرو:</p>
                <p>⏺️ در مکانی امن توقف کنید و داخل خودرو بمانید</p>
                <p>⏺️ از پل‌ها و جاده‌های آسیب‌دیده دوری کنید</p>
                
                <br>
                
                <p style="font-weight: bold;">بعد از وقوع زلزله:</p>
                <p>⏺️ اگر مسیر امن است، ساختمان را ترک کنید و به فضای باز بروید</p>
                <p>⏺️ آماده لرزش‌های بعدی باشید</p>
                <p>⏺️ قفسه‌ها را با احتیاط باز کنید</p>
                <p>⏺️ از مناطق آسیب‌دیده دوری کنید مگر برای کمک به امدادگران</p>
                <p>⏺️ اخبار را از منابع رسمی دنبال کنید</p>
                <p>⏺️ اگر مهارت دارید به مصدومان کمک کنید</p>
                <p>⏺️ شیر اصلی گاز و آب را ببندید</p>
                
                <br>
                
                <p style="font-weight: bold;">اگر زیر آوار محبوس شده‌اید:</p>
                <p>⏺️ کبریت روشن نکنید</p>
                <p>⏺️ جابه‌جا نشوید</p>
                <p>⏺️ دهان خود را با دستمال بپوشانید</p>
                <p>⏺️ با تلفن یا پیام کمک بخواهید</p>
                <p>⏺️ به لوله یا دیوار ضربه بزنید یا از سوت استفاده کنید</p>
                <p>⏺️ فقط در صورت ضرورت فریاد بزنید</p>
            </div>
            """, height=2500, scrolling=False)

        elif emergency_type == "چاقو خوردگی":
            st.markdown("<h2 style='text-align: center; color: #ff4d4d; font-weight: bold;'>چاقو خوردگی</h2>", unsafe_allow_html=True)
            
            components.html("""
            <link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
            
            <div style="
                background: rgba(255, 255, 255, 0.08);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 18px;
                padding: 25px;
                margin: 15px 0;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
                color: #e0e0e0;
                font-family: 'Vazirmatn', sans-serif !important;
                direction: rtl;
                text-align: right;
                font-size: 17px;
                line-height: 1.8;
            ">
                <p>ورود اشیای نافذ به بدن زمانی اتفاق می‌افتد که جسمی پوست را سوراخ کرده و وارد بافت بدن شود. این وضعیت یک زخم باز ایجاد می‌کند که دردناک است و ممکن است خون‌ریزی داشته باشد.</p>
                
                <br>
                
                <p>زخم سوراخ‌شده ممکن است به دلیل هر نوع ماده تیز مانند شیشه، قیچی، چاقو، سنجاق، ناخن، تکه‌های چوب و سنگ‌های تیز ایجاد شود. ممکن است جسم در زخم ثابت شده باشد یا از قسمت آسیب‌دیده عبور کرده باشد.</p>
                
                <br>
                
                <p style="font-weight: bold;">کمک‌های اولیه:</p>
                <p>⏺️ جسم را برندارید مگر اینکه خیلی کوچک باشد (مثلاً تراشه چوب ریز)</p>
                <p>⏺️ با وارد آوردن فشار به اطراف زخم، خون‌ریزی را متوقف کنید و مراقب باشید که جسم خارج نشود</p>
                <p>⏺️ فوراً با اورژانس تماس بگیرید و به دنبال مراقبت‌های پزشکی باشید</p>
                
                <br>
                
                <p>برای جلوگیری از آسیب بیشتر به ساختارهای عمیق زیر پوست، مهم است که تا حد امکان جسم را ثابت نگه دارید.</p>
                
                <br>
                
                <p>هرچند برداشتن جسم خارجی از زخم وسوسه‌انگیز است، اما این کار می‌تواند باعث خون‌ریزی بیشتر و آسیب به بافت شود و وضعیت مصدوم را بدتر کند. برداشتن اشیای نفوذکرده فقط باید توسط متخصص پزشکی انجام شود.</p>
                
                <br>
                
                <p style="font-weight: bold;">اگر جسم وارد شده مانند چاقو باشد:</p>
                <p>⏺️ هرگز آن را از بدن خارج نکنید، چون باعث تشدید زخم می‌شود</p>
                <p>⏺️ خارج کردن چاقو فقط باید در اتاق عمل انجام شود</p>
                <p>⏺️ با استفاده از پارچه و باند، اطراف جسم وارد شده را محکم کنید تا تکان نخورد و از بدن خارج نشود</p>
                <p>⏺️ با استفاده از بانداژ و فشار روی زخم، تا رسیدن اورژانس خون‌ریزی را کنترل کنید</p>
            </div>
            """, height=1100, scrolling=False)

    st.divider()
    st.markdown("<h3 style='text-align: center; color: white;'>شماره‌های اضطراری</h3>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #e0e0e0; font-size: 18px;'>در صورت نیاز فوری با شماره‌های زیر تماس بگیرید</p>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div style="
            background: rgba(126, 177, 240, 0.25);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.25);
            border-radius: 16px;
            padding: 20px;
            text-align: center;
            color: white;
            font-family: 'Vazirmatn', sans-serif;
            margin-bottom: 15px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        ">
            <b style="font-size: 28px;">۱۱۵</b><br>
            اورژانس
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style="
            background: rgba(126, 240, 221, 0.25);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.25);
            border-radius: 16px;
            padding: 20px;
            text-align: center;
            color: white;
            font-family: 'Vazirmatn', sans-serif;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        ">
            <b style="font-size: 28px;">۱۱۰</b><br>
            پلیس
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="
            background: rgba(233, 110, 110, 0.25);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.25);
            border-radius: 16px;
            padding: 20px;
            text-align: center;
            color: white;
            font-family: 'Vazirmatn', sans-serif;
            margin-bottom: 15px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        ">
            <b style="font-size: 28px;">۱۱۲</b><br>
            هلال احمر
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style="
            background: rgba(244, 242, 132, 0.25);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.25);
            border-radius: 16px;
            padding: 20px;
            text-align: center;
            color: white;
            font-family: 'Vazirmatn', sans-serif;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        ">
            <b style="font-size: 28px;">۱۲۵</b><br>
            آتش نشانی
        </div>
        """, unsafe_allow_html=True)
        
        
        
st.write(" ")    
st.write(" ")       
st.write("")
st.write("")
st.markdown("<hr style='border: none; height: 1px; background: rgba(255,255,255,0.15); margin: 30px 0 20px 0;'>", unsafe_allow_html=True)

components.html("""
<link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">

<div style="
    text-align: center;
    padding: 15px 0 20px 0;
    font-family: 'Vazirmatn', sans-serif !important;
">
    <p style="color: white; font-size: 22px; font-weight: 600; margin: 0 0 6px 0;">
        مدی گارد - پلتفرم هوشمند سلامت
    </p>
    
    <p style="color: #c4b5fd; font-size: 20px; margin: 0 0 18px 0;">
        ایران - تبریز
    </p>
    
    <div style="margin: 0 0 18px 0;">
        <a href="https://t.me/MBH_PS" target="_blank" style="text-decoration: none; margin: 0 15px; color: #29b6f6; font-size: 24px;">
            <i class="fab fa-telegram"></i>
        </a>
        <a href="https://github.com/Mobinhabibzadeh2009" target="_blank" style="text-decoration: none; margin: 0 15px; color: #ffffff; font-size: 24px;">
            <i class="fab fa-github"></i>
        </a>
        <a href="https://mail.google.com/mail/?view=cm&fs=1&to=mbhhabibzadeh@gmail.com" style="text-decoration: none; margin: 0 15px; color: #ea4335; font-size: 24px;">
            <i class="fas fa-envelope"></i>
        </a>
    </div>
    
    <p style="color: #9ca3af; font-size: 15px; margin: 0;">
        © MediGuard | Developed by Mobin Habibzadeh
    </p>
</div>
""", height=200, scrolling=False)