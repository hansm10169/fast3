import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
from collections import deque, Counter

# 1. 화면 설정 (다크 모드, 아이콘 설정)
st.set_page_config(page_title="AI 수면 분석기", page_icon="🌙", layout="centered")

# CSS 스타일 (글자 크기, 색상 등 예쁘게 꾸미기)
st.markdown("""
    <style>
    .stApp { background-color: #0e1117; color: white; }
    .big-icon { font-size: 80px; text-align: center; margin-bottom: 10px; }
    .status-text { font-size: 30px; font-weight: bold; text-align: center; }
    .sub-info { font-size: 14px; color: gray; text-align: center; margin-bottom: 20px; }
    </style>
""", unsafe_allow_html=True)

# 2. AI 모델 불러오기
@st.cache_resource
def load_ai_model():
    try:
        # 같은 폴더에 있는 모델 파일을 읽어옵니다.
        return joblib.load('real_ai_model.pkl')
    except:
        return None

model = load_ai_model()

# 3. 상태 저장소 초기화
# (이게 있어야 새로고침 되어도 그래프가 안 사라집니다)
if 'buffer' not in st.session_state:
    st.session_state.buffer = deque(maxlen=10) # 10초 버퍼 (안티 플리커링용)
if 'chart_data' not in st.session_state:
    st.session_state.chart_data = pd.DataFrame(columns=['움직임', '소음'])

st.title("🌙 AI Sleep Monitor")

if model is None:
    st.error("⚠️ 'real_ai_model.pkl' 파일이 없어요! train.py를 먼저 실행해주세요.")
    st.stop()

# 4. 메인 화면 (1초마다 갱신되는 부분)
@st.fragment(run_every=1)
def main_loop():
    # --- [A] 센서 데이터 입력 (테스트용 슬라이더 + 랜덤 미세 떨림) ---
    # 실제 폰 센서는 HTTPS 배포 전에는 연동이 어려워서, 
    # 우선 슬라이더로 AI가 잘 작동하는지 테스트합니다.
    
    # 가속도 (0 ~ 0.5)
    import random
    noise_jitter = random.uniform(-5, 5) # 자연스러운 떨림 추가
    
    # (나중에 이 부분을 실제 폰 센서 값으로 교체하면 됩니다)
    col1, col2 = st.columns(2)
    with col1:
        acc_input = st.slider("움직임 강도 (Acc)", 0.0, 0.5, 0.01)
    with col2:
        vol_input = st.slider("주변 소음 (dB)", 30.0, 90.0, 40.0)
    
    # 값에 약간의 랜덤성을 줘서 그래프가 살아있는 것처럼 만듦
    real_acc = max(0, acc_input + random.uniform(-0.01, 0.01))
    real_vol = max(30, vol_input + noise_jitter)
    
    # 데이터 변환 (학습된 모델이 이해하는 숫자로 바꿈)
    # 소음(dB) -> MFCC(에너지)로 대략 변환
    input_mfcc = (real_vol - 50) / 2.5 

    # --- [B] AI의 판단 (3단계) ---
    # 0:Wake, 1:Rest, 2:Sleep
    pred = model.predict([[real_acc, input_mfcc]])[0]

    # --- [C] 4단계 확장 로직 (규칙 기반) ---
    final_state = "알 수 없음"
    if pred == 0:
        final_state = "Wake (기상)"
    elif pred == 1:
        final_state = "Rest (휴식)"
    elif pred == 2:
        # AI는 잔다고 했지만, 움직임을 한 번 더 체크해서 쪼갭니다.
        if real_acc > 0.02: 
            final_state = "Light Sleep (얕은 잠)"
        else:
            final_state = "Deep Sleep (깊은 잠)"

    # --- [D] 안티 플리커링 (진정 효과) ---
    # 최근 10번의 판단 중 가장 많이 나온 걸 진짜 상태로 인정
    st.session_state.buffer.append(final_state)
    stable_state = Counter(st.session_state.buffer).most_common(1)[0][0]

    # --- [E] 화면 표시 ---
    icon_map = {
        "Wake (기상)": "👀", 
        "Rest (휴식)": "🛌", 
        "Light Sleep (얕은 잠)": "🧠", 
        "Deep Sleep (깊은 잠)": "😴"
    }
    color_map = {
        "Wake (기상)": "#ff4b4b",       # 빨강
        "Rest (휴식)": "#ffa500",       # 주황
        "Light Sleep (얕은 잠)": "#bf00ff", # 보라
        "Deep Sleep (깊은 잠)": "#00c853"   # 초록
    }
    
    # 1. 상태 아이콘 & 텍스트
    st.markdown(f'<div class="big-icon">{icon_map.get(stable_state, "❓")}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="status-text" style="color:{color_map.get(stable_state, "white")}">{stable_state}</div>', 
        unsafe_allow_html=True
    )
    st.markdown(f'<div class="sub-info">입력 감도: 움직임 {real_acc:.3f} | 소음 {real_vol:.1f} dB</div>', unsafe_allow_html=True)

    # 2. 실시간 그래프
    new_data = pd.DataFrame({'움직임': [real_acc*100], '소음': [real_vol]})
    st.session_state.chart_data = pd.concat([st.session_state.chart_data, new_data], ignore_index=True).tail(60)
    
    st.line_chart(st.session_state.chart_data, height=200, color=["#00ff00", "#ffff00"])

# 실행
main_loop()