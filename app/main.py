from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
import traceback

# transformers, torch 임포트
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

from fastapi.middleware.cors import CORSMiddleware

# logging 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 개발 중엔 *로 두고 나중에 제한 가능
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 입력 모델
class TextInput(BaseModel):
    text: str

# 감정 레이블
emotion_labels = ['angry', 'anxious', 'embarrassed', 'happy', 'heartache', 'sad']

# 🔄 모델 로딩
@app.on_event("startup")
async def load_model():
    global model, tokenizer
    try:
        logger.info("🔄 KoELECTRA 모델 로딩 중...")
        model_name = "Jinuuuu/KoELECTRA_fine_tunning_emotion"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        logger.info("✅ KoELECTRA 모델 로딩 완료")
    except Exception as e:
        logger.error("🚨 모델 로딩 실패:")
        logger.error(traceback.format_exc())
        raise e

# 감정 분석 함수
def analyze_emotion(text):
    try:
        # 토크나이즈 및 입력 tensor 변환
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )
        # 예측
        with torch.no_grad():
            outputs = model(**inputs)
        # 확률값 구하기
        probs = torch.softmax(outputs.logits, dim=1)
        emotion_probs = {}
        for i, label in enumerate(emotion_labels):
            emotion_probs[label] = float(probs[0][i])
        return emotion_probs
    except Exception as e:
        # 함수 내 오류 로깅 (필요시)
        logger.error("🚨 analyze_emotion 함수 오류:")
        logger.error(traceback.format_exc())
        raise e

# 🧪 ping 테스트
@app.get("/ping")
async def ping():
    return {"message": "pong"}

# 🔍 감정 예측 API
@app.post("/predict")
async def predict(input: TextInput):
    try:
        logger.info(f"📩 입력 받은 텍스트: {input.text}")
        result = analyze_emotion(input.text)
        logger.info(f"📤 예측 결과: {result}")
        return {"emotion": result}
    except Exception as e:
        logger.error("🚨 예측 중 에러 발생:")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail="예측 중 서버 내부 오류가 발생했습니다.")

