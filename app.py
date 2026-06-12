from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import re

# ===================== AUTH + DB =====================
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.orm import sessionmaker, declarative_base
from passlib.context import CryptContext
from jose import jwt
from datetime import datetime, timedelta

DATABASE_URL = "sqlite:///./users.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    email = Column(String, unique=True)
    username = Column(String)
    password = Column(String)

class Chat(Base):
    __tablename__ = "chats"
    id = Column(Integer, primary_key=True)
    username = Column(String)
    question = Column(String)
    answer = Column(String)
    timestamp = Column(String)

Base.metadata.create_all(bind=engine)

# ===================== AUTH =====================
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

SECRET_KEY = "secret123"
ALGORITHM = "HS256"

def hash_password(password):
    return pwd_context.hash(password[:72])

def verify_password(plain, hashed):
    return pwd_context.verify(plain, hashed)

def create_token(username):
    payload = {
        "sub": username,
        "exp": datetime.utcnow() + timedelta(hours=1)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(authorization: str = Header(None)):
    if not authorization:
        raise HTTPException(401, "Token missing")

    try:
        parts = authorization.split()

        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise HTTPException(401, "Invalid token format")

        token = parts[1]
        jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])

        return token

    except Exception as e:
        print("TOKEN ERROR:", e)
        raise HTTPException(401, "Invalid token")
# ===================== MODEL PATHS =====================
BASE_MODEL_PATH = "/Users/mac/covid-qa-backend/TinyLlama-1.1B-Chat"
FINETUNED_PATH = "/Users/mac/covid-qa-backend/MyFinetunedModel"
DEVICE = "cpu"


# ===================== FASTAPI APP =====================
app = FastAPI(
    title="COVID-19 QA Backend",
    description="Fine-tuned Transformer (LoRA) API - Clean & Domain Restricted",
    version="5.0"
)

origins = [
    "null",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5500",
    "http://localhost:5500",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===================== LOAD MODEL =====================
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, local_files_only=True)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    device_map="cpu",
    torch_dtype=torch.float32,
    local_files_only=True
)
# ===================== LOAD LoRA ADAPTER =====================
model = PeftModel.from_pretrained(
    base_model,
    FINETUNED_PATH,
    local_files_only=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model.eval()
print("✅ Fine-tuned COVID-QA model loaded successfully")

# ===================== SCHEMAS =====================
class QuestionRequest(BaseModel):
    question: str

class UserRequest(BaseModel):
    email: str
    username: str = None
    password: str
# ===================== GREETING =====================
GREETING_KEYWORDS = [
    "hi", "hello", "hey",
    "good morning",
    "good afternoon",
    "good evening"
]

def is_greeting(text: str)-> bool:
    text = text.lower().strip()
    return any(great in text for great in GREETING_KEYWORDS)

def greeting_response(text: str) -> str:

    text = text.lower()

    if "morning" in text:
        return "Good morning! ☀️ How can I help you with COVID-19 questions today?"

    if "afternoon" in text:
        return "Good afternoon! 😊 Ask me anything related to COVID-19."

    if "evening" in text:
        return "Good evening! 🌙 I'm here to help with COVID-19 questions."

    return "Hello! 👋 How can I assist you with COVID-19 information today?"


# ===================== COVID FILTER =====================
COVID_KEYWORDS = [
    "covid", "covid-19", "coronavirus", "sars-cov-2",
    "long covid", "pandemic", "quarantine", "isolation",
    "mask", "vaccination", "vaccine", "booster",
    "symptoms", "infection", "testing", "rt-pcr",
    "immunity", "variant", "omicron", "delta"
]
def is_covid_related(question: str) -> bool:
    question = question.lower()
    return any(keyword in question for keyword in COVID_KEYWORDS)

# ===================== CLEAN FUNCTION =====================
def clean_and_limit_answer(text: str) -> str:

    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(r'(?<=[.!?]) +', text)

    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

    limited = sentences[:3]

    result = " ".join(limited)

    if not result.endswith((".", "!", "?")):
        result += "."

    return result

# ===================== AUTH APIs =====================
@app.post("/register")
def register(user: UserRequest):
    db = SessionLocal()

    print("Incoming user:", user.email, user.password)  # 👈 ADD THIS

    existing = db.query(User).filter(User.email == user.email).first()
    if existing:
        raise HTTPException(400, "Email already exists")

    try:
        hashed = hash_password(user.password)
        print("Hashed password:", hashed)  # 👈 ADD THIS

        db.add(User(
            email=user.email,
            username=user.username,
            password=hashed
        ))

        db.commit()
        print("User saved successfully")  # 👈 ADD THIS

    except Exception as e:
        print("ERROR:", e)  # 👈 THIS WILL SHOW REAL ISSUE
        raise HTTPException(500, str(e))

    return {"message": "Registered"}
@app.post("/login")
def login(user: UserRequest):
    db = SessionLocal()

    db_user = db.query(User).filter(User.email==user.email).first()

    if not db_user or not verify_password(user.password, db_user.password):
        raise HTTPException(401,"Invalid credentials")

    return {
        "token":create_token(db_user.email),
        "username":db_user.username or db_user.email
    }
# ===================== ASK =====================
@app.post("/ask")
def ask(data: QuestionRequest, token=Depends(verify_token)):

    question = data.question.strip()

    # 1️⃣ Greeting detection
    if is_greeting(question):
        return {
            "question": question,
            "answer": greeting_response(question)
        }

    # 2️⃣ Restrict to COVID-only
    if not is_covid_related(question):
        return {
            "question": question,
            "answer": "This system answers only COVID-19 related questions."
        }
    prompt = (
        f"Answer the following COVID-19 question clearly in 3 short sentences.\n"
        f"Question: {question}\nAnswer:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=60,
            temperature=0.2,
            top_p=0.7,
            do_sample=False,
            repetition_penalty=1.4,
            no_repeat_ngram_size=3,
            eos_token_id=tokenizer.eos_token_id
        )

    full_output = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    answer = full_output.replace(prompt, "").strip()

    answer = clean_and_limit_answer(answer)

    
    # SAVE HISTORY
    payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    username = payload["sub"]

    db = SessionLocal()
    db.add(Chat(
        username=username,
        question=question,
        answer=answer,
        timestamp=str(datetime.now())
    ))
    db.commit()

    return {
        "question": question,
        "answer": answer
    }

# ===================== HISTORY =====================
@app.get("/history")
def history(token=Depends(verify_token)):
    payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    username = payload["sub"]

    db = SessionLocal()
    chats = db.query(Chat).filter(Chat.username==username).all()

    return chats

# ===================== CLEAR =====================
@app.delete("/clear")
def clear(token=Depends(verify_token)):
    payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    username = payload["sub"]

    db = SessionLocal()
    db.query(Chat).filter(Chat.username==username).delete()
    db.commit()

    return {"message":"Cleared"}
@app.get("/")
def health():
    return {
        "status": "Fine-tuned COVID-QA backend running",
        "domain_restriction": "Enabled",
        "greeting_support": "Enabled"
    }