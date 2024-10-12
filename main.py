from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Header
import whisper
import base64
import dotenv
import os
import random
import string
from pathlib import Path


app = FastAPI()

model = whisper.load_model("turbo", download_root='data/whisper')
dotenv.load_dotenv()

token = os.getenv('TOKEN')

Path("data/temp").mkdir(parents=True, exist_ok=True)

def gen_random_name() -> str:
    return ''.join(random.choice(string.ascii_uppercase + string.digits) for _ in range(6))

def verify_token(authorization: str = Header(None)):
    if authorization != f"Bearer {token}":
        raise HTTPException(status_code=401, detail="Unauthorized")

@app.post("/api/whisper")
def whisper(audio: UploadFile = File(...),
            authorization: str = Depends(verify_token)):
    path = f'data/temp/{gen_random_name()}.mp3'
    with open(path, 'wb') as f:
        contents = audio.file.read()
        f.write(contents)
    text = model.transcribe(path)['text']
    print(text)
    os.remove(path)
    return {'status': 'ok', 'text': text}

