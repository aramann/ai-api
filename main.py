from fastapi import FastAPI, UploadFile, File
import whisper
import base64
import dotenv
import os
import random
import string


app = FastAPI()

model = whisper.load_model("turbo", download_root='data/whisper')
dotenv.load_dotenv()

token = os.getenv('TOKEN')

def gen_random_name() -> str:
    return ''.join(random.choice(string.ascii_uppercase + string.digits) for _ in range(6))

@app.post("/api/whisper")
def whisper(audio: UploadFile, auth: str):
    if auth != token:
        return {'status': 'fail'}
    path = f'data/temp/{gen_random_name()}.mp3'
    with open(path, 'wb') as f:
        contents = audio.read()
        f.write(contents)
    text = model.transcribe(path)['text']
    print(text)
    os.remove(path)
    return {'status': 'ok', 'text': text}

