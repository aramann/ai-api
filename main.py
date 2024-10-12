from fastapi import FastAPI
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
def whisper(audio: str, auth: str):
    if auth != token:
        return {'status': 'fail'}
    audio = base64.b64decode(audio)
    path = f'data/{gen_random_name()}.mp3'
    with open(path, 'wb') as file:
        file.write(audio)
    text = model.transcribe(path)['text']
    print(text)
    os.remove(path)
    return {'status': 'ok', 'text': text}

