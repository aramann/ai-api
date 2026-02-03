from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Header, Form
import dotenv
import os
from pathlib import Path
import base64
import asyncio

from modules.ai.audio import Whisper
from modules.helpers import Helpers
from modules.ai.image import DreamShaper
from modules.ai.image import SD35
import modules.types as custom_types


app = FastAPI()
lock = asyncio.Lock()

helpers = Helpers()

whisper_ai = Whisper()
dreamshaper_ai = DreamShaper(helpers)
# sd35_ai = SD35(helpers)



dotenv.load_dotenv()

token = os.getenv('TOKEN')

Path("data/temp").mkdir(parents=True, exist_ok=True)
Path("data/models").mkdir(parents=True, exist_ok=True)


def verify_token(authorization: str = Header(None)):
    if authorization != f"Bearer {token}":
        raise HTTPException(status_code=401, detail="Unauthorized")

@app.post("/api/whisper")
async def whisper(audio: UploadFile = File(...),
            authorization: str = Depends(verify_token)):
    path = f'data/temp/{helpers.gen_random_name()}.mp3'
    with open(path, 'wb') as f:
        contents = audio.file.read()
        f.write(contents)
    text = await whisper_ai.transcribe(path)
    os.remove(path)
    return {'status': 'ok', 'text': text}


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(default="whisper-1"),
    language: str = Form(default=None),
    authorization: str = Depends(verify_token)
):
    path = f'data/temp/{helpers.gen_random_name()}.mp3'
    with open(path, 'wb') as f:
        contents = await file.read()
        f.write(contents)

    text = await whisper_ai.transcribe(path)
    os.remove(path)

    return {'text': text}


@app.post("/api/gen_image")
async def generate_image(request: custom_types.ImageGenRequest, authorization: str = Depends(verify_token)):
    async with lock:
        path = await dreamshaper_ai.generate(request.prompt)

        image_b64 = base64.b64encode(open(path, 'rb').read()).decode()

        os.remove(path)
        return {'status': 'ok', 'image': image_b64}
