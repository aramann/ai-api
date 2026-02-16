import warnings
import logging

# Suppress noisy deprecation warnings from torchaudio/pyannote
warnings.filterwarnings("ignore", message=".*torchaudio.*deprecated.*")
warnings.filterwarnings("ignore", message=".*MPEG_LAYER_III.*")
warnings.filterwarnings("ignore", message=".*TensorFloat-32.*")
warnings.filterwarnings("ignore", message=".*torchaudio.load_with_torchcodec.*")
warnings.filterwarnings("ignore", message=".*Bad things might happen.*")
warnings.filterwarnings("ignore", message=".*TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD.*")
warnings.filterwarnings("ignore", message=".*std\\(\\): degrees of freedom.*")
# Suppress pyannote/speechbrain noisy loggers
for _logger_name in [
    "pyannote.audio.core.model",
    "speechbrain.utils.torch_audio_backend",
    "pytorch_lightning.utilities.migration",
]:
    logging.getLogger(_logger_name).setLevel(logging.ERROR)

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Header, Form
from typing import List, Optional
import dotenv
import os
from pathlib import Path
import base64
import asyncio

from modules.ai.audio import WhisperX
from modules.helpers import Helpers
from modules.ai.image import DreamShaper
from modules.ai.image import SD35
import modules.types as custom_types


dotenv.load_dotenv()

app = FastAPI()
lock = asyncio.Lock()

helpers = Helpers()

hf_token = os.getenv('HF_TOKEN')
whisper_ai = WhisperX(hf_token=hf_token)
# dreamshaper_ai = DreamShaper(helpers)
# sd35_ai = SD35(helpers)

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
    language: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
    timestamp_granularities: Optional[List[str]] = Form(default=None, alias="timestamp_granularities[]"),
    authorization: str = Depends(verify_token)
):
    path = f'data/temp/{helpers.gen_random_name()}.mp3'
    with open(path, 'wb') as f:
        contents = await file.read()
        f.write(contents)

    try:
        if response_format == "verbose_json":
            result = await whisper_ai.transcribe_verbose(
                path,
                language=language,
                timestamp_granularities=timestamp_granularities
            )
            return result
        else:
            text = await whisper_ai.transcribe(path, language=language)
            return {'text': text}
    finally:
        os.remove(path)


@app.post("/api/whisper/advanced")
async def whisper_advanced(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(default=None),
    diarize: bool = Form(default=False),
    num_speakers: Optional[int] = Form(default=None),
    authorization: str = Depends(verify_token)
):
    path = f'data/temp/{helpers.gen_random_name()}.mp3'
    with open(path, 'wb') as f:
        contents = await audio.read()
        f.write(contents)

    try:
        result = await whisper_ai.transcribe_advanced(
            path,
            language=language,
            diarize=diarize,
            num_speakers=num_speakers
        )
        return result
    finally:
        os.remove(path)


# @app.post("/api/gen_image")
# async def generate_image(request: custom_types.ImageGenRequest, authorization: str = Depends(verify_token)):
#     async with lock:
#         path = await dreamshaper_ai.generate(request.prompt)
#
#         image_b64 = base64.b64encode(open(path, 'rb').read()).decode()
#
#         os.remove(path)
#         return {'status': 'ok', 'image': image_b64}
