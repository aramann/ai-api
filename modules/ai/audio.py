import whisper

class Whisper:
    def __init__(self):
        self.model = whisper.load_model("turbo", download_root='data/whisper')

    async def transcribe(self, file_path: str):
        text = self.model.transcribe(file_path)['text']

        return text