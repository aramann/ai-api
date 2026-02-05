import whisperx
import torch
import logging

logger = logging.getLogger(__name__)


class WhisperX:
    def __init__(self, hf_token: str = None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute_type = "int8" if self.device == "cuda" else "float32"

        logger.info(f"Loading WhisperX model: large-v3, device={self.device}, compute_type={self.compute_type}")

        self.model = whisperx.load_model(
            "large-v3",
            device=self.device,
            compute_type=self.compute_type,
            download_root="data/models"
        )

        logger.info("WhisperX model loaded successfully")

        self.hf_token = hf_token
        self.align_models = {}
        self.diarize_model = None

    def _get_align_model(self, language: str):
        """Получить или загрузить модель выравнивания для языка"""
        if language not in self.align_models:
            model, metadata = whisperx.load_align_model(
                language_code=language,
                device=self.device
            )
            self.align_models[language] = (model, metadata)
        return self.align_models[language]

    def _get_diarize_model(self):
        """Lazy load модели диаризации"""
        if self.diarize_model is None:
            if not self.hf_token:
                raise ValueError("HF_TOKEN required for speaker diarization")
            self.diarize_model = whisperx.DiarizationPipeline(
                use_auth_token=self.hf_token,
                device=self.device
            )
        return self.diarize_model

    async def transcribe(self, file_path: str, language: str = None) -> str:
        """Базовая транскрипция - только текст"""
        audio = whisperx.load_audio(file_path)
        result = self.model.transcribe(audio, batch_size=16, language=language)

        text = " ".join([seg["text"].strip() for seg in result["segments"]])
        return text

    async def transcribe_verbose(
        self,
        file_path: str,
        language: str = None,
        timestamp_granularities: list = None
    ) -> dict:
        """OpenAI-compatible verbose_json формат"""
        audio = whisperx.load_audio(file_path)
        result = self.model.transcribe(audio, batch_size=16, language=language)

        detected_language = result.get("language", language)

        segments = []
        words = []

        need_words = timestamp_granularities and "word" in timestamp_granularities

        if need_words and detected_language:
            try:
                align_model, metadata = self._get_align_model(detected_language)
                result = whisperx.align(
                    result["segments"],
                    align_model,
                    metadata,
                    audio,
                    self.device,
                    return_char_alignments=False
                )
            except Exception:
                need_words = False

        for seg in result.get("segments", []):
            segment_data = {
                "id": len(segments),
                "start": seg.get("start", 0),
                "end": seg.get("end", 0),
                "text": seg.get("text", "").strip()
            }
            segments.append(segment_data)

            if need_words and "words" in seg:
                for w in seg["words"]:
                    if "word" in w:
                        words.append({
                            "word": w["word"],
                            "start": w.get("start", 0),
                            "end": w.get("end", 0)
                        })

        duration = segments[-1]["end"] if segments else 0

        response = {
            "task": "transcribe",
            "language": detected_language,
            "duration": duration,
            "text": " ".join([s["text"] for s in segments]),
            "segments": segments
        }

        if need_words:
            response["words"] = words

        return response

    async def transcribe_advanced(
        self,
        file_path: str,
        language: str = None,
        diarize: bool = False,
        num_speakers: int = None
    ) -> dict:
        """Полная транскрипция с alignment и диаризацией"""
        audio = whisperx.load_audio(file_path)
        result = self.model.transcribe(audio, batch_size=16, language=language)

        detected_language = result.get("language", language)

        if detected_language:
            try:
                align_model, metadata = self._get_align_model(detected_language)
                result = whisperx.align(
                    result["segments"],
                    align_model,
                    metadata,
                    audio,
                    self.device,
                    return_char_alignments=False
                )
            except Exception:
                pass

        if diarize:
            diarize_model = self._get_diarize_model()
            diarize_segments = diarize_model(
                audio,
                min_speakers=num_speakers,
                max_speakers=num_speakers
            )
            result = whisperx.assign_word_speakers(diarize_segments, result)

        segments = []
        for seg in result.get("segments", []):
            segment_data = {
                "start": seg.get("start", 0),
                "end": seg.get("end", 0),
                "text": seg.get("text", "").strip()
            }

            if diarize and "speaker" in seg:
                segment_data["speaker"] = seg["speaker"]

            if "words" in seg:
                segment_data["words"] = [
                    {
                        "word": w.get("word", ""),
                        "start": w.get("start", 0),
                        "end": w.get("end", 0)
                    }
                    for w in seg["words"]
                    if "word" in w
                ]

            segments.append(segment_data)

        duration = segments[-1]["end"] if segments else 0

        return {
            "status": "ok",
            "language": detected_language,
            "duration": duration,
            "segments": segments
        }
