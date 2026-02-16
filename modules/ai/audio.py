import whisperx
import torch
import gc
import os
import logging
from collections import Counter

logger = logging.getLogger(__name__)


def _free_vram():
    """Освободить VRAM между этапами"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class WhisperX:
    def __init__(self, hf_token: str = None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute_type = "int8" if self.device == "cuda" else "float32"
        self.model = None
        self.hf_token = hf_token
        self.align_models = {}
        self.diarize_model = None
        self.diarize_device = None

    def _get_model(self):
        """Lazy load whisper модели"""
        if self.model is None:
            logger.info(f"Loading WhisperX model: large-v3, device={self.device}, compute_type={self.compute_type}")
            self.model = whisperx.load_model(
                "large-v3",
                device=self.device,
                compute_type=self.compute_type,
                download_root="data/models"
            )
            logger.info("WhisperX model loaded successfully")
        return self.model

    def _unload_model(self):
        """Выгрузить whisper и align модели для освобождения VRAM"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.align_models:
            self.align_models.clear()
        _free_vram()
        logger.info("Whisper/align models unloaded, VRAM freed")

    def _get_align_model(self, language: str):
        """Получить или загрузить модель выравнивания для языка"""
        if language not in self.align_models:
            model, metadata = whisperx.load_align_model(
                language_code=language,
                device=self.device
            )
            self.align_models[language] = (model, metadata)
        return self.align_models[language]

    def _get_diarize_model(self, prefer_cpu: bool = False):
        """Lazy load модели диаризации с возможностью CPU fallback"""
        target_device = "cpu" if prefer_cpu else self.device

        # Если модель уже загружена на нужном устройстве
        if self.diarize_model is not None and self.diarize_device == target_device:
            return self.diarize_model

        if not self.hf_token:
            raise ValueError("HF_TOKEN required for speaker diarization")

        from pyannote.audio import Pipeline

        # Если переключаемся на другое устройство — выгрузить старую
        if self.diarize_model is not None:
            del self.diarize_model
            self.diarize_model = None
            _free_vram()

        if target_device == "cpu":
            num_threads = os.cpu_count() or 4
            torch.set_num_threads(num_threads)
            logger.info(f"Loading diarization model on CPU with {num_threads} threads")
        else:
            logger.info(f"Loading diarization model on {target_device}")
        self.diarize_model = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=self.hf_token
        ).to(torch.device(target_device))
        self.diarize_device = target_device
        return self.diarize_model

    def _detect_language(self, audio) -> str | None:
        """Определить язык по нескольким фрагментам длинного аудио (голосование)"""
        sample_rate = 16000
        chunk_samples = 30 * sample_rate
        total = len(audio)

        if total <= chunk_samples * 2:
            return None  # короткое аудио — пусть whisper определяет штатно

        offsets = [0, total // 2, max(0, total - chunk_samples)]
        votes = Counter()

        model = self._get_model()
        for offset in offsets:
            chunk = audio[offset:offset + chunk_samples]
            result = model.transcribe(chunk, batch_size=1)
            lang = result.get("language")
            if lang:
                votes[lang] += 1

        if votes:
            lang = votes.most_common(1)[0][0]
            logger.info(f"Language detected from {len(offsets)} chunks: {dict(votes)} -> {lang}")
            return lang
        return None

    def _adaptive_batch_size(self) -> int:
        """Подобрать batch_size по свободной VRAM"""
        if not torch.cuda.is_available():
            return 4
        free_mb = torch.cuda.mem_get_info()[0] / 1024 / 1024
        if free_mb > 4000:
            return 16
        elif free_mb > 2000:
            return 8
        return 4

    def _transcribe_with_retry(self, audio, language: str = None) -> dict:
        """Транскрипция с OOM retry — уменьшает batch_size при нехватке VRAM"""
        batch_size = self._adaptive_batch_size()
        while batch_size >= 1:
            try:
                _free_vram()
                return self._get_model().transcribe(audio, batch_size=batch_size, language=language)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower():
                    raise
                prev = batch_size
                batch_size = max(1, batch_size // 2) if batch_size > 1 else 0
                if batch_size == 0:
                    raise
                logger.warning(f"CUDA OOM during transcription (batch_size={prev}), retrying with batch_size={batch_size}")
                _free_vram()
        raise RuntimeError("Transcription failed: CUDA OOM even with batch_size=1")

    async def transcribe(self, file_path: str, language: str = None) -> str:
        """Базовая транскрипция - только текст"""
        audio = whisperx.load_audio(file_path)
        if language is None:
            language = self._detect_language(audio)
        result = self._transcribe_with_retry(audio, language=language)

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
        if language is None:
            language = self._detect_language(audio)
        result = self._transcribe_with_retry(audio, language=language)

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

    def _run_diarization(self, audio, num_speakers: int = None, prefer_cpu: bool = False) -> list:
        """Запустить диаризацию с OOM fallback на CPU.
        audio: numpy array от whisperx.load_audio (mono float32, 16kHz)
        """
        waveform = torch.from_numpy(audio).unsqueeze(0)  # (1, samples)
        audio_input = {"waveform": waveform, "sample_rate": 16000}

        try:
            diarize_pipeline = self._get_diarize_model(prefer_cpu=prefer_cpu)
            diarize_result = diarize_pipeline(
                audio_input,
                min_speakers=num_speakers,
                max_speakers=num_speakers
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if prefer_cpu or "out of memory" not in str(e).lower():
                raise
            logger.warning(f"CUDA OOM during diarization, falling back to CPU")
            _free_vram()
            diarize_pipeline = self._get_diarize_model(prefer_cpu=True)
            diarize_result = diarize_pipeline(
                audio_input,
                min_speakers=num_speakers,
                max_speakers=num_speakers
            )

        diarize_segments = []
        for turn, speaker in diarize_result.exclusive_speaker_diarization:
            diarize_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })
        return diarize_segments

    async def transcribe_advanced(
        self,
        file_path: str,
        language: str = None,
        diarize: bool = False,
        num_speakers: int = None
    ) -> dict:
        """Полная транскрипция с alignment и диаризацией"""
        audio = whisperx.load_audio(file_path)
        if language is None:
            language = self._detect_language(audio)
        result = self._transcribe_with_retry(audio, language=language)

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
            self._unload_model()  # выгрузить whisper/align — освободить VRAM для диаризации
            diarize_segments = self._run_diarization(audio, num_speakers)
            # Assign speakers to whisper segments
            for seg in result.get("segments", []):
                seg_mid = (seg["start"] + seg["end"]) / 2
                best_speaker = None
                for ds in diarize_segments:
                    if ds["start"] <= seg_mid <= ds["end"]:
                        best_speaker = ds["speaker"]
                        break
                if best_speaker:
                    seg["speaker"] = best_speaker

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
