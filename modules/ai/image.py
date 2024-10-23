import os
from diffusers import AutoPipelineForText2Image, LCMScheduler, DEISMultistepScheduler
from diffusers import BitsAndBytesConfig, SD3Transformer2DModel
from diffusers import StableDiffusion3Pipeline
from transformers import T5EncoderModel
import torch
from huggingface_hub import login
import dotenv

from modules.helpers import Helpers


class DreamShaper:
    def __init__(self, helpers: Helpers):
        self.helpers = helpers

        self.pipe = AutoPipelineForText2Image.from_pretrained(
            'lykon/dreamshaper-8',
            torch_dtype=torch.float16,
            variant='fp16',
            safety_checker=None,
        )
        self.pipe.scheduler = DEISMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to("cuda")


    async def generate(self, prompt):
        negative_prompt = "BadDream"
        generator = torch.manual_seed(torch.seed())

        image = self.pipe(prompt, negative_prompt=negative_prompt, num_inference_steps=30, guidance_scale=8, generator=generator).images[0]

        name = f'data/temp/{self.helpers.gen_random_name()}.png'
        image.save(name)

        return name


class SD35:
    def __init__(self, helpers: Helpers):
        dotenv.load_dotenv()
        huggingface_token = os.getenv("HUGGINGFACE_KEY")
        login(token=huggingface_token)

        self.helpers = helpers

        model_id = "stabilityai/stable-diffusion-3.5-large-turbo"

        nf4_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        model_nf4 = SD3Transformer2DModel.from_pretrained(
            model_id,
            subfolder="transformer",
            quantization_config=nf4_config,
            torch_dtype=torch.bfloat16
        )

        t5_nf4 = T5EncoderModel.from_pretrained("diffusers/t5-nf4", torch_dtype=torch.bfloat16)

        self.pipeline = StableDiffusion3Pipeline.from_pretrained(
            model_id,
            transformer=model_nf4,
            text_encoder_3=t5_nf4,
            torch_dtype=torch.bfloat16
        )
        self.pipeline.enable_model_cpu_offload()

    async def generate(self, prompt):
        image = self.pipeline(
            prompt=prompt,
            num_inference_steps=4,
            guidance_scale=0.0,
            max_sequence_length=512,
        ).images[0]

        name = f'data/temp/{self.helpers.gen_random_name()}.png'
        image.save(name)

        return name