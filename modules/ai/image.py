from diffusers import AutoPipelineForText2Image, LCMScheduler, DEISMultistepScheduler
import torch

from modules.helpers import Helpers


class ImageAI:
    def __init__(self, helpers: Helpers):
        self.helpers = helpers

        self.pipe = AutoPipelineForText2Image.from_pretrained(
            'lykon/dreamshaper-8',
            torch_dtype=torch.float16,
            variant='fp16',
            safety_checker=None,
            cache_dir='data/image_model'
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