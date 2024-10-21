from diffusers import AutoPipelineForText2Image, LCMScheduler
import torch

from modules.helpers import Helpers


class ImageAI:
    def __init__(self, helpers: Helpers):
        self.helpers = helpers

        self.pipe = AutoPipelineForText2Image.from_pretrained('lykon/dreamshaper-8-lcm', torch_dtype=torch.float16,
                                                         safety_checker=None, cache_dir='data/image_model')
        self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to("cuda")


    def generate(self, prompt):
        generator = torch.manual_seed(torch.seed())
        image = self.pipe(prompt, num_inference_steps=15, guidance_scale=2, generator=generator, height=1024, width=1024).images[0]

        name = f'data/temp/{self.helpers.gen_random_name()}.png'
        image.save(name)

        return name