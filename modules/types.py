from pydantic import BaseModel

class ImageGenRequest(BaseModel):
    prompt: str