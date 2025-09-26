from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler
import torch
from PIL import Image
from google.colab import files
import io

# === 1. Load base and LoRA models ===
base_model = "runwayml/stable-diffusion-v1-5"
lora_model = "nerijs/pastel-mix-stylized-anime"  # Ghibli-style compatible LoRA

# === 2. Load pipeline ===
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    base_model,
    torch_dtype=torch.float16,
    safety_checker=None,
    variant="fp16"
)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

# === 3. Load LoRA weights ===
pipe.load_lora_weights(lora_model)

# === 4. Upload image via Colab ===
uploaded = files.upload()
input_image = Image.open(io.BytesIO(next(iter(uploaded.values())))).convert("RGB")
input_image = input_image.refrom diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler
import torch
from PIL import Image
import os

# === 1. Load base and LoRA models ===
base_model = "runwayml/stable-diffusion-v1-5"
lora_model = "nerijs/pastel-mix-stylized-anime"  # Ghibli-style compatible LoRA

# === 2. Load pipeline ===
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    base_model,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    safety_checker=None,
    variant="fp16" if torch.cuda.is_available() else None
)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

# === 3. Load LoRA weights ===
pipe.load_lora_weights(lora_model)

# === 4. Load image from local path ===
input_path = "your_input_image.png"  # Change this to your actual image filename
input_image = Image.open(input_path).convert("RGB")
input_image = input_image.resize((512, 512))

# === 5. Ghibli-style transformation ===
prompt = "A magical forest in Studio Ghibli style"
strength = 0.6
guidance = 7.5

output_image = pipe(
    prompt=prompt,
    image=input_image,
    strength=strength,
    guidance_scale=guidance
).images[0]

# === 6. Save and show output ===
output_image.save("ghibli_output.png")
output_image.show()
size((512, 512))

# === 5. Ghibli-style transformation ===
prompt = "A magical forest in Studio Ghibli style"
strength = 0.6  # Reasonable value for img2img
guidance = 7.5

output_image = pipe(prompt=prompt, image=input_image, strength=strength, guidance_scale=guidance).images[0]

# === 6. Save and display ===
output_image.save("ghibli_output.png")
output_image.show()