from diffusers import AutoPipelineForImage2Image
import torch
from PIL import Image

# === 1. Load and resize input image ===
input_path = r"C:\Users\nisha\Downloads\STUDENT_P.png"
input_image = Image.open(input_path).convert("RGB")
input_image = input_image.resize((512, 512))  # FLUX supports higher res

# === 2. Load FLUX.1-dev base pipeline ===
pipe = AutoPipelineForImage2Image.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    torch_dtype=torch.float32  # bfloat16 also works
).to("cpu")  # GPU is required

# === 3. Load Ghibli-style LoRA ===
pipe.load_lora_weights(
    "openfree/flux-chatgpt-ghibli-lora",
    weight_name="flux-chatgpt-ghibli-lora.safetensors"
)

# === 4. Generate Ghibli-style image ===
output = pipe(prompt="", image=input_image, strength=1.0, guidance_scale=7.5).images[0]

# === 5. Save & display output ===
output.save("ghibli_flux_output.png")
output.show()
print("done")
