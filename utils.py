import numpy as np
from PIL import Image, ImageDraw

# Optional: import segmentation model (e.g., from transformers or ultralytics)
# from transformers import pipeline
# segmenter = pipeline('image-segmentation', model='facebook/detr-resnet-50-panoptic')

def generate_mask(image: Image.Image, region: str) -> Image.Image:
    """
    Generate a mask for the selected region (upper/lower).
    Replace this with a segmentation model for better results.
    """
    w, h = image.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    # --- Placeholder: Use rectangle mask ---
    if region == "Upper Region":
        draw.rectangle([0, 0, w, int(h*0.4)], fill=255)
    else:
        draw.rectangle([0, int(h*0.6), w, h], fill=255)
    # --- For real use: apply segmentation model here and return mask for clothing region ---
    return mask

def inpaint_image(image: Image.Image, mask: Image.Image, prompt: str) -> Image.Image:
    """
    Inpaint the masked region using Stable Diffusion inpainting pipeline.
    Requires diffusers, torch, and a suitable inpainting model.
    """
    try:
        from diffusers import StableDiffusionInpaintPipeline
        import torch
    except ImportError:
        # If diffusers/torch not installed, fallback to demo overlay
        result = image.copy()
        result_np = np.array(result)
        mask_np = np.array(mask)
        result_np[mask_np > 0] = [255, 200, 200]
        result = Image.fromarray(result_np)
        draw = ImageDraw.Draw(result)
        w, h = result.size
        draw.text((10, h//2), prompt, fill=(0,0,0))
        return result

    # Convert PIL images to required format
    init_image = image.convert("RGB").resize((512, 512))
    mask_image = mask.convert("L").resize((512, 512))

    # Load the inpainting pipeline (first time will download weights)
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")

    # Run inpainting
    result = pipe(
        prompt=prompt,
        image=init_image,
        mask_image=mask_image
    ).images[0]
    return result
