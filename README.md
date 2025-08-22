# Virtual Try-On Web App

This is a Streamlit application that demonstrates a simple Virtual Try-On system using image inpainting and generative AI.

## Features
- Upload your own image
- Select region (upper/lower body)
- Enter a clothing description prompt
- The app generates a mask for the selected region and inpaints the new clothing item onto your image
- Displays both the try-on result and the mask used

## How it works
1. Upload an image of yourself (preferably with clear view of the region you want to try on).
2. Select the region (upper or lower body).
3. Enter a prompt describing the clothing item you want to try on (e.g., "A red Hawaiian shirt").
4. The app generates a mask for the selected region and uses an AI model to inpaint the new clothing item.
5. Both the result and the mask are displayed.

## Requirements
- Python 3.8+
- See `requirements.txt` for dependencies

## Running the app
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- For best results, use clear, well-lit images.
- The inpainting model may require a GPU for fast results.
- You may need an API key if using a hosted inpainting service (e.g., Replicate).

## Credits
- Streamlit
- HuggingFace Diffusers / Replicate API
- OpenCV, Pillow
