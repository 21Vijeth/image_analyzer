import streamlit as st
import requests
import os
import json
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables
load_dotenv()

# --- CONFIGURATION ---
VISION_ENDPOINT = os.getenv("AZURE_VISION_ENDPOINT")
VISION_KEY = os.getenv("AZURE_VISION_KEY")
VISION_URL = f"{VISION_ENDPOINT}vision/v3.2/analyze" if VISION_ENDPOINT else None

OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
OPENAI_VERSION = os.getenv("AZURE_OPENAI_VERSION")

# --- INITIALIZATION CHECKS ---
st.set_page_config(page_title="AI Image Analyzer", page_icon="👁️", layout="wide")

# Check if keys exist before starting the client
missing_keys = []
if not VISION_ENDPOINT: missing_keys.append("AZURE_VISION_ENDPOINT")
if not VISION_KEY: missing_keys.append("AZURE_VISION_KEY")
if not OPENAI_ENDPOINT: missing_keys.append("AZURE_OPENAI_ENDPOINT")
if not OPENAI_KEY: missing_keys.append("AZURE_OPENAI_KEY")
if not OPENAI_VERSION: missing_keys.append("AZURE_OPENAI_VERSION")

if missing_keys:
    st.error(f"❌ Missing Environment Variables: {', '.join(missing_keys)}")
    st.info("Please check your .env file. Ensure there are no spaces around '=' and no missing quotes.")
    st.stop()

# Initialize OpenAI Client securely
try:
    client = AzureOpenAI(
        azure_endpoint=OPENAI_ENDPOINT,
        api_key=OPENAI_KEY,
        api_version=OPENAI_VERSION
    )
except Exception as e:
    st.error(f"❌ Error Initializing OpenAI Client: {e}")
    st.stop()


# --- FUNCTIONS ---

def analyze_image_vision_api(image_bytes):
    """
    🔹 ASSIGNMENT POINT 1: Binary Data Handling & Transmission
    """
    headers = {
        "Ocp-Apim-Subscription-Key": VISION_KEY,
        "Content-Type": "application/octet-stream"
    }
    params = {
        "visualFeatures": "Objects,Tags,Description,Color",
        "language": "en"
    }
    try:
        response = requests.post(VISION_URL, headers=headers, params=params, data=image_bytes)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error connecting to Vision API: {e}")
        return None


def generate_summary(vision_result):
    """
    Uses Azure OpenAI to generate a human-like summary based on Vision API data.
    """
    # Extract data to feed into GPT
    description_data = vision_result.get("description", {})
    captions = description_data.get("captions", [])

    if not captions:
        return "No caption available to summarize."

    caption = captions[0]["text"]
    tags = [tag["name"] for tag in vision_result.get("tags", []) if tag["confidence"] > 0.6]

    prompt = f"""
    You are an intelligent assistant. 
    I have an image described as: "{caption}". 
    It contains these elements: {', '.join(tags)}.

    Write a brief, 2-sentence summary of what is likely happening in this image. 
    Make it sound natural and descriptive.
    """

    try:
        response = client.chat.completions.create(
            model=OPENAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=100
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Could not generate summary. Error: {e}"


# --- STREAMLIT UI ---

st.title("👁️ Image Analyzer App")
st.markdown("**Powered by Azure Computer Vision & Azure OpenAI**")

# Sidebar for Assignment Context
with st.sidebar:
    st.header("Assignment Requirements")
    st.info("1. Binary Data Handling ✅")
    st.info("2. JSON Parsing ✅")
    st.info("3. Probabilistic Decisions ✅")
    st.info("4. Uncertainty Handling ✅")

# 1. Image Upload
uploaded_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
        image_bytes = uploaded_file.getvalue()

    with col2:
        if st.button("🔍 Analyze Image"):
            with st.spinner("Processing image with Azure Vision..."):
                # Call Vision API
                result = analyze_image_vision_api(image_bytes)

            if result:
                # --- AI SUMMARY SECTION ---
                st.subheader("🤖 AI Summary")
                with st.spinner("Generating summary with OpenAI..."):
                    summary = generate_summary(result)
                    # Check if summary is an error message
                    if "Error" in summary:
                        st.error(summary)
                    else:
                        st.success(summary)

                # --- DETAILED ANALYSIS ---
                st.subheader("📊 Detailed Analysis")

                # 🔹 ASSIGNMENT POINT 2: JSON Parsing
                if "description" in result and result["description"]["captions"]:
                    cap = result["description"]["captions"][0]
                    text = cap["text"]
                    conf = cap["confidence"]

                    # 🔹 ASSIGNMENT POINT 4: Uncertainty Handling
                    color = "green" if conf > 0.8 else "orange"
                    st.markdown(f"**Vision API Caption:** {text}")
                    st.caption(f"Confidence: :{color}[{conf:.2f}]")

                    if conf < 0.5:
                        st.warning("⚠️ Low confidence detected. Results may be inaccurate.")

                # Objects Tab
                tab1, tab2, tab3 = st.tabs(["Objects", "Tags", "Raw JSON"])

                with tab1:
                    # 🔹 ASSIGNMENT POINT 3: Probabilistic Decisions
                    found_objects = False
                    for obj in result.get("objects", []):
                        if obj['confidence'] > 0.5:  # Threshold
                            found_objects = True
                            st.write(f"**{obj['object']}**")
                            st.progress(obj['confidence'], text=f"Confidence: {obj['confidence']:.2f}")

                    if not found_objects:
                        st.write("No distinct objects detected with high confidence.")

                with tab2:
                    tags = [t['name'] for t in result.get("tags", []) if t['confidence'] > 0.6]
                    st.write(", ".join([f"`{t}`" for t in tags]))

                with tab3:
                    st.json(result)