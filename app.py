import json, torch, torch.nn as nn, streamlit as st
from torchvision import models, transforms
from PIL import Image

classes = json.load(open("classes.json"))
reuse = json.load(open("reuse.json"))

@st.cache_resource
def load_model():
    m = models.mobilenet_v3_large(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(classes))
    m.load_state_dict(torch.load("model.pth", map_location="cpu"))
    return m.eval()

tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
     transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

st.title("AI Based Packaging Reuse Intelligence and Second Life Recommendation System")
st.write("Upload a photo of a packaging item to get reuse ideas.")
file = st.file_uploader("Choose an image", type=["jpg","jpeg","png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, width=300)
    with torch.no_grad():
        probs = torch.softmax(load_model()(tf(img).unsqueeze(0)), dim=1)[0]
    conf, i = probs.max(0)
    label = classes[i.item()]
    st.subheader(f"Detected: {label}  ({conf.item()*100:.1f}% confident)")
    if conf.item() < 0.6:
        st.warning("Not sure. Try a clearer photo with a plain background.")
    info = reuse.get(label)
    if info:
        st.markdown("**Reuse ideas**")
        for r in info["reuse"]:
            st.write("- " + r)
        st.markdown(f"**Recycle:** {info['recycle']}")
        st.markdown(f"**Dispose:** {info['dispose']}")