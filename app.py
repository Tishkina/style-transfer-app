import streamlit as st
import torch
import os
import sys
from torchvision import transforms
from PIL import Image

# --- НАСТРОЙКИ ПУТЕЙ ---
REPO_DIR = 'pytorch-CycleGAN-and-pix2pix'
CURRENT_DIR = os.getcwd()
REPO_PATH = os.path.join(CURRENT_DIR, REPO_DIR)

# 1. Проверяем папку репозитория
if not os.path.exists(REPO_PATH):
    st.error(f"❌ Не найдена папка {REPO_PATH}")
    st.stop()

# 2. Добавляем в sys.path для импорта
sys.path.append(REPO_PATH)

try:
    from models.networks import define_G
except ImportError:
    st.error("❌ Ошибка импорта модели. Проверьте структуру папок.")
    st.stop()

# --- ФУНКЦИЯ ЗАГРУЗКИ ---
@st.cache_resource
def load_model(style_name):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    style_folders = {
        "Моне (Monet)": "style_monet_pretrained",
        "Ван Гог (Vangogh)": "style_vangogh_pretrained",
        "Сезанн (Cezanne)": "style_cezanne_pretrained",
        "Укиё-э (Ukiyoe)": "style_ukiyoe_pretrained"
    }
    
    folder = style_folders.get(style_name)
    
    # Путь к файлу
    model_path = os.path.join(REPO_PATH, 'cyclegan', 'checkpoints', folder, 'latest_net_G.pth')
    
    if not os.path.exists(model_path):
         # Запасной путь (если вдруг папки cyclegan нет)
        model_path = os.path.join(REPO_PATH, 'checkpoints', folder, 'latest_net_G.pth')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Файл не найден: {model_path}")

    # Создаем генератор
    netG = define_G(input_nc=3, output_nc=3, ngf=64, netG='resnet_9blocks', 
                    norm='instance', use_dropout=False, init_type='normal', 
                    init_gain=0.02)
    
    netG.to(device)
    
    # Загружаем веса
    checkpoint = torch.load(model_path, map_location=device)
    
    # --- ВОТ ЗДЕСЬ ИСПРАВЛЕНИЕ: strict=False ---
    # Это позволяет игнорировать лишние ключи running_mean/var
    netG.load_state_dict(checkpoint, strict=False)
    
    netG.eval()
    return netG, device

# --- ОБРАБОТКА ---
def process_image(image, model, device):
    # Ресайз до 256x256 для корректной работы
    transform = transforms.Compose([
        transforms.Resize((256, 256)), 
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output_tensor = model(input_tensor)
    
    output_tensor = output_tensor * 0.5 + 0.5
    to_pil = transforms.ToPILImage()
    result_image = to_pil(output_tensor.squeeze(0).cpu())
    return result_image

# --- ИНТЕРФЕЙС ---
st.title("🎨 Художественная Галерея (AI)")
st.write("Выберите стиль и загрузите фото, чтобы превратить его в картину.")

# 1. Выбор стиля
style_choice = st.selectbox(
    "Выберите художника:",
    ["Моне (Monet)", "Ван Гог (Vangogh)", "Сезанн (Cezanne)", "Укиё-э (Ukiyoe)"]
)

# 2. Загрузка модели
try:
    with st.spinner(f"Загружаем стиль {style_choice}..."):
        model, device = load_model(style_choice)
    st.success(f"Стиль {style_choice} активирован!")
except Exception as e:
    st.error(f"Ошибка: {e}")
    st.stop()

# 3. Загрузка фото
uploaded_file = st.file_uploader("Ваше фото:", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Исходное фото")
        st.image(image, use_container_width=True)

    if st.button("Нарисовать!"):
        with st.spinner("Нейросеть рисует..."):
            result = process_image(image, model, device)
            
        with col2:
            st.subheader("Результат")
            st.image(result, use_container_width=True)