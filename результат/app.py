import streamlit as st
import torch
import os
import sys
from torchvision import transforms
from PIL import Image

# --- НАСТРОЙКИ ПУТЕЙ ---
# Добавляем папку cyclegan в системные пути, чтобы видеть models.networks
sys.path.append(os.path.join(os.getcwd(), 'cyclegan'))

# Импорт из репозитория
try:
    from models.networks import define_G
except ImportError:
    st.error("Не удалось найти папку 'cyclegan'. Убедитесь, что запускаете app.py из корня проекта.")
    st.stop()

# Путь к весам
MODEL_PATH = os.path.join('cyclegan', 'checkpoints', 'style_monet_pretrained', 'latest_net_G.pth')

# --- ЗАГРУЗКА МОДЕЛИ (с кэшированием) ---
@st.cache_resource
def load_model():
    # Определяем устройство
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Создаем генератор (параметры как в ноутбуке)
    netG = define_G(input_nc=3, output_nc=3, ngf=64, netG='resnet_9blocks', 
                    norm='instance', use_dropout=False, init_type='normal', 
                    init_gain=0.02, gpu_ids=[] if device.type == 'cpu' else [0])
    
    # Загружаем веса
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Файл модели не найден: {MODEL_PATH}")
        
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    netG.load_state_dict(checkpoint)
    netG.eval()
    return netG, device

# --- ФУНКЦИЯ ОБРАБОТКИ ---
def process_image(image, model, device):
    # Препроцессинг
    transform = transforms.Compose([
        transforms.Resize((256, 256)), 
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Подготовка тензора
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Инференс
    with torch.no_grad():
        output_tensor = model(input_tensor)
    
    # Постпроцессинг
    output_tensor = output_tensor * 0.5 + 0.5 # Денормализация
    to_pil = transforms.ToPILImage()
    result_image = to_pil(output_tensor.squeeze(0).cpu())
    return result_image

# --- ИНТЕРФЕЙС STREAMLIT ---
st.title("🎨 Преврати фото в картину Моне")
st.write("Загрузите фотографию, и нейросеть (CycleGAN) перерисует её в стиле импрессионизма.")

# 1. Загрузка модели
try:
    model, device = load_model()
    st.success("Модель готова к работе!")
except Exception as e:
    st.error(f"Ошибка загрузки модели: {e}")
    st.stop()

# 2. Виджет загрузки файла
uploaded_file = st.file_uploader("Выберите изображение...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Отображаем оригинал
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Оригинал")
        st.image(image, use_container_width=True)

    # Кнопка обработки
    if st.button("Применить стиль"):
        with st.spinner("Художник рисует..."):
            result = process_image(image, model, device)
            
        with col2:
            st.subheader("Стиль Моне")
            st.image(result, use_container_width=True)
            
            # Кнопка скачивания
            # Сохраняем во временный буфер для скачивания
            from io import BytesIO
            buf = BytesIO()
            result.save(buf, format="JPEG")
            byte_im = buf.getvalue()
            
            st.download_button(
                label="Скачать результат",
                data=byte_im,
                file_name="monet_result.jpg",
                mime="image/jpeg"
            )