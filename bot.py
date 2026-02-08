import telebot
import torch
import os
import sys
from torchvision import transforms
from PIL import Image
import io

# --- НАСТРОЙКИ ---
# Вставьте токен от @BotFather
TOKEN = "8502728778:AAEO1IchanCfq81Zwb8tLLPPVYG2mIeJZtA"

# Настройка путей (как в app.py)
REPO_DIR = 'pytorch-CycleGAN-and-pix2pix'
CURRENT_DIR = os.getcwd()
sys.path.append(os.path.join(CURRENT_DIR, REPO_DIR))

# Импорт модели
try:
    from models.networks import define_G
except ImportError:
    print("Ошибка: Не найдена папка с нейросетью")
    sys.exit()

bot = telebot.TeleBot(TOKEN)
user_styles = {} # Память бота: кто какой стиль выбрал

# Функция загрузки (упрощенная)
def get_style_model(style_name):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    style_folders = {
        "Monet": "style_monet_pretrained",
        "Vangogh": "style_vangogh_pretrained",
        "Cezanne": "style_cezanne_pretrained",
        "Ukiyoe": "style_ukiyoe_pretrained"
    }
    
    folder_name = style_folders.get(style_name)
    # Ищем путь (учитываем возможную папку cyclegan)
    base_path = os.path.join(CURRENT_DIR, REPO_DIR)
    path = os.path.join(base_path, 'cyclegan', 'checkpoints', folder_name, 'latest_net_G.pth')
    
    if not os.path.exists(path):
        path = os.path.join(base_path, 'checkpoints', folder_name, 'latest_net_G.pth')
        
    netG = define_G(input_nc=3, output_nc=3, ngf=64, netG='resnet_9blocks', 
                    norm='instance', use_dropout=False, init_type='normal', init_gain=0.02)
    
    checkpoint = torch.load(path, map_location=device)
    netG.load_state_dict(checkpoint, strict=False)
    netG.to(device)
    netG.eval()
    return netG, device

# --- ЛОГИКА БОТА ---

@bot.message_handler(commands=['start'])
def start(message):
    bot.send_message(message.chat.id, "Привет! Я AI-художник.\nНапиши /style чтобы выбрать стиль.")

@bot.message_handler(commands=['style'])
def choose_style(message):
    # Клавиатура кнопок
    markup = telebot.types.ReplyKeyboardMarkup(resize_keyboard=True)
    markup.row('Monet', 'Vangogh')
    markup.row('Cezanne', 'Ukiyoe')
    bot.send_message(message.chat.id, "Выбери стиль:", reply_markup=markup)

@bot.message_handler(func=lambda msg: msg.text in ['Monet', 'Vangogh', 'Cezanne', 'Ukiyoe'])
def set_style(message):
    user_styles[message.chat.id] = message.text
    bot.send_message(message.chat.id, f"Выбран стиль: {message.text}. Теперь пришли фото!", 
                     reply_markup=telebot.types.ReplyKeyboardRemove())

@bot.message_handler(content_types=['photo'])
def process_photo(message):
    style = user_styles.get(message.chat.id)
    if not style:
        bot.reply_to(message, "Сначала выбери стиль через /style")
        return
    
    bot.reply_to(message, "Рисую... 🎨")
    
    try:
        # Скачиваем фото
        file_info = bot.get_file(message.photo[-1].file_id)
        downloaded_file = bot.download_file(file_info.file_path)
        image = Image.open(io.BytesIO(downloaded_file)).convert('RGB')
        
        # Инференс
        model, device = get_style_model(style)
        
        transform = transforms.Compose([
            transforms.Resize((256, 256)), 
            transforms.ToTensor(), 
            transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
        ])
        
        input_tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(input_tensor)
            
        output = output * 0.5 + 0.5
        res_image = transforms.ToPILImage()(output.squeeze(0).cpu())
        
        # Отправка
        bio = io.BytesIO()
        res_image.save(bio, 'JPEG')
        bio.seek(0)
        bot.send_photo(message.chat.id, bio)
        
    except Exception as e:
        bot.send_message(message.chat.id, f"Ошибка: {e}")

if __name__ == '__main__':
    print("Бот запущен...")
    bot.polling(none_stop=True)