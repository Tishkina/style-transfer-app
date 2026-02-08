# 1. Берем легкий образ Python
FROM python:3.9-slim

# 2. Указываем рабочую папку внутри контейнера
WORKDIR /app

# 3. Копируем файл зависимостей
COPY requirements.txt .

# 4. Устанавливаем зависимости
# Мы используем --no-cache-dir, чтобы не засорять образ кэшем
RUN pip install --no-cache-dir -r requirements.txt

# 5. Копируем код приложения и папку с весами
# Внимание: это скопирует всё из текущей папки (кроме того, что в .dockerignore)
COPY . .

# 6. Открываем порт 8501 (стандартный для Streamlit)
EXPOSE 8501

# 7. Команда запуска
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]