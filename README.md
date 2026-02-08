# Neural Style Transfer App

Проект по переносу стиля с использованием CycleGAN.

## Функционал
- Веб-интерфейс на Streamlit
- Поддержка 4 стилей (Monet, Vangogh, Cezanne, Ukiyoe)
- Работает на CPU

## Как запустить через Docker
1. Соберите образ:
   docker build -t style-transfer-app .
2. Запустите:
   docker run -p 8501:8501 style-transfer-app