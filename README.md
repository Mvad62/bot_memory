# Telegram-бот с краткой и долгой памятью

Асинхронный Telegram-бот на aiogram 3 с двумя видами памяти:

- Короткая память: последние 10 сообщений на пользователя, хранится в RAM и
  сбрасывается при перезапуске.
- Долгая память: загруженные PDF, TXT и DOCX разбиваются на фрагменты,
  индексируются в Chroma и сохраняются локально.

## Требования

- Python 3.10 или новее
- Токен Telegram-бота от [@BotFather](https://t.me/BotFather)
- API-ключ OpenAI

## Установка и запуск в Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Заполните `.env`: укажите токен в `BOT_TOKEN` и API-ключ в `OPENAI_API_KEY`.
`OPENAI_MODEL` задаёт модель чата (по умолчанию `gpt-4o`), а
`OPENAI_BASE_URL` позволяет указать совместимый API endpoint для чата. Векторы
документов и запросов создаются локально через Chroma, поэтому API-провайдеру
не требуется поддерживать embeddings. Не публикуйте `.env`:
он исключён из Git через `.gitignore`.

Запустите объединённого бота:

```powershell
python bot_long_memory.py
```

Оригиналы документов сохраняются в `documents/`, векторы — в постоянной базе
Chroma `memory/`. Эти каталоги исключены из Git через `.gitignore`.

