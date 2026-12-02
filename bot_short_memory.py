"""Telegram-бот с краткой памятью на пользователя.

Установка зависимостей: pip install -r requirements.txt
Заполните BOT_TOKEN и OPENAI_API_KEY в файле .env.
OPENAI_MODEL и OPENAI_BASE_URL можно оставить пустыми для значений по умолчанию.
Запуск: python bot_short_memory.py
"""

import asyncio
import logging
import os
from collections import defaultdict

from aiogram import Bot, Dispatcher
from aiogram.filters import CommandStart
from aiogram.types import Message
from dotenv import load_dotenv
from openai import AsyncOpenAI


load_dotenv()

HISTORY_LIMIT = 10
MODEL = os.getenv("OPENAI_MODEL") or "gpt-4o"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# История хранится отдельно для каждого пользователя и только в оперативной памяти.
histories: dict[int, list[dict[str, str]]] = defaultdict(list)


async def main() -> None:
    """Создать бота и запустить обработку обновлений."""
    bot_token = os.getenv("BOT_TOKEN")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    openai_base_url = os.getenv("OPENAI_BASE_URL") or None

    if not bot_token:
        raise RuntimeError("Не задана переменная окружения BOT_TOKEN.")
    if not openai_api_key:
        raise RuntimeError("Не задана переменная окружения OPENAI_API_KEY.")

    bot = Bot(token=bot_token)
    dispatcher = Dispatcher()
    openai_client = AsyncOpenAI(
        api_key=openai_api_key,
        base_url=openai_base_url,
    )

    @dispatcher.message(CommandStart())
    async def start_handler(message: Message) -> None:
        await message.answer(
            "Привет! Напиши мне сообщение — я отвечу, учитывая последние "
            f"{HISTORY_LIMIT} сообщений нашего диалога."
        )

    @dispatcher.message()
    async def chat_handler(message: Message) -> None:
        # Учитываем только текстовые сообщения.
        if not message.text:
            await message.answer("Пожалуйста, отправь текстовое сообщение.")
            return

        user_id = message.from_user.id if message.from_user else message.chat.id
        user_message = {"role": "user", "content": message.text}

        # В запрос входят сохранённая история и новое сообщение; общий лимит — 10.
        request_history = [*histories[user_id], user_message][-HISTORY_LIMIT:]

        try:
            completion = await openai_client.chat.completions.create(
                model=MODEL,
                messages=request_history,
            )
            answer = completion.choices[0].message.content
            if not answer:
                raise RuntimeError("Модель вернула пустой ответ.")
        except Exception:
            logger.exception("Не удалось получить ответ от OpenAI.")
            await message.answer(
                "Не удалось получить ответ сейчас. Пожалуйста, попробуй ещё раз."
            )
            return

        # Сохраняем обмен только после успешного ответа, оставляя последние 10 реплик.
        histories[user_id] = [
            *request_history,
            {"role": "assistant", "content": answer},
        ][-HISTORY_LIMIT:]
        await message.answer(answer)

    try:
        await dispatcher.start_polling(bot)
    finally:
        await openai_client.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
