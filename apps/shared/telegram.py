import os
import logging
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import TelegramError
from typing import Optional, List, Dict, Any

# Import the shared logger
from .logger import app_logger

class TelegramNotifier:
    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None):
        """
        Initialize the Telegram notifier.

        Args:
            bot_token (str, optional): Telegram bot token. If not provided, reads from TELEGRAM_BOT_TOKEN env var.
            chat_id (str, optional): Telegram chat ID. If not provided, reads from TELEGRAM_CHAT_ID env var.
        """
        self.bot_token = bot_token or os.getenv('TELEGRAM_BOT_TOKEN')
        self.chat_id = chat_id or os.getenv('TELEGRAM_CHAT_ID')

        if not self.bot_token:
            app_logger.warning("Telegram bot token not set. Notifications will be disabled.")
            self.bot = None
        else:
            self.bot = Bot(token=self.bot_token)

        if not self.chat_id:
            app_logger.warning("Telegram chat ID not set. Notifications will be disabled.")

    def send_message(self, text: str, parse_mode: str = 'HTML') -> bool:
        """
        Send a text message to the configured chat.

        Args:
            text (str): The message text to send.
            parse_mode (str, optional): The parse mode for the message. Defaults to 'HTML'.

        Returns:
            bool: True if message was sent successfully, False otherwise.
        """
        if not self.bot or not self.chat_id:
            app_logger.error("Telegram notifier not properly configured. Cannot send message.")
            return False

        try:
            self.bot.send_message(chat_id=self.chat_id, text=text, parse_mode=parse_mode)
            app_logger.info(f"Telegram message sent successfully to chat {self.chat_id}")
            return True
        except TelegramError as e:
            app_logger.error(f"Failed to send Telegram message: {e}")
            return False

    def send_approval_message(self, text: str, approval_data: Dict[str, Any],
                              reject_data: Dict[str, Any],
                              parse_mode: str = 'HTML') -> bool:
        """
        Send a message with interactive approval buttons (Approve/Reject).

        Args:
            text (str): The message text to send.
            approval_data (dict): Data to be sent when approve button is clicked.
            reject_data (dict): Data to be sent when reject button is clicked.
            parse_mode (str, optional): The parse mode for the message. Defaults to 'HTML'.

        Returns:
            bool: True if message was sent successfully, False otherwise.
        """
        if not self.bot or not self.chat_id:
            app_logger.error("Telegram notifier not properly configured. Cannot send approval message.")
            return False

        # Create inline keyboard with approve and reject buttons
        keyboard = [
            [
                InlineKeyboardButton("✅ Approve", callback_data=f"APPROVE:{approval_data}"),
                InlineKeyboardButton("❌ Reject", callback_data=f"REJECT:{reject_data}")
            ]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)

        try:
            self.bot.send_message(
                chat_id=self.chat_id,
                text=text,
                parse_mode=parse_mode,
                reply_markup=reply_markup
            )
            app_logger.info(f"Telegram approval message sent successfully to chat {self.chat_id}")
            return True
        except TelegramError as e:
            app_logger.error(f"Failed to send Telegram approval message: {e}")
            return False

# Convenience functions for quick use
def send_telegram_message(text: str) -> bool:
    """
    Convenience function to send a simple Telegram message.
    Uses environment variables for configuration.
    """
    notifier = TelegramNotifier()
    return notifier.send_message(text)

def send_telegram_approval(text: str, approval_data: Dict[str, Any], reject_data: Dict[str, Any]) -> bool:
    """
    Convenience function to send a Telegram message with approval buttons.
    Uses environment variables for configuration.
    """
    notifier = TelegramNotifier()
    return notifier.send_approval_message(text, approval_data, reject_data)