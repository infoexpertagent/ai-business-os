import sys
from loguru import logger

def setup_logger(name: str = "ai_business_os", level: str = "INFO"):
    """
    Set up the logger for the application.

    Args:
        name (str): The name of the logger.
        level (str): The logging level (e.g., "INFO", "DEBUG").

    Returns:
        logger: Configured loguru logger instance.
    """
    # Remove default logger
    logger.remove()

    # Convert level to uppercase for loguru compatibility
    level = level.upper()

    # Add console logger with custom format
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=level,
        colorize=True
    )

    # Add file logger
    logger.add(
        "logs/{time:YYYY-MM-DD}.log",
        rotation="00:00",  # Rotate at midnight
        retention="30 days",  # Keep logs for 30 days
        compression="zip",  # Compress rotated logs
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=level,
    )

    return logger

# Initialize the logger
app_logger = setup_logger()

# Export the logger for use in other modules
__all__ = ["app_logger", "setup_logger"]