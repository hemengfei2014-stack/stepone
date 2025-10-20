"""
Web服务模块

提供基于Bottle框架的Web API服务，包括：
- 聊天推理API
- 静态文件服务
- CORS支持
"""

from .chat_server import app

__all__ = ['app']