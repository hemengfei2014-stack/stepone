#!/usr/bin/env python3
"""
聊天服务器启动脚本

这是 StepOne 项目的 Web 聊天服务器主入口脚本。
该脚本位于项目根目录，方便用户启动服务。
实际的实现代码在 web/chat_server.py 中。
"""

import sys
import os

# 添加项目根目录到 Python 路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 导入并运行聊天服务器
if __name__ == '__main__':
    from web.chat_server import app

    # Use 'waitress' for a production-ready WSGI server on Windows/Linux
    try:
        from waitress import serve
        print("启动 Waitress 服务器...")
        serve(app, host='0.0.0.0', port=8080)
    except ImportError:
        print("Waitress 未找到，回退到 Bottle 默认服务器。")
        # Fallback for environments without waitress
        from bottle import run
        run(app, host='0.0.0.0', port=8080, server='paste')

    print("StepOne 聊天服务器已启动: http://0.0.0.0:8080/")