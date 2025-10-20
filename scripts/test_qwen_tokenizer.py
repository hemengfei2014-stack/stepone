from transformers import AutoTokenizer
import os

def test_qwen_tokenizer():
    """
    测试Qwen分词器的编码和解码功能
    """
    # 加载分词器
    tokenizer_path = "./tokens/tokens_qwen/"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    # 测试字符串列表
    test_strings = [
        # 中文测试
        "你好，世界！",
        "今天天气真不错，适合出去散步。",
        "人工智能正在改变我们的生活方式。",
        
        # 英文测试
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        
        # 中英文混合
        "我正在学习Python编程语言。",
        "今天我要去Apple Store买一台MacBook Pro。",
        "Let's go to 北京大学 for a visit!",
        
        # 数字和符号
        "2024年1月1日是新年的第一天。",
        "价格是$99.99，折扣后只要￥688元。",
        "Email: user@example.com, Phone: +86-138-0013-8000",
        
        # 代码片段
        "def hello_world(): print('Hello, World!')",
        "SELECT * FROM users WHERE age > 18;",
        "<html><body><h1>标题</h1></body></html>",
        
        # 特殊情况
        "",  # 空字符串
        "   ",  # 空格
        "\n\t\r",  # 换行符和制表符
        "😀😃😄😁😆😅😂🤣",  # emoji表情
        "αβγδεζηθικλμνξοπρστυφχψω",  # 希腊字母
    ]
    
    print("=" * 60)
    print("Qwen分词器测试")
    print("=" * 60)
    
    # 打印分词器基本信息
    print(f"分词器类型: {type(tokenizer).__name__}")
    print(f"词汇表大小: {tokenizer.vocab_size}")
    print(f"特殊token数量: {len(tokenizer.get_added_vocab())}")
    print()
    
    # 打印特殊token信息
    print("特殊Token信息:")
    special_tokens = {
        'pad_token': tokenizer.pad_token,
        'eos_token': tokenizer.eos_token,
        'unk_token': tokenizer.unk_token,
        'bos_token': getattr(tokenizer, 'bos_token', None),
    }
    
    for token_name, token_value in special_tokens.items():
        if token_value is not None:
            token_id = tokenizer.convert_tokens_to_ids(token_value)
            print(f"  {token_name}: '{token_value}' (id: {token_id})")
    print()
    
    # 测试每个字符串
    for i, text in enumerate(test_strings, 1):
        print(f"测试 {i:2d}: {repr(text)}")
        
        # 编码
        tokens = tokenizer.encode(text, add_special_tokens=False)
        tokens_with_special = tokenizer.encode(text, add_special_tokens=True)
        
        # 解码
        decoded = tokenizer.decode(tokens)
        decoded_with_special = tokenizer.decode(tokens_with_special)
        
        # 分词（获取token文本）
        token_texts = tokenizer.tokenize(text)
        
        print(f"         Token数量: {len(tokens)} (无特殊) / {len(tokens_with_special)} (含特殊)")
        print(f"         Token IDs: {tokens}")
        print(f"         Token文本: {token_texts}")
        print(f"         解码结果: {repr(decoded)}")
        
        # 检查编码解码一致性
        if decoded == text:
            print(f"         ✅ 编码解码一致")
        else:
            print(f"         ❌ 编码解码不一致！原文: {repr(text)}, 解码: {repr(decoded)}")
        
        print()
    
    # 批量编码测试
    print("批量编码测试:")
    batch_texts = test_strings[:5]  # 取前5个进行批量测试
    batch_encoded = tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt")
    print(f"批量编码shape: {batch_encoded['input_ids'].shape}")
    print(f"attention_mask shape: {batch_encoded['attention_mask'].shape}")
    print()
    
    # 长文本截断测试
    long_text = "这是一个很长的文本。" * 100
    long_encoded = tokenizer(long_text, max_length=50, truncation=True, padding=True)
    print(f"长文本截断测试 (max_length=50):")
    print(f"原文长度: {len(long_text)} 字符")
    print(f"编码后长度: {len(long_encoded['input_ids'])} tokens")
    print(f"截断后文本: {repr(tokenizer.decode(long_encoded['input_ids']))}")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)

if __name__ == "__main__":
    test_qwen_tokenizer()