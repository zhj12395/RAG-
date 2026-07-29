import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pdf_processor import parse_pdf

chunks = parse_pdf()
print(f"生成了 {len(chunks)} 个文本块")
print("\n前3块预览:")
for c in chunks[:3]:
    print(f"  [{c['id']}] p{c['page']}: {c['text'][:100]}...")

print("\n后3块预览:")
for c in chunks[-3:]:
    print(f"  [{c['id']}] p{c['page']}: {c['text'][:100]}...")
