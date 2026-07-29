import os
import sys
import json
import logging
from typing import List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pypdf import PdfReader

from src.config import PDF_FILE, CHUNK_SIZE, CHUNK_OVERLAP, LOGS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOGS_DIR, "pdf_processor.log"), encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def parse_pdf(pdf_path: str = PDF_FILE) -> List[Dict[str, Any]]:
    """解析PDF文件，提取文本并分块"""
    logger.info(f"开始解析PDF: {pdf_path}")

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF文件不存在: {pdf_path}")

    reader = PdfReader(pdf_path)
    logger.info(f"PDF共 {len(reader.pages)} 页")

    page_texts = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            page_texts.append({
                "page": page_num + 1,
                "text": text.strip()
            })

    logger.info(f"提取到 {len(page_texts)} 页有内容的页面")

    chunks = _create_chunks(page_texts, os.path.basename(pdf_path))
    logger.info(f"分块完成，共 {len(chunks)} 个文本块")
    return chunks


def _create_chunks(page_texts: List[Dict[str, Any]], source: str) -> List[Dict[str, Any]]:
    """从页面文本创建分块"""
    chunks = []
    chunk_id = 0
    current_text = ""
    current_page = 0

    for page_info in page_texts:
        page = page_info["page"]
        text = page_info["text"]

        sentences = _split_text(text)

        for sentence in sentences:
            if not sentence.strip():
                continue

            if current_text == "":
                current_page = page
                current_text = sentence
            elif len(current_text) + len(sentence) <= CHUNK_SIZE:
                current_text += sentence
            else:
                if len(current_text) >= CHUNK_SIZE // 3:
                    chunks.append({
                        "id": f"chunk_{chunk_id}",
                        "text": current_text.strip(),
                        "page": current_page,
                        "source": source,
                    })
                    chunk_id += 1
                    current_text = sentence
                    current_page = page
                else:
                    current_text += sentence

    if current_text:
        chunks.append({
            "id": f"chunk_{chunk_id}",
            "text": current_text.strip(),
            "page": current_page,
            "source": source,
        })

    chunks = _merge_small_chunks(chunks)
    return chunks


def _split_text(text: str) -> List[str]:
    """智能分割文本，按句子和段落分割"""
    import re

    text = re.sub(r'\s+', ' ', text)

    sentences = []
    current = ""

    i = 0
    while i < len(text):
        char = text[i]
        current += char

        if char in '。！？；.!?;\n' and len(current.strip()) > 0:
            if len(current.strip()) >= 10:
                sentences.append(current)
                current = ""
            else:
                i += 1
                continue

        if len(current) >= CHUNK_SIZE:
            sentences.append(current)
            current = ""

        i += 1

    if current.strip():
        sentences.append(current)

    return sentences


def _merge_small_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """合并过小的文本块"""
    if len(chunks) < 2:
        return chunks

    merged = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        text = chunk["text"]
        page = chunk["page"]

        while i + 1 < len(chunks) and len(text) < CHUNK_SIZE // 3:
            next_chunk = chunks[i + 1]
            text += next_chunk["text"]
            page = max(page, next_chunk["page"])
            i += 1

        merged.append({
            "id": chunk["id"],
            "text": text.strip(),
            "page": page,
            "source": chunk["source"],
        })
        i += 1

    return merged


def save_chunks(chunks: List[Dict[str, Any]], output_path: str):
    """保存分块数据为JSON"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    logger.info(f"分块数据已保存到: {output_path}")


def load_chunks(input_path: str) -> List[Dict[str, Any]]:
    """加载分块数据"""
    with open(input_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    logger.info(f"从 {input_path} 加载了 {len(chunks)} 个文本块")
    return chunks


if __name__ == "__main__":
    chunks = parse_pdf()
    data_dir = os.path.join(os.path.dirname(os.path.dirname(PDF_FILE)), "src", "data")
    save_chunks(chunks, os.path.join(data_dir, "chunks.json"))
    print(f"共生成 {len(chunks)} 个文本块")
    for chunk in chunks[:5]:
        print(f"  [{chunk['id']}] p{chunk['page']}: {chunk['text'][:100]}...")
