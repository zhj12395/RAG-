import os
import sys
import json
import logging
from typing import List, Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import ZHIPU_API_KEY, ZHIPU_API_URL, LLM_MODEL, PROMPT_TEMPLATE, LOGS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOGS_DIR, "llm_service.log"), encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class LLMService:
    """大语言模型服务封装（智谱AI）"""

    def __init__(self, api_key: str = ZHIPU_API_KEY, model: str = LLM_MODEL):
        self.api_key = api_key
        self.model = model
        self.client = None
        self._initialize_client()

    def _initialize_client(self):
        """初始化LLM客户端（智谱AI兼容OpenAI协议）"""
        if not self.api_key:
            logger.warning("API Key未配置，将使用降级模式")
            self.client = None
            return

        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=ZHIPU_API_URL
            )
            logger.info(f"智谱AI客户端初始化成功，模型: {self.model}")
        except ImportError:
            logger.warning("openai库未安装，尝试安装...")
            try:
                import subprocess
                subprocess.run([sys.executable, "-m", "pip", "install", "openai"], capture_output=True)
                from openai import OpenAI
                self.client = OpenAI(
                    api_key=self.api_key,
                    base_url=ZHIPU_API_URL
                )
                logger.info(f"智谱AI客户端初始化成功，模型: {self.model}")
            except Exception as e:
                logger.error(f"初始化失败: {e}")
                self.client = None

    def generate_answer(
        self,
        question: str,
        contexts: List[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
        max_context_length: int = 2000
    ) -> Dict[str, Any]:
        """生成回答（非流式，支持历史对话）"""
        logger.info(f"生成回答，问题: {question[:50]}...，上下文数量: {len(contexts)}，历史轮数: {len(history or [])}")

        context_text = self._prepare_context(contexts, max_context_length)
        prompt = PROMPT_TEMPLATE.format(
            context=context_text,
            question=question
        )

        sources = self._extract_sources(contexts)
        answer = self._call_llm(prompt, history)

        if not answer:
            answer = self._generate_fallback_answer(question, contexts)

        return {
            "answer": answer,
            "sources": sources,
            "question": question,
        }

    def generate_answer_stream(
        self,
        question: str,
        contexts: List[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
        max_context_length: int = 2000
    ):
        """流式生成回答（生成器，逐字产出）"""
        logger.info(f"流式生成回答，问题: {question[:50]}...，历史轮数: {len(history or [])}")

        context_text = self._prepare_context(contexts, max_context_length)
        prompt = PROMPT_TEMPLATE.format(
            context=context_text,
            question=question
        )

        sources = self._extract_sources(contexts)

        yield {"type": "sources", "data": sources}

        if not self.client:
            fallback = self._generate_fallback_answer(question, contexts)
            for i in range(0, len(fallback), 5):
                yield {"type": "text", "data": fallback[i:i+5]}
            yield {"type": "done", "data": None}
            return

        try:
            messages = self._build_messages(prompt, history)

            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=2048,
                temperature=0.7,
                stream=True,
            )

            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    delta = chunk.choices[0].delta.content
                    yield {"type": "text", "data": delta}

            yield {"type": "done", "data": None}
        except Exception as e:
            logger.error(f"流式调用失败: {e}")
            yield {"type": "error", "data": str(e)}

    def _prepare_context(self, contexts: List[Dict[str, Any]], max_length: int) -> str:
        """准备上下文文本"""
        if not contexts:
            return "（无相关教材内容）"

        context_parts = []
        total_length = 0

        for i, ctx in enumerate(contexts):
            text = ctx.get("text", "")
            page = ctx.get("page", "?")
            source = ctx.get("source", "教材")

            segment = f"[来源{source}第{page}页] {text}"
            segment_length = len(segment)

            if total_length + segment_length > max_length:
                break

            context_parts.append(segment)
            total_length += segment_length

        return "\n\n".join(context_parts)

    def _extract_sources(self, contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """提取来源信息（程序化生成，不依赖LLM）"""
        sources = []
        seen = set()

        for ctx in contexts:
            source_key = f"{ctx.get('source', '')}_{ctx.get('page', 0)}"
            if source_key not in seen:
                seen.add(source_key)
                sources.append({
                    "source": ctx.get("source", "教材"),
                    "page": ctx.get("page", 0),
                    "snippet": ctx.get("text", "")[:150] + "..." if len(ctx.get("text", "")) > 150 else ctx.get("text", ""),
                })

        return sources

    def _build_messages(self, prompt: str, history: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, str]]:
        """构建消息列表（包含历史对话）"""
        messages = [
            {'role': 'system', 'content': '你是一个专业的教材问答助手。请严格根据提供的教材内容回答，不要编造信息。\n\n重要规则：\n1. 仔细阅读历史对话，理解用户问题的上下文\n2. 如果用户使用代词（如"它""这个""上面提到的""这项技术"），必须回看历史对话确定指代对象\n3. 如果用户说"简洁一点""详细说说""再解释一下"等跟进指令，是针对上一轮回答的，需结合上一轮的主题回答\n4. 如果用户问"有什么优点/缺点/应用/原理"，必须结合上文确定具体主题\n5. 回答时先点明主题："根据上文提到的XX，其优点是..."\n6. 只使用教材提供的内容回答，不要编造信息\n\n如果用户问题涉及上文（如“它”“上面提到”等），请结合历史对话理解。'}
        ]

        if history:
            for msg in history[-6:]:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": prompt})
        return messages

    def _call_llm(self, prompt: str, history: Optional[List[Dict[str, str]]] = None) -> Optional[str]:
        """调用智谱大模型生成回答（支持历史对话）"""
        if not self.client:
            return None

        try:
            messages = self._build_messages(prompt, history)

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=2048,
                temperature=0.7,
            )

            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"智谱大模型调用失败: {e}")
            return None

    def _generate_fallback_answer(self, question: str, contexts: List[Dict[str, Any]]) -> str:
        """生成降级回答"""
        if not contexts:
            return "抱歉，教材中未找到与您问题相关的内容。"

        best_context = contexts[0]
        answer_text = f"根据教材第{best_context.get('page', '?')}页的内容，"

        relevant_sentences = self._extract_relevant_sentences(question, best_context.get("text", ""))

        if relevant_sentences:
            answer_text += "相关内容如下：\n\n" + relevant_sentences
        else:
            answer_text += best_context.get("text", "")[:300] + "..."

        return answer_text

    def _extract_relevant_sentences(self, question: str, text: str) -> str:
        """从文本中提取与问题相关的句子"""
        import re

        sentences = re.split(r'([。！？\n])', text)
        sentences = [s for s in sentences if s.strip() and s.strip() not in ('。', '！', '？', '\n')]

        if not sentences:
            return text[:200]

        question_words = set(re.findall(r'[\u4e00-\u9fff]{2,}', question))

        scored_sentences = []
        for sentence in sentences:
            sentence_words = set(re.findall(r'[\u4e00-\u9fff]{2,}', sentence))
            overlap = question_words & sentence_words
            score = len(overlap) / max(len(question_words), 1)
            scored_sentences.append((score, sentence))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)

        relevant = [s[1] for s in scored_sentences[:3] if s[0] > 0.1]

        if relevant:
            return "".join(relevant)
        else:
            return "".join(sentences[:5])


if __name__ == "__main__":
    llm = LLMService()

    test_contexts = [
        {"text": "无线通信是利用电磁波在空中进行信息传输的一种通信方式。", "page": 10, "source": "智能无线通信.pdf"},
        {"text": "无线通信系统通常由发送端、接收端和传输介质三部分组成。", "page": 11, "source": "智能无线通信.pdf"},
    ]

    result = llm.generate_answer("什么是无线通信？", test_contexts)
    print(f"\n回答: {result['answer']}")
    print(f"\n来源: {json.dumps(result['sources'], ensure_ascii=False, indent=2)}")
