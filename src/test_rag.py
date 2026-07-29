import os
import sys
import json
import time
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

API_URL = "http://localhost:8000"

TEST_QUESTIONS = [
    "什么是无线通信？",
    "无线通信有哪些分类？",
    "如何提高通信质量？",
    "什么是信道编码？",
    "OFDM技术是什么？",
    "说明MIMO技术的基本原理",
    "什么是调制和解调？",
    "CDMA和GSM有什么区别？",
    "5G通信有哪些关键技术？",
    "如何减少通信中的干扰？",
]


def run_tests():
    """运行测试问题集"""
    print("=" * 60)
    print("🧪 RAG 系统测试")
    print("=" * 60)

    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        if response.status_code != 200:
            print("❌ 后端服务未启动！请先运行: python src/api.py")
            return
    except requests.exceptions.ConnectionError:
        print("❌ 无法连接到后端服务！")
        print("   请先启动服务: python src/api.py")
        return

    print("✅ 后端服务已连接\n")

    results = []
    total_time = 0

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\n📝 测试 {i}/{len(TEST_QUESTIONS)}: {question}")

        start = time.time()
        try:
            response = requests.post(
                f"{API_URL}/ask",
                json={"question": question, "top_k": 5},
                timeout=120
            )
            elapsed = time.time() - start

            if response.status_code == 200:
                data = response.json()
                answer = data["answer"]
                sources = data.get("sources", [])
                processing_time = data.get("processing_time", elapsed)

                results.append({
                    "question": question,
                    "answer": answer,
                    "sources_count": len(sources),
                    "processing_time": processing_time,
                    "success": True,
                })

                print(f"   ✅ 回答成功 (耗时: {processing_time:.2f}s)")
                print(f"   📖 找到 {len(sources)} 个来源")
                print(f"   💡 回答: {answer[:100]}...")

            else:
                results.append({
                    "question": question,
                    "answer": f"错误: {response.status_code}",
                    "sources_count": 0,
                    "processing_time": elapsed,
                    "success": False,
                })
                print(f"   ❌ 请求失败 (状态码: {response.status_code})")

        except Exception as e:
            elapsed = time.time() - start
            results.append({
                "question": question,
                "answer": f"异常: {str(e)}",
                "sources_count": 0,
                "processing_time": elapsed,
                "success": False,
            })
            print(f"   ❌ 异常: {str(e)}")

        total_time += elapsed

    print("\n" + "=" * 60)
    print("📊 测试结果汇总")
    print("=" * 60)

    success_count = sum(1 for r in results if r["success"])
    avg_time = total_time / len(results) if results else 0

    print(f"\n   总问题数: {len(TEST_QUESTIONS)}")
    print(f"   成功数: {success_count}")
    print(f"   失败数: {len(TEST_QUESTIONS) - success_count}")
    print(f"   平均耗时: {avg_time:.2f}s")
    print(f"   总耗时: {total_time:.2f}s")

    results_file = os.path.join(os.path.dirname(__file__), "test_results.json")
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump({
            "test_questions": TEST_QUESTIONS,
            "results": results,
            "summary": {
                "total": len(TEST_QUESTIONS),
                "success": success_count,
                "failed": len(TEST_QUESTIONS) - success_count,
                "avg_time": avg_time,
                "total_time": total_time,
            }
        }, f, ensure_ascii=False, indent=2)

    print(f"\n💾 详细结果已保存到: {results_file}")
    print("\n" + "=" * 60)

    return results


def evaluate_quality(results_file: str):
    """评估回答质量"""
    with open(results_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data["results"]

    print("\n" + "=" * 60)
    print("🔍 回答质量评估")
    print("=" * 60)

    for i, r in enumerate(results, 1):
        print(f"\n📝 问题 {i}: {r['question']}")

        if r["success"]:
            answer = r["answer"]
            has_sources = r["sources_count"] > 0
            is_refusal = "抱歉" in answer and "未找到" in answer

            if is_refusal:
                print("   ⚠️ 系统回答'未找到'，可能检索需要优化")
            elif has_sources:
                print(f"   ✅ 回答有引用来源 ({r['sources_count']}个)")
            else:
                print("   ⚠️ 回答无引用来源")

            if len(answer) < 20:
                print("   ⚠️ 回答过短，可能不完整")
            elif len(answer) > 2000:
                print("   ⚠️ 回答过长，可能需要精简")
            else:
                print("   ✅ 回答长度适中")
        else:
            print("   ❌ 回答失败")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "test"

    if action == "test":
        run_tests()
    elif action == "evaluate":
        results_file = sys.argv[2] if len(sys.argv) > 2 else "test_results.json"
        if os.path.exists(results_file):
            evaluate_quality(results_file)
        else:
            print(f"结果文件不存在: {results_file}")
    else:
        print("用法:")
        print("  python test_rag.py test     # 运行测试")
        print("  python test_rag.py evaluate # 评估结果")
