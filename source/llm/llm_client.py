"""LLM客户端封装 - 独立模块"""
import os
import json
import requests
from typing import List, Dict, Generator, Optional
from pathlib import Path





class LLMClient:
    """兼容多厂商的LLM客户端封装"""

    def __init__(self, provider="openai", api_key=None, base_url=None, model_name="deepseek-chat"):
        self.provider = provider
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
        self.model_name = model_name or os.getenv("LLM_MODEL_ID", "deepseek-chat")
        self.temperature = float(os.getenv("LLM_TEMPERATURE", 0.1))
        self.reasoning_effort = os.getenv("LLM_REASONING_EFFORT", "high")

        # 验证API密钥
        if not self.api_key or self.api_key == "dummy_key":
            raise ValueError("❌ LLM_API_KEY未配置！请在API.env文件中设置有效的API密钥")

        # 聚焦型系统提示词（治疗与预后导向）
        self.focus_prompt = """
你是三甲医院胰腺专病组临床专家，输出必须面向“治疗方案与预后管理”，不是影像诊断报告。

硬性要求：
1) 仅使用 Markdown 输出，结构清晰，便于医生快速浏览。
2) 内容必须以治疗、诊疗路径、风险分层、预后、随访为核心。
3) 不得编造未提供的患者特异信息；缺失数据明确写“当前资料未提供”。
4) 语气专业、客观、可执行，优先使用条目化短句，避免冗长大段落。
5) 禁止输出与请求无关的说明、报错、道歉或系统提示语。
"""

        print("✅ LLM客户端配置验证通过")
        print(f"   模型：{self.model_name}")
        print(f"   API地址：{self.base_url}")
        print(f"   Temperature：{self.temperature}")

    def invoke(self, messages: List[Dict], **kwargs) -> str:
        """同步调用LLM API生成完整回答"""
        full_messages = [
            {"role": "system", "content": self.focus_prompt},
            *messages
        ]
        full_messages = [msg for msg in full_messages if msg.get("content")]

        payload = {
            "model": self.model_name,
            "messages": full_messages,
            "temperature": self.temperature,
            "max_tokens": 2000,
            "stream": False,
            "reasoning_effort": self.reasoning_effort
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        try:
            response = requests.post(
                url=f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"].strip()
        except requests.exceptions.RequestException as e:
            error_msg = f"❌ API调用失败：{str(e)}"
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_detail = e.response.json()
                    error_msg += f" | 详情：{error_detail.get('error', {}).get('message', '未知错误')}"
                except:
                    error_msg += f" | 响应状态码：{e.response.status_code}"
            return error_msg
        except Exception as e:
            return f"❌ 响应解析失败：{str(e)}"

    def stream_invoke(self, messages: List[Dict], **kwargs) -> Generator[str, None, None]:
        """流式调用LLM API生成回答"""
        full_messages = [
            {"role": "system", "content": self.focus_prompt},
            *messages
        ]
        full_messages = [msg for msg in full_messages if msg.get("content")]

        payload = {
            "model": self.model_name,
            "messages": full_messages,
            "temperature": self.temperature,
            "max_tokens": 2000,
            "stream": True,
            "reasoning_effort": self.reasoning_effort
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        try:
            response = requests.post(
                url=f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                stream=True,
                timeout=30
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    line = line.decode('utf-8')
                    if line.startswith('data: '):
                        data = line[6:]
                        if data == '[DONE]':
                            break
                        try:
                            chunk = json.loads(data)
                            content = chunk["choices"][0]["delta"].get("content", "")
                            if content:
                                yield content
                        except:
                            continue
        except requests.exceptions.RequestException as e:
            yield f"❌ 流式API调用失败：{str(e)}"
        except Exception as e:
            yield f"❌ 流式响应解析失败：{str(e)}"


# 测试代码
if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        current_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(current_dir)
        API_path = os.path.join(parent_dir, "API.env")
        load_dotenv(API_path)

        llm_client = LLMClient()
        messages = [{"role": "user", "content": "患者年龄：6，性别：男，急性胰腺炎重症概率0.05%"}]
        print("同步调用结果：")
        print(llm_client.invoke(messages))

        print("\n流式调用结果：")
        for chunk in llm_client.stream_invoke(messages):
            print(chunk, end="", flush=True)
    except Exception as e:
        print(f"测试失败：{e}")