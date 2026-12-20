"""
Transformers本地推理引擎 - 不使用vLLM

直接使用HuggingFace transformers库加载本地模型
"""

import logging
from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from vcache.inference_engine.inference_engine import InferenceEngine

logger = logging.getLogger(__name__)


class TransformersLocalInferenceEngine(InferenceEngine):
    """
    使用transformers库的本地推理引擎
    
    不需要vLLM，直接用transformers加载模型
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda:0",
        temperature: float = 0.8,
        max_new_tokens: int = 512,
        top_p: float = 0.9,
        torch_dtype=torch.bfloat16,
    ):
        """
        初始化transformers推理引擎
        
        Args:
            model_name_or_path: 模型名称或本地路径
            device: 设备 (cuda:0, cuda:1, cpu等)
            temperature: 采样温度
            max_new_tokens: 最大生成token数
            top_p: nucleus sampling参数
            torch_dtype: 模型数据类型
        """
        super().__init__()
        
        self.model_name_or_path = str(model_name_or_path)  # 确保是字符串
        self.device = device
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.top_p = top_p
        self.torch_dtype = torch_dtype
        
        logger.info(f"Loading model from: {self.model_name_or_path}")
        logger.info(f"Device: {device}, dtype: {torch_dtype}")
        
        try:
            # 加载tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name_or_path,
                trust_remote_code=True,
                use_fast=False,  # 使用慢速tokenizer，更稳定
            )
            
            # 确保有 pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info("Tokenizer loaded successfully!")
            
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")
            raise
        
        try:
            # 加载模型
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                torch_dtype=torch_dtype,
                device_map=device,
                trust_remote_code=True,
            )
            
            self.model.eval()
            logger.info("Model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def create(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        生成回答
        
        Args:
            prompt: 用户输入
            system_prompt: 系统提示（可选）
        
        Returns:
            生成的文本
        """
        try:
            # 确保 prompt 是字符串
            if not isinstance(prompt, str):
                prompt = str(prompt)
            
            # 构建完整prompt
            if system_prompt:
                full_prompt = f"System: {system_prompt}\n\nUser: {prompt}\n\nAssistant:"
            else:
                full_prompt = prompt
            
            # Tokenize
            inputs = self.tokenizer(
                full_prompt, 
                return_tensors="pt",
                truncation=True,
                max_length=2048,  # 限制输入长度
            ).to(self.device)
            
            # 生成
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            # 解码
            generated_text = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],  # 只取新生成的部分
                skip_special_tokens=True,
            )
            
            return generated_text.strip()
            
        except Exception as e:
            logger.error(f"Error during generation: {e}")
            logger.error(f"Prompt type: {type(prompt)}, Prompt: {prompt[:100] if isinstance(prompt, str) else prompt}")
            raise
