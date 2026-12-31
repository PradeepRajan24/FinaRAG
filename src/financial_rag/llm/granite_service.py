"""
IBM Granite LLM Service for Financial RAG.
Handles model loading, inference, and prompt management.
"""

from typing import List, Dict, Optional, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import structlog
from dataclasses import dataclass

from ..config import settings

logger = structlog.get_logger()


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_new_tokens: int = 512
    temperature: float = 0.1  # Low for factual answers
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True


class GraniteService:
    """Service for IBM Granite LLM inference."""
    
    def __init__(
        self,
        model_name: str = "ibm-granite/granite-3.0-8b-instruct",
        load_in_4bit: bool = True,
        device_map: str = "auto"
    ):
        """
        Initialize Granite LLM service.
        
        Args:
            model_name: HuggingFace model identifier
            load_in_4bit: Use 4-bit quantization (recommended)
            device_map: Device mapping strategy
        """
        self.model_name = model_name
        self.load_in_4bit = load_in_4bit
        self.device_map = device_map
        
        self.tokenizer = None
        self.model = None
        self.generation_config = GenerationConfig()
        
        logger.info(
            "granite_service_initializing",
            model=model_name,
            quantization="4-bit" if load_in_4bit else "fp16"
        )
        
        self._load_model()
    
    def _load_model(self):
        """Load Granite model and tokenizer."""
        try:
            logger.info("loading_tokenizer", model=self.model_name)
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            # Ensure pad token is set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info("tokenizer_loaded")
            
            # Configure quantization
            if self.load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
            else:
                quantization_config = None
            
            logger.info("loading_model", model=self.model_name)
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                device_map=self.device_map,
                torch_dtype=torch.float16,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            # Set to evaluation mode
            self.model.eval()
            
            logger.info(
                "model_loaded",
                device=str(self.model.device),
                memory_allocated=f"{torch.cuda.memory_allocated() / 1024**3:.2f}GB" if torch.cuda.is_available() else "N/A"
            )
            
        except Exception as e:
            logger.error("model_load_failed", error=str(e))
            raise
    
    def create_rag_prompt(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Create RAG prompt from query and retrieved chunks.
        
        Args:
            query: User query
            context_chunks: Retrieved chunks with metadata
            system_prompt: Optional system prompt override
            
        Returns:
            Formatted prompt string
        """
        if system_prompt is None:
            system_prompt = """You are a financial analyst assistant specializing in automotive industry data. 
Your role is to provide accurate, data-driven answers based on the provided context.

Guidelines:
- Answer based ONLY on the provided context
- If the context doesn't contain the answer, say "I don't have enough information"
- Cite specific numbers, dates, and sources when available
- Be precise with financial figures and units
- If data is from a table, mention that explicitly"""
        
        # Format context chunks
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            chunk_text = chunk.get("text", "")
            chunk_type = chunk.get("type", "text")
            page = chunk.get("page", "unknown")
            
            # Add metadata context
            if chunk_type == "table_row" and chunk.get("table_json"):
                table_data = chunk["table_json"]
                if isinstance(table_data, dict) and "row_dict" in table_data:
                    chunk_text = f"[Table Row] {table_data['row_dict']}"
            
            context_parts.append(
                f"[Source {i} - Page {page}]\n{chunk_text}"
            )
        
        context_text = "\n\n".join(context_parts)
        
        # Granite prompt format
        prompt = f"""<|system|>
{system_prompt}
<|user|>
Context:
{context_text}

Question: {query}
<|assistant|>
"""
        
        return prompt
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> str:
        """
        Generate text from prompt.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional generation parameters
            
        Returns:
            Generated text
        """
        # Use config defaults if not specified
        gen_config = {
            "max_new_tokens": max_new_tokens or self.generation_config.max_new_tokens,
            "temperature": temperature or self.generation_config.temperature,
            "top_p": kwargs.get("top_p", self.generation_config.top_p),
            "top_k": kwargs.get("top_k", self.generation_config.top_k),
            "repetition_penalty": kwargs.get("repetition_penalty", self.generation_config.repetition_penalty),
            "do_sample": kwargs.get("do_sample", self.generation_config.do_sample),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=4096  # Granite context window
            ).to(self.model.device)
            
            input_length = inputs.input_ids.shape[1]
            
            logger.debug(
                "generating",
                input_tokens=input_length,
                max_new_tokens=gen_config["max_new_tokens"]
            )
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    **gen_config
                )
            
            # Decode only the generated part
            generated_ids = outputs[0][input_length:]
            generated_text = self.tokenizer.decode(
                generated_ids,
                skip_special_tokens=True
            )
            
            logger.debug(
                "generation_complete",
                output_tokens=len(generated_ids),
                output_length=len(generated_text)
            )
            
            return generated_text.strip()
            
        except Exception as e:
            logger.error("generation_failed", error=str(e))
            raise
    
    def generate_answer(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate answer for RAG query.
        
        Args:
            query: User query
            context_chunks: Retrieved context chunks
            **kwargs: Additional generation parameters
            
        Returns:
            Dictionary with answer and metadata
        """
        logger.info("generating_answer", query=query, num_chunks=len(context_chunks))
        
        # Create prompt
        prompt = self.create_rag_prompt(query, context_chunks)
        
        # Generate answer
        answer = self.generate(prompt, **kwargs)
        
        # Extract sources
        sources = [
            {
                "chunk_id": chunk.get("chunk_id"),
                "page": chunk.get("page"),
                "type": chunk.get("type"),
                "score": chunk.get("score", 0.0)
            }
            for chunk in context_chunks
        ]
        
        result = {
            "query": query,
            "answer": answer,
            "sources": sources,
            "num_sources": len(sources),
            "model": self.model_name
        }
        
        logger.info(
            "answer_generated",
            answer_length=len(answer),
            num_sources=len(sources)
        )
        
        return result
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        info = {
            "model_name": self.model_name,
            "quantization": "4-bit" if self.load_in_4bit else "fp16",
            "device": str(self.model.device) if self.model else "not loaded",
        }
        
        if torch.cuda.is_available() and self.model:
            info.update({
                "gpu_memory_allocated": f"{torch.cuda.memory_allocated() / 1024**3:.2f}GB",
                "gpu_memory_reserved": f"{torch.cuda.memory_reserved() / 1024**3:.2f}GB",
            })
        
        return info


# Singleton instance
_granite_service = None


def get_granite_service(
    model_name: str = "ibm-granite/granite-3.0-8b-instruct",
    load_in_4bit: bool = True
) -> GraniteService:
    """
    Get or create Granite service singleton.
    
    Args:
        model_name: Model identifier
        load_in_4bit: Use 4-bit quantization
        
    Returns:
        GraniteService instance
    """
    global _granite_service
    
    if _granite_service is None:
        _granite_service = GraniteService(
            model_name=model_name,
            load_in_4bit=load_in_4bit
        )
    
    return _granite_service
