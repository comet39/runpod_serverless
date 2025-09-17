import os
import torch
import runpod
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, BitsAndBytesConfig

# 모델 캐싱 경로
os.environ["HF_HOME"] = "/workspace/cache"

# 전역 변수로 모델 저장 (핸들러 호출 전에 초기화)
model = None
tokenizer = None
generation_config = None

def load_model():
    """RunPod에서 모델 로드 (양자화 옵션 포함)"""
    global model, tokenizer, generation_config
    
    model_name = "K-intelligence/Midm-2.0-Base-Instruct"
    
    # 8-bit 양자화 설정 (메모리 절약)
    quantization_config = BitsAndBytesConfig(
        load_in_8bit=True,
        bnb_8bit_compute_dtype=torch.float16,
    )
    
    print(f"Loading model: {model_name}")
    
    # 모델 로드 (8-bit 양자화)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map="auto"
    )
    
    # 토크나이저와 생성 설정 로드
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    generation_config = GenerationConfig.from_pretrained(model_name)
    
    print("Model loaded successfully")
    return model, tokenizer, generation_config

# 모델을 미리 로드 (콜드 스타트 방지)
print("Pre-loading model...")
model, tokenizer, generation_config = load_model()

def handler(job):
    """
    RunPod Serverless 핸들러 함수
    RunPod 문서에 따라 job["input"]에서 입력을 받고 결과를 반환
    """
    global model, tokenizer, generation_config
    
    # 입력 데이터 가져오기
    job_input = job["input"]
    prompt = job_input.get("prompt", "")
    max_new_tokens = job_input.get("max_new_tokens", 128)
    temperature = job_input.get("temperature", 0.7)
    top_p = job_input.get("top_p", 0.9)
    do_sample = job_input.get("do_sample", True)
    system_message = job_input.get("system_message", "Mi:dm(믿:음)은 KT에서 개발한 AI 기반 어시스턴트이다.")
    
    try:
        # 메시지 형식
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]
        
        # 토큰화
        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        )
        
        # token_type_ids 제거 (필요한 경우)
        if hasattr(input_ids, "token_type_ids"):
            delattr(input_ids, "token_type_ids")
        
        # 생성 설정 업데이트
        generation_config.max_new_tokens = max_new_tokens
        generation_config.temperature = temperature
        generation_config.top_p = top_p
        generation_config.do_sample = do_sample
        
        # 텍스트 생성
        with torch.no_grad():
            output = model.generate(
                input_ids.to(model.device),
                generation_config=generation_config,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        # 디코듩 - 입력 부분을 제외하고 생성된 부분만 추출
        full_response = tokenizer.decode(output[0], skip_special_tokens=True)
        
        # 입력 프롬프트를 제거하고 생성된 부분만 추출
        # 또는 전체 응답을 반환할 수도 있음
        generated_text = full_response
        
        # 응답 반환
        return {
            "generated_text": generated_text,
            "prompt": prompt,
            "tokens_generated": len(output[0]) - len(input_ids[0]),
            "status": "success"
        }
        
    except Exception as e:
        return {
            "error": str(e),
            "status": "failed"
        }

# RunPod Serverless 실행
if __name__ == "__main__":
    print("Starting RunPod Serverless Worker...")
    runpod.serverless.start({"handler": handler})