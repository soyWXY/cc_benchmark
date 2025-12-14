import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ================= 設定區 =================
MODEL_ID = "ibm-granite/granite-4.0-h-micro"
USE_QUANTIZATION = True
BS_LIST = [2**n for n in range(7)]
SEQLEN_LIST = [128]
MAX_NEW_TOKENS = 20  # to generate consistent output
# ==========================================


def load_model(use_quant):
    print(f"正在載入模型 (量化模式: {use_quant})...")
    if use_quant:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, quantization_config=bnb_config, device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
        )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    return model, tokenizer


def show_model_static_memory(model):
    """
    measure model static memory usage including weight and cuda context
    """
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    # dummy operation to initialize CUDA context
    dummy_input = torch.tensor([[1]]).to(model.device)
    with torch.no_grad():
        model(dummy_input)

    # release dummy runtime memory
    del dummy_input
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # measure current allocated memory, which contains model and cuda context
    nbytes = torch.cuda.memory_allocated()
    print(f"模型靜態記憶體使用量: {nbytes / (1024**2):.2f} MB")


def run_benchmark():
    model, tokenizer = load_model(USE_QUANTIZATION)

    # show_model_static_memory(model)

    print(f"開始測試: {MODEL_ID}")
    print(
        f"{'Batch Size':<12} | {'Seq Len':<10} | {'Time (sec)':<12} | {'Tokens/sec':<12}"
    )
    print("-" * 50)

    # warm up GPU to complete initialization
    dummy_input = torch.randint(0, 1000, (1, 64)).to(model.device)
    model.generate(
        dummy_input,
        attention_mask=torch.ones_like(dummy_input),
        max_new_tokens=5,
        pad_token_id=tokenizer.eos_token_id,
    )

    for bs in BS_LIST:
        for seq_len in SEQLEN_LIST:
            # torch.cuda.reset_peak_memory_stats()

            input_ids = torch.randint(
                100, tokenizer.vocab_size - 100, (bs, seq_len)
            ).to(model.device)
            attention_mask = torch.ones_like(input_ids)

            torch.cuda.synchronize()
            start_time = time.time()

            with torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=MAX_NEW_TOKENS,
                    min_new_tokens=MAX_NEW_TOKENS,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                    do_sample=False,
                )

            _ = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

            torch.cuda.synchronize()
            end_time = time.time()

            # nbytes = torch.cuda.max_memory_allocated()
            # print(f"模型執行時期記憶體峰值: {nbytes / (1024**2):.2f} MB")

            elapsed_time = end_time - start_time
            throughput = (bs * MAX_NEW_TOKENS) / elapsed_time

            print(
                f"{bs:<12} | {seq_len:<10} | {elapsed_time:.4f}       | {throughput:.2f}"
            )


if __name__ == "__main__":
    run_benchmark()
