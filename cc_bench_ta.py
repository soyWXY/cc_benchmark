import socket
import struct
import pickle
import time
import torch
import io
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ================= 設定區 =================
MODEL_ID = "ibm-granite/granite-4.0-h-micro"
USE_QUANTIZATION = True
MAX_NEW_TOKENS = 20  # to generate consistent output
# ==========================================

PORT = 5000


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


def recv_msg(sock):
    raw_msglen = sock.recv(4)
    if not raw_msglen:
        return None
    msglen = struct.unpack(">I", raw_msglen)[0]
    data = b""
    while len(data) < msglen:
        packet = sock.recv(msglen - len(data))
        if not packet:
            return None
        data += packet
    return data


def run_worker():
    model, tokenizer = load_model(USE_QUANTIZATION)

    s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    s.bind((socket.VMADDR_CID_ANY, PORT))
    s.listen()

    print(f"VM Worker 就緒，正在監聽 VSock Port {PORT}...")

    conn, addr = s.accept()
    print(f"已連接 Host: {addr}")

    # warm up GPU to complete initialization
    dummy_input = torch.randint(0, 1000, (1, 64)).to(model.device)
    model.generate(
        dummy_input,
        attention_mask=torch.ones_like(dummy_input),
        max_new_tokens=5,
        pad_token_id=tokenizer.eos_token_id,
    )

    try:
        while True:
            raw_data = recv_msg(conn)
            if not raw_data:
                break
            input_ids = pickle.loads(raw_data).to(model.device)

            print(f"收到 Batch: {input_ids.shape}, 開始推論...")

            torch.cuda.synchronize()
            start_time = time.time()

            attention_mask = torch.ones_like(input_ids)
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

            torch.cuda.synchronize()
            end_time = time.time()

            elapsed_time = end_time - start_time

            result = {"time": elapsed_time, "output_ids": output_ids.cpu()}
            response_data = pickle.dumps(result)
            conn.sendall(struct.pack(">I", len(response_data)) + response_data)

    except Exception as e:
        print(f"發生錯誤: {e}")
    finally:
        conn.close()
        s.close()


if __name__ == "__main__":
    run_worker()
