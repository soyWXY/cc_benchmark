import socket
import struct
import pickle
import torch
import time
from transformers import AutoTokenizer

# ================= 設定區 =================
MODEL_ID = "ibm-granite/granite-4.0-h-micro"
BS_LIST = [2**n for n in range(7)]
SEQLEN_LIST = [128]
MAX_NEW_TOKENS = 20  # to generate consistent output
# ==========================================

VM_CID = 3
VM_PORT = 5000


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


def run_feeder():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)

    try:
        s.connect((VM_CID, VM_PORT))
    except ConnectionRefusedError:
        print("連線失敗：請確認 VM 內的 script 已經啟動，且 CID 正確。")
        return

    print(f"開始測試: {MODEL_ID}")
    print(
        f"{'Batch Size':<12} | {'Seq Len':<10} | {'VM Time(s)':<12} | {'Tokens/sec':<12}"
    )
    print("-" * 50)

    for bs in BS_LIST:
        for seq_len in SEQLEN_LIST:
            input_ids = torch.randint(100, tokenizer.vocab_size - 100, (bs, seq_len))

            start_time = time.time()

            data = pickle.dumps(input_ids)
            s.sendall(struct.pack(">I", len(data)) + data)

            raw_response = recv_msg(s)
            result = pickle.loads(raw_response)
            output_ids = result["output_ids"]
            _ = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

            end_time = time.time()

            elapsed_time = end_time - start_time
            throughput = (bs * MAX_NEW_TOKENS) / elapsed_time

            print(
                f"{bs:<12} | {seq_len:<10} | {elapsed_time:.4f}       | {throughput:.2f}"
            )

            # 簡單的間隔，避免 socket 緩衝區問題
            time.sleep(0.1)

    s.close()


if __name__ == "__main__":
    run_feeder()
