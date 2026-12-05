"""Loopback-only matched inference for the Halo smoke. Requires llguidance 1.9.1."""
import argparse
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import traceback

import numpy as np
import torch
from llguidance import LLMatcher
from llguidance.hf import from_tokenizer
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed

from lab import action_schema


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                local_files_only=True)
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True).eval()
    schema = action_schema(exclusive_sell_size=True)
    vocab = base.config.vocab_size
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    grammar = LLMatcher(from_tokenizer(tokenizer, n_vocab=vocab, eos_token=eos),
                        LLMatcher.grammar_from_json_schema(schema))
    if grammar.is_error():
        raise ValueError(grammar.get_error())

    @torch.inference_mode()
    def generate(req):
        if req["response_format"]["json_schema"]["schema"] != schema or req["model"] not in ("base", "adapter"):
            raise ValueError("unexpected schema or model")
        prompt = tokenizer.apply_chat_template(req["messages"], tokenize=True, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True).to("cuda")
        length = prompt["input_ids"].shape[1]
        if length + req["max_tokens"] > 4096:
            raise ValueError("context limit exceeded")
        matcher = grammar.deep_copy()

        def constrain(input_ids, scores):
            if input_ids.shape[1] > length and not matcher.consume_token(input_ids[0, -1].item()):
                raise ValueError(matcher.get_error())
            if matcher.is_accepting():
                allowed = torch.zeros_like(scores, dtype=torch.bool)
                allowed[:, eos] = True
            else:
                bits = np.unpackbits(np.frombuffer(matcher.compute_bitmask(), dtype=np.uint8), bitorder="little")
                if matcher.is_error():
                    raise ValueError(matcher.get_error())
                allowed = torch.from_numpy(bits[:vocab].astype(bool)).to(scores.device)
            return scores.masked_fill(~allowed, -float("inf"))

        set_seed(req["seed"])
        with model.disable_adapter() if req["model"] == "base" else nullcontext():
            ids = model.generate(**prompt, max_new_tokens=req["max_tokens"], do_sample=True,
                                 temperature=req["temperature"], top_p=1.0, top_k=0,
                                 logits_processor=LogitsProcessorList([constrain]),
                                 pad_token_id=tokenizer.pad_token_id)[0, length:]
        content = tokenizer.decode(ids, skip_special_tokens=True)
        return {"choices": [{"message": {"content": content}}], "usage": {
            "prompt_tokens": length, "completion_tokens": len(ids), "total_tokens": length + len(ids)}}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            try:
                payload = generate(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            except Exception:
                traceback.print_exc()
                self.send_error(500)
                return
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", 8000), Handler) as server:
        print("Serving base and reloaded adapter on loopback", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
