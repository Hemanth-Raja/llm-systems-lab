import os
import time
import numpy as np
import triton_python_backend_utils as pb_utils

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_ID = os.environ.get("HF_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.2")
CACHE_DIR = os.environ.get("HF_HOME", "/hf_cache")


class TritonPythonModel:
    def initialize(self, args):
        print(f"[mistral7b_python] init start model_id={MODEL_ID} cache_dir={CACHE_DIR}", flush=True)
        print(f"[mistral7b_python] torch={torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
        if torch.cuda.is_available():
            print(f"[mistral7b_python] gpu={torch.cuda.get_device_name(0)}", flush=True)

        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, cache_dir=CACHE_DIR)
        print(f"[mistral7b_python] tokenizer loaded in {time.time()-t0:.1f}s", flush=True)

        t1 = time.time()
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto",
            cache_dir=CACHE_DIR,
        )
        self.model.eval()
        print(f"[mistral7b_python] model loaded in {time.time()-t1:.1f}s", flush=True)

        self.max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "128"))
        print(f"[mistral7b_python] init done max_new_tokens={self.max_new_tokens}", flush=True)

    def execute(self, requests):
        # Guard: if initialize failed for some reason, error clearly.
        if not hasattr(self, "tokenizer") or not hasattr(self, "model"):
            err = "Model not initialized (missing tokenizer/model). Check init logs."
            responses = []
            for _ in requests:
                responses.append(pb_utils.InferenceResponse(
                    output_tensors=[],
                    error=pb_utils.TritonError(err)
                ))
            return responses

        responses = []
        with torch.inference_mode():
            for request in requests:
                prompt_tensor = pb_utils.get_input_tensor_by_name(request, "PROMPT")
                prompt = prompt_tensor.as_numpy()[0][0].decode("utf-8")

                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
                text = self.tokenizer.decode(out[0], skip_special_tokens=True).encode("utf-8")
                out_tensor = pb_utils.Tensor("TEXT", np.array([[text]], dtype=object))
                responses.append(pb_utils.InferenceResponse(output_tensors=[out_tensor]))
        return responses
