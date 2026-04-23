from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional


_MCQ_LETTER_RE = re.compile(r"\b([A-E])\b", re.IGNORECASE)
_CHAT_NOISE_RE = re.compile(
    r"^(?:system\s+you are a helpful assistant\.\s*user\s*assistant\s*|assistant\s*|user\s*)+",
    re.IGNORECASE,
)


def build_prompt(*, prompt_version: str, task: str, language: str, subject: str) -> str:
    version = (prompt_version or "baseline_v1").strip().lower()

    if task == "mcq":
        return (
            "You are given an exam multiple-choice question as an image. "
            f"The question language is {language}. The subject is {subject}. "
            "Read the question and options in the image carefully, then choose the single correct option. "
            "Respond with ONLY one capital letter from {A,B,C,D,E}. No explanation."
        )

    if version == "prompt_fix_v1":
        return (
            "You are given an exam open-ended question as an image. "
            f"The question language is {language}. The subject is {subject}. "
            "Read the question and any formulas, labels, numbers, or answer blanks in the image carefully. "
            "Answer in the SAME language and writing system as the question. "
            "Give a concise direct answer that matches the expected exam answer. "
            "Do not explain your reasoning. Do not restate the question. Do not translate. "
            "Do not add prefixes such as Answer:. Do not add option labels or numbered steps. "
            "If the answer is a word, phrase, formula, number, symbol, or list, copy it exactly. "
            "Return only the final answer."
        )

    return (
        "You are given an exam open-ended question as an image. "
        f"The question language is {language}. The subject is {subject}. "
        "Read the question in the image carefully and answer concisely. "
        "Return only the final answer with no extra explanation."
    )


@dataclass(frozen=True)
class VlmConfig:
    model_id: str
    prompt_version: str = "baseline_v1"
    torch_dtype: str = "bfloat16"  # "float16" | "bfloat16" | "float32"
    device_map: str = "auto"
    trust_remote_code: bool = True
    max_new_tokens_mcq: int = 8
    max_new_tokens_openqa: int = 64
    max_pixels: Optional[int] = None
    min_pixels: Optional[int] = None
    local_files_only: bool = False
    api_base_url: str = ""
    api_model_name: str = ""
    api_key: str = ""
    api_timeout_seconds: int = 600


class VlmRunner:
    def __init__(self, cfg: VlmConfig):
        self.cfg = cfg
        self._model = None
        self._processor = None

    def load(self):
        if self.is_remote_api:
            return
        if self._model is not None:
            return

        import torch
        from transformers import AutoConfig, AutoProcessor

        adapter_dir: Optional[str] = None
        base_model_id = self.cfg.model_id
        processor_source = self.cfg.model_id

        adapter_config_path = os.path.join(self.cfg.model_id, "adapter_config.json")
        if os.path.isdir(self.cfg.model_id) and os.path.exists(adapter_config_path):
            from peft import PeftConfig

            adapter_dir = self.cfg.model_id
            peft_cfg = PeftConfig.from_pretrained(adapter_dir)
            base_model_id = peft_cfg.base_model_name_or_path
            processor_source = adapter_dir

        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[self.cfg.torch_dtype]

        # Note: Qwen VL models are supported via transformers model_doc, but
        # depending on local version, trust_remote_code may still be required.
        model_config = AutoConfig.from_pretrained(
            base_model_id,
            trust_remote_code=self.cfg.trust_remote_code,
            local_files_only=self.cfg.local_files_only,
        )
        processor_kwargs: dict[str, Any] = {
            "trust_remote_code": self.cfg.trust_remote_code,
            "local_files_only": self.cfg.local_files_only,
        }
        if self.cfg.max_pixels is not None:
            processor_kwargs["max_pixels"] = self.cfg.max_pixels
        if self.cfg.min_pixels is not None:
            processor_kwargs["min_pixels"] = self.cfg.min_pixels
        self._processor = AutoProcessor.from_pretrained(processor_source, **processor_kwargs)

        cfg_name = model_config.__class__.__name__
        if cfg_name == "Qwen2_5_VLConfig":
            from transformers.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration as ModelCls
        elif cfg_name == "Qwen3VLConfig":
            from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration as ModelCls
        elif cfg_name == "Qwen2VLConfig":
            from transformers.models.qwen2_vl import Qwen2VLForConditionalGeneration as ModelCls
        else:
            # Fallback for other seq2seq-capable models.
            from transformers import AutoModelForSeq2SeqLM as ModelCls

        self._model = ModelCls.from_pretrained(
            base_model_id,
            torch_dtype=dtype,  # transformers prints deprecation warning in this build; safe to keep
            device_map=self.cfg.device_map,
            trust_remote_code=self.cfg.trust_remote_code,
            config=model_config,
            local_files_only=self.cfg.local_files_only,
        )

        if adapter_dir is not None:
            from peft import PeftModel

            self._model = PeftModel.from_pretrained(self._model, adapter_dir, is_trainable=False)

        try:
            self._model.eval()
        except Exception:
            pass

    @property
    def model(self):
        self.load()
        return self._model

    @property
    def processor(self):
        self.load()
        return self._processor

    @property
    def is_remote_api(self) -> bool:
        return bool(self.cfg.api_base_url.strip())

    @property
    def prompt_version(self) -> str:
        return (self.cfg.prompt_version or "baseline_v1").strip().lower()

    def _build_prompt(self, *, task: str, language: str, subject: str) -> str:
        return build_prompt(
            prompt_version=self.prompt_version,
            task=task,
            language=language,
            subject=subject,
        )

    def _encode(self, prompt: str, image: Any):
        """
        Encode inputs for the underlying VLM. Qwen VL processors support a chat template.
        We implement a small compatibility layer:
        - Prefer apply_chat_template if present
        - Fall back to plain text+image encoding
        """
        proc = self.processor

        if hasattr(proc, "apply_chat_template"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = proc.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return proc(text=[text], images=[image], return_tensors="pt")

        # Fallback
        return proc(text=[prompt], images=[image], return_tensors="pt")

    def _decode(self, generated_ids):
        proc = self.processor
        if hasattr(proc, "batch_decode"):
            return proc.batch_decode(generated_ids, skip_special_tokens=True)
        # Last-resort
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.cfg.model_id, trust_remote_code=True)
        return tok.batch_decode(generated_ids, skip_special_tokens=True)

    def _generated_suffix_ids(self, inputs: dict[str, Any], generated_ids):
        input_ids = inputs.get("input_ids")
        if input_ids is None:
            return generated_ids

        prompt_len = int(input_ids.shape[-1])
        return generated_ids[:, prompt_len:]

    def _clean_openqa_text(self, text: str) -> str:
        cleaned = text.strip()
        cleaned = _CHAT_NOISE_RE.sub("", cleaned).strip()
        cleaned = cleaned.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()
        cleaned = cleaned.strip("`\"' \t\r\n")

        if self.prompt_version == "prompt_fix_v1":
            cleaned = re.sub(
                r"^(?:answer|final answer|response|output|答案|回答|答|risposta|odgovor|отговор|одговор)\s*[:：-]\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            ).strip()

            lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
            if lines:
                cleaned = lines[0]

            cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)]|[A-E][.)])\s*", "", cleaned).strip()

        return cleaned

    def _image_to_data_url(self, image: Any) -> str:
        mime = "image/png"

        if hasattr(image, "save"):
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            raw = buf.getvalue()
        elif isinstance(image, dict):
            if image.get("bytes") is not None:
                raw = image["bytes"]
                mime = image.get("mime_type", mime)
            elif image.get("path"):
                path = str(image["path"])
                with open(path, "rb") as f:
                    raw = f.read()
                if path.lower().endswith(".jpg") or path.lower().endswith(".jpeg"):
                    mime = "image/jpeg"
            else:
                raise TypeError("Unsupported image dict format for remote API call")
        elif isinstance(image, str):
            with open(image, "rb") as f:
                raw = f.read()
            if image.lower().endswith(".jpg") or image.lower().endswith(".jpeg"):
                mime = "image/jpeg"
        else:
            raise TypeError(f"Unsupported image type for remote API call: {type(image)!r}")

        encoded = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def _normalize_remote_content(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                    continue
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            return "\n".join(p for p in parts if p).strip()
        return ""

    def _remote_chat_completion(self, *, prompt: str, image: Any, max_tokens: int) -> str:
        base_url = self.cfg.api_base_url.rstrip("/")
        model_name = self.cfg.api_model_name.strip() or self.cfg.model_id
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": self._image_to_data_url(image)}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
        }

        req = urllib.request.Request(
            url=f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.cfg.api_key.strip():
            req.add_header("Authorization", f"Bearer {self.cfg.api_key.strip()}")

        with urllib.request.urlopen(req, timeout=self.cfg.api_timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"Remote VLM returned no choices: {body}")

        message = choices[0].get("message") or {}
        content = self._normalize_remote_content(message.get("content"))
        return content.strip()

    def predict_mcq(self, *, image: Any, language: str, subject: str) -> str:
        if self.is_remote_api:
            prompt = self._build_prompt(task="mcq", language=language, subject=subject)
            text = self._remote_chat_completion(
                prompt=prompt,
                image=image,
                max_tokens=self.cfg.max_new_tokens_mcq,
            ).strip()
            m = _MCQ_LETTER_RE.search(text)
            if m:
                return m.group(1).upper()
            return "A"

        import torch

        prompt = self._build_prompt(task="mcq", language=language, subject=subject)
        inputs = self._encode(prompt, image)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.cfg.max_new_tokens_mcq,
            )

        generated_only = self._generated_suffix_ids(inputs, out)
        text = self._decode(generated_only)[0].strip()
        m = _MCQ_LETTER_RE.search(text)
        if m:
            return m.group(1).upper()
        # Conservative fallback: always output a valid key
        return "A"

    def predict_openqa(self, *, image: Any, language: str, subject: str) -> str:
        if self.is_remote_api:
            prompt = self._build_prompt(task="openqa", language=language, subject=subject)
            text = self._remote_chat_completion(
                prompt=prompt,
                image=image,
                max_tokens=self.cfg.max_new_tokens_openqa,
            ).strip()
            text = self._clean_openqa_text(text)
            return text or ""

        import torch

        prompt = self._build_prompt(task="openqa", language=language, subject=subject)
        inputs = self._encode(prompt, image)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.cfg.max_new_tokens_openqa,
            )

        generated_only = self._generated_suffix_ids(inputs, out)
        text = self._decode(generated_only)[0].strip()
        text = self._clean_openqa_text(text)
        return text or ""


def set_hf_mirror_env() -> None:
    # Respect existing HF_ENDPOINT; default to common mirror if unset.
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
